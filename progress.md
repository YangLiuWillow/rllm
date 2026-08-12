# Project Progress

Goal: validate the rllm eval pipeline locally with all defaults, then scale to RunPod with larger Qwen models.

## Step 1 — Docker up ✅ (2026-08-05)

- Docker Desktop had been uninstalled (dangling root-owned symlinks in `/usr/local/bin`, stale socket).
- Reinstalled via `brew install --cask --no-binaries docker-desktop` (the `--no-binaries` flag avoids the sudo prompt Homebrew needs to overwrite the old symlinks; the old symlinks now point at the fresh app anyway).
- Verified: engine 29.6.2, aarch64, 8 CPUs, 4 GB VM memory (kept at default for now).

## Step 2 — Vanilla hello-world eval ✅ (2026-08-05)

**Result:** `rllm eval rllm-swesmith --agent qwen-code --max-examples 1 --concurrency 1 --sandbox-backend docker` completes end to end. Accuracy 0/1 (expected with a 0.6B model), errors 0, 825s total (setup 134s, agentflow 461s with 3 LLM steps / 113s model time, verifier 222s). Traces: `~/.rllm/eval_results/rllm-swesmith_qwen3-0.6b-32k_20260806_035750` (`rllm view <id>`).

**Model serving (local, no API key):**
- Ollama (already installed, Metal-accelerated on the M2) serving `qwen3-0.6b-32k` — a variant of `qwen3:0.6b` created with `num_ctx 32768` because Ollama's 4k default overflows qwen-code's prompts.
- rllm's own LiteLLM proxy (`EvalProxyManager`, provider string `ollama_chat`) at `127.0.0.1:4000` in front of Ollama.
- `~/.rllm/config.json`: provider `custom`, base_url `http://127.0.0.1:4000/v1`, model `qwen3-0.6b-32k`.

**Dataset:** 1-task SWE-Smith slice at `~/.rllm/datasets/rllm-swesmith` via `build_benchmark(out_dir=..., limit=1)` (full `rllm dataset pull` would fetch ~4.7K tasks / ~40 min).

**Issues found and fixed along the way:**
1. Venv had a stale `rllm-model-gateway` wheel → `create_app() got an unexpected keyword argument 'local_handler'`. Fixed by installing it editable from `./rllm-model-gateway` (matches `[tool.uv.sources]`).
2. Venv had `litellm 1.95.0`, which cannot import against the installed fastapi (`get_flat_dependant` ImportError) — the stock hosted-provider eval path was broken. Pinned back to `litellm[proxy]==1.83.0` per the repo's uv override.
3. `docker` pip package installed (docker sandbox backend needs it; it's only in the `swe` extra).
4. Gateway health-check pitfall: the gateway probes upstream `GET /health` (5s timeout, 3 strikes → worker marked dead → all agent calls 500). Ollama has no `/health` route, and LiteLLM's default `/health` live-calls the model, which starves behind long generations. Fixed with LiteLLM `general_settings: {background_health_checks: true, health_check_interval: 300}` — no repo changes.

**Known-but-unfixed (candidate upstream issues):**
- Published `rllm-model-gateway` wheel is behind the repo source.
- Gateway health check assumes a vLLM-style `/health`; `--base-url`/custom endpoints without one (e.g. Ollama) get marked dead. Declined to patch `session_router.py` locally — keep the framework stock; file upstream if it keeps biting.

**Loose ends:**
- LiteLLM proxy script lives at `~/.rllm/litellm_ollama_proxy.py`; start it with `.venv/bin/python ~/.rllm/litellm_ollama_proxy.py` before running evals (it must be running for evals to work). Edit `model_name` in the script when switching models.

## Step 3 — RunPod (in progress, 2026-08-06)

Submit script `runpod_eval.py` (repo root, git-excluded) — Slurm-style one-shot: creates a RunPod GPU pod running vLLM with `Qwen/Qwen3.6-27B-FP8`, waits for `/health` (vLLM serves it natively → no LiteLLM layer needed), runs `rllm eval` locally against it via `--base-url` (no config.json changes), terminates the pod in a `finally`. Sandboxes stay on the Mac.

- API key: `RUNPOD_API_KEY` from env or `pie-rl/.env` (also forwards `HF_TOKEN` to the pod).
- `--gpus` takes a priority list (RunPod falls back by availability); `--pod-id`/`--keep-pod` to reuse a warm pod across runs; `--teardown <id>` to clean up.
- Default GPUs: A40 → RTX A6000 (48 GB secure, cheapest fit for FP8 27B ≈ 28 GB weights).
- GPU chosen: A40 Secure Cloud $0.44/hr (community had no A40/A6000 availability).

**Findings from the first RunPod runs (2026-08-06):**
1. `Qwen/Qwen3.6-27B-FP8` crash-loops on the A40 — Qwen's FP8 checkpoints are block-quantized, vLLM needs compute capability ≥ 8.9 (Ada/Hopper); A40 is Ampere. Switched to `QuantTrio/Qwen3.6-27B-AWQ` (AWQ-Marlin works on Ampere, ~15 GB).
2. RunPod's proxy 403s Python-urllib's default User-Agent (curl and httpx pass) — script now sends a custom UA in its health poll.
3. qwen-code requests `max_tokens=64000` by default → vLLM 400s if `max_model_len` is smaller. Script now serves 64k context and passes `--max-tokens 8192` to `rllm eval` (gateway-enforced rewrite).
4. Tool calls silently dropped with `--tool-call-parser hermes` — the model chats but never acts (2-step episodes, no tool_calls in traces). Qwen3.6 needs `--tool-call-parser qwen3_coder` (per model card); script default updated.
5. Pod restarts wipe the container disk → every config change re-downloads image+weights (~10 min at $0.44/hr). If iteration continues, attach a RunPod network volume as HF cache.
6. Pipeline speed with the 27B on A40: episode in 122s total vs 825s local (llm 46s/2 steps vs 113s/3 steps on the 0.6B).

**Step 3 result (2026-08-06): RunPod pipeline fully validated.** With `qwen3_coder`, the agent ran a real 9-step session (glob → read_file → edit → 5× run_shell_command → summary): found the reversed-`exceptions` bug, patched it, verified. Episode 352s (llm 262s/9 steps). Reward 0.0 is *legitimate*: `combine_file` tasks inject several bugs per file (this one: 4+ mutations, 38 FAIL_TO_PASS tests); the issue text describes only one symptom, and the agent fixed only that one. Traces: `rllm view rllm-swesmith_QuantTrio_Qwen3.6-27B-AWQ_20260806_163022`. Pod terminated; total GPU spend for the session ≈ $0.60.

## Track A / Phase 0 (pie-rl-verl-integration.md) — 2026-08-06

- §6 launch profile baked into `rllm/harnesses/qwen_code.py`: env isolation (`QWEN_HOME`/`QWEN_RUNTIME_DIR`), telemetry/preconnect/auto-title off, `QWEN_CODE_TOOL_CALL_STYLE=general`, settings.json killing H1/H2/H9/H12/H13, `--bare --safe-mode --auth-type openai` + turn/wall/tool caps, npm pinned `@qwen-code/qwen-code@0.21.6`. `RLLM_QWEN_OPENAI_LOGGING=1` passes `--openai-logging` through. Fork patches (H3/H11) deferred per audit.
- Determinism check tooling: `determinism_check.py` at repo root (wire-capture watcher + byte-diff of prompt heads + compaction-marker scan). Ran after the 10-task eval freed the Docker VM — PASSED, see Track A section below.

## Phase 1a groundwork (done ahead of Track A exit)

- `renderers` installed; family map covers `Qwen/Qwen3-0.6B` exactly; `Qwen3.6-27B` dense not in map → pin `renderer_family: qwen3` and let Track B's parity harness verify byte-correctness for the 3.6 template.
- `phase1a_golden_traces.py` (repo root, git-excluded): training-mode gateway (cumulative_token_mode + logprobs + return_token_ids + sqlite traces) wrapped around the eval runner via `run_dataset(gateway=...)` — zero repo changes. Emits per-step enrichment report; exit 1 unless every step has prompt_ids/response_ids/logprobs.
- Integration doc updated: Phase 1a model → Qwen3.6-27B BF16 on RunPod (+ a 0.6B fixture set for the Phase 1b CPU swap).
- Not installed locally (Linux-only): `verl==0.8.0`, `vllm`, `flash-attn` — needed for `transform_episodes_to_dataproto` row-merge check; run that on a Linux box or defer to Phase 2 environment.

## Step 4 — 10-task RunPod eval ✅ (2026-08-06)

`runpod_eval.py --max-examples 10 --concurrency 4`, Qwen3.6-27B BF16 on an A100 SXM
(pod d82q264crtexyb): **6/10 accuracy, 0 errors, 36 min wall-clock**. Solved episodes ran
8–24 LLM steps; failures are the multi-bug `combine_file` pattern (incl. a 27-step
python-readability grind) — agent fixes the described symptom, not the other injected bugs.
Results: `rllm view rllm-swesmith_Qwen_Qwen3.6-27B_20260806_193357`.

- First attempt of this run died silently when Docker Desktop went down — and episodes/results
  only flush to disk at END of run (nothing persisted at 7/10), so a crashed eval is a total
  loss. Worth an upstream look (incremental episode writes exist in `episode_store` but
  weren't hit).
- The submit script's `finally`-teardown never ran on that hard kill → pod billed idle for
  ~1.5h. Check `runpod_eval.py --teardown` / the console after any crashed run.

## Track A determinism check ✅ (2026-08-06) — Phase 0 exit criterion met

`determinism_check.py` (repo root, git-excluded; rebuilt after the scratchpad copy was lost —
session scratchpads are tmp-cleaned, keep tools in-repo). Two 1-task rollouts vs the warm pod
with `RLLM_QWEN_OPENAI_LOGGING=1`; a docker-cp watcher rescues `<cwd>/logs/openai` before
sandbox teardown. Verified on 13+11 wire requests: **append-only holds (every request a strict
prefix of the next), prompt heads byte-identical within and across runs, zero compaction
markers in request messages**. Captures: `~/.rllm/determinism_check/20260806_131033`.

- Analyzer gotchas fixed en route: repeated `docker cp` nests a duplicate capture dir (dedupe
  by basename, sort by filename timestamp, not path); compaction-marker scan must skip model
  response text (models legitimately say "to summarize") — scan request messages only.

## Phase 1a — Golden traces through vLLM ✅ capture done, 27B arm (2026-08-06)

`phase1a_golden_traces.py` (training-mode gateway: cumulative_token_mode + qwen3.6 renderer +
logprobs/token-ids injection + sqlite traces) vs the warm A100 pod. Final capture at
`~/.rllm/golden_traces/phase1a/`: 2 qwen-code episodes (10+13 steps), **23/23 steps fully
enriched** (prompt_ids/response_ids/logprobs), **21/21 consecutive step-pairs hold token-level
append-only prefix extension**, one tool call per non-final turn, zero client retries. Client
wire captures (23 request/response JSONs) alongside under `wire/`.

Two real §3-contract gaps found and fixed en route (both in `rllm-model-gateway` — local edits
to tracked source, candidate upstream PRs):
1. `server.py`: `create_renderer()` API drift vs renderers 0.1.8 (typed config via
   `config_from_name`, not a `renderer=` kwarg). Also: renderers now has a proper `qwen3.6`
   family — supersedes the old `renderer_family: qwen3` pin; dense Qwen3.6-27B is still NOT in
   MODEL_RENDERER_MAP (only 3.6 MoE), so the family must be passed explicitly.
2. `proxy.py`: the cumulative `/v1/completions` rewrite returned raw text — vLLM's
   `--tool-call-parser`/`--reasoning-parser` only run on the chat endpoint, so tool calls
   reached qwen-code as literal `<tool_call>` XML and episodes died at 2 steps. Added
   `_parsed_chat_message`: renderer `parse_response` → OpenAI `tool_calls`/`reasoning_content`/
   `finish_reason:"tool_calls"`; streaming path buffers the completion and emits the parsed
   message as a single delta (SSE keep-alive comments while buffering). Second iteration:
   forward tool calls with non-OK parse status but usable name+arguments (e.g. hallucinated
   `glob` → INVALID_JSON absent a declared spec) — vLLM forwards these and qwen-code's
   "tool not found" reply is signal the model learns from; dropping caused contentless turns
   and duplicate-prompt retries (audit hazard H3 observed live).

Ops notes: gateway sqlite is empty post-run BY DESIGN (engine batch-deletes harvested
sessions; episode dumps + wire captures are the durable goldens — snapshot the sqlite mid-run
if raw pairs are ever needed). Archived failure captures: `phase1a_BUG_toolcalls_dropped`,
`phase1a_run2_retry_artifact`. Background watcher loops must guard with
`pgrep -f "phase1a_golden_traces[.]py"` (bracket trick) or they match their own command text
and never exit.

Fixtures copied to `pie/tests/inferlets/fixtures/rl_completions/` (2026-08-06, untracked —
commit on a branch when Phase 1b starts; README documents provenance + contract caveats).
NOTE: raw vLLM /v1/completions envelopes are NOT in the set (client wire captures are
gateway-sanitized; sqlite deleted post-run) — capture them during the 0.6B run via mid-run
sqlite snapshot.

**Phase 1a FULLY COMPLETE (2026-08-06).** The two remaining items closed:

1. **Small-model fixture set → Qwen3-1.7B** at `pie/tests/inferlets/fixtures/rl_completions_1.7b/`.
   0.6B was tried first and REJECTED: it never emits a tool call under qwen-code (both attempts
   answered in prose on turn 0), so episodes die at 1 step and the cumulative path is never
   exercised (failed captures archived at `~/.rllm/golden_traces/phase1a_0.6b_FAILED_no_toolcalls`).
   1.7B (the spec's original alternate) tool-calls reliably: 2 episodes (6 + 60 steps — one hit
   the 60-turn session cap), 66/66 enriched, append-only 5/5 + 59/59. The driver now also
   snapshots the gateway sqlite mid-run (online backup thread; engine deletes sessions post-run)
   and dumps per-turn trace records to `raw_envelopes/` — each carries vLLM-extracted
   `prompt_token_ids`/`completion_token_ids`/`logprobs`/`finish_reason` + chat-form raw_request.
   Literal /v1/completions bodies aren't retained by the gateway (it logs the chat-form request;
   the completions prompt == prompt_token_ids by construction) — good enough for contract tests.
2. **`transform_episodes_to_dataproto` merged-rows check PASSED on both fixture sets**
   (`verl_transform_check.py`, repo root, git-excluded; run in a linux/arm64 Docker container):
   27B: 23 steps → 2 rows (compression 11.5×); 1.7B: 66 steps → 2 rows. rows == trajectories,
   non-empty response masks. Container recipe (pip resolver backtracks forever on stock
   `pip install verl==0.8.0` — killed after 35 min): install
   `torch tensordict numpy omegaconf pydantic transformers cachetools uvicorn fastapi`, then
   `verl==0.8.0 --no-deps`. JSON→Episode round-trip needs rehydration of `model_output`
   (dict→ModelOutput dataclass) and `termination_reason` (str→enum) — see the check script.

All pods torn down (account verified at zero). Next: Phase 1b — build `inferlets/rl-completions`
against these fixtures (CPU), or Track B foundations if not already done.

## Phase 1b bring-up + engine bug hunt (2026-08-06/07)

`inferlets/rl-completions` built and contract-tested on pie branch `liu/rl-completions`
(worktree `Lin_startup/pie-rl-worktree`, 6 commits): §3.1 completions endpoint (streaming +
non-streaming, exact token-id echo, stop token in ids not text, raw unfiltered output),
empty-input API guard (the never-implemented "fix #6"), golden fixtures committed into
`tests/inferlets/fixtures/`, replay + probe tests, test-harness knobs.

**2026-08-10: FIXTURE REPLAY GREEN** — `test_rl_completions_replay` passes on an A40 pod
(portable-CUDA, Qwen3-1.7B F16-converted, local-path load, fixed runtime): both recorded
9.3k-token cumulative turns replay with byte-exact id echo and correct streaming envelope.
The Phase 1b "serve the recorded contract" milestone is met; next: KV snapshot reuse,
renderer parity + chat endpoint, then the vLLM→Pie swap.

Contract test PASSES (dummy + portable/Qwen3-0.6B, and on GPU per above). **Fixture replay is RED for an engine
reason: Qwen3-1.7B generation is broken on pie's portable driver — stock text-completion
reproduces it in ~80s** (forward silently samples zero tokens). Proven by two-machine A/B
(8GB M2 vs 96-CPU/503GB RunPod pod) eliminating memory/timeout/length/sampler/our-code.
Full ledger: `pie-rl-worktree/KNOWN_ISSUES.md` (incl. the "silent empty" failure family,
macOS Metal SIGKILL, dev-driver breakage, build paper cuts). Next session: C++ graph debug
in `driver/portable/src/graph_qwen3*.cpp` with the fast pod repro (pod recipe in project
memory; debug pods use `~/.ssh/id_ed25519_runpod` — the account key is passphrase-locked).

## Step 5 — Next candidates

- Phase 1a golden-trace capture: `phase1a_golden_traces.py` vs the same pod/model (pod kept warm).
- Better agent thoroughness: prompt/scaffold tuning or a stronger model (Qwen3-Coder-Next?) to
  push past symptom-only fixes on `combine_file` tasks.
- If iterating on vLLM flags again: attach a RunPod network volume as HF cache so restarts don't
  re-download weights.
