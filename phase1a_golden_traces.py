#!/usr/bin/env python3
"""Phase 1a golden-trace capture: qwen-code episodes through a TRAINING-mode
gateway against a stock vLLM worker (pie-rl-verl-integration.md §5 Phase 1a).

Differences from `rllm eval`:
  * gateway runs with cumulative_token_mode=True + an explicit renderer
    family — turn k+1 is forwarded as pre-tokenized /v1/completions
    extending turn k's exact token IDs (append-only invariant);
  * logprobs + return_token_ids injection ON (vLLM-only fields);
  * traces persist to sqlite (the golden gateway-side capture);
  * after the run, every step is checked for prompt_ids/response_ids/
    logprobs and episodes are dumped next to the sqlite db.

Client-side wire captures: run with RLLM_QWEN_OPENAI_LOGGING=1 (this driver
sets it) and keep wire_capture_watcher.sh running to pull /testbed/logs/openai
out of the sandboxes before teardown.

Usage:
  .venv/bin/python phase1a_golden_traces.py --base-url https://<pod>-8000.proxy.runpod.net/v1 \
      --model Qwen/Qwen3.6-27B --renderer-family qwen3 --max-examples 1 --attempts 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from omegaconf import OmegaConf


def build_gateway(upstream_url: str, model: str, renderer_family: str, db_path: str):
    from rllm.gateway.manager import EvalGatewayManager, GatewayManager, _find_free_port

    class TrainingModeEvalGateway(EvalGatewayManager):
        """Eval-shaped lifecycle (static upstream), training-shaped data path."""

        add_logprobs = True
        add_return_token_ids = True

        def __init__(self) -> None:
            cfg = OmegaConf.create(
                {
                    "rllm": {
                        "gateway": {
                            "host": "127.0.0.1",
                            "port": _find_free_port(),
                            "store": "sqlite",
                            "db_path": db_path,
                            "tunnel": None,
                            "cumulative_token_mode": True,
                            "renderer_family": renderer_family,
                        }
                    },
                    "model": {"name": model},
                }
            )
            GatewayManager.__init__(self, cfg, mode="thread")
            self._upstream_urls = [upstream_url]

    return TrainingModeEvalGateway()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True, help="vLLM OpenAI-compatible URL (…/v1)")
    p.add_argument("--model", required=True)
    p.add_argument("--renderer-family", default="qwen3")
    p.add_argument("--benchmark-dir", default=str(Path.home() / ".rllm/datasets/rllm-swesmith"))
    p.add_argument("--max-examples", type=int, default=1)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--out", default=str(Path.home() / ".rllm/golden_traces/phase1a"))
    args = p.parse_args()

    os.environ["RLLM_QWEN_OPENAI_LOGGING"] = "1"  # client-side wire capture

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db_path = str(out / "gateway_traces.sqlite")

    from rllm.eval.agent_loader import load_agent
    from rllm.eval.runner import run_dataset
    from rllm.tasks.loader import BenchmarkLoader

    bench = BenchmarkLoader.load(args.benchmark_dir, harness_name="qwen-code")
    tasks = bench.tasks[: args.max_examples]
    agent_flow = load_agent("qwen-code")

    # The engine batch-deletes harvested sessions from the trace store at end
    # of run, so the raw vLLM request/response pairs only survive via a
    # mid-run snapshot (sqlite online-backup every few seconds; last one wins).
    import sqlite3
    import threading

    snap_path = str(out / "gateway_traces_snapshot.sqlite")
    snap_stop = threading.Event()

    def _snapshot_loop() -> None:
        while not snap_stop.is_set():
            try:
                src = sqlite3.connect(db_path)
                dst = sqlite3.connect(snap_path + ".tmp")
                with dst:
                    src.backup(dst)
                dst.close()
                src.close()
                n = sqlite3.connect(snap_path + ".tmp").execute("SELECT COUNT(*) FROM traces").fetchone()[0]
                if n > 0:  # never overwrite a populated snapshot with an emptied store
                    os.replace(snap_path + ".tmp", snap_path)
            except Exception:
                pass
            snap_stop.wait(3)

    gateway = build_gateway(args.base_url, args.model, args.renderer_family, db_path)
    gateway.start()
    snap_thread = threading.Thread(target=_snapshot_loop, daemon=True)
    snap_thread.start()
    try:
        result, episodes = asyncio.run(
            run_dataset(
                tasks,
                agent_flow,
                base_url=args.base_url,
                model=args.model,
                concurrency=args.concurrency,
                sandbox_backend="docker",
                agent_name="qwen-code",
                dataset_name="phase1a-golden",
                gateway=gateway,
                sampling_params={"max_tokens": args.max_tokens},
                attempts=args.attempts,
            )
        )
    finally:
        snap_stop.set()
        snap_thread.join(timeout=10)
        gateway.stop()

    # Dump raw wire pairs from the snapshot (request/response as the gateway
    # saw them — for cumulative turns that's the /v1/completions envelope).
    raw_dir = out / "raw_envelopes"
    raw_dir.mkdir(exist_ok=True)
    try:
        import sqlite3 as _sq

        conn = _sq.connect(snap_path)
        rows = conn.execute("SELECT trace_id, data FROM traces").fetchall()
        for trace_id, data in rows:
            (raw_dir / f"{trace_id}.json").write_text(data if isinstance(data, str) else data.decode())
        print(f"raw envelopes: {len(rows)} traces -> {raw_dir}")
    except Exception as e:
        print(f"raw envelope dump failed: {e}")

    # --- Enrichment audit: the Phase 1a exit criterion, per step -----------
    report = {"episodes": len(episodes), "steps": 0, "enriched_steps": 0, "missing": []}
    for ep in episodes:
        ep_dict = ep.to_dict() if hasattr(ep, "to_dict") else json.loads(ep.model_dump_json())
        for tj in ep_dict.get("trajectories", []):
            for i, step in enumerate(tj.get("steps", [])):
                report["steps"] += 1
                ok = bool(step.get("prompt_ids")) and bool(step.get("response_ids")) and bool(step.get("logprobs"))
                if ok:
                    report["enriched_steps"] += 1
                else:
                    report["missing"].append({"episode": ep_dict.get("id"), "step": i})
        (out / f"episode_{ep_dict.get('id', 'unknown').replace('/', '_')}.json").write_text(json.dumps(ep_dict, indent=1))

    report["fully_enriched"] = report["steps"] > 0 and report["enriched_steps"] == report["steps"]
    (out / "enrichment_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"gateway traces: {db_path}")
    return 0 if report["fully_enriched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
