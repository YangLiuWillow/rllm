#!/usr/bin/env python3
"""Determinism check for the qwen-code RL launch profile (Track A / Phase 0 exit).

Reruns the same 1-task eval N times (default 2) with ``RLLM_QWEN_OPENAI_LOGGING=1``
so the CLI writes its exact wire JSON to ``<cwd>/logs/openai`` inside the sandbox.
Sandboxes are destroyed at teardown, so a watcher thread ``docker cp``s the
capture dir (and ``/tmp/qwen-code.log``) out of every live ``rllm-sandbox-*``
container every few seconds — the last copy before teardown wins.

Checks (exit criterion from pie/docs/qwen-code-rl-audit.md §6 / progress.md):
  1. append-only   — within a run, request k's ``messages`` must be a strict
                     prefix of request k+1's (no history rewrite).
  2. head (intra)  — system prompt + first user message byte-identical across
                     every step of a run.
  3. head (inter)  — step-0 prompt head byte-identical across runs.
  4. compaction    — no compaction/compression/summarization markers anywhere
                     in the wire JSON or the CLI stdout log.

Exit 0 = all checks pass on all runs.

Usage:
  .venv/bin/python determinism_check.py                     # 2 runs vs the warm pod
  .venv/bin/python determinism_check.py --pod-id abc123
  .venv/bin/python determinism_check.py --base-url http://127.0.0.1:4000/v1 --model qwen3-0.6b-32k
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
COMPACTION_RE = re.compile(r"compact|compress(?:ed|ing|ion)|summariz|state_snapshot", re.IGNORECASE)


# ---------------------------------------------------------------- watcher

def _docker(*argv: str, timeout: int = 20) -> str:
    try:
        out = subprocess.run(
            ["docker", *argv], capture_output=True, text=True, timeout=timeout
        )
        return out.stdout if out.returncode == 0 else ""
    except Exception:
        return ""


def watcher(dest: Path, stop: threading.Event) -> None:
    """Copy wire captures out of live rllm sandboxes until ``stop`` is set."""
    while not stop.is_set():
        ids = _docker("ps", "-q", "--filter", "name=rllm-sandbox-").split()
        for cid in ids:
            # qwen-code writes to <cwd>/logs/openai; cwd depends on the exec,
            # so locate rather than assume.
            found = _docker(
                "exec", cid, "sh", "-c",
                "find / -maxdepth 6 -type d -path '*/logs/openai' "
                "-not -path '/proc/*' -not -path '/sys/*' 2>/dev/null | head -3",
            )
            for path in found.split():
                _docker("cp", f"{cid}:{path}", str(dest / f"openai_{cid[:12]}"), timeout=60)
            _docker("cp", f"{cid}:/tmp/qwen-code.log", str(dest / f"qwen-code_{cid[:12]}.log"), timeout=60)
        stop.wait(3)


# ---------------------------------------------------------------- capture parsing

def load_requests(run_dir: Path) -> list[tuple[str, list]]:
    """Return [(filename, messages)] for every wire request, in step order.

    Repeated ``docker cp`` runs nest a second copy of the capture dir
    (``openai_<id>/openai/...``), so dedupe by basename and order by the
    timestamp embedded in the filename, not by path.
    """
    by_name: dict[str, list] = {}
    for f in run_dir.rglob("*.json"):
        if f.name in by_name:
            continue
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        body = data.get("request", data) if isinstance(data, dict) else None
        if isinstance(body, dict) and isinstance(body.get("messages"), list):
            by_name[f.name] = body["messages"]
    return sorted(by_name.items())


def canon(msg: dict) -> str:
    return json.dumps(msg, sort_keys=True, ensure_ascii=False)


def head_of(messages: list) -> str:
    """System prompt + first user message, canonicalized."""
    head = messages[:1]
    if len(messages) > 1 and messages[1].get("role") == "user":
        head = messages[:2]
    return "\n".join(canon(m) for m in head)


# ---------------------------------------------------------------- checks

def check_run(run_dir: Path) -> tuple[list[str], list]:
    """Return (failures, requests) for one run's captures."""
    fails: list[str] = []
    reqs = load_requests(run_dir)
    if not reqs:
        return [f"no wire captures found under {run_dir} — watcher missed the sandbox?"], reqs

    # 1. append-only prefix property
    for (name_a, prev), (name_b, cur) in zip(reqs, reqs[1:]):
        if len(cur) < len(prev):
            fails.append(f"append-only: {name_b} has FEWER messages than {name_a} ({len(cur)} < {len(prev)})")
            continue
        for i, m in enumerate(prev):
            if canon(m) != canon(cur[i]):
                fails.append(f"append-only: {name_b} rewrites message[{i}] of {name_a} (role={m.get('role')})")
                break

    # 2. intra-run head stability
    heads = {head_of(msgs) for _, msgs in reqs}
    if len(heads) > 1:
        fails.append(f"head(intra): {len(heads)} distinct prompt heads across {len(reqs)} steps")

    # 4. compaction markers — scan REQUEST messages only (model responses
    # legitimately say "to summarize"), plus a narrow scan of CLI stdout
    # (which also echoes model output, so only compact/compress there).
    for name, messages in reqs:
        for i, msg in enumerate(messages):
            m = COMPACTION_RE.search(canon(msg))
            if m:
                fails.append(f"compaction-marker '{m.group(0)}' in {name} messages[{i}] (role={msg.get('role')})")
    log_re = re.compile(r"compact|compress(?:ed|ing|ion)", re.IGNORECASE)
    for f in run_dir.rglob("*.log"):
        for line in f.read_text(errors="replace").splitlines():
            m = log_re.search(line)
            if m:
                fails.append(f"compaction-marker '{m.group(0)}' in {f.name}: {line.strip()[:160]}")

    return fails, reqs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--pod-id", default="d82q264crtexyb", help="RunPod pod id serving vLLM on 8000/http")
    p.add_argument("--base-url", default=None, help="override; defaults to the pod proxy URL")
    p.add_argument("--model", default="Qwen/Qwen3.6-27B")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--benchmark", default="rllm-swesmith")
    p.add_argument("--agent", default="qwen-code")
    p.add_argument("--out", default=None, help="output root (default ~/.rllm/determinism_check/<ts>)")
    p.add_argument("--analyze-only", metavar="DIR", help="re-analyze existing captures, no new eval runs")
    args = p.parse_args()

    base_url = args.base_url or f"https://{args.pod_id}-8000.proxy.runpod.net/v1"
    if args.analyze_only:
        out_root = Path(args.analyze_only).expanduser()
        args.runs = len(sorted(out_root.glob("run*")))
    else:
        out_root = Path(args.out) if args.out else Path.home() / ".rllm/determinism_check" / time.strftime("%Y%m%d_%H%M%S")
        out_root.mkdir(parents=True, exist_ok=True)
    print(f"[det] captures -> {out_root}")

    import os
    env = dict(os.environ, RLLM_QWEN_OPENAI_LOGGING="1")

    for n in range(args.runs if not args.analyze_only else 0):
        run_dir = out_root / f"run{n}"
        run_dir.mkdir(exist_ok=True)
        stop = threading.Event()
        t = threading.Thread(target=watcher, args=(run_dir, stop), daemon=True)
        t.start()
        cmd = [
            str(REPO / ".venv/bin/rllm"), "eval", args.benchmark,
            "--agent", args.agent,
            "--sandbox-backend", "docker",
            "--max-examples", "1",
            "--concurrency", "1",
            "--base-url", base_url,
            "--model", args.model,
            "--max-tokens", str(args.max_tokens),
        ]
        print(f"[det] run {n}: {' '.join(cmd)}")
        rc = subprocess.call(cmd, cwd=REPO, env=env)
        stop.set()
        t.join(timeout=90)
        if rc != 0:
            print(f"[det] run {n}: rllm eval exited {rc}", file=sys.stderr)

    # ---- analysis
    all_fails: list[str] = []
    step0_heads: dict[int, str] = {}
    for n in range(args.runs):
        run_dir = out_root / f"run{n}"
        fails, reqs = check_run(run_dir)
        print(f"\n[det] run {n}: {len(reqs)} wire requests, {len(fails)} failure(s)")
        for f in fails:
            print(f"  FAIL {f}")
        all_fails += [f"run{n}: {f}" for f in fails]
        if reqs:
            step0_heads[n] = head_of(reqs[0][1])

    # 3. inter-run head stability
    if len(set(step0_heads.values())) > 1:
        all_fails.append(f"head(inter): step-0 prompt head differs across runs {sorted(step0_heads)}")
        print("  FAIL head(inter): step-0 prompt head differs across runs")
    elif step0_heads:
        print("\n[det] head(inter): step-0 head byte-identical across runs")

    print(f"\n[det] {'PASS' if not all_fails else f'FAIL ({len(all_fails)})'} — captures kept at {out_root}")
    return 0 if not all_fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
