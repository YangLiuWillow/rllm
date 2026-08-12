#!/usr/bin/env python3
"""Slurm-style submit script: run an rllm eval against a temporary RunPod vLLM pod.

Flow: create GPU pod (vLLM serving the model) -> wait until /health + model
loaded -> run `rllm eval` locally against it -> terminate the pod (always,
unless --keep-pod). Sandboxes stay local (Docker on this machine); only model
inference happens on RunPod.

Usage:
  .venv/bin/python runpod_eval.py                          # defaults: 1 task, Qwen3.6-27B-FP8, A40/A6000
  .venv/bin/python runpod_eval.py --max-examples 5 --concurrency 2
  .venv/bin/python runpod_eval.py --gpus "NVIDIA L40S" --model Qwen/Qwen3.6-27B-FP8
  .venv/bin/python runpod_eval.py --pod-id abc123 --keep-pod   # reuse a running pod
  .venv/bin/python runpod_eval.py --teardown abc123            # just kill a pod

The RunPod API key is read from $RUNPOD_API_KEY, falling back to
~/Desktop/Lin_startup/pie-rl/.env. HF_TOKEN is forwarded to the pod if present
(speeds up / unlocks Hugging Face downloads).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REST = "https://rest.runpod.io/v1"
ENV_FILE = Path.home() / "Desktop/Lin_startup/pie-rl/.env"
REPO = Path(__file__).resolve().parent

# BF16 27B needs ~54 GB weights + KV -> 80 GB cards, priority-ordered by price.
# Ampere/Hopper only: stock vllm-openai images crash-loop on Blackwell (RTX PRO 6000)
# — pod ir70e3374mzl5r never served in 30 min on 2026-08-06.
DEFAULT_GPUS = ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA H100 PCIe"]
DEFAULT_MODEL = "Qwen/Qwen3.6-27B"
# Budget alternative: --gpus "NVIDIA A40" --model QuantTrio/Qwen3.6-27B-AWQ ($0.44/hr).
# Qwen's official FP8 needs Ada/Hopper (block quant, cc >= 8.9) — not Ampere A40s.


def read_env_var(name: str) -> str | None:
    import os

    if os.environ.get(name):
        return os.environ[name].strip()
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def api(key: str, method: str, path: str, body: dict | None = None) -> dict | list | None:
    req = urllib.request.Request(
        f"{REST}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:500]
        raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {detail}") from e


def http_get_status(url: str, timeout: float = 10) -> int:
    # RunPod's proxy 403s Python-urllib's default User-Agent.
    req = urllib.request.Request(url, headers={"User-Agent": "runpod-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def create_pod(key: str, args: argparse.Namespace) -> str:
    vllm_cmd = [
        "--model", args.model,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--max-model-len", str(args.max_model_len),
        "--enable-auto-tool-choice",
        "--tool-call-parser", args.tool_call_parser,
    ]
    if args.reasoning_parser:
        vllm_cmd += ["--reasoning-parser", args.reasoning_parser]

    env = {}
    hf_token = read_env_var("HF_TOKEN")
    if hf_token:
        env["HF_TOKEN"] = hf_token

    body = {
        "name": f"rllm-eval-{int(time.time())}",
        "computeType": "GPU",
        "cloudType": args.cloud,
        "gpuTypeIds": args.gpus,
        "gpuTypePriority": "availability",
        "gpuCount": 1,
        "imageName": args.image,
        "dockerStartCmd": vllm_cmd,
        "ports": ["8000/http"],
        "containerDiskInGb": args.disk_gb,
        "volumeInGb": 0,
        "env": env,
    }
    pod = api(key, "POST", "/pods", body)
    pod_id = pod["id"]
    print(f"[runpod] created pod {pod_id} ({pod.get('machine', {}).get('gpuTypeId') or args.gpus})")
    return pod_id


def wait_ready(key: str, pod_id: str, timeout_s: int) -> str:
    base = f"https://{pod_id}-8000.proxy.runpod.net"
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        pod = api(key, "GET", f"/pods/{pod_id}")
        status = pod.get("desiredStatus"), pod.get("lastStartedAt") is not None
        if status != last:
            print(f"[runpod] pod status: {pod.get('desiredStatus')}")
            last = status
        # vLLM /health returns 200 only once the server is up; the model is
        # loaded before the server binds, so 200 here means ready to serve.
        if http_get_status(f"{base}/health") == 200:
            print(f"[runpod] vLLM healthy at {base}")
            return base
        time.sleep(15)
    raise TimeoutError(f"pod {pod_id} not serving after {timeout_s}s — check RunPod console logs")


def run_eval(base_url: str, args: argparse.Namespace) -> int:
    cmd = [
        str(REPO / ".venv/bin/rllm"), "eval", args.benchmark,
        "--agent", args.agent,
        "--sandbox-backend", "docker",
        "--max-examples", str(args.max_examples),
        "--concurrency", str(args.concurrency),
        "--base-url", f"{base_url}/v1",
        "--model", args.model,
        "--max-tokens", str(args.eval_max_tokens),
    ] + args.extra
    print(f"[eval] {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gpus", default=",".join(DEFAULT_GPUS), help="comma-separated RunPod gpuTypeIds, priority order")
    p.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    p.add_argument("--image", default="vllm/vllm-openai:latest")
    p.add_argument("--disk-gb", type=int, default=100)
    p.add_argument("--max-model-len", type=int, default=65536)
    p.add_argument("--eval-max-tokens", type=int, default=8192, help="cap on output tokens per request, gateway-enforced (qwen-code asks for 64000 by default)")
    p.add_argument("--tool-call-parser", default="qwen3_coder", help="vLLM tool parser (qwen3_coder per the Qwen3.6 model card)")
    p.add_argument("--reasoning-parser", default="qwen3", help="vLLM reasoning parser ('' to disable)")
    p.add_argument("--benchmark", default="rllm-swesmith")
    p.add_argument("--agent", default="qwen-code")
    p.add_argument("--max-examples", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--boot-timeout", type=int, default=1800, help="seconds to wait for the pod + model load")
    p.add_argument("--pod-id", help="reuse an existing pod instead of creating one")
    p.add_argument("--keep-pod", action="store_true", help="do not terminate the pod afterwards")
    p.add_argument("--teardown", metavar="POD_ID", help="terminate this pod and exit")
    p.add_argument("extra", nargs="*", help="extra args passed through to `rllm eval`")
    args = p.parse_args()
    args.gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    key = read_env_var("RUNPOD_API_KEY")
    if not key:
        print("RUNPOD_API_KEY not found (env or pie-rl/.env)", file=sys.stderr)
        return 1

    if args.teardown:
        api(key, "DELETE", f"/pods/{args.teardown}")
        print(f"[runpod] pod {args.teardown} terminated")
        return 0

    created = False
    pod_id = args.pod_id
    t0 = time.time()
    try:
        if not pod_id:
            pod_id = create_pod(key, args)
            created = True
        base_url = wait_ready(key, pod_id, args.boot_timeout)
        rc = run_eval(base_url, args)
        return rc
    finally:
        mins = (time.time() - t0) / 60
        if pod_id and (created and not args.keep_pod):
            try:
                api(key, "DELETE", f"/pods/{pod_id}")
                print(f"[runpod] pod {pod_id} terminated after {mins:.1f} min")
            except Exception as e:
                print(f"[runpod] FAILED to terminate pod {pod_id}: {e} — kill it manually!", file=sys.stderr)
        elif pod_id:
            print(f"[runpod] pod {pod_id} left running ({mins:.1f} min so far) — terminate with: runpod_eval.py --teardown {pod_id}")


if __name__ == "__main__":
    raise SystemExit(main())
