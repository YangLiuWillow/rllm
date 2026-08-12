#!/usr/bin/env python3
"""Phase 1a exit check: transform_episodes_to_dataproto produces MERGED rows.

Runs inside a Linux container (verl is Linux-only): feed the golden-trace
episodes through the verl transform and assert the append-only invariant
made it merge each multi-step trajectory into ONE training row (prefix-merged)
rather than one row per step, with no EnrichMismatchError.

Usage (container: /rllm = rllm repo, /fixtures = pie tests fixtures dir):
  python /rllm/verl_transform_check.py /fixtures/rl_completions/episodes/*.json
"""

from __future__ import annotations

import glob
import json
import sys

sys.path.insert(0, "/rllm")

from transformers import AutoTokenizer  # noqa: E402

from rllm.trainer.verl.transform import transform_episodes_to_dataproto  # noqa: E402
from rllm.types import Episode  # noqa: E402


class StubEngine:
    """transform_episodes_to_dataproto only touches .tokenizer / .processor."""

    processor = None

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer


def main() -> int:
    paths = sorted(p for arg in (sys.argv[1:] or ["/fixtures/rl_completions/episodes/*.json"]) for p in glob.glob(arg))
    if not paths:
        print("no episode files matched")
        return 1

    episodes = [Episode.model_validate(json.load(open(p))) for p in paths]

    # Step.model_output is typed Any (circular-import dodge), so JSON
    # round-trip leaves a dict; the transform expects ModelOutput attributes.
    from dataclasses import fields as dc_fields

    from rllm.engine.rollout.rollout_engine import ModelOutput

    from rllm.workflows.workflow import TerminationReason

    mo_fields = {f.name for f in dc_fields(ModelOutput)}
    for ep in episodes:
        if isinstance(ep.termination_reason, str):
            try:
                ep.termination_reason = TerminationReason(ep.termination_reason)
            except ValueError:
                ep.termination_reason = TerminationReason[ep.termination_reason.rsplit(".", 1)[-1]]
        for tj in ep.trajectories:
            for s in tj.steps:
                if isinstance(s.model_output, dict):
                    mo = {k: v for k, v in s.model_output.items() if k in mo_fields}
                    mo.pop("tool_calls", None)  # nested ToolCall dicts; unused by the transform
                    s.model_output = ModelOutput(**mo)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")

    n_trajs = sum(len(ep.trajectories) for ep in episodes)
    n_steps = sum(len(t.steps) for ep in episodes for t in ep.trajectories)
    print(f"input: {len(episodes)} episodes, {n_trajs} trajectories, {n_steps} steps")

    batch = transform_episodes_to_dataproto(
        episodes,
        StubEngine(tok),
        max_prompt_length=32768,
        max_response_length=8192,
    )

    rows = batch.batch["input_ids"].shape[0]
    mm = batch.meta_info.get("merge_metrics", {})
    print(f"DataProto rows: {rows}")
    print(f"tensor keys: {sorted(batch.batch.keys())}")
    print(f"merge_metrics: {mm}")

    ok = rows == n_trajs
    print(f"\nMERGE CHECK: rows({rows}) == trajectories({n_trajs}) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        return 1

    # Sanity: response mask covers > 0 tokens per row
    if "response_mask" in batch.batch:
        import torch

        per_row = batch.batch["response_mask"].sum(dim=1)
        print(f"response tokens per row: {per_row.tolist()}")
        if bool((per_row == 0).any()):
            print("FAIL: some row has an empty response mask")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
