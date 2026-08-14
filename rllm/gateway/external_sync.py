"""R-G2: weight sync for an external rollout fleet (the pie bridge).

R-G1 (``rllm.gateway.external_workers``) let an external OpenAI-compatible
server take over rollout generation from verl's colocated vLLM replicas. It
left one hole: verl syncs the freshly-updated actor weights into *its* replicas
via ``checkpoint_manager.update_weights``, which the external fleet never sees.
Without something closing that hole, every step after the first trains on
rollouts drawn from the *initial* policy — the run is silently off-policy and
gets more so each step.

Pie has no weight-update RPC (weights load once at engine boot), so v0 of the
sync is a restart:

    verl writes an HF export  ->  ``pie model import``  ->  restart pie serve
    + the bridge              ->  health-wait           ->  advance the version

Everything after "verl writes an HF export" is deployment-specific shell, so it
lives in a script named by config rather than in this file. What this module
owns is the ordering and the failure policy: find the export the trainer just
wrote, run the script to completion, wait for the fleet to answer again, and
tell the workers and the gateway which weights they are now serving.

Config (all under ``rllm.gateway.external_weight_sync``)::

    command:        shell command to run verbatim. The export dir and version
                    reach it through the environment (RLLM_HF_CKPT_DIR,
                    RLLM_WEIGHT_VERSION, RLLM_GLOBAL_STEP), never argv.
                    Required.
    timeout_s:      hard cap on the command (default 1800).
    checkpoint_dir: where verl saves; defaults to trainer.default_local_dir.
    wait_for_export_s: how long to wait for the export to appear (default 300;
                    verl's async_save writes it after save_checkpoint returns).
    health_timeout_s: how long to wait for the workers to serve again (300).
    required:       if True (default) a failed sync aborts training rather than
                    letting the run continue off-policy.

The trainer must also be told to write the export every step::

    trainer.save_freq=1
    actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model']
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 1800.0
_DEFAULT_EXPORT_WAIT_S = 300.0
_DEFAULT_HEALTH_TIMEOUT_S = 300.0
_HEALTH_POLL_INTERVAL_S = 2.0


class ExternalWeightSyncError(RuntimeError):
    """The external fleet could not be moved onto the new weights."""


def _find_hf_export(checkpoint_dir: str, global_step: int) -> Path | None:
    """Locate the HuggingFace export verl wrote for ``global_step``.

    Searched rather than hardcoded: verl's FSDP checkpoint manager has moved
    the export between ``actor/huggingface`` and sharded layouts across
    versions, and a wrong path here would be indistinguishable from "the
    trainer has not finished writing yet".
    """
    # Absolute, always. verl's ``default_local_dir`` is relative by default
    # ("checkpoints/<project>/<experiment>"), and this path is handed to another
    # process that resolves it against something else: pie's loader joined the
    # shard names in the index onto the source path and produced
    # ".../huggingface/checkpoints/.../huggingface/model-00001-of-...".
    # It failed loudly here; a relative path that happens to resolve somewhere
    # would be worse.
    step_dir = (Path(checkpoint_dir) / f"global_step_{global_step}" / "actor").resolve()
    if not step_dir.is_dir():
        return None
    candidates = [step_dir / "huggingface", *sorted(step_dir.glob("*/huggingface"))]
    for candidate in candidates:
        # config.json alone is what verl writes for a config-only export; the
        # weights are what pie needs, so require them.
        if candidate.is_dir() and (any(candidate.glob("*.safetensors")) or any(candidate.glob("*.bin"))):
            return candidate.resolve()
    return None


async def _await_hf_export(checkpoint_dir: str, global_step: int, timeout_s: float) -> Path:
    deadline = time.monotonic() + timeout_s
    while True:
        found = _find_hf_export(checkpoint_dir, global_step)
        if found is not None:
            return found
        if time.monotonic() >= deadline:
            raise ExternalWeightSyncError(
                f"no HuggingFace export with weights under "
                f"{checkpoint_dir}/global_step_{global_step}/actor after {timeout_s:.0f}s — "
                f"set trainer.save_freq=1 and "
                f"actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model']"
            )
        await asyncio.sleep(2.0)


class ExternalWeightSync:
    """Drives the restart-based sync for ``GatewayManager.external_workers``."""

    def __init__(self, cfg: Any, worker_urls: list[str], checkpoint_dir: str | None) -> None:
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: getattr(cfg, k, d))
        self.command: str = get("command", "") or ""
        self.timeout_s: float = float(get("timeout_s", _DEFAULT_TIMEOUT_S))
        self.checkpoint_dir: str | None = get("checkpoint_dir", None) or checkpoint_dir
        self.wait_for_export_s: float = float(get("wait_for_export_s", _DEFAULT_EXPORT_WAIT_S))
        self.health_timeout_s: float = float(get("health_timeout_s", _DEFAULT_HEALTH_TIMEOUT_S))
        self.required: bool = bool(get("required", True))
        self.worker_urls = list(worker_urls)

        if not self.command:
            raise ValueError("rllm.gateway.external_weight_sync.command is required")
        if not self.checkpoint_dir:
            raise ValueError("external_weight_sync needs a checkpoint_dir (or trainer.default_local_dir)")

    async def sync(self, global_step: int, weight_version: int) -> None:
        """Move the external fleet onto the weights produced at ``global_step``.

        Returns only once the fleet answers again on the new weights. Raises
        :class:`ExternalWeightSyncError` on failure unless ``required=False``,
        in which case the failure is logged loudly and training continues on
        stale rollout weights.
        """
        t0 = time.perf_counter()
        try:
            export = await _await_hf_export(self.checkpoint_dir, global_step, self.wait_for_export_s)
            logger.info("[ExternalWeightSync] step %d: HF export at %s", global_step, export)
            await self._run_command(export, global_step, weight_version)
            await self._await_healthy()
            await self._announce_version(weight_version)
        except Exception as exc:
            if self.required:
                raise ExternalWeightSyncError(f"weight sync failed at step {global_step}: {exc}") from exc
            logger.error(
                "[ExternalWeightSync] step %d FAILED (%s) — rollouts continue on STALE weights; "
                "metrics from here on are off-policy",
                global_step, exc,
            )
            return
        logger.info(
            "[ExternalWeightSync] step %d: fleet serving weight_version %d (%.1fs)",
            global_step, weight_version, time.perf_counter() - t0,
        )

    async def _run_command(self, export: Path, global_step: int, weight_version: int) -> None:
        env = {
            **os.environ,
            "RLLM_HF_CKPT_DIR": str(export),
            "RLLM_GLOBAL_STEP": str(global_step),
            "RLLM_WEIGHT_VERSION": str(weight_version),
            "RLLM_EXTERNAL_WORKERS": ",".join(self.worker_urls),
        }
        # Capture through a FILE, not a pipe. The sync command's whole job is to
        # restart a fleet, so it leaves daemons running — and a daemon inherits
        # the pipe and holds it open forever. `communicate()` waits for EOF as
        # well as exit, so it blocks until the timeout even though the script
        # finished in a minute: the first live run imported the new weights and
        # restarted the stack, then sat there for the full 1800s and failed. Wait
        # on the exit status alone and read the file afterwards.
        with tempfile.NamedTemporaryFile(prefix="rllm-weight-sync-", suffix=".log", delete=False) as handle:
            log_path = Path(handle.name)
        try:
            # Run verbatim: the checkpoint and version travel in the environment,
            # not in argv. Appending them would corrupt any command that takes
            # arguments of its own or pipes into anything.
            proc = await asyncio.create_subprocess_shell(
                f"{{ {self.command} ; }} > {log_path} 2>&1",
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.timeout_s)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                tail = log_path.read_text(errors="replace").strip()
                raise ExternalWeightSyncError(
                    f"sync command timed out after {self.timeout_s:.0f}s: {self.command}\n--- output ---\n{tail or '<no output>'}"
                ) from None
            output = log_path.read_text(errors="replace").strip()
        finally:
            log_path.unlink(missing_ok=True)
        if output:
            # Never truncated: a bootstrap that hides the real error behind a
            # tail costs a whole rerun to rediscover.
            logger.info("[ExternalWeightSync] command output:\n%s", output)
        if proc.returncode != 0:
            # The output goes in the *exception*, not just the log. A failure
            # here aborts training, and whoever reads that traceback may have no
            # INFO-level logging configured — leaving them with an exit code and
            # no cause, which is exactly how a rerun gets wasted.
            logger.error("[ExternalWeightSync] sync command FAILED (exit %d):\n%s", proc.returncode, output or "<no output>")
            raise ExternalWeightSyncError(f"sync command exited {proc.returncode}: {self.command}\n--- output ---\n{output or '<no output>'}")

    async def _await_healthy(self) -> None:
        """Poll every worker's /health until it answers, or give up."""
        import httpx

        deadline = time.monotonic() + self.health_timeout_s
        async with httpx.AsyncClient(timeout=10.0) as client:
            for url in self.worker_urls:
                health_url = _health_url(url)
                last_error: Exception | str = "never polled"
                while True:
                    try:
                        resp = await client.get(health_url)
                        if resp.status_code == 200:
                            break
                        last_error = f"HTTP {resp.status_code}"
                    except Exception as exc:  # connection refused while restarting
                        last_error = exc
                    if time.monotonic() >= deadline:
                        raise ExternalWeightSyncError(f"{health_url} never came back ({last_error})")
                    await asyncio.sleep(_HEALTH_POLL_INTERVAL_S)

    async def _announce_version(self, weight_version: int) -> None:
        """Tell each worker which weights it is serving.

        This is what actually lands in the traces: the gateway stamps its own
        weight_version onto a trace, but ``data_process.extract_weight_version``
        lets the worker's *response body* override it. A worker that keeps
        reporting 0 makes every trace look on-policy forever.
        """
        import httpx

        async with httpx.AsyncClient(timeout=30.0) as client:
            for url in self.worker_urls:
                admin_url = _admin_version_url(url)
                try:
                    resp = await client.post(admin_url, json={"weight_version": weight_version})
                    resp.raise_for_status()
                except Exception as exc:
                    raise ExternalWeightSyncError(f"{admin_url} rejected weight_version {weight_version}: {exc}") from exc


def _base_url(worker_url: str) -> str:
    """Strip the OpenAI ``/v1`` suffix a worker URL carries."""
    trimmed = worker_url.rstrip("/")
    if trimmed.endswith("/v1"):
        trimmed = trimmed[: -len("/v1")]
    return trimmed


def _health_url(worker_url: str) -> str:
    return f"{_base_url(worker_url)}/health"


def _admin_version_url(worker_url: str) -> str:
    return f"{_base_url(worker_url)}/admin/weight_version"
