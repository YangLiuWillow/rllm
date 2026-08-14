"""Local subprocess sandbox backend for development and testing."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile

logger = logging.getLogger(__name__)

# ``/app`` is translated unconditionally: it is the conventional sandbox
# workdir, and commands name it whether or not anything was uploaded there.
_IMPLICIT_ROOTS = ("/app",)


class LocalSandbox:
    """Sandbox implementation using local temp directories and subprocesses.

    Useful for development and testing without Docker or cloud infrastructure.
    """

    def __init__(self, name: str, **kwargs):
        self.name = name
        self._workdir = tempfile.mkdtemp(prefix=f"rllm-sandbox-{name}-")
        self._env = os.environ.copy()
        # Absolute paths this sandbox has materialized inside the workdir. A
        # command naming one must be rewritten to match, or it addresses the
        # host's filesystem instead of the copy that was uploaded.
        #
        # Only ``/app/`` used to be rewritten, and only with a trailing slash.
        # Both gaps were silent and both were fatal to scoring: the evaluator
        # uploads the verifier to ``/tests`` and then runs
        # ``chmod +x /tests/test.sh && cd /app && /tests/test.sh``, where
        # ``/tests/...`` resolved to a host path that does not exist and
        # ``cd /app`` (no trailing slash) was left alone too. The chmod failed,
        # the chain never ran, no reward file was written, and every rollout
        # scored 0.0 — indistinguishable from a task the model cannot solve.
        #
        # Tracking uploads (rather than listing well-known names) keeps this
        # honest as callers upload elsewhere, and it deliberately leaves paths
        # nobody uploaded — ``/tmp/rllm``, ``/logs`` — pointing at the host.
        # Those are written by *verifier scripts*, whose contents are never
        # translated, so redirecting the command side alone would just break
        # the agreement in the other direction.
        self._uploaded: set[str] = set(_IMPLICIT_ROOTS)
        # A Docker backend gets /app from the image's WORKDIR; here nothing
        # creates it, so `cd /app` fails even once it is translated.
        for root in _IMPLICIT_ROOTS:
            os.makedirs(self._translate_path(root), exist_ok=True)
        # Where commands run. A Docker backend gets this from the image's
        # WORKDIR, so the agent and the verifier both land in /app and a task
        # phrased as "the current directory" means one place. Here the default
        # was the sandbox ROOT while the evaluator ran its script under `cd
        # /app` — so the agent's relative writes went to <root>/ and the
        # verifier looked in <root>/app, and every such task was unsolvable by
        # construction. Nothing said so: the agent worked, the verifier ran, the
        # reward was 0.
        self._cwd = self._translate_path(_IMPLICIT_ROOTS[0])
        logger.info("LocalSandbox %s created at %s", name, self._workdir)

    def exec(self, command: str, timeout: float | None = None, user: str | None = None) -> str:  # noqa: ARG002
        """Execute a command in the sandbox working directory.

        ``user`` is accepted for protocol compatibility but ignored — the
        local backend always runs as the host user.
        """
        timeout = timeout or 300.0
        translated_cmd = self.translate_command(command)
        result = subprocess.run(
            translated_cmd,
            shell=True,
            cwd=self._cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._env,
        )
        if result.returncode != 0:
            logger.warning("Command failed in sandbox %s: %s\nstderr: %s", self.name, translated_cmd, result.stderr[:500])
            raise subprocess.CalledProcessError(result.returncode, translated_cmd, result.stdout, result.stderr)
        return result.stdout

    def translate_command(self, command: str) -> str:
        """Rewrite sandbox-owned absolute paths to their place in the workdir.

        The counterpart of :meth:`_translate_path`, which does the same for the
        upload side. The two must agree: a file uploaded to ``/tests`` is only
        reachable if commands naming ``/tests`` are pointed at the same copy.
        """
        if not self._uploaded:
            return command
        # Longest first, so /tmp/rllm_setup.sh wins over a hypothetical /tmp.
        roots = sorted(self._uploaded, key=len, reverse=True)
        # A root matches only as a whole path component: not preceded by a word
        # or path character (so ``/var/app`` and an already-translated path are
        # left alone), and followed by a separator, a shell delimiter, or the
        # end of the string.
        pattern = re.compile(r"(?<![\w./-])(" + "|".join(re.escape(r) for r in roots) + r")(?=[/\s;&|\"'`)]|$)")
        return pattern.sub(lambda m: f"{self._workdir}{m.group(1)}", command)

    def upload_file(self, local_path: str, remote_path: str) -> None:
        """Copy a file into the sandbox working directory."""
        dest = self._translate_path(remote_path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(local_path, dest)
        self._remember(remote_path)

    def upload_dir(self, local_path: str, remote_path: str) -> None:
        """Copy a directory tree into the sandbox working directory."""
        dest = self._translate_path(remote_path)
        if os.path.exists(dest):
            shutil.rmtree(dest)

        # Skip heavy directories that are never needed inside a sandbox
        _IGNORE_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", ".tox", ".mypy_cache", ".pytest_cache", "*.egg-info"}

        def _ignore(directory: str, contents: list[str]) -> set[str]:
            return {c for c in contents if c in _IGNORE_DIRS or c.endswith(".egg-info")}

        shutil.copytree(local_path, dest, ignore=_ignore)
        self._remember(remote_path)

    def is_alive(self) -> bool:
        """The sandbox is just a temp working directory; alive while it exists."""
        return os.path.isdir(self._workdir)

    def close(self) -> None:
        """Clean up the temp directory."""
        if os.path.exists(self._workdir):
            shutil.rmtree(self._workdir, ignore_errors=True)
        logger.info("LocalSandbox %s closed", self.name)

    def set_default_cwd(self, remote_path: str) -> None:
        """Run subsequent commands in ``remote_path`` (the task's workdir).

        The local equivalent of a Dockerfile WORKDIR. Called by task setup when
        the task declares one, so the agent and the verifier agree on what "the
        current directory" is.
        """
        target = self._translate_path(remote_path)
        os.makedirs(target, exist_ok=True)
        self._remember(remote_path)
        self._cwd = target

    def _remember(self, remote_path: str) -> None:
        """Record an absolute upload target so commands naming it get rewritten."""
        if remote_path.startswith("/"):
            self._uploaded.add(remote_path.rstrip("/"))

    def _translate_path(self, remote_path: str) -> str:
        """Translate an absolute /app/... path to the local workdir."""
        if remote_path.startswith("/"):
            # Strip leading / and join with workdir
            return os.path.join(self._workdir, remote_path.lstrip("/"))
        return os.path.join(self._workdir, remote_path)


def create_local_sandbox(name: str, **kwargs) -> LocalSandbox:
    """Factory function for creating a LocalSandbox."""
    return LocalSandbox(name=name, **kwargs)
