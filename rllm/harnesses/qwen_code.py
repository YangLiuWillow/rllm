"""QwenCodeHarness: runs Alibaba's Qwen Code CLI inside the sandbox.

Qwen Code (``@qwen-code/qwen-code``) is a fork of gemini-cli wired for
Qwen models over the OpenAI-compatible API. It reads
``OPENAI_BASE_URL`` / ``OPENAI_API_KEY`` / ``OPENAI_MODEL`` natively.

The harness launches the CLI with the RL launch profile from
``pie/docs/qwen-code-rl-audit.md`` §6: the profile pins the npm version,
isolates all ``~/.qwen`` state per rollout, disables every history
mutation mechanism that has a setting (auto-compaction H1 via a huge
``contextWindowSize``, microcompaction H2, auto-memory side-queries H9,
startup folder snapshot H12) and pins prompt-affecting knobs
(``QWEN_CODE_TOOL_CALL_STYLE``, ``--bare`` tool set, ``--safe-mode``)
so rollout prompts stay append-only and byte-stable for gateway
cumulative-token mode and KV/snapshot reuse.

Set ``RLLM_QWEN_OPENAI_LOGGING=1`` on the host to pass
``--openai-logging`` through: the CLI then writes its exact wire JSON to
``<cwd>/logs/openai`` inside the sandbox (ground truth for determinism
checks — diff two rollouts byte-for-byte).

``run()`` returns ``None``; the gateway captures every LLM call and
the engine builds the trajectory.
"""

from __future__ import annotations

import json
import os
import shlex
import uuid

from rllm.harnesses.cli_harness import BaseCliHarness
from rllm.types import AgentConfig, Task

# Audit target version (qwen-code v0.21.6, commit 3235faf). Pinned so the
# system prompt and wire behavior can't drift under us on sandbox installs.
_QWEN_CODE_VERSION = "0.21.6"

# apt branch hardened against arm64 ubuntu-ports GPG flakes — same
# rationale as claude_code.py's install script.
_INSTALL_SCRIPT = rf"""
set -e
export DEBIAN_FRONTEND=noninteractive
if ! command -v qwen >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then
        if command -v apt-get >/dev/null 2>&1; then
            apt-get update -qq \
                -o Acquire::AllowInsecureRepositories=true \
                -o Acquire::AllowDowngradeToInsecureRepositories=true \
                -o Acquire::Check-Valid-Until=false 2>/dev/null || true
            apt-get install -y -qq --no-install-recommends --allow-unauthenticated \
                -o Acquire::AllowInsecureRepositories=true \
                curl ca-certificates
        elif command -v apk >/dev/null 2>&1; then
            apk add --no-cache curl bash ca-certificates
        fi
    fi
    command -v curl >/dev/null 2>&1 \
        || {{ echo "qwen-code install: failed to bootstrap curl in sandbox" >&2; exit 1; }}
    if ! command -v node >/dev/null 2>&1; then
        export NVM_DIR="$HOME/.nvm"
        curl -fsSL -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash
        \. "$NVM_DIR/nvm.sh"
        nvm install 22
    fi
    [ -s "$HOME/.nvm/nvm.sh" ] && \. "$HOME/.nvm/nvm.sh"
    npm install -g @qwen-code/qwen-code@{_QWEN_CODE_VERSION}
fi
qwen --version >/dev/null
"""

# Workspace/user settings from audit §6. Every entry kills a specific
# nondeterminism or history-mutation hazard:
#   model.skipStartupContext          — H12 folder-snapshot prelude
#   model.generationConfig.contextWindowSize — H1 auto-compaction never triggers
#   context.clearContextOnIdle.*=-1   — H2 microcompaction off
#   memory.*=false                    — H9/H13 auto-memory side-queries off
#   privacy.usageStatisticsEnabled    — Alibaba RUM beacon off (belt+braces
#                                       with QWEN_USAGE_STATISTICS_ENABLED)
#   tools.truncateToolOutputThreshold — bound tool-result size instead of
#                                       relying on char-budget compaction
_QWEN_SETTINGS: dict = {
    "model": {
        "skipStartupContext": True,
        "maxToolCallsPerTurn": 0,
        "generationConfig": {"contextWindowSize": 100000000},
    },
    "context": {
        "clearContextOnIdle": {
            "toolResultsThresholdMinutes": -1,
            "toolResultsTotalCharsThreshold": -1,
        }
    },
    "memory": {
        "enableManagedAutoMemory": False,
        "enableManagedAutoDream": False,
        "enableAutoSkill": False,
    },
    "privacy": {"usageStatisticsEnabled": False},
    "tools": {"truncateToolOutputThreshold": 30000},
}

# All ~/.qwen state redirected here — fresh per sandbox, never a leaked
# host/home dir (H13); paths are also part of the settings-lookup chain.
_QWEN_HOME = "/tmp/qwen-home"
_QWEN_RUNTIME_DIR = "/tmp/qwen-runtime"


class QwenCodeHarness(BaseCliHarness):
    """Run Qwen Code inside the sandbox with the RL launch profile."""

    name = "qwen-code"
    sandbox_backend = "docker"
    stdout_log_path = "/tmp/qwen-code.log"

    def install_script(self) -> str:
        return _INSTALL_SCRIPT

    def build_env(self, task: Task, config: AgentConfig) -> dict[str, str]:
        gateway_url = config.base_url
        # Qwen Code uses the OpenAI-compatible client, so a bare model
        # id (the part after ``provider/``) is what the wire expects;
        # the gateway routes by model name, not by env var.
        _, model_id, _ = self.ensure_provider_prefix(config.model)
        return {
            "OPENAI_API_KEY": self.gateway_api_key(config, "OPENAI_API_KEY"),
            "OPENAI_BASE_URL": gateway_url,
            "OPENAI_MODEL": model_id,
            # --- RL launch profile (audit §6) ---
            "QWEN_HOME": _QWEN_HOME,
            "QWEN_RUNTIME_DIR": _QWEN_RUNTIME_DIR,
            "QWEN_USAGE_STATISTICS_ENABLED": "false",
            "QWEN_CODE_SKIP_UPDATE_CHECK_ONCE": "1",
            "QWEN_CODE_DISABLE_PRECONNECT": "1",
            "QWEN_DISABLE_AUTO_TITLE": "1",
            # Tool-call example dialect keys on the client-side model name
            # (XML for qwen*-coder). Pin it so gateway model renames can't
            # flip the system prompt between dialects (H15).
            "QWEN_CODE_TOOL_CALL_STYLE": "general",
        }

    def write_configs(
        self,
        sandbox,
        task: Task,
        config: AgentConfig,
        env: dict[str, str],
    ) -> None:
        content = json.dumps(_QWEN_SETTINGS, indent=2)
        marker = f"_RLLM_QWEN_EOF_{uuid.uuid4().hex[:8]}"

        # User-scope settings under QWEN_HOME cover every cwd; a second
        # copy in the task workdir's .qwen/ keeps workspace-scope lookups
        # identical to user-scope (no setting can differ between the two).
        targets = [f"{_QWEN_HOME}/settings.json"]
        workdir = task.metadata.get("workdir")
        if workdir:
            targets.append(f"{workdir}/.qwen/settings.json")

        for target in targets:
            parent = target.rsplit("/", 1)[0]
            cmd = f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(target)} << '{marker}'\n{content}\n{marker}"
            self._exec_agent(sandbox, cmd, env=env)

    def build_invocation(
        self,
        instruction: str,
        task: Task,
        config: AgentConfig,
    ) -> str:
        # ``-p`` (alias of ``--prompt``) is qwen-code's non-interactive
        # mode — the CLI runs the agent loop and exits when the model
        # signals done. ``--yolo`` auto-approves every tool call (matches
        # the unattended-eval contract; we're inside the rLLM sandbox
        # already so per-call approval gates add nothing).
        #
        # Launch profile (audit §6):
        #   --bare        OFF by default since 2026-08-14. It pins the tool
        #                 list (H14/H9), but in qwen-code 0.21.6 it also makes
        #                 write_file require approval — which never arrives in
        #                 headless mode. The model calls the tool, the tool
        #                 silently never runs, and the model then reports
        #                 success, so every file-producing task scores 0 and
        #                 looks like a model too weak to do it. Set
        #                 RLLM_QWEN_BARE=1 to restore the pinned tool list once
        #                 an upstream version stops gating on it.
        #   --safe-mode   no auto-memory tail in the system prompt (H13)
        #   --auth-type openai   never sniff DashScope off the base URL
        #   --max-session-turns/--max-wall-time/--max-tool-calls  bounded
        #                 rollouts (the CLI default is UNLIMITED turns)
        #   --chat-recording false   no session files in the sandbox
        #
        # ``</dev/null`` keeps Modal-style execs from blocking on a
        # never-closing stdin — same lesson learned in opencode.py.
        _, model_id, _ = self.ensure_provider_prefix(config.model)
        openai_logging = "--openai-logging " if os.environ.get("RLLM_QWEN_OPENAI_LOGGING") else ""
        bare = "--bare " if os.environ.get("RLLM_QWEN_BARE") else ""
        return (
            f"{self._cd_prefix(task)}"
            f". $HOME/.nvm/nvm.sh 2>/dev/null; "
            f"qwen --yolo {bare}--safe-mode --auth-type openai "
            f"--max-session-turns 60 --max-wall-time 30m --max-tool-calls 400 "
            f"--chat-recording false {openai_logging}"
            f"--model {shlex.quote(model_id)} "
            f"-p {shlex.quote(instruction)} "
            f"</dev/null 2>&1 | tee {shlex.quote(self.stdout_log_path)}"
        )
