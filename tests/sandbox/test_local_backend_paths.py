"""LocalSandbox path translation.

The regression these pin down: the evaluator uploads the verifier to ``/tests``
and then execs it, but only ``/app/`` was ever rewritten, so the command ran the
*host's* ``/tests/test.sh``, failed, wrote no reward file, and every rollout in
the run scored 0.0 — reported as ``too_hard: 1.0``, which reads as a task the
model cannot solve rather than a broken reward channel.
"""

import os

import pytest

from rllm.sandbox.backends.local import LocalSandbox


@pytest.fixture
def sandbox():
    sb = LocalSandbox("pathtest")
    yield sb
    sb.close()


class TestUploadedPathsAreReachable:
    def test_uploaded_dir_is_executable_by_its_absolute_name(self, sandbox, tmp_path):
        """The whole bug, end to end, in the evaluator's own command shape."""
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        script = tests_dir / "test.sh"
        script.write_text("#!/bin/bash\necho VERIFIER_RAN\n")

        sandbox.upload_dir(str(tests_dir), "/tests")
        out = sandbox.exec("chmod +x /tests/test.sh && cd /app && /tests/test.sh")
        assert "VERIFIER_RAN" in out

    def test_uploaded_file_is_reachable(self, sandbox, tmp_path):
        src = tmp_path / "setup.sh"
        src.write_text("echo SETUP\n")
        sandbox.upload_file(str(src), "/tmp/rllm_setup.sh")
        assert "SETUP" in sandbox.exec("bash /tmp/rllm_setup.sh")

    def test_workspace_upload_is_reachable(self, sandbox, tmp_path):
        """_resolution.py uploads task files to the workdir or /workspace."""
        files = tmp_path / "files"
        files.mkdir()
        (files / "data.txt").write_text("payload")
        sandbox.upload_dir(str(files), "/workspace")
        assert "payload" in sandbox.exec("cat /workspace/data.txt")


class TestTranslationBoundaries:
    def test_bare_app_is_translated(self, sandbox):
        """``cd /app`` has no trailing slash — the gap that sent it to the host."""
        translated = sandbox.translate_command("cd /app && pwd")
        assert translated.startswith(f"cd {sandbox._workdir}/app")

    def test_app_with_slash_still_translated(self, sandbox):
        assert f"{sandbox._workdir}/app/calc.py" in sandbox.translate_command("python3 /app/calc.py")

    def test_similar_paths_are_left_alone(self, sandbox):
        """Only whole path components match — /var/app is not /app."""
        for untouched in ("/var/app/x", "/application/y", "/apptest"):
            assert sandbox.translate_command(f"ls {untouched}") == f"ls {untouched}"

    def test_host_paths_are_left_alone(self, sandbox):
        cmd = "/usr/bin/python3 -c 'print(1)' > /tmp/out.log"
        assert sandbox.translate_command(cmd) == cmd

    def test_reward_drop_is_not_translated(self, sandbox):
        """Verifier scripts hardcode /tmp/rllm/reward.json, and a script's
        *contents* are never translated — so redirecting the command side would
        make the evaluator read a path nothing ever writes."""
        cmd = "cat /tmp/rllm/reward.json"
        assert sandbox.translate_command(cmd) == cmd

    def test_translation_is_idempotent(self, sandbox):
        once = sandbox.translate_command("ls /app/x")
        assert sandbox.translate_command(once) == once


class TestRewardChannel:
    """The evaluator's full sequence must be able to tell solved from unsolved.

    Before the path fix it could not: the verifier never ran, no reward file was
    written, and both cases scored 0.0.
    """

    # The contract a verifier script is written against: the evaluator has
    # already cd'd to the task workdir, so paths are relative; the reward drop
    # is absolute because the evaluator reads it back by that name.
    VERIFIER = """#!/bin/bash
mkdir -p /tmp/rllm
if [ -f solution.txt ]; then echo '{"reward": 1.0}' > /tmp/rllm/reward.json; echo PASS; exit 0; fi
echo '{"reward": 0.0}' > /tmp/rllm/reward.json
echo FAIL; exit 1
"""

    def _score(self, tmp_path, solved: bool) -> float:
        import json
        import subprocess

        tests_dir = tmp_path / f"tests-{solved}"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(self.VERIFIER)

        sb = LocalSandbox(f"reward-{solved}")
        try:
            sb.exec("mkdir -p /tmp/rllm; rm -f /tmp/rllm/reward.json; true")
            if solved:
                sb.exec("echo done > /app/solution.txt")
            sb.upload_dir(str(tests_dir), "/tests")
            try:
                sb.exec("chmod +x /tests/test.sh && cd /app && /tests/test.sh", timeout=60)
            except subprocess.CalledProcessError:
                pass  # non-zero exit is the normal unsolved outcome
            assert sb.exec("test -f /tmp/rllm/reward.json && echo yes || echo no").strip() == "yes", "verifier wrote no reward file"
            return json.loads(sb.exec("cat /tmp/rllm/reward.json").strip())["reward"]
        finally:
            sb.close()

    def test_solved_scores_one(self, tmp_path):
        assert self._score(tmp_path, solved=True) == 1.0

    def test_unsolved_scores_zero(self, tmp_path):
        assert self._score(tmp_path, solved=False) == 0.0


class TestWorkdirAgreement:
    """The agent and the verifier must agree on "the current directory".

    They did not: commands ran in the sandbox ROOT while the evaluator runs its
    verifier under `cd /app`, so an agent's relative write landed somewhere the
    verifier never looked, and every such task scored 0.0 with no symptom.
    """

    def test_default_cwd_is_app(self, sandbox):
        assert sandbox.exec("pwd").strip() == os.path.realpath(sandbox._translate_path("/app"))

    def test_relative_write_is_visible_to_the_verifier(self, sandbox):
        sandbox.exec("echo 42 > answer.txt")          # what the agent does
        assert sandbox.exec("cd /app && cat answer.txt").strip() == "42"   # what the verifier does

    def test_set_default_cwd_follows_a_declared_workdir(self, sandbox):
        sandbox.set_default_cwd("/testbed")
        assert sandbox.exec("pwd").strip() == os.path.realpath(sandbox._translate_path("/testbed"))
        sandbox.exec("echo hi > note.txt")
        assert sandbox.exec("cat /testbed/note.txt").strip() == "hi"


class TestExec:

    def test_nonzero_exit_still_raises(self, sandbox):
        import subprocess

        with pytest.raises(subprocess.CalledProcessError):
            sandbox.exec("exit 7")
