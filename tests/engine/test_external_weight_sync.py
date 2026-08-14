"""Unit tests for R-G2 external weight sync (rllm.gateway.external_sync).

Exercised without a GPU or a real pie stack: a throwaway HTTP server stands in
for the bridge, and a shell command stands in for the pod-side sync script.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rllm.gateway.external_sync import ExternalWeightSync, ExternalWeightSyncError, _find_hf_export
from rllm.gateway.manager import GatewayManager


def _cfg(**overrides):
    return OmegaConf.create(overrides)


def _write_export(root: Path, step: int, *, weights: bool = True) -> Path:
    hf = root / f"global_step_{step}" / "actor" / "huggingface"
    hf.mkdir(parents=True)
    (hf / "config.json").write_text("{}")
    if weights:
        (hf / "model.safetensors").write_bytes(b"\x00")
    return hf


class _FakeBridge(BaseHTTPRequestHandler):
    """Minimal stand-in for the bridge's /health + /admin/weight_version."""

    weight_version = 0
    healthy_after = 0  # number of /health probes to refuse first

    def _json(self, code, body):
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            if type(self).healthy_after > 0:
                type(self).healthy_after -= 1
                self._json(503, {"status": "starting"})
                return
            self._json(200, {"status": "ok", "weight_version": type(self).weight_version})
        else:
            self._json(404, {})

    def do_POST(self):
        if self.path == "/admin/weight_version":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            type(self).weight_version = int(body["weight_version"])
            self._json(200, {"weight_version": type(self).weight_version})
        else:
            self._json(404, {})

    def log_message(self, *args):  # keep pytest output clean
        pass


@pytest.fixture
def fake_bridge():
    _FakeBridge.weight_version = 0
    _FakeBridge.healthy_after = 0
    server = HTTPServer(("127.0.0.1", 0), _FakeBridge)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", _FakeBridge
    server.shutdown()
    server.server_close()


class TestExportDiscovery:
    def test_finds_export_with_weights(self, tmp_path):
        expected = _write_export(tmp_path, 3)
        assert _find_hf_export(str(tmp_path), 3) == expected

    def test_config_only_export_is_not_ready(self, tmp_path):
        """save_contents without 'hf_model' leaves a config-only dir behind.

        Treating it as the export would hand pie a model with no weights."""
        _write_export(tmp_path, 3, weights=False)
        assert _find_hf_export(str(tmp_path), 3) is None

    def test_missing_step_is_none(self, tmp_path):
        _write_export(tmp_path, 3)
        assert _find_hf_export(str(tmp_path), 4) is None

    def test_export_path_is_absolute(self, tmp_path, monkeypatch):
        """verl's default_local_dir is relative, and this path crosses a process
        boundary — the consumer resolves it against its own notion of cwd."""
        _write_export(tmp_path, 3)
        monkeypatch.chdir(tmp_path)
        found = _find_hf_export(".", 3)
        assert found is not None and found.is_absolute(), found


class TestConfigValidation:
    def test_command_is_required(self, tmp_path):
        with pytest.raises(ValueError, match="command is required"):
            ExternalWeightSync(_cfg(), ["http://x/v1"], str(tmp_path))

    def test_checkpoint_dir_is_required(self):
        with pytest.raises(ValueError, match="checkpoint_dir"):
            ExternalWeightSync(_cfg(command="true"), ["http://x/v1"], None)


class TestSync:
    def test_happy_path(self, tmp_path, fake_bridge):
        url, bridge = fake_bridge
        _write_export(tmp_path, 1)
        receipt = tmp_path / "receipt.txt"
        sync = ExternalWeightSync(
            _cfg(command=f"printf '%s|%s|%s' \"$RLLM_HF_CKPT_DIR\" \"$RLLM_WEIGHT_VERSION\" \"$RLLM_GLOBAL_STEP\" > {receipt}"),
            [url],
            str(tmp_path),
        )
        asyncio.run(sync.sync(global_step=1, weight_version=1))

        ckpt, version, step = receipt.read_text().split("|")
        assert ckpt == str(tmp_path / "global_step_1" / "actor" / "huggingface")
        assert (version, step) == ("1", "1")
        assert bridge.weight_version == 1, "the fleet was never told which weights it serves"

    def test_waits_for_the_fleet_to_come_back(self, tmp_path, fake_bridge):
        """The restart takes pie down; sync must not return until it answers."""
        url, bridge = fake_bridge
        bridge.healthy_after = 2
        _write_export(tmp_path, 1)
        sync = ExternalWeightSync(_cfg(command="true", health_timeout_s=30), [url], str(tmp_path))
        asyncio.run(sync.sync(global_step=1, weight_version=4))
        assert bridge.healthy_after == 0
        assert bridge.weight_version == 4

    def test_failed_command_aborts_training(self, tmp_path, fake_bridge):
        url, bridge = fake_bridge
        _write_export(tmp_path, 1)
        sync = ExternalWeightSync(_cfg(command="echo boom >&2; exit 3"), [url], str(tmp_path))
        with pytest.raises(ExternalWeightSyncError, match="exited 3"):
            asyncio.run(sync.sync(global_step=1, weight_version=1))
        assert bridge.weight_version == 0, "version advanced despite a failed swap"

    def test_missing_export_is_reported_as_a_config_error(self, tmp_path, fake_bridge):
        url, _ = fake_bridge
        sync = ExternalWeightSync(_cfg(command="true", wait_for_export_s=0.1), [url], str(tmp_path))
        with pytest.raises(ExternalWeightSyncError, match="save_contents"):
            asyncio.run(sync.sync(global_step=1, weight_version=1))

    def test_not_required_degrades_instead_of_aborting(self, tmp_path, fake_bridge):
        url, bridge = fake_bridge
        _write_export(tmp_path, 1)
        sync = ExternalWeightSync(_cfg(command="exit 1", required=False), [url], str(tmp_path))
        asyncio.run(sync.sync(global_step=1, weight_version=1))  # logs, does not raise
        assert bridge.weight_version == 0

    def test_command_timeout(self, tmp_path, fake_bridge):
        url, _ = fake_bridge
        _write_export(tmp_path, 1)
        sync = ExternalWeightSync(_cfg(command="sleep 30", timeout_s=0.5), [url], str(tmp_path))
        with pytest.raises(ExternalWeightSyncError, match="timed out"):
            asyncio.run(sync.sync(global_step=1, weight_version=1))


class TestGatewayWiring:
    def test_off_without_external_workers(self):
        """A colocated-vLLM run must not try to restart anything."""
        gw = GatewayManager(
            OmegaConf.create({"rllm": {"gateway": {"external_weight_sync": {"command": "true"}}}}),
            mode="thread",
        )
        assert gw.has_external_weight_sync is False
        asyncio.run(gw.async_external_weight_sync(1, 1, checkpoint_dir="/nonexistent"))

    def test_off_without_the_sync_config(self):
        gw = GatewayManager(
            OmegaConf.create({"rllm": {"gateway": {"external_workers": ["http://x/v1"]}}}),
            mode="thread",
        )
        assert gw.has_external_weight_sync is False

    def test_on_with_both(self, tmp_path, fake_bridge):
        url, bridge = fake_bridge
        _write_export(tmp_path, 2)
        gw = GatewayManager(
            OmegaConf.create({"rllm": {"gateway": {"external_workers": [url], "external_weight_sync": {"command": "true"}}}}),
            mode="thread",
        )
        assert gw.has_external_weight_sync is True
        asyncio.run(gw.async_external_weight_sync(2, 5, checkpoint_dir=str(tmp_path)))
        assert bridge.weight_version == 5
