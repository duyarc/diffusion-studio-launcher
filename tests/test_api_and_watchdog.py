"""End-to-end API tests and IdleWatchdog auto-termination tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.db import init_db
from backend.main import app
from backend.services.pod_orchestrator import IdleWatchdog
from backend.services.runpod_client import RunPodClient


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="ghcr.io/alice/diffusion-studio-pod:latest",
        idle_terminate_minutes=5,
    )


def test_api_health_no_secrets_and_crud(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["runpod_configured"] is True
        assert body["civitai_configured"] is True
        assert body["hf_token_configured"] is True
        assert body["hf_private_repo"] == "alice/models"
        raw = h.text
        assert "rp_secret_key" not in raw
        assert "civ_secret_key" not in raw
        assert "hf_secret_token" not in raw

        # UI HTML loads
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Diffusion Studio Launcher" in ui.text

        # Preset list has built-ins
        presets = client.get("/api/presets").json()
        assert len(presets) >= 4

        # LoRA CRUD
        created = client.post(
            "/api/loras",
            json={
                "name": "Test LoRA",
                "base_model": "MOSS Image",
                "source": "civitai",
                "civitai_version_id": 12345,
                "filename": "test_lora.safetensors",
            },
        )
        assert created.status_code == 200
        lid = created.json()["id"]
        assert client.delete(f"/api/loras/{lid}").status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_launch_status_and_idle_watchdog(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)

    captured_create: dict = {}
    deleted_ids: list[str] = []

    def rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/pods":
            captured_create.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "pod-xyz", "desiredStatus": "RUNNING"})
        if request.method == "GET" and request.url.path == "/v2/pods/pod-xyz":
            return httpx.Response(200, json={"id": "pod-xyz", "desiredStatus": "RUNNING"})
        if request.method == "DELETE" and request.url.path == "/v2/pods/pod-xyz":
            deleted_ids.append("pod-xyz")
            return httpx.Response(204)
        return httpx.Response(404)

    rp_client = RunPodClient(api_key="rp_secret_key", transport=httpx.MockTransport(rp_handler))

    from backend.models import PodLaunchRequest
    from backend.services.pod_orchestrator import get_pod_live_status, launch_pod_session

    sess = launch_pod_session(
        settings,
        PodLaunchRequest(preset_id="moss-image-sft-int8", idle_terminate_minutes=5),
        runpod_client=rp_client,
    )
    assert sess["pod_id"] == "pod-xyz"
    assert "agent_token" not in sess

    # Bootstrap manifest was encoded into Pod env
    manifest_raw = base64.b64decode(captured_create["env"]["BOOTSTRAP_MANIFEST_B64"]).decode("utf-8")
    manifest = json.loads(manifest_raw)
    assert len(manifest["items"]) == 3
    assert manifest["refresh_comfy"] is True

    # Simulate ready Pod that has been idle for 360 seconds (> 5 min threshold)
    def agent_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "comfy_ready": True,
                    "comfy_queue_running": 0,
                    "comfy_queue_pending": 0,
                    "active_jobs": 0,
                    "disk_free_gb": 28.4,
                    "idle_seconds": 360.0,
                    "gpu_info": "NVIDIA GeForce RTX 4090, 5200 MiB, 24564 MiB",
                },
            )
        if request.url.path == "/jobs":
            return httpx.Response(200, json={"jobs": []})
        if request.url.path == "/models":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    agent_transport = httpx.MockTransport(agent_handler)
    live = get_pod_live_status(
        settings,
        "pod-xyz",
        runpod_client=rp_client,
        agent_transport=agent_transport,
    )
    assert live["stage"] == "ready"
    assert live["comfy_ready"] is True
    assert "agent_token" not in live["session"]

    watchdog = IdleWatchdog(settings, interval_s=30.0)
    terminated = watchdog.run_once(runpod_client=rp_client, agent_transport=agent_transport)
    assert terminated == ["pod-xyz"]
    assert deleted_ids == ["pod-xyz"]

    after = get_pod_live_status(settings, "pod-xyz", runpod_client=rp_client)
    assert after["stage"] == "terminated"
