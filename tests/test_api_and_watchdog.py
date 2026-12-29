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
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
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

        # UI HTML loads with 4-tab unified workspace
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Diffusion Studio" in ui.text
        for tab_label in ("1. Dataset", "2. Train LoRA", "3. Tạo &amp; Sửa", "4. Pods"):
            assert tab_label in ui.text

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
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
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

    # Bootstrap manifest was encoded into Pod env (3 preset files + 3 Krita common models)
    manifest_raw = base64.b64decode(captured_create["env"]["BOOTSTRAP_MANIFEST_B64"]).decode("utf-8")
    manifest = json.loads(manifest_raw)
    assert len(manifest["items"]) == 6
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


def test_remote_pods_reconcile_untracked_and_cleanup(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
    init_db(settings.db_path)

    from backend.db import create_pod_session, get_pod_session, utc_now_iso
    from backend.services.pod_orchestrator import (
        cleanup_stopped_pods,
        list_remote_runpod_pods,
        terminate_pod_session,
    )

    now = utc_now_iso()
    # Local pod that already disappeared remotely -> should reconcile to terminated
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "gone-pod",
            "name": "stale",
            "gpu_id": "NVIDIA GeForce RTX 4090",
            "cloud": "COMMUNITY",
            "hourly_rate_usd": 0.34,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "agent_token": "tok",
            "comfy_url": "https://gone-pod-8188.proxy.runpod.net",
            "agent_url": "https://gone-pod-8189.proxy.runpod.net",
            "status": "stopped",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 5,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    deleted_ids: list[str] = []

    def rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/pods":
            return httpx.Response(
                200,
                json={
                    "pods": [
                        {"id": "orphan-exited", "name": "old-1", "status": "EXITED", "cloud": "COMMUNITY", "cost": 0.0, "disk": 45, "gpu": {"id": "NVIDIA GeForce RTX 4090"}},
                        {"id": "live-running", "name": "active-1", "status": "RUNNING", "cloud": "COMMUNITY", "cost": 0.34, "disk": 45, "gpu": {"id": "NVIDIA GeForce RTX 4090"}},
                    ]
                },
            )
        if request.method == "DELETE":
            pid = request.url.path.split("/")[-1]
            if pid == "missing-404":
                return httpx.Response(404, json={"detail": "pod not found"})
            deleted_ids.append(pid)
            return httpx.Response(204)
        return httpx.Response(404)

    rp_client = RunPodClient(api_key="rp_secret_key", transport=httpx.MockTransport(rp_handler))

    # Listing remote pods reconciles gone-pod to terminated
    remote = list_remote_runpod_pods(settings, runpod_client=rp_client)
    assert [p["pod_id"] for p in remote] == ["orphan-exited", "live-running"]
    assert get_pod_session(settings.db_path, "gone-pod")["status"] == "terminated"

    # Cleanup terminates only EXITED/STOPPED pods
    cleaned = cleanup_stopped_pods(settings, runpod_client=rp_client)
    assert cleaned["terminated"] == ["orphan-exited"]
    assert cleaned["count"] == 1
    assert deleted_ids == ["orphan-exited"]

    # Terminating an untracked or already-deleted (404) pod succeeds cleanly
    res_404 = terminate_pod_session(settings, "missing-404", runpod_client=rp_client)
    assert res_404["ok"] is True
    assert res_404["status"] == "terminated"


def test_auto_fallback_success_and_no_gpu_error(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
    init_db(settings.db_path)

    from backend.models import PodLaunchRequest
    from backend.services.pod_orchestrator import NoGpuAvailableError, launch_pod_session

    gql_data = {
        "data": {
            "gpuTypes": [
                {
                    "id": "NVIDIA GeForce RTX 4090",
                    "displayName": "RTX 4090",
                    "memoryInGb": 24,
                    "commStock": {"uninterruptablePrice": 0.34, "stockStatus": "Low"},
                    "secStock": {"uninterruptablePrice": 0.89, "stockStatus": "Low"},
                },
                {
                    "id": "NVIDIA A40",
                    "displayName": "A40",
                    "memoryInGb": 48,
                    "commStock": {"uninterruptablePrice": None, "stockStatus": None},
                    "secStock": {"uninterruptablePrice": 0.59, "stockStatus": "High"},
                },
                {
                    "id": "NVIDIA H200",
                    "displayName": "H200",
                    "memoryInGb": 141,
                    "commStock": {"uninterruptablePrice": None, "stockStatus": None},
                    "secStock": {"uninterruptablePrice": 3.59, "stockStatus": "High"},
                },
            ]
        }
    }
    gql_transport = httpx.MockTransport(lambda req: httpx.Response(200, json=gql_data))

    # Case 1: RTX 4090 COMMUNITY out of stock -> auto-fallback picks A40 SECURE ($0.59 <= $0.75)
    attempts: list[tuple[str, str]] = []

    def rp_ok_on_a40(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        attempts.append((body["gpu"]["id"], body["cloud"]))
        if body["gpu"]["id"] == "NVIDIA A40":
            return httpx.Response(200, json={"id": "fb-pod-1", "status": "RUNNING"})
        return httpx.Response(
            400,
            json={"detail": "There are no longer any instances available with the requested specifications."},
        )

    sess = launch_pod_session(
        settings,
        PodLaunchRequest(
            preset_id="moss-image-sft-int8",
            gpu_id="NVIDIA GeForce RTX 4090",
            cloud="COMMUNITY",
            auto_fallback=True,
            max_fallback_price_usd=0.75,
        ),
        runpod_client=RunPodClient(api_key="rp_secret", transport=httpx.MockTransport(rp_ok_on_a40)),
        graphql_transport=gql_transport,
    )
    assert attempts == [("NVIDIA GeForce RTX 4090", "COMMUNITY"), ("NVIDIA A40", "SECURE")]
    assert sess["pod_id"] == "fb-pod-1"
    assert sess["gpu_id"] == "NVIDIA A40"
    assert sess["cloud"] == "SECURE"
    assert sess["fallback_used"] is True
    assert "A40" in (sess["fallback_message"] or "")

    from backend.db import update_pod_session
    update_pod_session(settings.db_path, sess["pod_id"], status="terminated")

    # Case 1b: SECURE primary out of stock -> never downgrades to cheaper COMMUNITY GPU
    sec_attempts: list[tuple[str, str]] = []

    def rp_ok_on_a40_sec(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sec_attempts.append((body["gpu"]["id"], body["cloud"]))
        if body["gpu"]["id"] == "NVIDIA A40" and body["cloud"] == "SECURE":
            return httpx.Response(200, json={"id": "fb-sec-1", "status": "RUNNING"})
        return httpx.Response(
            400,
            json={"detail": "There are no longer any instances available with the requested specifications."},
        )

    sess_sec = launch_pod_session(
        settings,
        PodLaunchRequest(
            preset_id="moss-image-sft-int8",
            gpu_id="NVIDIA RTX A5000",
            cloud="SECURE",
            auto_fallback=True,
            max_fallback_price_usd=0.75,
        ),
        runpod_client=RunPodClient(api_key="rp_secret", transport=httpx.MockTransport(rp_ok_on_a40_sec)),
        graphql_transport=gql_transport,
    )
    assert sec_attempts == [("NVIDIA RTX A5000", "SECURE"), ("NVIDIA A40", "SECURE")]
    assert sess_sec["pod_id"] == "fb-sec-1"
    assert sess_sec["cloud"] == "SECURE"

    update_pod_session(settings.db_path, sess_sec["pod_id"], status="terminated")

    # Case 2: All within-budget candidates fail -> raises NoGpuAvailableError listing ALL available GPUs (incl. H200)
    def rp_always_full(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"detail": "There are no longer any instances available with the requested specifications."},
        )

    import pytest
    with pytest.raises(NoGpuAvailableError) as exc_info:
        launch_pod_session(
            settings,
            PodLaunchRequest(
                preset_id="moss-image-sft-int8",
                gpu_id="NVIDIA GeForce RTX 4090",
                cloud="COMMUNITY",
                auto_fallback=True,
                max_fallback_price_usd=0.75,
            ),
            runpod_client=RunPodClient(api_key="rp_secret", transport=httpx.MockTransport(rp_always_full)),
            graphql_transport=gql_transport,
        )
    err = exc_info.value
    assert len(err.tried) == 2
    assert any(g["gpu_id"] == "NVIDIA H200" for g in err.available_gpus)


def test_mirror_path_persisted_for_preset_and_reused(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
    init_db(settings.db_path)

    from backend.db import create_pod_session, get_preset, upsert_preset, utc_now_iso
    from backend.services.pod_orchestrator import build_bootstrap_manifest, get_pod_live_status

    upsert_preset(
        settings.db_path,
        {
            "id": "custom-ckpt-test",
            "name": "Custom Checkpoint",
            "base_model": "MOSS Image",
            "files": [
                {
                    "source": "civitai",
                    "target_folder": "diffusion_models",
                    "filename": "custom_int8.safetensors",
                    "civitai_version_id": 555,
                }
            ],
        },
    )
    now = utc_now_iso()
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "pod-mirror-1",
            "name": "mirror-test",
            "gpu_id": "NVIDIA GeForce RTX 4090",
            "cloud": "COMMUNITY",
            "hourly_rate_usd": 0.34,
            "preset_id": "custom-ckpt-test",
            "preset_name": "Custom Checkpoint",
            "agent_token": "tok-m",
            "comfy_url": "https://pod-mirror-1-8188.proxy.runpod.net",
            "agent_url": "https://pod-mirror-1-8189.proxy.runpod.net",
            "status": "syncing_models",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 5,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    def agent_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "comfy_ready": True, "active_jobs": 0})
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "job_id": "j1",
                            "status": "done",
                            "items": [
                                {
                                    "target_folder": "diffusion_models",
                                    "filename": "custom_int8.safetensors",
                                    "status": "done",
                                    "mirrored_hf_path": "diffusion_models/custom_int8.safetensors",
                                }
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"models": []})

    rp_client = RunPodClient(
        api_key="rp_secret",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"id": "pod-mirror-1", "status": "RUNNING"})),
    )
    get_pod_live_status(
        settings,
        "pod-mirror-1",
        runpod_client=rp_client,
        agent_transport=httpx.MockTransport(agent_handler),
    )

    preset = get_preset(settings.db_path, "custom-ckpt-test")
    assert preset is not None
    assert preset["files"][0]["mirrored_hf_path"] == "diffusion_models/custom_int8.safetensors"

    # Next session bootstrap manifest automatically pulls from HF Private!
    manifest = build_bootstrap_manifest(preset, [], hf_private_repo="alice/models", mirror_to_hf_private=False)
    assert manifest["items"][0]["source"] == "hf_private"
    assert manifest["items"][0]["repo_id"] == "alice/models"
    assert manifest["items"][0]["repo_filename"] == "diffusion_models/custom_int8.safetensors"


def test_fast_boot_injection_and_moss_path_migration(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "studio.db"
    init_db(db_path)

    # Simulate legacy custom preset carrying split_files/ prefix on Comfy-Org/MOSS-Image
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO presets (id, name, base_model, description, recommended_gpu, estimated_vram_gb, files_json, is_builtin, created_at) "
            "VALUES ('old-moss', 'Old Moss', 'MOSS Image', '', 'NVIDIA GeForce RTX 4090', 20, ?, 0, '2026-01-01T00:00:00Z')",
            (
                json.dumps(
                    [
                        {
                            "source": "hf_public",
                            "target_folder": "text_encoders",
                            "filename": "qwen3.5_9b_w4a8_gptq.safetensors",
                            "repo_id": "Comfy-Org/MOSS-Image",
                            "repo_filename": "split_files/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
                        },
                        {
                            "source": "hf_public",
                            "target_folder": "vae",
                            "filename": "flux2-vae.safetensors",
                            "repo_id": "Comfy-Org/MOSS-Image",
                            "repo_filename": "split_files/vae/flux2-vae.safetensors",
                        },
                    ]
                ),
            ),
        )
        conn.commit()

    init_db(db_path)
    from backend.db import get_preset
    migrated = get_preset(db_path, "old-moss")
    assert migrated is not None
    assert migrated["files"][0]["repo_filename"] == "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"
    assert migrated["files"][1]["repo_filename"] == "vae/flux2-vae.safetensors"

    # Fast-Boot injection triggers on runpod/comfyui:latest
    settings = Settings(
        db_path=db_path,
        runpod_api_key="rp_secret",
        runpod_default_image="runpod/comfyui:latest",
    )
    captured: dict = {}

    def rp_handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"id": "fast-pod-1", "status": "RUNNING"})

    from backend.models import PodLaunchRequest
    from backend.services.pod_orchestrator import launch_pod_session

    sess = launch_pod_session(
        settings,
        PodLaunchRequest(preset_id="moss-image-sft-int8"),
        runpod_client=RunPodClient(api_key="rp_secret", transport=httpx.MockTransport(rp_handler)),
    )
    assert sess["pod_id"] == "fast-pod-1"
    assert captured["image"] == "runpod/comfyui:latest"
    assert captured["entrypoint"] == ["/bin/bash", "-c"]
    assert len(captured["cmd"]) == 1
    assert "POD_AGENT_B64" in captured["env"]
    assert "REFRESH_NODE_B64" in captured["env"]
    boot_script = captured["cmd"][0]
    assert "moss_image" in boot_script
    assert "model_detection.py" in boot_script
    assert "comfy_master.tar.gz" in boot_script
    assert "--max-time 60" in boot_script
    assert "timeout 45 git" in boot_script
    assert "--timeout 30" in boot_script
    assert "requirements.txt" in boot_script
    assert "torch|torchvision|torchaudio" in boot_script
    assert boot_script.index("uvicorn agent:app") < boot_script.index("Starting ComfyUI")
    assert boot_script.index("Upgrading ComfyUI") < boot_script.index("http://127.0.0.1:8189/sync")

    # Confirm Krita common models toggle works
    from backend.db import get_preset
    from backend.services.pod_orchestrator import build_bootstrap_manifest
    moss = get_preset(db_path, "moss-image-sft-int8")
    assert moss is not None
    with_k = build_bootstrap_manifest(moss, [], include_krita_common=True)
    without_k = build_bootstrap_manifest(moss, [], include_krita_common=False)
    names_k = {it["filename"] for it in with_k["items"]}
    assert {
        "MAT_Places512_G_fp16.safetensors",
        "2x_DF2K_Redux_RealPLKSRLayerNorm_450k_fp16.safetensors",
        "4x_DF2K_Redux_RealPLKSRLayerNorm_50k_fp16.safetensors",
    }.issubset(names_k)
    assert len(without_k["items"]) == 3
    assert len(with_k["items"]) == 6


def test_crash_loop_restart_count_surfaced_in_status(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
    init_db(settings.db_path)

    from backend.db import create_pod_session, utc_now_iso
    from backend.services.pod_orchestrator import get_pod_live_status

    now = utc_now_iso()
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "crash-pod-1",
            "name": "crash-test",
            "gpu_id": "NVIDIA GeForce RTX 4090",
            "cloud": "COMMUNITY",
            "hourly_rate_usd": 0.34,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS Image",
            "agent_token": "tok-c",
            "comfy_url": "https://crash-pod-1-8188.proxy.runpod.net",
            "agent_url": "https://crash-pod-1-8189.proxy.runpod.net",
            "status": "starting_comfy",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 15,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    rp_client = RunPodClient(
        api_key="rp_secret",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"id": "crash-pod-1", "status": "RUNNING", "restarts": {"count": 3}})
        ),
    )
    agent_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"ok": True, "comfy_ready": False, "active_jobs": 0})
        if req.url.path == "/health"
        else httpx.Response(200, json={"jobs": [], "models": []})
    )
    live = get_pod_live_status(
        settings,
        "crash-pod-1",
        runpod_client=rp_client,
        agent_transport=agent_transport,
    )
    assert live["restart_count"] == 3
    assert live["error"] is not None
    assert "crash-loop" in live["error"]
    assert "SECURE" in live["error"]


def test_pod_templates_crud_and_launch_krita_flag(tmp_path: Path) -> None:
    import base64

    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_secret_key",
        civitai_api_key="civ_secret_key",
        hf_token="hf_secret_token",
        hf_private_repo="alice/models",
        runpod_default_image="runpod/comfyui:latest",
        idle_terminate_minutes=15,
    )
    init_db(settings.db_path)

    from backend.config import get_settings
    from backend.main import app
    from backend.services.pod_orchestrator import launch_pod_from_template

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        # 4 builtin templates seeded
        r_list = client.get("/api/templates")
        assert r_list.status_code == 200
        tpls = r_list.json()
        by_id = {t["id"]: t for t in tpls}
        assert {
            "tpl-dataset-klein9b",
            "tpl-studio-moss",
            "tpl-train-moss",
            "tpl-krita-full",
        }.issubset(by_id.keys())
        assert by_id["tpl-studio-moss"]["storage_mode"] == "hf_cache"
        assert by_id["tpl-studio-moss"]["estimated_cold_start_s"] == 50
        assert by_id["tpl-krita-full"]["estimated_cold_start_s"] == 90

        # Cannot delete builtin template
        assert client.delete("/api/templates/tpl-studio-moss").status_code == 400

        # Create custom template with network volume -> cold start 20s
        r_create = client.post(
            "/api/templates",
            json={
                "id": "tpl-fast-vol",
                "name": "Studio · Fast Vol",
                "role": "studio",
                "preset_id": "moss-image-sft-int8",
                "gpu_id": "NVIDIA RTX A5000",
                "cloud": "SECURE",
                "include_krita": False,
                "network_volume_id": "vol_abc123",
                "network_volume_mount_path": "/workspace",
                "datacenter_id": "EU-RO-1",
            },
        )
        assert r_create.status_code == 200
        created_tpl = r_create.json()
        assert created_tpl["storage_mode"] == "network_volume"
        assert created_tpl["estimated_cold_start_s"] == 20

        # Missing preset rejected
        assert client.post(
            "/api/templates",
            json={"id": "tpl-bad", "name": "Bad", "preset_id": "does-not-exist"},
        ).status_code == 404

        # Launch non-Krita template -> INCLUDE_KRITA_NODES="0" and no Krita common models
        captured_studio: dict = {}

        def rp_capture_studio(req: httpx.Request) -> httpx.Response:
            captured_studio.update(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "st-pod-1", "status": "RUNNING"})

        launch_pod_from_template(
            settings,
            "tpl-fast-vol",
            runpod_client=RunPodClient(api_key="rp_s", transport=httpx.MockTransport(rp_capture_studio)),
        )
        assert captured_studio["env"]["INCLUDE_KRITA_NODES"] == "0"
        assert captured_studio["env"]["USE_NETWORK_VOLUME"] == "1"
        assert captured_studio["mounts"] == {"network": [{"volumeId": "vol_abc123", "path": "/workspace"}]}
        assert captured_studio["dataCenterIds"] == ["EU-RO-1"]
        manifest_studio = json.loads(base64.b64decode(captured_studio["env"]["BOOTSTRAP_MANIFEST_B64"]).decode("utf-8"))
        assert len(manifest_studio["items"]) == 3

        # Launch Krita template -> INCLUDE_KRITA_NODES="1" and 3 Krita common models included
        captured_krita: dict = {}

        def rp_capture_krita(req: httpx.Request) -> httpx.Response:
            captured_krita.update(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "kr-pod-1", "status": "RUNNING"})

        launch_pod_from_template(
            settings,
            "tpl-krita-full",
            runpod_client=RunPodClient(api_key="rp_s", transport=httpx.MockTransport(rp_capture_krita)),
        )
        assert captured_krita["env"]["INCLUDE_KRITA_NODES"] == "1"
        assert "USE_NETWORK_VOLUME" not in captured_krita["env"]
        manifest_krita = json.loads(base64.b64decode(captured_krita["env"]["BOOTSTRAP_MANIFEST_B64"]).decode("utf-8"))
        assert len(manifest_krita["items"]) == 6

        # Delete custom template succeeds
        assert client.delete("/api/templates/tpl-fast-vol").status_code == 200
        assert client.delete("/api/templates/tpl-fast-vol").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_launch_pod_reuses_existing_active_pod_prevents_duplicates(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)

    create_calls: list[dict] = []

    def rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v2/pods":
            payload = json.loads(request.content.decode("utf-8"))
            create_calls.append(payload)
            return httpx.Response(200, json={"id": f"pod-dup-{len(create_calls)}", "desiredStatus": "RUNNING"})
        return httpx.Response(404)

    rp_client = RunPodClient(api_key="rp_secret_key", transport=httpx.MockTransport(rp_handler))
    from backend.models import PodLaunchRequest
    from backend.services.pod_orchestrator import launch_pod_session

    first = launch_pod_session(
        settings,
        PodLaunchRequest(preset_id="moss-image-sft-int8", name="tpl-studio-moss"),
        runpod_client=rp_client,
    )
    second = launch_pod_session(
        settings,
        PodLaunchRequest(preset_id="moss-image-sft-int8", name="tpl-studio-moss"),
        runpod_client=rp_client,
    )
    assert first["reused"] is False
    assert second["reused"] is True
    assert second["pod_id"] == first["pod_id"]
    assert len(create_calls) == 1


def test_get_pod_live_status_does_not_resurrect_terminated_pod(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)

    from backend.db import create_pod_session, get_pod_session, update_pod_session, utc_now_iso
    from backend.services.pod_orchestrator import get_pod_live_status

    now = utc_now_iso()
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "race-pod",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "agent_token": "tok",
            "comfy_url": "https://race-pod-8188.proxy.runpod.net",
            "agent_url": "https://race-pod-8189.proxy.runpod.net",
            "status": "provisioning",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    def rp_handler(request: httpx.Request) -> httpx.Response:
        # Simulate concurrent termination happening while /v2/pods/{id} is in flight
        update_pod_session(settings.db_path, "race-pod", status="terminated", terminated_at=utc_now_iso())
        return httpx.Response(200, json={"id": "race-pod", "desiredStatus": "RUNNING"})

    rp_client = RunPodClient(api_key="rp_secret_key", transport=httpx.MockTransport(rp_handler))
    res = get_pod_live_status(
        settings,
        "race-pod",
        runpod_client=rp_client,
        agent_transport=httpx.MockTransport(lambda _: httpx.Response(503)),
    )
    assert res["stage"] == "terminated"
    assert get_pod_session(settings.db_path, "race-pod")["status"] == "terminated"


def test_watchdog_auto_terminates_stopped_pod_and_studio_auto_stop_120(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)

    from backend.db import create_pod_session, get_pod_session, get_pod_template, utc_now_iso

    tpl = get_pod_template(settings.db_path, "tpl-studio-moss")
    assert tpl is not None
    assert tpl["auto_stop_minutes"] == 120
    assert tpl["idle_terminate_minutes"] == 8

    now = utc_now_iso()
    # Pod 1: still marked "ready" locally, RunPod reports EXITED
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "exited-active-pod",
            "name": "studio-test",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "agent_token": "tok",
            "comfy_url": "https://exited-active-pod-8188.proxy.runpod.net",
            "agent_url": "https://exited-active-pod-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    # Pod 2: already marked "stopped" locally with terminated_at=None
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "stopped-local-pod",
            "name": "studio-test",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "agent_token": "tok",
            "comfy_url": "https://stopped-local-pod-8188.proxy.runpod.net",
            "agent_url": "https://stopped-local-pod-8189.proxy.runpod.net",
            "status": "stopped",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    deleted_ids: list[str] = []

    def rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/exited-active-pod"):
            return httpx.Response(200, json={"id": "exited-active-pod", "desiredStatus": "EXITED"})
        if request.method == "DELETE":
            deleted_ids.append(request.url.path.rstrip("/").split("/")[-1])
            return httpx.Response(204)
        return httpx.Response(200, json={})

    rp_client = RunPodClient(api_key="rp_secret_key", transport=httpx.MockTransport(rp_handler))
    watchdog = IdleWatchdog(settings, interval_s=30.0)
    terminated = watchdog.run_once(
        runpod_client=rp_client,
        agent_transport=httpx.MockTransport(lambda _: httpx.Response(503)),
    )

    assert set(terminated) == {"exited-active-pod", "stopped-local-pod"}
    assert set(deleted_ids) == {"exited-active-pod", "stopped-local-pod"}
    for pid in ("exited-active-pod", "stopped-local-pod"):
        row = get_pod_session(settings.db_path, pid)
        assert row is not None
        assert row["status"] == "terminated"
        assert row["terminated_at"] is not None


