"""Unit tests for local NudeNet v3 ONNX NSFW detection & API backfill."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.db import (
    create_pod_session,
    create_studio_image,
    get_studio_image,
    init_db,
    update_studio_image_nsfw,
    utc_now_iso,
)
from backend.main import app
from backend.models import StudioGenerateRequest
from backend.services import nsfw_detector
from backend.services.studio_service import start_studio_generation


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_key",
        hf_token="hf_tok",
    )


def test_nsfw_schema_and_update_helper(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)

    row = create_studio_image(
        s.db_path,
        {
            "filename": "a.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "prompt": "portrait",
            "width": 896,
            "height": 1152,
            "steps": 30,
            "cfg": 4.0,
            "seed": 1,
        },
    )
    assert row["is_nsfw"] is None
    assert row["nsfw_score"] is None

    update_studio_image_nsfw(s.db_path, row["id"], True, 0.78)
    updated = get_studio_image(s.db_path, row["id"])
    assert updated is not None
    assert updated["is_nsfw"] is True
    assert abs(updated["nsfw_score"] - 0.78) < 1e-4


def test_postprocess_nudenet_explicit_vs_covered() -> None:
    # Shape (1, 22, 4) -> 4 candidate boxes, 18 class logits starting at index 4
    arr = np.zeros((1, 22, 4), dtype=np.float32)

    # Box 0: FACE_FEMALE (idx 1) = 0.90 -> safe
    arr[0, 4 + 1, 0] = 0.90
    # Box 1: FEMALE_BREAST_COVERED (idx 16) = 0.85 -> safe
    arr[0, 4 + 16, 1] = 0.85
    # Box 2: BELLY_EXPOSED (idx 13) = 0.80 -> safe
    arr[0, 4 + 13, 2] = 0.80
    # Box 3: FEMALE_BREAST_EXPOSED (idx 3) = 0.30 (below 0.35 threshold) -> safe
    arr[0, 4 + 3, 3] = 0.30
    res_safe = nsfw_detector.postprocess_nudenet_output(arr)
    assert res_safe["is_nsfw"] is False
    assert res_safe["labels"] == []
    assert abs(res_safe["score"] - 0.30) < 1e-4

    # Raise Box 3 to 0.62 -> triggers NSFW
    arr[0, 4 + 3, 3] = 0.62
    res_nsfw = nsfw_detector.postprocess_nudenet_output(arr)
    assert res_nsfw["is_nsfw"] is True
    assert res_nsfw["labels"] == ["FEMALE_BREAST_EXPOSED"]
    assert abs(res_nsfw["score"] - 0.62) < 1e-4


def test_studio_generation_auto_flags_and_api_backfill(tmp_path: Path, monkeypatch) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_nsfw_1",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "agent_token": "tok",
            "comfy_url": "https://pod_nsfw_1-8188.proxy.runpod.net",
            "agent_url": "https://pod_nsfw_1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    from backend.services import studio_service

    def _fake_detect(_db: Path, path: Path) -> dict[str, object]:
        flag = "gen_" in path.name
        return {
            "is_nsfw": flag,
            "score": 0.71 if flag else 0.05,
            "labels": ["FEMALE_BREAST_EXPOSED"] if flag else [],
        }

    monkeypatch.setattr(nsfw_detector, "detect_nsfw_file", _fake_detect)
    monkeypatch.setattr(studio_service, "detect_nsfw_file", _fake_detect)

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["moss.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}}})
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p_n1"})
        if req.url.path == "/history/p_n1":
            return httpx.Response(200, json={"p_n1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nout", headers={"content-type": "image/png"})
        return httpx.Response(404)

    job = start_studio_generation(
        s,
        StudioGenerateRequest(preset_id="moss-image-sft-int8", prompt="test", count=1),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done"
    created = job["created_images"][0]
    assert created["is_nsfw"] is True
    assert abs(created["nsfw_score"] - 0.71) < 1e-4

    # Add a legacy unscanned image and verify GET /api/studio/nsfw backfills it
    st_dir = s.db_path.parent / "studio" / "images"
    (st_dir / "legacy.png").write_bytes(b"\x89PNG\r\n\x1a\nold")
    legacy = create_studio_image(
        s.db_path,
        {
            "filename": "legacy.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "prompt": "old portrait",
            "width": 896,
            "height": 1152,
            "steps": 30,
            "cfg": 4.0,
            "seed": 2,
        },
    )
    assert legacy["is_nsfw"] is None

    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        r = client.get("/api/studio/nsfw")
        assert r.status_code == 200
        scores = r.json()["scores"]
        assert scores[str(created["id"])]["is_nsfw"] is True
        assert scores[str(legacy["id"])]["is_nsfw"] is False
    finally:
        app.dependency_overrides.clear()

    assert get_studio_image(s.db_path, legacy["id"])["is_nsfw"] is False
