"""Tests for Chặng 3: MOSS-Image LoRA training via ostris/ai-toolkit."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi.testclient import TestClient

import pod.train_agent as train_agent
from backend.config import Settings, get_settings
from backend.db import (
    create_dataset,
    create_dataset_image,
    create_pod_session,
    create_train_job,
    init_db,
    list_loras,
    utc_now_iso,
)
from backend.main import app
from backend.models import TrainPublishRequest, TrainStartRequest
from backend.services.dataset_service import dataset_images_dir
from backend.services.pod_orchestrator import IdleWatchdog, get_pod_live_status, launch_pod_from_template
from backend.services.train_service import (
    build_moss_aitoolkit_yaml,
    build_moss_fizgig_config,
    get_train_sample_path,
    poll_train_job,
    publish_train_checkpoint,
    start_train_job,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_test",
        hf_token="hf_test",
        hf_private_repo="user/diffusion-studio",
        civitai_api_key="civ_test",
    )


class _FakeRunPodClient:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.terminated: list[str] = []

    def create_pod(self, **kwargs: Any) -> dict[str, Any]:
        self.created.append(kwargs)
        return {"id": "pod_train_123", "desiredStatus": "RUNNING"}

    def terminate_pod(self, pod_id: str) -> None:
        self.terminated.append(pod_id)


def test_build_moss_aitoolkit_yaml_structure() -> None:
    defaults = TrainStartRequest(dataset_id="ds_test", lora_name="x")
    assert defaults.base_model_id == "OpenMOSS-Team/MOSS-Image-Base"
    assert defaults.steps == 1500
    assert defaults.save_every == 250
    assert defaults.sample_every == 250
    assert defaults.lr == 1.4e-4
    assert defaults.lora_rank == 32
    assert defaults.quantize_type == "convrot8"

    raw = build_moss_aitoolkit_yaml(
        run_name="trieudang_moss",
        trigger_word="trieudang",
        subject_class="young woman",
        dataset_dir="/tmp/train_workspace/datasets/tr_1",
        mode="character",
        steps=1200,
        save_every=200,
        sample_every=200,
        lr=1e-4,
        lora_rank=16,
        resolution=1024,
        quantize_type="qfloat8",
    )
    cfg = yaml.safe_load(raw)
    assert cfg["job"] == "extension"
    assert cfg["config"]["name"] == "trieudang_moss"
    proc = cfg["config"]["process"][0]
    assert proc["type"] == "sd_trainer"
    assert proc["trigger_word"] == "trieudang"
    assert proc["network"]["type"] == "lora"
    assert proc["network"]["linear"] == 16
    assert proc["network"]["network_kwargs"]["ignore_if_contains"] == ["layers.22."]
    assert proc["datasets"][0]["cache_text_embeddings"] is True
    assert proc["datasets"][0]["resolution"] == [768, 1024]
    assert proc["train"]["train_text_encoder"] is False
    assert proc["train"]["noise_scheduler"] == "flowmatch"
    assert proc["train"]["timestep_type"] == "shift"
    assert proc["train"]["lr_scheduler"] == "cosine"
    assert proc["model"]["arch"] == "moss_image"
    assert proc["model"]["qtype"] == "qfloat8"
    assert proc["model"]["qtype_te"] == "qfloat8"
    assert proc["model"]["model_kwargs"]["uncond_skip_layers"] == [22]
    assert proc["sample"]["guidance_scale"] == 3.0
    assert proc["sample"]["sample_steps"] == 30
    assert len(proc["sample"]["prompts"]) == 3
    assert all("trieudang, young woman" in p for p in proc["sample"]["prompts"])

    # Style mode keeps 512 bucket and custom HF .safetensors path passes through
    snofs_ref = "tranducduy/diffusion-studio/diffusion_models/snofsMossV1_1a_SFT_int8_convrot.safetensors"
    raw_style = build_moss_aitoolkit_yaml(
        run_name="style_run",
        trigger_word="tok",
        dataset_dir="/tmp/ds",
        base_model_id=snofs_ref,
        mode="style",
    )
    proc_style = yaml.safe_load(raw_style)["config"]["process"][0]
    assert proc_style["datasets"][0]["resolution"] == [512, 768, 1024]
    assert proc_style["model"]["name_or_path"] == snofs_ref
    assert proc_style["train"]["lr_scheduler"] == "cosine"

    # Default quantize uses convrot8 for both DiT and Qwen3.5 TE
    raw_def = build_moss_aitoolkit_yaml(
        run_name="def_run",
        trigger_word="tok",
        dataset_dir="/tmp/ds",
    )
    m_def = yaml.safe_load(raw_def)["config"]["process"][0]["model"]
    assert m_def["qtype"] == "convrot8"
    assert m_def["qtype_te"] == "convrot8"

    # Empty quantize omits qtype key
    raw_bf16 = build_moss_aitoolkit_yaml(
        run_name="bf16_run",
        trigger_word="tok",
        dataset_dir="/tmp/ds",
        quantize_type="",
    )
    cfg_bf16 = yaml.safe_load(raw_bf16)
    m_bf16 = cfg_bf16["config"]["process"][0]["model"]
    assert m_bf16["quantize"] is False
    assert "qtype" not in m_bf16


def test_train_agent_dataset_upload_and_scan_parsing(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(train_agent, "TRAIN_WORKSPACE", tmp_path)
    monkeypatch.setenv("POD_AGENT_TOKEN", "secret-tok")

    client = TestClient(train_agent.app)

    # Ping requires no auth
    assert client.get("/ping").status_code == 200
    # Health requires auth
    assert client.get("/health").status_code == 401
    hr = client.get("/health", headers={"Authorization": "Bearer secret-tok"})
    assert hr.status_code == 200
    assert hr.json()["mode"] == "train"
    assert hr.json()["comfy_ready"] is True

    # Valid zip upload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("img1.png", b"\x89PNG\r\n\x1a\nfake")
        zf.writestr("img1.txt", "trieudang, close-up portrait")
    r_up = client.post(
        "/train/dataset",
        headers={"Authorization": "Bearer secret-tok"},
        data={"job_id": "tr_abc123"},
        files={"file": ("ds.zip", buf.getvalue(), "application/zip")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["files_count"] == 2
    assert (tmp_path / "datasets" / "tr_abc123" / "img1.txt").exists()

    # Path traversal rejected
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "nope")
    r_bad = client.post(
        "/train/dataset",
        headers={"Authorization": "Bearer secret-tok"},
        data={"job_id": "tr_bad"},
        files={"file": ("bad.zip", bad.getvalue(), "application/zip")},
    )
    assert r_bad.status_code == 400

    # Checkpoint & sample scanning
    run_dir = tmp_path / "output" / "trieudang_moss"
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True)
    (run_dir / "trieudang_moss_000000600.safetensors").write_bytes(b"a" * 32)
    (run_dir / "trieudang_moss_000001000.safetensors").write_bytes(b"b" * 48)
    (run_dir / "trieudang_moss.safetensors").write_bytes(b"c" * 64)
    (samples_dir / "1735000000000__000000600_1.jpg").write_bytes(b"s1")
    (samples_dir / "1735000000000__000000600_0.jpg").write_bytes(b"s0")
    (samples_dir / "1735000000000__000001000_0.jpg").write_bytes(b"s2")

    ckpts = train_agent.scan_checkpoints(run_dir, total_steps=1200)
    assert [c["step"] for c in ckpts] == [600, 1000, 1200]
    assert ckpts[-1]["is_final"] is True

    samples = train_agent.scan_samples(run_dir)
    assert [g["step"] for g in samples] == [600, 1000]
    assert [im["prompt_idx"] for im in samples[0]["images"]] == [0, 1]


def test_train_pod_launch_injects_train_agent_not_comfy(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    rp = _FakeRunPodClient()

    sess = launch_pod_from_template(s, "tpl-train-moss", runpod_client=rp)
    assert sess["pod_id"] == "pod_train_123"
    assert sess["name"] == "tpl-train-moss"  # no tpl-tpl- double prefix
    assert len(rp.created) == 1
    req = rp.created[0]
    assert req["image"] == "ghcr.io/shootthesound/fizgig:latest"
    assert "TRAIN_AGENT_B64" in req["env"]
    assert "BOOTSTRAP_MANIFEST_B64" not in req["env"]
    assert "POD_AGENT_B64" not in req["env"]
    assert "TRAIN_ENGINE=fizgig" in req["cmd"][0]


def test_build_moss_fizgig_config_and_scan(tmp_path: Path) -> None:
    cfg = build_moss_fizgig_config(
        run_name="trieudang_v4",
        trigger_word="trieudang",
        subject_class="young woman",
        dataset_dir="/tmp/train_workspace/datasets/tr_4",
        image_count=21,
        mode="character",
        steps=1500,
        save_every=250,
        sample_every=250,
        resolution=1024,
    )
    assert cfg["engine"] == "fizgig"
    assert cfg["dit"]["filename"] == "diffusion_models/moss_image_base_bf16.safetensors"
    assert cfg["preview_dit"]["filename"] == "diffusion_models/moss_image_sft_int8_convrot.safetensors"
    assert cfg["vae"]["filename"] == "vae/flux2-vae_small.safetensors"
    assert cfg["text_encoder"]["filename"] == "text_encoders/qwen3.5_9b_int8_convrot.safetensors"
    assert cfg["optimizer_type"] == "muon"
    assert cfg["adaptive_lr"] is True
    assert cfg["ema_decay"] == 0.98
    assert cfg["lownoise_pct"] == "11:7:40:8:3"
    assert cfg["face_boost"] is True
    assert cfg["lora_sft"] is False
    assert cfg["sample_every_epochs"] == 12
    assert cfg["max_epochs"] == 72
    assert cfg["max_epochs"] % cfg["sample_every_epochs"] == 0
    assert cfg["max_epochs"] % 3 == 0
    assert cfg["total_steps"] == 72 * 21
    assert cfg["save_every_epochs"] % 3 == 0
    assert cfg["sample_every_epochs"] % 3 == 0
    assert all("trieudang, young woman" in p for p in cfg["prompts"])

    # Verify 23-image dataset snaps to 60 (multiple of sample_every_epochs=12, 40% #1)
    cfg23 = build_moss_fizgig_config(
        run_name="align_check_23",
        trigger_word="tdduy",
        dataset_dir="/tmp/ds",
        image_count=23,
        steps=1500,
        save_every=250,
        sample_every=250,
    )
    assert cfg23["sample_every_epochs"] == 12
    assert cfg23["max_epochs"] == 60
    assert cfg23["max_epochs"] % cfg23["sample_every_epochs"] == 0
    assert cfg23["max_epochs"] % 3 == 0

    # Verify alignment snaps interval=10 -> 9 and raw=60 -> 63 (multiple of 9, 40% #1)
    cfg25 = build_moss_fizgig_config(
        run_name="align_check",
        trigger_word="ohwx",
        dataset_dir="/tmp/ds",
        image_count=25,
        steps=1500,
        save_every=250,
        sample_every=250,
    )
    assert cfg25["max_epochs"] == 63
    assert cfg25["max_epochs"] % cfg25["sample_every_epochs"] == 0
    assert cfg25["max_epochs"] % 3 == 0
    assert cfg25["save_every_epochs"] == 9
    assert cfg25["sample_every_epochs"] == 9

    # Style mode switches to CAME without face boost
    st = build_moss_fizgig_config(
        run_name="style_v1",
        trigger_word="tok",
        dataset_dir="/tmp/ds",
        image_count=10,
        mode="style",
        lr=5e-5,
    )
    assert st["optimizer_type"] == "came"
    assert st["adaptive_lr"] is False
    assert st["ema_decay"] == 0.0
    assert st["face_boost"] is False

    # SFT base enables lora_sft and drops preview checkpoint
    sft = build_moss_fizgig_config(
        run_name="sft_v1",
        trigger_word="tok",
        dataset_dir="/tmp/ds",
        image_count=20,
        base_model_id="OpenMOSS-Team/MOSS-Image-SFT",
    )
    assert sft["lora_sft"] is True
    assert sft["preview_dit"] is None

    # Fizgig checkpoint & sample filename parsing
    run_dir = tmp_path / "output" / "trieudang_v4"
    sample_dir = run_dir / "sample"
    sample_dir.mkdir(parents=True)
    (run_dir / "trieudang_v4-000012.safetensors").write_bytes(b"a" * 32)
    (run_dir / "trieudang_v4-000071.safetensors").write_bytes(b"b" * 48)
    (run_dir / "trieudang_v4.safetensors").write_bytes(b"c" * 64)
    (sample_dir / "trieudang_v4_e000012_00_123456_42.png").write_bytes(b"p0")
    (sample_dir / "trieudang_v4_e000012_01_123457_43.png").write_bytes(b"p1")
    (sample_dir / ".prompts_trieudang_v4.json").write_text("{}", encoding="utf-8")

    ckpts = train_agent.scan_checkpoints(run_dir, total_steps=71 * 21, steps_per_epoch=21)
    assert [c["step"] for c in ckpts] == [12 * 21, 71 * 21]
    assert ckpts[-1]["filename"] == "trieudang_v4.safetensors"
    assert ckpts[-1]["is_final"] is True

    samples = train_agent.scan_samples(run_dir, steps_per_epoch=21)
    assert [g["step"] for g in samples] == [12 * 21]
    assert [im["prompt_idx"] for im in samples[0]["images"]] == [0, 1]

    r = train_agent._TrainRunner()
    r.total_steps = 1491
    r._parse_line("epoch 12/71  avr_loss=0.4123  step=252  1.23s/step")
    assert r.current_step == 252
    assert r.loss == 0.4123


def test_train_agent_fizgig_start_no_deadlock(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(train_agent, "TRAIN_WORKSPACE", tmp_path)
    monkeypatch.setenv("POD_AGENT_TOKEN", "secret-tok")

    called: list[str] = []

    def _fake_pipeline(self: Any, payload: Any) -> None:
        called.append(payload.job_id)

    monkeypatch.setattr(train_agent._TrainRunner, "_run_fizgig_pipeline", _fake_pipeline)
    client = TestClient(train_agent.app)
    resp = client.post(
        "/train/start",
        headers={"Authorization": "Bearer secret-tok"},
        json={
            "job_id": "tr_fz1",
            "run_name": "char_v4",
            "engine": "fizgig",
            "fizgig_config": {"steps_per_epoch": 21, "total_steps": 1491},
            "total_steps": 1491,
        },
        timeout=5.0,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "running"
    assert body["engine"] == "fizgig"
    assert body["job_id"] == "tr_fz1"


def test_train_api_start_poll_sample_cache_and_publish_terminates_pod(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    # Verify /api/train/jobs route is mounted on FastAPI app (against isolated tmp DB)
    app.dependency_overrides[get_settings] = lambda: s
    try:
        api_client = TestClient(app)
        assert api_client.get("/api/train/jobs").status_code == 200
    finally:
        app.dependency_overrides.clear()

    # Seed dataset + image
    create_dataset(s.db_path, {"id": "ds_test", "name": "Test Char", "trigger_word": "trieudang"})
    img_dir = dataset_images_dir(s.db_path, "ds_test")
    (img_dir / "src_1.png").write_bytes(b"\x89PNG\r\n\x1a\nimg")
    (img_dir / "src_1.txt").write_text("trieudang, front portrait", encoding="utf-8")
    create_dataset_image(
        s.db_path,
        {
            "dataset_id": "ds_test",
            "filename": "src_1.png",
            "kind": "source",
            "is_anchor": True,
            "is_selected": True,
            "caption": "trieudang, front portrait",
        },
    )

    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_tr_1",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.49,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_123",
            "comfy_url": "https://pod_tr_1-8188.proxy.runpod.net",
            "agent_url": "https://pod_tr_1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 60,
            "auto_stop_at": now,
            "idle_terminate_minutes": 2,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    seen_calls: list[tuple[str, str]] = []
    sample_bytes = b"\xff\xd8\xff\xe0fakejpeg"

    def handler(request: httpx.Request) -> httpx.Response:
        seen_calls.append((request.method, request.url.path))
        assert request.headers.get("Authorization") == "Bearer tok_123"
        if request.url.path == "/train/dataset":
            return httpx.Response(200, json={"ok": True, "dataset_dir": "/tmp/train_workspace/datasets/j1", "files_count": 2})
        if request.url.path == "/train/start":
            return httpx.Response(200, json={"status": "running", "current_step": 0})
        if request.url.path == "/train/status":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "current_step": 1200,
                    "total_steps": 1200,
                    "loss": 0.0812,
                    "elapsed_s": 540.0,
                    "logs_tail": ["step 1200/1200 loss=0.0812"],
                    "checkpoints": [
                        {"filename": "trieudang_moss_000001000.safetensors", "step": 1000, "size_bytes": 123456, "is_final": False}
                    ],
                    "samples": [
                        {"step": 1000, "images": [{"filename": "1735__000001000_0.jpg", "prompt_idx": 0}]}
                    ],
                },
            )
        if request.url.path.startswith("/train/sample/"):
            return httpx.Response(200, content=sample_bytes, headers={"content-type": "image/jpeg"})
        if request.url.path == "/train/publish":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "mirrored_hf_path": "loras/trieudang_moss_step1000.safetensors",
                    "sha256": "deadbeef",
                    "size_bytes": 123456,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    job = start_train_job(
        s,
        TrainStartRequest(dataset_id="ds_test", lora_name="trieudang_moss"),
        agent_transport=transport,
    )
    assert job["status"] == "running"
    assert job["lora_name"] == "trieudang_moss"

    polled = poll_train_job(s, job["id"], agent_transport=transport)
    assert polled["status"] == "completed"
    assert polled["current_step"] == 1200
    assert polled["loss"] == 0.0812
    assert polled["samples"][0]["images"][0]["url"].startswith(f"/api/train/jobs/{job['id']}/sample/")

    # Sample was cached locally
    cached_path = get_train_sample_path(s, job["id"], "1735__000001000_0.jpg", agent_transport=transport)
    assert cached_path.exists()
    assert cached_path.read_bytes() == sample_bytes

    # Publish registers saved LoRA and terminates pod
    rp = _FakeRunPodClient()
    pub = publish_train_checkpoint(
        s,
        job["id"],
        TrainPublishRequest(step=1000, filename="trieudang_moss_000001000.safetensors", terminate_pod=True),
        agent_transport=transport,
        runpod_client=rp,
    )
    assert pub["ok"] is True
    assert pub["pod_terminated"] is True
    assert rp.terminated == ["pod_tr_1"]
    assert pub["job"]["saved_step"] == 1000

    loras = list_loras(s.db_path)
    assert len(loras) == 1
    assert loras[0]["base_model"] == "MOSS Image"
    assert loras[0]["mirrored_hf_path"] == "loras/trieudang_moss_step1000.safetensors"


def test_train_pod_live_status_reports_ready_not_syncing_models(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_tr_live",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.59,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_live",
            "comfy_url": "https://pod_tr_live-8188.proxy.runpod.net",
            "agent_url": "https://pod_tr_live-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 60,
            "auto_stop_at": now,
            "idle_terminate_minutes": 2,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    def agent_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "mode": "train",
                    "comfy_ready": True,
                    "active_jobs": 1,
                    "training_status": "running",
                    "idle_seconds": 0.0,
                    "disk_free_gb": 30.0,
                },
            )
        if req.url.path == "/jobs":
            return httpx.Response(200, json={"jobs": []})
        if req.url.path == "/models":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    class _MockRP:
        def get_pod(self, pod_id: str) -> dict[str, Any]:
            return {"id": pod_id, "desiredStatus": "RUNNING", "restarts": {"count": 0}}

    live = get_pod_live_status(
        s,
        "pod_tr_live",
        runpod_client=_MockRP(),  # type: ignore[arg-type]
        agent_transport=httpx.MockTransport(agent_handler),
    )
    assert live["stage"] == "ready"
    assert live["pod_mode"] == "train"
    assert live["training_status"] == "running"


def test_idle_watchdog_rescues_unsaved_train_checkpoint_before_terminate(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_rescue",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.59,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_r",
            "comfy_url": "https://pod_rescue-8188.proxy.runpod.net",
            "agent_url": "https://pod_rescue-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 60,
            "auto_stop_at": "2099-01-01T00:00:00+00:00",
            "idle_terminate_minutes": 2,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_train_job(
        s.db_path,
        {
            "id": "tr_rescue",
            "dataset_id": "ds_x",
            "dataset_name": "DS",
            "trigger_word": "trieudang",
            "lora_name": "trieudang_moss",
            "status": "running",
        }
        | {"pod_id": "pod_rescue"},
    )

    events: list[str] = []

    def agent_handler(req: httpx.Request) -> httpx.Response:
        events.append(f"{req.method} {req.url.path}")
        if req.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "mode": "train",
                    "comfy_ready": True,
                    "active_jobs": 0,
                    "training_status": "completed",
                    "idle_seconds": 300.0,
                    "disk_free_gb": 30.0,
                },
            )
        if req.url.path == "/jobs":
            return httpx.Response(200, json={"jobs": []})
        if req.url.path == "/models":
            return httpx.Response(200, json={"models": []})
        if req.url.path == "/train/status":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "current_step": 1200,
                    "total_steps": 1200,
                    "checkpoints": [
                        {"filename": "trieudang_moss_000000600.safetensors", "step": 600, "size_bytes": 100, "is_final": False},
                        {"filename": "trieudang_moss_000001200.safetensors", "step": 1200, "size_bytes": 120, "is_final": True},
                    ],
                    "samples": [],
                },
            )
        if req.url.path == "/train/publish":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "mirrored_hf_path": "loras/trieudang_moss_step1200.safetensors",
                    "sha256": "abc123",
                    "size_bytes": 120,
                },
            )
        return httpx.Response(404)

    class _MockRP:
        def __init__(self) -> None:
            self.terminated: list[str] = []

        def get_pod(self, pod_id: str) -> dict[str, Any]:
            return {"id": pod_id, "desiredStatus": "RUNNING", "restarts": {"count": 0}}

        def terminate_pod(self, pod_id: str) -> None:
            events.append(f"TERMINATE {pod_id}")
            self.terminated.append(pod_id)

    rp = _MockRP()
    wd = IdleWatchdog(s)
    killed = wd.run_once(runpod_client=rp, agent_transport=httpx.MockTransport(agent_handler))  # type: ignore[arg-type]
    assert killed == ["pod_rescue"]
    assert "POST /train/publish" in events
    assert events.index("POST /train/publish") < events.index("TERMINATE pod_rescue")
    loras = list_loras(s.db_path)
    assert len(loras) == 1
    assert loras[0]["mirrored_hf_path"] == "loras/trieudang_moss_step1200.safetensors"


def test_poll_train_job_registers_cloud_auto_published_lora(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_cloud",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.59,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_c",
            "comfy_url": "https://pod_cloud-8188.proxy.runpod.net",
            "agent_url": "https://pod_cloud-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 60,
            "auto_stop_at": now,
            "idle_terminate_minutes": 10,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_train_job(
        s.db_path,
        {
            "id": "tr_cloud",
            "dataset_id": "ds_c",
            "dataset_name": "DS",
            "trigger_word": "trieudang",
            "lora_name": "trieudang_moss",
            "pod_id": "pod_cloud",
            "status": "running",
        },
    )

    def agent_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/train/status":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "current_step": 1200,
                    "total_steps": 1200,
                    "checkpoints": [],
                    "samples": [],
                    "auto_published": {
                        "filename": "trieudang_moss.safetensors",
                        "step": 1500,
                        "mirrored_hf_path": "loras/trieudang_moss_step1500.safetensors",
                        "sha256": "deadbeef3",
                        "size_bytes": 555,
                        "all_uploaded": [
                            {
                                "filename": "trieudang_moss_000001000.safetensors",
                                "step": 1000,
                                "mirrored_hf_path": "loras/trieudang_moss_step1000.safetensors",
                                "sha256": "deadbeef1",
                                "size_bytes": 500,
                            },
                            {
                                "filename": "trieudang_moss_000001250.safetensors",
                                "step": 1250,
                                "mirrored_hf_path": "loras/trieudang_moss_step1250.safetensors",
                                "sha256": "deadbeef2",
                                "size_bytes": 525,
                            },
                            {
                                "filename": "trieudang_moss.safetensors",
                                "step": 1500,
                                "mirrored_hf_path": "loras/trieudang_moss_step1500.safetensors",
                                "sha256": "deadbeef3",
                                "size_bytes": 555,
                            },
                        ],
                    },
                },
            )
        return httpx.Response(404)

    rp = _FakeRunPodClient()
    polled = poll_train_job(
        s,
        "tr_cloud",
        agent_transport=httpx.MockTransport(agent_handler),
        runpod_client=rp,  # type: ignore[arg-type]
    )
    assert polled["status"] == "completed"
    assert polled["saved_step"] == 1500
    assert polled["saved_lora_id"] is not None
    assert rp.terminated == ["pod_cloud"]
    assert polled["pod_stage"] == "terminated"
    assert any("[auto-stop]" in line for line in polled["logs_tail"])
    loras = list_loras(s.db_path)
    assert len(loras) == 3
    assert {l["filename"] for l in loras} == {
        "trieudang_moss_step1000.safetensors",
        "trieudang_moss_step1250.safetensors",
        "trieudang_moss_step1500.safetensors",
    }


def test_poll_train_job_keeps_pod_alive_without_hf_auto_publish(tmp_path: Path) -> None:
    from backend.db import get_pod_template

    s = _settings(tmp_path)
    init_db(s.db_path)
    tpl = get_pod_template(s.db_path, "tpl-train-moss")
    assert tpl is not None and tpl["idle_terminate_minutes"] == 2

    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_no_pub",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.59,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_np",
            "comfy_url": "https://pod_no_pub-8188.proxy.runpod.net",
            "agent_url": "https://pod_no_pub-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 60,
            "auto_stop_at": now,
            "idle_terminate_minutes": 2,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_train_job(
        s.db_path,
        {
            "id": "tr_no_pub",
            "dataset_id": "ds_np",
            "dataset_name": "DS",
            "trigger_word": "tdduy",
            "lora_name": "duy_moss",
            "pod_id": "pod_no_pub",
            "status": "running",
        },
    )

    def agent_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/train/status":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "current_step": 1200,
                    "total_steps": 1200,
                    "checkpoints": [],
                    "samples": [],
                    "auto_published": None,
                },
            )
        return httpx.Response(404)

    rp = _FakeRunPodClient()
    polled = poll_train_job(
        s,
        "tr_no_pub",
        agent_transport=httpx.MockTransport(agent_handler),
        runpod_client=rp,  # type: ignore[arg-type]
    )
    assert polled["status"] == "completed"
    assert rp.terminated == []
    assert polled["pod_stage"] == "ready"


def test_delete_lora_cleans_hf_private_file(tmp_path: Path, monkeypatch: Any) -> None:
    import backend.routers.presets as presets_router
    from backend.db import create_lora

    s = _settings(tmp_path)
    init_db(s.db_path)
    deleted_paths: list[str] = []

    def fake_del(settings: Settings, path_in_repo: str) -> tuple[bool, str | None]:
        deleted_paths.append(path_in_repo)
        return True, None

    monkeypatch.setattr(presets_router, "_delete_hf_private_file", fake_del)
    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        l1 = create_lora(
            s.db_path,
            {
                "name": "Copy 1",
                "base_model": "MOSS Image",
                "source": "hf_private",
                "hf_repo_id": s.hf_private_repo,
                "hf_filename": "loras/shared.safetensors",
                "filename": "shared.safetensors",
                "mirrored_hf_path": "loras/shared.safetensors",
            },
        )
        l2 = create_lora(
            s.db_path,
            {
                "name": "Copy 2",
                "base_model": "MOSS Image",
                "source": "hf_private",
                "hf_repo_id": s.hf_private_repo,
                "hf_filename": "loras/shared.safetensors",
                "filename": "shared.safetensors",
                "mirrored_hf_path": "loras/shared.safetensors",
            },
        )

        # First delete keeps HF file because l2 still references it
        r1 = client.delete(f"/api/loras/{l1['id']}")
        assert r1.status_code == 200
        assert r1.json()["hf_deleted"] is False
        assert deleted_paths == []

        # Second delete removes HF file as no remaining row references it
        r2 = client.delete(f"/api/loras/{l2['id']}")
        assert r2.status_code == 200
        assert r2.json()["hf_deleted"] is True
        assert deleted_paths == ["loras/shared.safetensors"]
        assert list_loras(s.db_path) == []
    finally:
        app.dependency_overrides.clear()


def test_poll_train_job_offline_syncs_samples_and_loras_from_hf(tmp_path: Path, monkeypatch: Any) -> None:
    import backend.services.train_service as ts

    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_gone",
            "name": "tpl-train-moss",
            "gpu_id": "NVIDIA A40",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.59,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_g",
            "comfy_url": "https://pod_gone-8188.proxy.runpod.net",
            "agent_url": "https://pod_gone-8189.proxy.runpod.net",
            "status": "terminated",
            "disk_gb": 60,
            "auto_stop_at": now,
            "idle_terminate_minutes": 10,
            "created_at": now,
            "terminated_at": now,
            "last_activity_at": now,
        },
    )
    create_train_job(
        s.db_path,
        {
            "id": "tr_travel",
            "dataset_id": "ds_t",
            "dataset_name": "Travel DS",
            "trigger_word": "trieudang",
            "lora_name": "trieudang_v3",
            "pod_id": "pod_gone",
            "status": "running",
        },
    )

    sample_bytes = b"\xff\xd8\xff\xe0offline_sample"
    fake_meta = {
        "job_id": "tr_travel",
        "run_name": "trieudang_v3",
        "status": "completed",
        "current_step": 1500,
        "total_steps": 1500,
        "loss": 0.3912,
        "checkpoints": [
            {"filename": "trieudang_v3_000001000.safetensors", "step": 1000, "size_bytes": 100, "is_final": False},
            {"filename": "trieudang_v3_000001250.safetensors", "step": 1250, "size_bytes": 110, "is_final": False},
            {"filename": "trieudang_v3.safetensors", "step": 1500, "size_bytes": 120, "is_final": True},
        ],
        "samples": [
            {"step": 1500, "images": [{"filename": "1800__000001500_0.jpg", "prompt_idx": 0}]},
        ],
        "logs_tail": ["step 1500/1500 loss=0.3912"],
        "auto_published": {
            "filename": "trieudang_v3.safetensors",
            "step": 1500,
            "mirrored_hf_path": "loras/trieudang_v3_step1500.safetensors",
            "sha256": "aaa3",
            "size_bytes": 120,
            "all_uploaded": [
                {"filename": "trieudang_v3_000001000.safetensors", "step": 1000, "mirrored_hf_path": "loras/trieudang_v3_step1000.safetensors", "sha256": "aaa1", "size_bytes": 100},
                {"filename": "trieudang_v3_000001250.safetensors", "step": 1250, "mirrored_hf_path": "loras/trieudang_v3_step1250.safetensors", "sha256": "aaa2", "size_bytes": 110},
                {"filename": "trieudang_v3.safetensors", "step": 1500, "mirrored_hf_path": "loras/trieudang_v3_step1500.safetensors", "sha256": "aaa3", "size_bytes": 120},
            ],
        },
    }

    monkeypatch.setattr(ts, "_fetch_hf_run_meta", lambda settings, jid: fake_meta if jid == "tr_travel" else None)

    def fake_dl(settings: Settings, jid: str, fname: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(sample_bytes)
        return True

    monkeypatch.setattr(ts, "_download_hf_sample_file", fake_dl)

    polled = poll_train_job(s, "tr_travel")
    assert polled["status"] == "completed"
    assert polled["current_step"] == 1500
    assert polled["saved_step"] == 1500
    assert polled["samples"][0]["images"][0]["url"] == "/api/train/jobs/tr_travel/sample/1800__000001500_0.jpg"
    loras = list_loras(s.db_path)
    assert {l["filename"] for l in loras} == {
        "trieudang_v3_step1000.safetensors",
        "trieudang_v3_step1250.safetensors",
        "trieudang_v3_step1500.safetensors",
    }
    local_sample = get_train_sample_path(s, "tr_travel", "1800__000001500_0.jpg")
    assert local_sample.read_bytes() == sample_bytes


def test_sample_prompts_adapt_to_subject_gender() -> None:
    for sc in ("man", "young man"):
        cfg = build_moss_fizgig_config(
            run_name="duy_moss",
            trigger_word="tdduy",
            subject_class=sc,
            dataset_dir="/tmp/ds",
            image_count=20,
        )
        prompts = cfg["prompts"]
        assert len(prompts) == 3
        assert all(f"tdduy, {sc}" in p for p in prompts)
        joined = " ".join(prompts)
        assert "t-shirt" in joined and "button-down" in joined and "sneakers" in joined
        for bad in ("blouse", "square-neck", "high-waisted"):
            assert bad not in joined

    female_cfg = build_moss_fizgig_config(
        run_name="trieudang_moss",
        trigger_word="trieudang",
        subject_class="young woman",
        dataset_dir="/tmp/ds",
        image_count=20,
    )
    female_joined = " ".join(female_cfg["prompts"])
    assert "blouse" in female_joined and "square-neck" in female_joined

    neutral_cfg = build_moss_fizgig_config(
        run_name="neutral_moss",
        trigger_word="ohwx",
        subject_class="",
        dataset_dir="/tmp/ds",
        image_count=20,
    )
    neutral_joined = " ".join(neutral_cfg["prompts"])
    assert "blouse" not in neutral_joined and "square-neck" not in neutral_joined

    yaml_cfg = yaml.safe_load(
        build_moss_aitoolkit_yaml(
            run_name="duy_moss",
            trigger_word="tdduy",
            subject_class="man",
            dataset_dir="/tmp/ds",
        )
    )
    assert yaml_cfg["config"]["process"][0]["sample"]["prompts"] == build_moss_fizgig_config(
        run_name="duy_moss",
        trigger_word="tdduy",
        subject_class="man",
        dataset_dir="/tmp/ds",
        image_count=20,
    )["prompts"]


def test_try_auto_publish_uploads_eligible_milestones_capped_at_8(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(train_agent, "TRAIN_WORKSPACE", tmp_path)
    agent = train_agent._TrainRunner()
    agent.steps_per_epoch = 20
    uploaded_steps: list[int] = []

    fake_ckpts = [
        {"filename": f"run_step{s}.safetensors", "step": s, "size_bytes": 100}
        for s in (100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000)
    ]
    monkeypatch.setattr(train_agent, "scan_checkpoints", lambda run_dir, total_steps, steps_per_epoch=0: fake_ckpts)
    monkeypatch.setattr(
        train_agent,
        "_upload_checkpoint_to_hf",
        lambda run_name, fname, repo_path: (
            uploaded_steps.append(int(repo_path.split("_step")[1].split(".")[0]))
            or {"mirrored_hf_path": repo_path, "sha256": "abc", "size_bytes": 100}
        ),
    )

    agent._try_auto_publish("run", 2000, "loras/run")
    # Eligible >= 500 (25% of 2000): 9 milestones -> capped at last 8
    assert uploaded_steps == [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]

    # Fallback to last 3 when none meet 25%
    uploaded_steps.clear()
    early_ckpts = [
        {"filename": f"run_step{s}.safetensors", "step": s, "size_bytes": 100}
        for s in (100, 200, 300, 400)
    ]
    monkeypatch.setattr(train_agent, "scan_checkpoints", lambda run_dir, total_steps, steps_per_epoch=0: early_ckpts)
    agent._try_auto_publish("run", 2000, "loras/run")
    assert uploaded_steps == [200, 300, 400]


def test_register_auto_published_loras_conservative_adaface_pruning(tmp_path: Path, monkeypatch) -> None:
    import backend.services.face_likeness as fl
    import backend.services.train_service as ts

    s = _settings(tmp_path)
    init_db(s.db_path)

    # Pre-existing LoRA path must NEVER be deleted even if score is low
    existing_path = "loras/duy_moss_step400.safetensors"
    from backend.db import create_lora

    create_lora(
        s.db_path,
        {
            "name": "duy_moss (step 400)",
            "base_model": "MOSS Image",
            "source": "hf_private",
            "hf_repo_id": s.hf_private_repo,
            "hf_filename": existing_path,
            "filename": "duy_moss_step400.safetensors",
            "trigger_words": ["tdduy"],
            "mirrored_hf_path": existing_path,
        },
    )

    job = {
        "id": "tr_ada_1",
        "lora_name": "duy_moss",
        "trigger_word": "tdduy",
        "mode": "character",
        "steps": 1500,
    }
    steps = [400, 500, 750, 1000, 1250, 1500, 1750]
    entries = [
        {"filename": f"duy_moss_step{st}.safetensors", "step": st, "mirrored_hf_path": f"loras/duy_moss_step{st}.safetensors", "size_bytes": 100, "sha256": f"h{st}"}
        for st in steps
    ]
    samples = [
        {"step": st, "images": [{"filename": f"s{st}_{i}.png", "prompt_idx": i} for i in range(3)]}
        for st in steps
    ]

    deleted_paths: list[str] = []
    monkeypatch.setattr(
        ts,
        "_delete_hf_private_file",
        lambda settings, path: (deleted_paths.append(path) or (True, None)),
    )

    def _per_img(score: float, valid: int = 3) -> list[dict[str, Any]]:
        return [{"score": score if i < valid else None} for i in range(3)]

    fake_likeness = {
        "enabled": True,
        "best_step": 1250,
        "steps": {
            "400": {"score": 0.25, "per_image": _per_img(0.25, 3)},   # pre-existing in DB -> keep
            "500": {"score": 0.31, "per_image": _per_img(0.31, 3)},   # < 0.35 -> prune
            "750": {"score": 0.38, "per_image": _per_img(0.38, 3)},   # < 0.40 & gap 0.12 -> prune
            "1000": {"score": 0.43, "per_image": _per_img(0.43, 3)},  # viable -> keep
            "1250": {"score": 0.50, "per_image": _per_img(0.50, 3)},  # best -> keep
            "1500": {"score": 0.46, "per_image": _per_img(0.46, 3)},  # viable -> keep
            "1750": {"score": 0.25, "per_image": _per_img(0.25, 1)},  # only 1/3 faces -> guard keep
        },
    }
    monkeypatch.setattr(fl, "score_train_job_likeness", lambda db_path, j: fake_likeness)

    lora_id, saved_step, logs = ts._register_auto_published_loras(
        s, job, {**entries[-1], "all_uploaded": entries}, 1750, samples=samples
    )
    assert lora_id is not None
    assert saved_step == 1250
    assert set(deleted_paths) == {
        "loras/duy_moss_step500.safetensors",
        "loras/duy_moss_step750.safetensors",
    }
    assert len(logs) == 2
    saved_files = {l["filename"] for l in list_loras(s.db_path)}
    assert "duy_moss_step500.safetensors" not in saved_files
    assert "duy_moss_step750.safetensors" not in saved_files
    assert {
        "duy_moss_step400.safetensors",
        "duy_moss_step1000.safetensors",
        "duy_moss_step1250.safetensors",
        "duy_moss_step1500.safetensors",
        "duy_moss_step1750.safetensors",
    }.issubset(saved_files)

    # Guard: prune nothing when best_score < 0.42
    deleted_paths.clear()
    weak_likeness = {
        "enabled": True,
        "best_step": 1000,
        "steps": {
            "500": {"score": 0.28, "per_image": _per_img(0.28, 3)},
            "1000": {"score": 0.39, "per_image": _per_img(0.39, 3)},
        },
    }
    monkeypatch.setattr(fl, "score_train_job_likeness", lambda db_path, j: weak_likeness)
    e2 = [
        {"filename": "weak_step500.safetensors", "step": 500, "mirrored_hf_path": "loras/weak_step500.safetensors"},
        {"filename": "weak_step1000.safetensors", "step": 1000, "mirrored_hf_path": "loras/weak_step1000.safetensors"},
    ]
    s2 = [{"step": 500, "images": [{"filename": "a.png"}] * 3}, {"step": 1000, "images": [{"filename": "b.png"}] * 3}]
    ts._register_auto_published_loras(
        s, {**job, "lora_name": "weak"}, {**e2[-1], "all_uploaded": e2}, 1000, samples=s2
    )
    assert deleted_paths == []

    # Guard: prune nothing for style mode
    deleted_paths.clear()
    monkeypatch.setattr(fl, "score_train_job_likeness", lambda db_path, j: fake_likeness)
    e3 = [
        {"filename": "st_step500.safetensors", "step": 500, "mirrored_hf_path": "loras/st_step500.safetensors"},
        {"filename": "st_step1250.safetensors", "step": 1250, "mirrored_hf_path": "loras/st_step1250.safetensors"},
    ]
    ts._register_auto_published_loras(
        s, {**job, "lora_name": "st", "mode": "style"}, {**e3[-1], "all_uploaded": e3}, 1250, samples=samples
    )
    assert deleted_paths == []
