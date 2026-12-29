"""Unit tests for local AdaFace ONNX likeness scoring & API routes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.db import (
    create_dataset,
    create_dataset_image,
    create_studio_image,
    create_train_job,
    get_face_embedding,
    init_db,
    upsert_face_embedding,
)
from backend.main import app
from backend.services import face_likeness


def _make_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "studio.db"
    init_db(db_path)
    return Settings(db_path=db_path)


def test_face_embedding_cache_and_mtime_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "studio.db"
    init_db(db_path)

    upsert_face_embedding(
        db_path,
        image_key="ds:d1:a.jpg",
        model_id="adaface_ir101",
        mtime_ns=111,
        embedding=[1.0, 0.0, 0.0],
        has_face=True,
        face_score=0.92,
    )
    hit = get_face_embedding(db_path, "ds:d1:a.jpg", "adaface_ir101", 111)
    assert hit is not None
    assert hit["has_face"] is True
    assert hit["embedding"] == [1.0, 0.0, 0.0]
    assert hit["face_score"] == 0.92

    # Different mtime invalidates cache hit
    assert get_face_embedding(db_path, "ds:d1:a.jpg", "adaface_ir101", 222) is None
    # Different model_id invalidates cache hit
    assert get_face_embedding(db_path, "ds:d1:a.jpg", "other_model", 111) is None


def test_score_train_job_likeness_best_step_and_style_disabled(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    ds = create_dataset(settings.db_path, {"id": "ds_char", "name": "Test Char", "trigger_word": "ohwx"})
    ds_dir = settings.db_path.parent / "datasets" / ds["id"] / "images"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("ref1.jpg", "ref2.jpg"):
        (ds_dir / fn).write_bytes(b"img")
        create_dataset_image(
            settings.db_path,
            {
                "dataset_id": ds["id"],
                "filename": fn,
                "shot_type": "closeup",
                "is_selected": 1,
                "width": 1024,
                "height": 1024,
            },
        )

    # Style job is disabled
    style_job = create_train_job(
        settings.db_path,
        {
            "id": "tr_style",
            "dataset_id": ds["id"],
            "dataset_name": ds["name"],
            "trigger_word": "ohwx",
            "lora_name": "style_run",
            "base_model_id": "OpenMOSS-Team/MOSS-Image-Base",
            "mode": "style",
            "steps": 500,
        },
    )
    res_style = face_likeness.score_train_job_likeness(settings.db_path, style_job)
    assert res_style["enabled"] is False
    assert res_style["steps"] == {}

    # Character job with step 0 (highest fake vec, must NOT win best_step!), 250 (0.60), 500 (0.80)
    char_job = create_train_job(
        settings.db_path,
        {
            "id": "tr_char",
            "dataset_id": ds["id"],
            "dataset_name": ds["name"],
            "trigger_word": "ohwx",
            "lora_name": "char_run",
            "base_model_id": "OpenMOSS-Team/MOSS-Image-Base",
            "mode": "character",
            "steps": 500,
        },
    )
    sdir = settings.db_path.parent / "train" / "tr_char" / "samples"
    sdir.mkdir(parents=True, exist_ok=True)
    for fn in ("s0.png", "s250.png", "s500.png"):
        (sdir / fn).write_bytes(b"img")

    char_job["samples"] = [
        {"step": 0, "images": [{"filename": "s0.png", "prompt_idx": 0}]},
        {"step": 250, "images": [{"filename": "s250.png", "prompt_idx": 0}]},
        {"step": 500, "images": [{"filename": "s500.png", "prompt_idx": 0}]},
    ]

    vecs = {
        "ref1.jpg": np.array([1.0, 0.0], dtype=np.float32),
        "ref2.jpg": np.array([1.0, 0.0], dtype=np.float32),
        "s0.png": np.array([1.0, 0.0], dtype=np.float32),
        "s250.png": np.array([0.6, 0.8], dtype=np.float32),
        "s500.png": np.array([0.8, 0.6], dtype=np.float32),
    }

    def fake_emb(_db_path: Path, image_path: Path, _key: str):
        return vecs.get(image_path.name), 0.99

    monkeypatch.setattr(face_likeness, "get_or_compute_embedding", fake_emb)
    res = face_likeness.score_train_job_likeness(settings.db_path, char_job)
    assert res["enabled"] is True
    assert res["dataset_baseline"] == 1.0
    assert res["best_step"] == 500
    assert res["steps"]["0"]["score"] == 1.0
    assert abs(res["steps"]["250"]["score"] - 0.6) < 1e-4
    assert abs(res["steps"]["500"]["score"] - 0.8) < 1e-4


def test_studio_likeness_resolution_and_api_routes(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    ds = create_dataset(settings.db_path, {"id": "ds_alice", "name": "Alice", "trigger_word": "alx"})
    ds_dir = settings.db_path.parent / "datasets" / ds["id"] / "images"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "a1.jpg").write_bytes(b"img")
    create_dataset_image(
        settings.db_path,
        {"dataset_id": ds["id"], "filename": "a1.jpg", "shot_type": "closeup", "is_selected": 1},
    )

    create_train_job(
        settings.db_path,
        {
            "id": "tr_alice",
            "dataset_id": ds["id"],
            "dataset_name": ds["name"],
            "trigger_word": "alx",
            "lora_name": "alice_moss",
            "base_model_id": "OpenMOSS-Team/MOSS-Image-Base",
            "mode": "character",
            "steps": 1500,
        },
    )

    st_dir = settings.db_path.parent / "studio" / "images"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "matched.png").write_bytes(b"img")
    (st_dir / "plain.png").write_bytes(b"img")

    im_matched = create_studio_image(
        settings.db_path,
        {
            "filename": "matched.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "prompt": "alx portrait",
            "loras": [{"id": 99, "name": "alice_moss (step 1500)", "filename": "alice_moss_step1500.safetensors", "strength": 1.0}],
            "width": 896,
            "height": 1152,
            "steps": 30,
            "cfg": 4.0,
            "seed": 42,
        },
    )
    im_plain = create_studio_image(
        settings.db_path,
        {
            "filename": "plain.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS",
            "prompt": "landscape",
            "loras": [],
            "width": 896,
            "height": 1152,
            "steps": 30,
            "cfg": 4.0,
            "seed": 43,
        },
    )

    vecs = {
        "a1.jpg": np.array([1.0, 0.0], dtype=np.float32),
        "matched.png": np.array([0.7, np.sqrt(1 - 0.7 ** 2)], dtype=np.float32),
    }

    def fake_emb(_db_path: Path, image_path: Path, _key: str):
        return vecs.get(image_path.name), 0.95

    monkeypatch.setattr(face_likeness, "get_or_compute_embedding", fake_emb)

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        r_st = client.get("/api/studio/likeness")
        assert r_st.status_code == 200
        body = r_st.json()
        assert str(im_matched["id"]) in body["scores"]
        assert abs(body["scores"][str(im_matched["id"])]["score"] - 0.7) < 1e-3
        assert str(im_plain["id"]) not in body["scores"]

        r_tr = client.get("/api/train/jobs/tr_alice/likeness")
        assert r_tr.status_code == 200
        assert r_tr.json()["enabled"] is True

        r_404 = client.get("/api/train/jobs/missing_id/likeness")
        assert r_404.status_code == 404
    finally:
        app.dependency_overrides.clear()
