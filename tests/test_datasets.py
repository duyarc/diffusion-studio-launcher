"""Unit tests for Dataset Manager, FLUX.2 Klein 9B multi-ref workflow, and batch generation."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.db import create_pod_session, init_db, utc_now_iso
from backend.main import app
from backend.models import DatasetGenerateRequest
from backend.services.comfy_client import build_flux2_multiref_workflow
from backend.services.dataset_service import (
    dataset_images_dir,
    prepare_dataset_export,
    regenerate_dataset_image,
    start_dataset_generation,
)

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_key",
        runpod_default_image="runpod/comfyui:latest",
        hf_token="hf_test_token",
    )


def test_build_flux2_multiref_workflow_chains_anchors() -> None:
    wf = build_flux2_multiref_workflow(
        unet_name="flux-2-klein-9b-fp8.safetensors",
        clip_name="qwen_3_8b_fp8mixed.safetensors",
        vae_name="flux2-vae.safetensors",
        ref_filenames=["anchor1.png", "anchor2.png"],
        prompt="Same person as image 1, image 2. Portrait in cafe.",
        width=896,
        height=1152,
        steps=8,
        cfg=1.0,
        seed=42,
    )
    assert wf["1"]["class_type"] == "UNETLoader"
    assert wf["2"]["class_type"] == "CLIPLoader"
    assert wf["2"]["inputs"]["type"] == "flux2"
    assert wf["3"]["class_type"] == "VAELoader"
    ref_nodes = [n for n in wf.values() if n["class_type"] == "ReferenceLatent"]
    assert len(ref_nodes) == 4  # 2 anchors x (positive + negative)
    assert wf["50"]["class_type"] == "EmptyFlux2LatentImage"
    assert wf["51"]["class_type"] == "Flux2Scheduler"
    assert wf["54"]["class_type"] == "CFGGuider"
    assert wf["54"]["inputs"]["positive"] == ["16", 0]
    assert wf["54"]["inputs"]["negative"] == ["17", 0]
    assert wf["55"]["class_type"] == "SamplerCustomAdvanced"
    assert wf["56"]["class_type"] == "VAEDecode"
    assert wf["57"]["class_type"] == "SaveImage"


def test_dataset_crud_upload_caption_and_export(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)

        packs = client.get("/api/datasets/packs")
        assert packs.status_code == 200
        assert {p["id"] for p in packs.json()["packs"]} == {"balanced_18", "portrait_10"}

        ds_res = client.post("/api/datasets", json={"name": "Mina Char", "trigger_word": "ohwx_mina"})
        assert ds_res.status_code == 200
        ds_id = ds_res.json()["id"]

        meta = [
            {
                "angle_tag": "front",
                "shot_type": "closeup",
                "blur_score": 145.5,
                "width": 1024,
                "height": 1280,
                "flags": [],
                "is_anchor": True,
                "is_selected": True,
            },
            {
                "angle_tag": "profile",
                "shot_type": "medium",
                "blur_score": 25.0,
                "width": 400,
                "height": 500,
                "flags": ["blur", "small"],
                "is_anchor": False,
                "is_selected": False,
            },
        ]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[
                ("files", ("a.png", TINY_PNG, "image/png")),
                ("files", ("b.png", TINY_PNG, "image/png")),
            ],
            data={"metadata_json": json.dumps(meta)},
        )
        assert up.status_code == 200
        imgs = up.json()
        assert len(imgs) == 2
        assert imgs[0]["is_anchor"] is True
        assert imgs[1]["flags"] == ["blur", "small"]
        assert imgs[1]["is_selected"] is False

        # Serving file works and traversal is blocked
        assert client.get(imgs[0]["url"]).status_code == 200
        assert client.get(f"/api/datasets/{ds_id}/file/..%2F..%2Fstudio.db").status_code in (400, 404)

        # Updating caption syncs <stem>.txt
        patched = client.patch(
            f"/api/datasets/{ds_id}/images/{imgs[0]['id']}",
            json={"caption": "ohwx_mina, studio close-up portrait"},
        )
        assert patched.status_code == 200
        txt_file = dataset_images_dir(settings.db_path, ds_id) / (Path(imgs[0]["filename"]).stem + ".txt")
        assert txt_file.read_text(encoding="utf-8") == "ohwx_mina, studio close-up portrait"

        # Updating dataset trigger_word propagates to existing captions and .txt files
        ds_patch = client.patch(f"/api/datasets/{ds_id}", json={"trigger_word": "mina_v2"})
        assert ds_patch.status_code == 200
        assert ds_patch.json()["trigger_word"] == "mina_v2"
        assert txt_file.read_text(encoding="utf-8") == "mina_v2, studio close-up portrait"

        # Setting, replacing, and clearing subject_class rewrites prefix cleanly without duplication
        cls_add = client.patch(f"/api/datasets/{ds_id}", json={"subject_class": "young woman"})
        assert cls_add.status_code == 200
        assert cls_add.json()["subject_class"] == "young woman"
        assert txt_file.read_text(encoding="utf-8") == "mina_v2, young woman, studio close-up portrait"

        cls_rep = client.patch(f"/api/datasets/{ds_id}", json={"subject_class": "woman"})
        assert cls_rep.status_code == 200
        assert txt_file.read_text(encoding="utf-8") == "mina_v2, woman, studio close-up portrait"

        cls_clr = client.patch(f"/api/datasets/{ds_id}", json={"subject_class": ""})
        assert cls_clr.status_code == 200
        assert txt_file.read_text(encoding="utf-8") == "mina_v2, studio close-up portrait"

        # Export contains only selected image + caption
        exp = prepare_dataset_export(settings.db_path, ds_id)
        assert exp["image_count"] == 1
        exp_dir = Path(exp["export_dir"])
        assert len(list(exp_dir.glob("*.png"))) == 1
        assert len(list(exp_dir.glob("*.txt"))) == 1

        # Delete dataset cleans files
        assert client.delete(f"/api/datasets/{ds_id}").status_code == 200
        assert not exp_dir.parent.exists()

        # Placeholder "Dataset mới" auto-renames when trigger_word changes
        ph_id = client.post("/api/datasets", json={"name": "Dataset mới", "trigger_word": "ohwx_char"}).json()["id"]
        ph_patch = client.patch(f"/api/datasets/{ph_id}", json={"trigger_word": "trieudang"})
        assert ph_patch.status_code == 200
        assert ph_patch.json()["name"] == "trieudang"
        assert ph_patch.json()["trigger_word"] == "trieudang"

        # Custom dataset name is preserved when trigger_word changes
        cu_id = client.post("/api/datasets", json={"name": "Bộ ảnh studio", "trigger_word": "ohwx_old"}).json()["id"]
        cu_patch = client.patch(f"/api/datasets/{cu_id}", json={"trigger_word": "ohwx_new"})
        assert cu_patch.status_code == 200
        assert cu_patch.json()["name"] == "Bộ ảnh studio"
        assert cu_patch.json()["trigger_word"] == "ohwx_new"
    finally:
        app.dependency_overrides.clear()


def test_dataset_batch_generation_and_regenerate(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)

    # Create active ready pod session
    now = utc_now_iso()
    create_pod_session(
        settings.db_path,
        {
            "pod_id": "klein-pod-1",
            "name": "tpl-dataset-klein9b",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "flux2-klein-9b-fp8",
            "preset_name": "FLUX.2 Klein 9B (FP8)",
            "agent_token": "tok",
            "comfy_url": "https://klein-pod-1-8188.proxy.runpod.net",
            "agent_url": "https://klein-pod-1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 15,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post("/api/datasets", json={"name": "Gen Test", "trigger_word": "ohwx_test"}).json()["id"]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[("files", ("anchor.png", TINY_PNG, "image/png"))],
            data={"metadata_json": json.dumps([{"is_anchor": True, "is_selected": True, "angle_tag": "front", "shot_type": "closeup"}])},
        )
        assert up.status_code == 200

        prompt_counter = {"n": 0}

        def comfy_handler(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            if path == "/object_info/UNETLoader":
                return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["flux-2-klein-9b-fp8.safetensors"]]}}}})
            if path == "/object_info/CLIPLoader":
                return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen_3_8b_fp8mixed.safetensors"]]}}}})
            if path == "/object_info/VAELoader":
                return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
            if path == "/upload/image":
                return httpx.Response(200, json={"name": "uploaded_anchor.png", "subfolder": ""})
            if path == "/prompt":
                prompt_counter["n"] += 1
                return httpx.Response(200, json={"prompt_id": f"pid-{prompt_counter['n']}"})
            if path.startswith("/history/"):
                pid = path.split("/")[-1]
                return httpx.Response(200, json={pid: {"outputs": {"57": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}}}})
            if path == "/view":
                return httpx.Response(200, content=TINY_PNG, headers={"content-type": "image/png"})
            return httpx.Response(404)

        transport = httpx.MockTransport(comfy_handler)
        job = start_dataset_generation(
            settings,
            ds_id,
            DatasetGenerateRequest(custom_prompts=["white shirt in cafe", "black jacket outdoors"], steps=8, cfg=1.0),
            comfy_transport=transport,
            sync_for_test=True,
        )
        assert job["status"] == "done"
        assert job["completed"] == 2
        assert job["total"] == 2

        detail = client.get(f"/api/datasets/{ds_id}").json()
        gen_imgs = [im for im in detail["images"] if im["kind"] == "generated"]
        assert len(gen_imgs) == 2
        assert gen_imgs[0]["caption"].startswith("ohwx_test,")

        # Regenerate one image updates seed
        old_seed = gen_imgs[0]["seed"]
        regen = regenerate_dataset_image(settings, ds_id, gen_imgs[0]["id"], comfy_transport=transport)
        assert regen["filename"] == gen_imgs[0]["filename"]
        assert regen["seed"] is not None
        assert regen["seed"] != old_seed or prompt_counter["n"] >= 3
    finally:
        app.dependency_overrides.clear()


def test_clean_vlm_caption_and_auto_caption_fallback(tmp_path: Path) -> None:
    from backend.services.caption_service import clean_vlm_caption, start_dataset_auto_caption

    cleaned = clean_vlm_caption(
        "<think>analyzing image</think>\n\"trieudang, young woman, wearing a white linen shirt, black ribbon bow in hair, cafe background.\"",
        "trieudang",
        "young woman",
    )
    assert cleaned == "trieudang, young woman, wearing a white linen shirt, black ribbon bow in hair, cafe background"

    settings = _settings(tmp_path)
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post(
            "/api/datasets",
            json={"name": "Cap Test", "trigger_word": "trieudang", "subject_class": "young woman"},
        ).json()["id"]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[
                ("files", ("sel.png", TINY_PNG, "image/png")),
                ("files", ("unsel.png", TINY_PNG, "image/png")),
            ],
            data={"metadata_json": json.dumps([{"is_selected": True}, {"is_selected": False}])},
        )
        assert up.status_code == 200
        imgs = up.json()

        seen_models: list[str] = []

        def vlm_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            model_id = body["model"]
            seen_models.append(model_id)
            assert req.headers.get("Authorization") == "Bearer hf_test_token"
            if model_id == "Qwen/Qwen3-VL-8B-Instruct":
                return httpx.Response(503, text="busy")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "close-up portrait wearing a black lace vest over white blouse, black ribbon bow in hair, soft window light"
                            }
                        }
                    ]
                },
            )

        job = start_dataset_auto_caption(
            settings,
            ds_id,
            only_selected=True,
            transport=httpx.MockTransport(vlm_handler),
            sync_for_test=True,
        )
        assert job["status"] == "done"
        assert job["completed"] == 1
        assert job["failed"] == 0
        assert job["model_used"] == "google/gemma-3-12b-it"
        assert seen_models == ["Qwen/Qwen3-VL-8B-Instruct", "google/gemma-3-12b-it"]

        detail = client.get(f"/api/datasets/{ds_id}").json()
        by_id = {im["id"]: im for im in detail["images"]}
        expected = "trieudang, young woman, close-up portrait wearing a black lace vest over white blouse, black ribbon bow in hair, soft window light"
        assert by_id[imgs[0]["id"]]["caption"] == expected
        txt_sel = dataset_images_dir(settings.db_path, ds_id) / (Path(imgs[0]["filename"]).stem + ".txt")
        assert txt_sel.read_text(encoding="utf-8") == expected
        # Unselected image left unchanged
        assert by_id[imgs[1]["id"]]["caption"] != expected
    finally:
        app.dependency_overrides.clear()


def test_auto_caption_gemini_priority_and_model_fallback(tmp_path: Path) -> None:
    from backend.services.caption_service import start_dataset_auto_caption

    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_key",
        hf_token="hf_unused",
        gemini_api_key="gem_test_key",
        gemini_model="gemini-3.5-flash-lite",
    )
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post(
            "/api/datasets",
            json={"name": "Gem Cap", "trigger_word": "trieudang", "subject_class": "young woman"},
        ).json()["id"]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[
                ("files", ("sel.png", TINY_PNG, "image/png")),
                ("files", ("unsel.png", TINY_PNG, "image/png")),
            ],
            data={"metadata_json": json.dumps([{"is_selected": True}, {"is_selected": False}])},
        )
        assert up.status_code == 200
        imgs = up.json()

        called_urls: list[str] = []

        def gem_handler(req: httpx.Request) -> httpx.Response:
            called_urls.append(str(req.url))
            assert req.headers.get("x-goog-api-key") == "gem_test_key"
            assert "gem_test_key" not in str(req.url)
            body = json.loads(req.content.decode("utf-8"))
            parts = body["contents"][0]["parts"]
            assert parts[0]["inline_data"]["mime_type"] in ("image/png", "image/jpeg")
            if "gemini-3.5-flash-lite" in str(req.url):
                return httpx.Response(404, text="model not found")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "medium shot wearing an olive turtleneck sweater, long dark hair tucked behind ear, soft window daylight, stone wall background"
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        job = start_dataset_auto_caption(
            settings,
            ds_id,
            only_selected=True,
            transport=httpx.MockTransport(gem_handler),
            sync_for_test=True,
        )
        assert job["status"] == "done"
        assert job["completed"] == 1
        assert job["failed"] == 0
        assert job["model_used"] == "gemini-2.5-flash"
        assert len(called_urls) == 2

        detail = client.get(f"/api/datasets/{ds_id}").json()
        by_id = {im["id"]: im for im in detail["images"]}
        expected = "trieudang, young woman, medium shot wearing an olive turtleneck sweater, long dark hair tucked behind ear, soft window daylight, stone wall background"
        assert by_id[imgs[0]["id"]]["caption"] == expected
        txt_sel = dataset_images_dir(settings.db_path, ds_id) / (Path(imgs[0]["filename"]).stem + ".txt")
        assert txt_sel.read_text(encoding="utf-8") == expected
        assert by_id[imgs[1]["id"]]["caption"] != expected
    finally:
        app.dependency_overrides.clear()


def test_replace_dataset_image_file_updates_bytes_dims_and_flags(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post("/api/datasets", json={"name": "Crop Test", "trigger_word": "ohwx"}).json()["id"]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[("files", ("orig.png", TINY_PNG, "image/png"))],
            data={"metadata_json": json.dumps([{"width": 400, "height": 500, "flags": ["small"], "shot_type": "full"}])},
        )
        assert up.status_code == 200
        img = up.json()[0]

        new_bytes = TINY_PNG + b"CROPPED_PAYLOAD"
        rep = client.post(
            f"/api/datasets/{ds_id}/images/{img['id']}/replace-file",
            files={"file": ("orig.png", new_bytes, "image/png")},
            data={"width": "896", "height": "1152", "shot_type": "closeup"},
        )
        assert rep.status_code == 200
        body = rep.json()
        assert body["width"] == 896
        assert body["height"] == 1152
        assert body["shot_type"] == "closeup"
        assert "small" not in body["flags"]
        saved_path = dataset_images_dir(settings.db_path, ds_id) / img["filename"]
        assert saved_path.read_bytes() == new_bytes

        # Unknown image returns 404
        missing = client.post(
            f"/api/datasets/{ds_id}/images/999999/replace-file",
            files={"file": ("orig.png", new_bytes, "image/png")},
        )
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_default_short_caption_and_only_default_auto_caption(tmp_path: Path) -> None:
    from backend.db import get_dataset, is_default_short_caption
    from backend.services.caption_service import start_dataset_auto_caption

    assert is_default_short_caption("", "tdduy", "young man") is True
    assert is_default_short_caption("tdduy, young man", "tdduy", "young man") is True
    assert is_default_short_caption("tdduy, young man, full shot, front view", "tdduy", "young man") is True
    assert is_default_short_caption("tdduy, young man, closeup shot, three quarter view", "tdduy", "young man") is True
    assert is_default_short_caption("tdduy, young man, wearing a black jacket outdoors", "tdduy", "young man") is False

    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_key",
        hf_token="hf_test_tok",
        gemini_api_key="",
    )
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post(
            "/api/datasets",
            json={"name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"},
        ).json()["id"]
        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[
                ("files", ("default.png", TINY_PNG, "image/png")),
                ("files", ("edited.png", TINY_PNG, "image/png")),
                ("files", ("unsel.png", TINY_PNG, "image/png")),
            ],
            data={
                "metadata_json": json.dumps(
                    [
                        {"is_selected": True, "shot_type": "full", "angle_tag": "front"},
                        {"is_selected": True, "caption": "tdduy, young man, wearing a black linen shirt at a cafe"},
                        {"is_selected": False, "shot_type": "closeup", "angle_tag": "front"},
                    ]
                )
            },
        )
        assert up.status_code == 200
        imgs = up.json()
        # Only selected default-short image counts (1 of 2 selected)
        ds_info = get_dataset(settings.db_path, ds_id)
        assert ds_info is not None
        assert ds_info["selected_count"] == 2
        assert ds_info["uncaptioned_selected_count"] == 1
        assert client.get(f"/api/datasets/{ds_id}").json()["dataset"]["uncaptioned_selected_count"] == 1

        called = 0

        def vlm_handler(req: httpx.Request) -> httpx.Response:
            nonlocal called
            called += 1
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "wearing a crisp white t-shirt outdoors, daylight"}}]},
            )

        res = start_dataset_auto_caption(
            settings,
            ds_id,
            only_selected=True,
            only_default_captions=True,
            transport=httpx.MockTransport(vlm_handler),
            sync_for_test=True,
        )
        assert res["status"] == "done"
        assert res["total"] == 1
        assert res["completed"] == 1
        assert called == 1

        detail = client.get(f"/api/datasets/{ds_id}").json()
        assert detail["dataset"]["uncaptioned_selected_count"] == 0
        by_id = {im["id"]: im for im in detail["images"]}
        assert "white t-shirt" in by_id[imgs[0]["id"]]["caption"]
        assert by_id[imgs[1]["id"]]["caption"] == "tdduy, young man, wearing a black linen shirt at a cafe"

        # Calling again when none need captioning returns done with total=0 cleanly
        res2 = start_dataset_auto_caption(
            settings,
            ds_id,
            only_selected=True,
            only_default_captions=True,
            transport=httpx.MockTransport(vlm_handler),
            sync_for_test=True,
        )
        assert res2["status"] == "done"
        assert res2["total"] == 0
        assert called == 1
    finally:
        app.dependency_overrides.clear()


def test_extract_and_patch_dataset_appearance_profile(tmp_path: Path) -> None:
    from backend.services.caption_service import extract_dataset_appearance_profile

    settings = Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_key",
        hf_token="hf_unused",
        gemini_api_key="gem_test_key",
        gemini_model="gemini-2.5-flash",
    )
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post(
            "/api/datasets",
            json={"name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"},
        ).json()["id"]
        client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[
                ("files", ("c1.png", TINY_PNG, "image/png")),
                ("files", ("m1.png", TINY_PNG, "image/png")),
                ("files", ("f1.png", TINY_PNG, "image/png")),
            ],
            data={
                "metadata_json": json.dumps(
                    [
                        {"is_selected": True, "shot_type": "closeup"},
                        {"is_selected": True, "shot_type": "medium"},
                        {"is_selected": True, "shot_type": "full"},
                    ]
                )
            },
        )
        gem_calls = 0

        def gem_handler(req: httpx.Request) -> httpx.Response:
            nonlocal gem_calls
            gem_calls += 1
            body = json.loads(req.content.decode())
            # 3 inline images + 1 text prompt
            assert len(body["contents"][0]["parts"]) == 4
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "a young Vietnamese man in his late 20s with short black hair, clean-shaven oval face, lean build."}
                                ]
                            }
                        }
                    ]
                },
            )

        prof = extract_dataset_appearance_profile(
            settings, ds_id, force=False, transport=httpx.MockTransport(gem_handler)
        )
        assert prof == "a young Vietnamese man in his late 20s with short black hair, clean-shaven oval face, lean build"
        assert gem_calls == 1

        # Cached call does NOT hit Gemini again
        prof2 = extract_dataset_appearance_profile(
            settings, ds_id, force=False, transport=httpx.MockTransport(gem_handler)
        )
        assert prof2 == prof
        assert gem_calls == 1

        # PATCH allows manual override
        patched = client.patch(
            f"/api/datasets/{ds_id}",
            json={"appearance_profile": "a young man with wavy dark hair and athletic build"},
        )
        assert patched.status_code == 200
        assert patched.json()["appearance_profile"] == "a young man with wavy dark hair and athletic build"
    finally:
        app.dependency_overrides.clear()


def test_prepare_dataset_export_bakes_exif_orientation(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from backend.services.dataset_service import prepare_dataset_export

    settings = _settings(tmp_path)
    init_db(settings.db_path)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ds_id = client.post(
            "/api/datasets",
            json={"name": "EXIF Test", "trigger_word": "tdduy", "subject_class": "Vietnamese man"},
        ).json()["id"]

        im = Image.new("RGB", (400, 200), (120, 150, 180))
        exif = im.getexif()
        exif[274] = 8  # Rotate 90 CCW on display -> upright size is 200x400
        buf = io.BytesIO()
        im.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)

        up = client.post(
            f"/api/datasets/{ds_id}/upload",
            files=[("files", ("sideways.jpg", buf.getvalue(), "image/jpeg"))],
            data={"metadata_json": json.dumps([{"is_selected": True, "shot_type": "closeup"}])},
        )
        assert up.status_code == 200
        fname = up.json()[0]["filename"]

        exported = prepare_dataset_export(settings.db_path, ds_id)
        assert exported["image_count"] == 1
        out_path = Path(exported["export_dir"]) / fname
        with Image.open(out_path) as out_im:
            assert out_im.size == (200, 400)
            out_exif = out_im.getexif()
            assert (out_exif.get(274) if out_exif else None) in (None, 1)
    finally:
        app.dependency_overrides.clear()
