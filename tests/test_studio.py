"""Tests for Chặng 4: Studio (MOSS-Image T2I + FLUX.2 Klein 9B Edit + Gallery)."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.db import create_lora, create_pod_session, init_db, utc_now_iso
from backend.main import app
from backend.models import StudioGenerateRequest, StudioLoraSpec
from backend.services.comfy_client import (
    build_flux2_edit_workflow,
    build_moss_t2i_workflow,
)
from backend.services.studio_service import (
    list_all_studio_images,
    remove_studio_image,
    start_studio_generation,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "studio.db",
        runpod_api_key="rp_test",
        hf_token="hf_test",
        hf_private_repo="user/diffusion-studio",
        civitai_api_key="civ_test",
    )


def test_build_moss_t2i_workflow_with_loras() -> None:
    wf = build_moss_t2i_workflow(
        unet_name="snofsMossV1_1a_SFT_int8_convrot.safetensors",
        clip_name="qwen3.5_9b_w4a8_gptq.safetensors",
        vae_name="flux2-vae.safetensors",
        prompt="trieudang, sunlit cafe portrait",
        negative_prompt="blurry",
        loras=[
            {"filename": "trieudang_moss_step1000.safetensors", "strength": 0.9},
            {"filename": "detail_fix.safetensors", "strength": 0.4},
            {"filename": "ignored.safetensors", "strength": 0.0},
        ],
        width=896,
        height=1152,
        steps=25,
        cfg=2.5,
        seed=42,
    )
    assert wf["1"]["class_type"] == "UNETLoader"
    assert wf["2"]["inputs"]["type"] == "moss_image"
    assert wf["10"]["class_type"] == "LoraLoaderModelOnly"
    assert wf["10"]["inputs"]["model"] == ["1", 0]
    assert wf["10"]["inputs"]["strength_model"] == 0.9
    assert wf["11"]["class_type"] == "LoraLoaderModelOnly"
    assert wf["11"]["inputs"]["model"] == ["10", 0]
    assert "12" not in wf
    assert wf["7"]["inputs"]["model"] == ["11", 0]
    assert wf["7"]["inputs"]["sampler_name"] == "er_sde"
    assert wf["7"]["inputs"]["scheduler"] == "simple"
    assert wf["7"]["inputs"]["seed"] == 42
    assert wf["9"]["inputs"]["filename_prefix"] == "studio_gen"


def test_build_moss_t2i_workflow_with_bypass_and_slg() -> None:
    wf = build_moss_t2i_workflow(
        unet_name="snofsMossV1_1a_SFT_int8_convrot.safetensors",
        clip_name="qwen3.5_9b_w4a8_gptq.safetensors",
        vae_name="flux2-vae.safetensors",
        prompt="trieudang, close-up portrait",
        loras=[{"filename": "trieudang_v4.safetensors", "strength": 0.9}],
        steps=30,
        cfg=4.0,
        seed=7,
        use_lora_bypass=True,
        use_slg=True,
        sampler_name="res_multistep",
    )
    assert wf["10"]["class_type"] == "LoraLoaderBypassModelOnly"
    assert wf["19"]["class_type"] == "SkipLayerGuidanceDiTSimple"
    assert wf["19"]["inputs"]["model"] == ["10", 0]
    assert wf["19"]["inputs"]["single_layers"] == "22"
    assert wf["19"]["inputs"]["start_percent"] == 0.0
    assert wf["19"]["inputs"]["end_percent"] == 0.5
    assert wf["7"]["inputs"]["model"] == ["19", 0]
    assert wf["7"]["inputs"]["sampler_name"] == "res_multistep"


def test_build_flux2_edit_workflow_unmasked_and_masked() -> None:
    wf_plain = build_flux2_edit_workflow(
        unet_name="flux-2-klein-9b-fp8.safetensors",
        clip_name="qwen_3_8b_fp8mixed.safetensors",
        vae_name="flux2-vae.safetensors",
        source_filename="src.png",
        prompt="change shirt to crisp white linen",
    )
    assert wf_plain["57"]["inputs"]["filename_prefix"] == "studio_edit"
    assert wf_plain["57"]["inputs"]["images"] == ["56", 0]
    assert "60" not in wf_plain

    wf_masked = build_flux2_edit_workflow(
        unet_name="flux-2-klein-9b-fp8.safetensors",
        clip_name="qwen_3_8b_fp8mixed.safetensors",
        vae_name="flux2-vae.safetensors",
        source_filename="src.png",
        mask_filename="mask.png",
        prompt="change shirt to crisp white linen",
    )
    assert wf_masked["60"]["class_type"] == "LoadImageMask"
    assert wf_masked["60"]["inputs"]["channel"] == "alpha"
    assert wf_masked["61"]["class_type"] == "ImageCompositeMasked"
    assert wf_masked["61"]["inputs"]["destination"] == ["10", 0]
    assert wf_masked["61"]["inputs"]["source"] == ["56", 0]
    assert wf_masked["57"]["inputs"]["images"] == ["61", 0]


def test_studio_create_auto_hotload_and_gallery_crud(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)

    lora = create_lora(
        s.db_path,
        {
            "name": "trieudang_moss (step 1000)",
            "base_model": "MOSS Image",
            "source": "hf_private",
            "hf_repo_id": "user/diffusion-studio",
            "hf_filename": "loras/trieudang_moss_step1000.safetensors",
            "filename": "trieudang_moss_step1000.safetensors",
            "trigger_words": ["trieudang"],
            "mirrored_hf_path": "loras/trieudang_moss_step1000.safetensors",
        },
    )

    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_st_1",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_st",
            "comfy_url": "https://pod_st_1-8188.proxy.runpod.net",
            "agent_url": "https://pod_st_1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    hotload_seen: list[str] = []
    def agent_handler(req: httpx.Request) -> httpx.Response:
        hotload_seen.append(f"{req.method} {req.url.path}")
        if req.method == "POST" and req.url.path == "/sync":
            return httpx.Response(200, json={"job_id": "sync_1", "status": "running"})
        if req.method == "GET" and req.url.path == "/jobs/sync_1":
            return httpx.Response(200, json={"job_id": "sync_1", "status": "done"})
        return httpx.Response(404)

    png_bytes = b"\x89PNG\r\n\x1a\nstudio-gen"
    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofsMossV1_1a_SFT_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b_w4a8_gptq.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}}})
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p_st_1"})
        if req.url.path == "/history/p_st_1":
            return httpx.Response(200, json={"p_st_1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=png_bytes, headers={"content-type": "image/png"})
        return httpx.Response(404)

    job = start_studio_generation(
        s,
        StudioGenerateRequest(
            mode="create",
            preset_id="moss-image-sft-int8",
            prompt="trieudang, golden hour street portrait",
            loras=[StudioLoraSpec(id=lora["id"], strength=0.9)],
            aspect_ratio="3:4",
            count=1,
            seed=123,
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        agent_transport=httpx.MockTransport(agent_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert job["completed"] == 1
    assert any(c.startswith("POST /sync") for c in hotload_seen)

    imgs = list_all_studio_images(s, q="golden hour", lora="trieudang_moss")
    assert len(imgs) == 1
    assert imgs[0]["url"].startswith("/api/studio/file/")
    assert imgs[0]["width"] == 896 and imgs[0]["height"] == 1152

    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        assert client.get("/api/studio/images").status_code == 200
        assert client.get(imgs[0]["url"]).content == png_bytes
        assert client.delete(f"/api/studio/images/{imgs[0]['id']}").status_code == 200
        assert list_all_studio_images(s) == []
    finally:
        app.dependency_overrides.clear()


def test_studio_edit_with_source_and_mask(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_k9_1",
            "name": "tpl-dataset-klein9b",
            "gpu_id": "NVIDIA RTX A5000",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.27,
            "preset_id": "flux2-klein-9b-fp8",
            "preset_name": "FLUX.2 Klein 9B (FP8)",
            "agent_token": "tok_k9",
            "comfy_url": "https://pod_k9_1-8188.proxy.runpod.net",
            "agent_url": "https://pod_k9_1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 5,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    uploads: list[str] = []
    submitted_wf: dict[str, object] = {}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["flux-2-klein-9b-fp8.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen_3_8b_fp8mixed.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/upload/image":
            uploads.append(f"up_{len(uploads) + 1}.png")
            return httpx.Response(200, json={"name": uploads[-1], "subfolder": ""})
        if req.url.path == "/prompt":
            import json
            submitted_wf.update(json.loads(req.content.decode())["prompt"])
            return httpx.Response(200, json={"prompt_id": "p_edit_1"})
        if req.url.path == "/history/p_edit_1":
            return httpx.Response(200, json={"p_edit_1": {"status": {"status_str": "success"}, "outputs": {"57": {"images": [{"filename": "edited.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nedited", headers={"content-type": "image/png"})
        return httpx.Response(404)

    fake_b64 = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nraw").decode("ascii")
    job = start_studio_generation(
        s,
        StudioGenerateRequest(
            mode="edit",
            preset_id="flux2-klein-9b-fp8",
            prompt="change shirt to white linen",
            source_image_b64=fake_b64,
            mask_image_b64=fake_b64,
            count=1,
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert len(uploads) == 2  # source + mask
    assert "60" in submitted_wf and "61" in submitted_wf
    assert submitted_wf["57"]["inputs"]["images"] == ["61", 0]  # type: ignore[index]

    imgs = list_all_studio_images(s, mode="edit")
    assert len(imgs) == 1
    assert remove_studio_image(s, imgs[0]["id"]) is True


def test_studio_hires_preserves_loras_and_creates_new_image(tmp_path: Path) -> None:
    import json
    from backend.db import create_studio_image
    from backend.models import StudioHiresRequest
    from backend.services.studio_service import start_studio_hires, studio_images_dir

    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_moss_hr",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX PRO 4000 Blackwell",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.57,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_hr",
            "comfy_url": "https://pod_moss_hr-8188.proxy.runpod.net",
            "agent_url": "https://pod_moss_hr-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    img_dir = studio_images_dir(s.db_path)
    orig_bytes = b"\x89PNG\r\n\x1a\norig"
    (img_dir / "orig.png").write_bytes(orig_bytes)
    orig_row = create_studio_image(
        s.db_path,
        {
            "filename": "orig.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "prompt": "trieudang, young woman portrait",
            "negative_prompt": "blurry",
            "loras": [{"id": None, "name": "trieudang_moss (step 1260)", "filename": "trieudang_moss_step1260.safetensors", "strength": 1.2}],
            "width": 896,
            "height": 1152,
            "steps": 30,
            "cfg": 4.0,
            "seed": 12345,
        },
    )

    submitted_wf: dict[str, object] = {}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofs_moss_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["trieudang_moss_step1260.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderBypassModelOnly":
            return httpx.Response(200, json={"LoraLoaderBypassModelOnly": {}})
        if req.url.path == "/object_info/SkipLayerGuidanceDiTSimple":
            return httpx.Response(200, json={"SkipLayerGuidanceDiTSimple": {}})
        if req.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "up_hr.png", "subfolder": ""})
        if req.url.path == "/prompt":
            submitted_wf.update(json.loads(req.content.decode())["prompt"])
            return httpx.Response(200, json={"prompt_id": "p_hr_1"})
        if req.url.path == "/history/p_hr_1":
            return httpx.Response(200, json={"p_hr_1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "hr.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nhires", headers={"content-type": "image/png"})
        return httpx.Response(404)

    job = start_studio_hires(
        s,
        orig_row["id"],
        StudioHiresRequest(scale=1.5, denoise=0.30, pod_id="pod_moss_hr"),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert submitted_wf["20"]["class_type"] == "LoadImage"  # type: ignore[index]
    assert submitted_wf["21"]["class_type"] == "ImageScale"  # type: ignore[index]
    assert submitted_wf["21"]["inputs"]["width"] == 1344  # type: ignore[index]
    assert submitted_wf["21"]["inputs"]["height"] == 1728  # type: ignore[index]
    assert submitted_wf["21"]["inputs"]["upscale_method"] == "lanczos"  # type: ignore[index]
    assert submitted_wf["22"]["class_type"] == "VAEEncode"  # type: ignore[index]
    assert submitted_wf["10"]["class_type"] == "LoraLoaderBypassModelOnly"  # type: ignore[index]
    assert submitted_wf["10"]["inputs"]["lora_name"] == "trieudang_moss_step1260.safetensors"  # type: ignore[index]
    assert submitted_wf["10"]["inputs"]["strength_model"] == 1.2  # type: ignore[index]
    assert submitted_wf["7"]["inputs"]["denoise"] == 0.30  # type: ignore[index]

    all_imgs = list_all_studio_images(s)
    assert len(all_imgs) == 2
    hr_img = next(x for x in all_imgs if x["id"] != orig_row["id"])
    assert hr_img["filename"].startswith("hires_")
    assert hr_img["width"] == 1344 and hr_img["height"] == 1728
    assert hr_img["source_image_id"] == orig_row["id"]
    assert hr_img["loras"][0]["strength"] == 1.2

    # Double-upscale of >= 2.2 MP image is rejected with HTTP 400
    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        r_dup = client.post(f"/api/studio/images/{hr_img['id']}/hires", json={"scale": 1.5, "denoise": 0.30})
        assert r_dup.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_two_char_helpers_and_pipeline_and_pro4500_default(tmp_path: Path, monkeypatch) -> None:
    import io
    import json
    from PIL import Image
    from backend.db import create_dataset, create_lora, get_pod_template
    from backend.models import StudioFaceRedrawRequest, FaceRedrawTarget, StudioLoraSpec
    import backend.services.studio_service as ss

    s = _settings(tmp_path)
    init_db(s.db_path)

    tpl = get_pod_template(s.db_path, "tpl-studio-moss")
    assert tpl is not None
    assert tpl["gpu_id"] == "NVIDIA RTX PRO 4500 Blackwell"
    assert tpl["cloud"] == "SECURE"
    assert float(tpl["max_fallback_price_usd"]) == 0.75

    # Helper tests: rewrite, crop, composite
    profiles = [
        {"dataset_id": "duy-1", "trigger_word": "tdduy", "subject_class": "young man", "appearance_profile": "a young Asian man with short black hair, lean build"},
        {"dataset_id": "td-1", "trigger_word": "trieudang", "subject_class": "young woman", "appearance_profile": "a young Asian woman with long dark brown hair, slender build"},
    ]
    rewritten = ss._rewrite_pass1_two_char_prompt("a young man tdduy and a beautiful young woman trieudang at a cafe", profiles)
    assert "tdduy" not in rewritten and "trieudang" not in rewritten
    assert "short black hair" in rewritten and "long dark brown hair" in rewritten
    assert rewritten.startswith("A young Asian man")
    assert "a a " not in rewritten.lower()
    assert "A beautiful Young" not in rewritten
    assert "a beautiful young Asian woman" in rewritten

    base_im = Image.new("RGB", (1152, 896), (120, 130, 140))
    crop, box = ss._crop_face_region(base_im, [200, 150, 360, 330], target_size=768)
    assert crop.size == (768, 768)
    redrawn = Image.new("RGB", (768, 768), (220, 100, 100))
    comp = ss._composite_face_crop(base_im, redrawn, box)
    assert comp.size == (1152, 896)
    # Center of face region changed, far corner untouched
    assert comp.getpixel((280, 220)) != (120, 130, 140)
    assert comp.getpixel((1140, 880)) == (120, 130, 140)

    # Close faces: neighbor face core pixels MUST stay untouched
    neighbor_bbox = [350.0, 155.0, 490.0, 335.0]
    tight_crop, tight_box = ss._crop_face_region(
        base_im, [200, 150, 360, 330], target_size=768, other_bboxes=[neighbor_bbox]
    )
    assert (tight_box[2] - tight_box[0]) < (box[2] - box[0])
    comp_guarded = ss._composite_face_crop(
        base_im,
        redrawn,
        tight_box,
        face_bbox=[200.0, 150.0, 360.0, 330.0],
        exclude_bboxes=[neighbor_bbox],
    )
    # Target face center updated, neighbor face core completely protected
    assert comp_guarded.getpixel((260, 230)) != (120, 130, 140)
    assert comp_guarded.getpixel((420, 245)) == (120, 130, 140)
    assert comp_guarded.getpixel((460, 200)) == (120, 130, 140)

    # Full 1.B generation pipeline: Pass 1 (0 LoRA) -> Pass 2 (2 single-LoRA redraws)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_2c",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX PRO 4500 Blackwell",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.72,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_2c",
            "comfy_url": "https://pod_2c-8188.proxy.runpod.net",
            "agent_url": "https://pod_2c-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_dataset(s.db_path, {"id": "duy-1", "name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"})
    create_dataset(s.db_path, {"id": "td-1", "name": "TD", "trigger_word": "trieudang", "subject_class": "young woman"})
    from backend.db import update_dataset
    update_dataset(s.db_path, "duy-1", appearance_profile="a young Vietnamese man with short black hair")
    update_dataset(s.db_path, "td-1", appearance_profile="a young Vietnamese woman with long dark hair")

    l1 = create_lora(s.db_path, {"name": "tdduy (step 1472)", "base_model": "MOSS Image", "source": "hf_private", "filename": "tdduy_step1472.safetensors", "trigger_words": ["tdduy"]})
    l2 = create_lora(s.db_path, {"name": "trieudang_moss (step 1260)", "base_model": "MOSS Image", "source": "hf_private", "filename": "trieudang_moss_step1260.safetensors", "trigger_words": ["trieudang"]})

    buf = io.BytesIO()
    base_im.save(buf, format="PNG")
    png_sample = buf.getvalue()

    submitted_wfs: list[dict[str, object]] = []
    call_n = {"n": 0}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofs_moss_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["tdduy_step1472.safetensors", "trieudang_moss_step1260.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderBypassModelOnly":
            return httpx.Response(200, json={"LoraLoaderBypassModelOnly": {}})
        if req.url.path == "/object_info/SkipLayerGuidanceDiTSimple":
            return httpx.Response(200, json={"SkipLayerGuidanceDiTSimple": {}})
        if req.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "up_face.png", "subfolder": ""})
        if req.url.path == "/prompt":
            call_n["n"] += 1
            submitted_wfs.append(json.loads(req.content.decode())["prompt"])
            return httpx.Response(200, json={"prompt_id": f"p_{call_n['n']}"})
        if req.url.path.startswith("/history/p_"):
            pid = req.url.path.split("/")[-1]
            return httpx.Response(200, json={pid: {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=png_sample, headers={"content-type": "image/png"})
        return httpx.Response(404)

    monkeypatch.setattr(
        ss,
        "detect_faces_in_image",
        lambda db_path, img_path, max_faces=6: {
            "width": 1152,
            "height": 896,
            "faces": [
                {"index": 0, "bbox": [180.0, 140.0, 340.0, 320.0], "norm_bbox": [0.15, 0.15, 0.3, 0.35], "score": 0.92},
                {"index": 1, "bbox": [700.0, 150.0, 860.0, 330.0], "norm_bbox": [0.6, 0.16, 0.75, 0.36], "score": 0.91},
            ],
        },
    )
    monkeypatch.setattr(ss, "match_faces_to_datasets", lambda db_path, img_path, faces, ds_ids: [0, 1])

    job = start_studio_generation(
        s,
        StudioGenerateRequest(
            mode="create",
            preset_id="moss-image-sft-int8",
            prompt="tdduy and trieudang having coffee together",
            loras=[
                StudioLoraSpec(id=l1["id"], name=l1["name"], filename=l1["filename"], strength=1.15),
                StudioLoraSpec(id=l2["id"], name=l2["name"], filename=l2["filename"], strength=1.2),
            ],
            two_character_mode=True,
            aspect_ratio="4:3",
            count=1,
            steps=30,
            cfg=4.0,
            seed=777,
            pod_id="pod_2c",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert len(submitted_wfs) == 3
    # Pass 1: NO LoRA loaded, rewritten appearance prompt
    assert "10" not in submitted_wfs[0]
    p1_text = submitted_wfs[0]["4"]["inputs"]["text"]  # type: ignore[index]
    assert "tdduy" not in p1_text and "short black hair" in p1_text and "long dark hair" in p1_text
    # Pass 2a & 2b: strictly 1 LoRA per face at 768x768, anti-plastic denoise 0.58 & CFG <= 2.8
    assert submitted_wfs[1]["10"]["inputs"]["lora_name"] == "tdduy_step1472.safetensors"  # type: ignore[index]
    assert "11" not in submitted_wfs[1]
    assert submitted_wfs[1]["21"]["inputs"]["width"] == 768  # type: ignore[index]
    assert submitted_wfs[1]["7"]["inputs"]["denoise"] == 0.58  # type: ignore[index]
    assert submitted_wfs[1]["7"]["inputs"]["cfg"] <= 2.8  # type: ignore[index]
    assert "plastic skin" in submitted_wfs[1]["5"]["inputs"]["text"].lower()  # type: ignore[index]
    assert "matching surrounding scene lighting" in submitted_wfs[1]["4"]["inputs"]["text"].lower()  # type: ignore[index]
    cue = ss._extract_scene_lighting_cue("35mm film still for tdduy in a dim wood train compartment at night, warm lamp", ["tdduy"])
    assert "tdduy" not in cue.lower() and "train" in cue.lower() and "lamp" in cue.lower()
    assert "luminous" not in ss._sanitize_pass2_appearance("luminous fair ivory skin, silky hair, photorealistic").lower()
    assert submitted_wfs[2]["10"]["inputs"]["lora_name"] == "trieudang_moss_step1260.safetensors"  # type: ignore[index]
    assert "11" not in submitted_wfs[2]
    assert submitted_wfs[2]["7"]["inputs"]["denoise"] == 0.58  # type: ignore[index]
    assert submitted_wfs[2]["7"]["inputs"]["cfg"] <= 2.8  # type: ignore[index]

    created_id = job["created_images"][0]["id"]

    # Test GET /faces and Lightbox face-redraw route
    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        rf = client.get(f"/api/studio/images/{created_id}/faces")
        assert rf.status_code == 200
        assert len(rf.json()["faces"]) == 2
        assert rf.json()["suggested_lora_ids"] == [l1["id"], l2["id"]]
    finally:
        app.dependency_overrides.clear()

    submitted_wfs.clear()
    rj = ss.start_studio_face_redraw(
        s,
        created_id,
        StudioFaceRedrawRequest(
            targets=[
                FaceRedrawTarget(face_index=0, bbox=[180.0, 140.0, 340.0, 320.0], lora_id=l1["id"], strength=1.15)
            ],
            crop_size=768,
            pod_id="pod_2c",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert rj["status"] == "done"
    assert len(submitted_wfs) == 1
    assert submitted_wfs[0]["10"]["inputs"]["lora_name"] == "tdduy_step1472.safetensors"  # type: ignore[index]
    assert submitted_wfs[0]["7"]["inputs"]["denoise"] == 0.58  # type: ignore[index]
    assert submitted_wfs[0]["7"]["inputs"]["cfg"] <= 2.8  # type: ignore[index]
    assert len(list_all_studio_images(s)) == 2


def test_studio_local_inpaint_and_klein_mask_inversion(tmp_path: Path) -> None:
    import io
    import json
    from PIL import Image, ImageDraw
    from backend.db import create_studio_image
    from backend.models import StudioInpaintRequest
    import backend.services.studio_service as ss

    # 1. Klein alpha inversion flips painted 255 -> 0 and empty 0 -> 255
    mask_rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(mask_rgba).rectangle((16, 16, 48, 48), fill=(79, 140, 255, 255))
    mbuf = io.BytesIO()
    mask_rgba.save(mbuf, format="PNG")
    inv_bytes = ss._invert_mask_alpha_for_comfy(mbuf.getvalue())
    with Image.open(io.BytesIO(inv_bytes)) as inv_im:
        assert inv_im.getpixel((32, 32))[3] == 0
        assert inv_im.getpixel((2, 2))[3] == 255

    # 2. Local MOSS crop-inpaint
    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_moss_inp",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX PRO 4500 Blackwell",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.72,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_inp",
            "comfy_url": "https://pod_moss_inp-8188.proxy.runpod.net",
            "agent_url": "https://pod_moss_inp-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )

    img_dir = ss.studio_images_dir(s.db_path)
    base_img = Image.new("RGB", (896, 640), (40, 50, 60))
    orig_path = img_dir / "src_hand.png"
    base_img.save(orig_path, format="PNG")
    orig_row = create_studio_image(
        s.db_path,
        {
            "filename": "src_hand.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "prompt": "A 35mm film still in a dim wood train compartment at night",
            "negative_prompt": "",
            "loras": [{"id": 12, "name": "trieudang_moss (step 1260)", "filename": "trieudang_moss_step1260.safetensors", "strength": 1.2}],
            "width": 896,
            "height": 640,
            "steps": 30,
            "cfg": 4.0,
            "seed": 4242,
        },
    )

    # Painted hand region mask
    hand_mask = Image.new("RGBA", (896, 640), (0, 0, 0, 0))
    ImageDraw.Draw(hand_mask).ellipse((360, 260, 480, 380), fill=(79, 140, 255, 255))
    hbuf = io.BytesIO()
    hand_mask.save(hbuf, format="PNG")
    hand_mask_b64 = "data:image/png;base64," + base64.b64encode(hbuf.getvalue()).decode("ascii")

    # Empty mask should return HTTP 400
    empty_mask = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ebuf = io.BytesIO()
    empty_mask.save(ebuf, format="PNG")
    empty_b64 = "data:image/png;base64," + base64.b64encode(ebuf.getvalue()).decode("ascii")
    app.dependency_overrides[get_settings] = lambda: s
    try:
        client = TestClient(app)
        r_bad = client.post(f"/api/studio/images/{orig_row['id']}/inpaint", json={"mask_image_b64": empty_b64})
        assert r_bad.status_code == 400
    finally:
        app.dependency_overrides.clear()

    # Redrawn patch color distinctly different inside mask
    redrawn_patch = Image.new("RGB", (768, 768), (200, 140, 110))
    rbuf = io.BytesIO()
    redrawn_patch.save(rbuf, format="PNG")
    redrawn_bytes = rbuf.getvalue()

    submitted_wfs: list[dict[str, object]] = []
    call_n = {"n": 0}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofs_moss_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}}})
        if req.url.path == "/object_info/SkipLayerGuidanceDiTSimple":
            return httpx.Response(200, json={"SkipLayerGuidanceDiTSimple": {}})
        if req.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "up_inp.png", "subfolder": ""})
        if req.url.path == "/prompt":
            call_n["n"] += 1
            submitted_wfs.append(json.loads(req.content.decode())["prompt"])
            return httpx.Response(200, json={"prompt_id": f"p_inp_{call_n['n']}"})
        if req.url.path.startswith("/history/p_inp_"):
            pid = req.url.path.split("/")[-1]
            return httpx.Response(200, json={pid: {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=redrawn_bytes, headers={"content-type": "image/png"})
        return httpx.Response(404)

    job = ss.start_studio_inpaint(
        s,
        orig_row["id"],
        StudioInpaintRequest(
            mask_image_b64=hand_mask_b64,
            prompt="natural slender woman hand with five fingers",
            denoise=0.70,
            count=2,
            crop_size=768,
            pod_id="pod_moss_inp",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert job["completed"] == 2
    assert len(submitted_wfs) == 2
    # Local inpaint uses NO LoRA nodes so faces don't bleed into hands
    assert "10" not in submitted_wfs[0]
    assert submitted_wfs[0]["7"]["inputs"]["denoise"] == 0.70  # type: ignore[index]
    assert "train" in submitted_wfs[0]["4"]["inputs"]["text"].lower()  # type: ignore[index]

    edits = list_all_studio_images(s, mode="edit")
    assert len(edits) == 2
    for ed in edits:
        assert ed["filename"].startswith("inpaint_")
        assert ed["source_image_id"] == orig_row["id"]
        assert ed["loras"][0]["name"] == "trieudang_moss (step 1260)"
        with Image.open(img_dir / ed["filename"]) as out_im:
            assert out_im.size == (896, 640)
            # Center of mask updated
            assert out_im.getpixel((420, 320)) != (40, 50, 60)
            # Far outside pixels bit-for-bit preserved
            assert out_im.getpixel((10, 10)) == (40, 50, 60)
            assert out_im.getpixel((880, 620)) == (40, 50, 60)


def test_multi_character_studio_likeness_matches_each_face(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from backend.db import create_dataset, create_lora, create_studio_image, create_train_job
    from backend.services import face_likeness as fl
    from backend.services.studio_service import studio_images_dir

    s = _settings(tmp_path)
    init_db(s.db_path)

    create_dataset(s.db_path, {"id": "ds-duy", "name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"})
    create_dataset(s.db_path, {"id": "ds-td", "name": "trieudang", "trigger_word": "trieudang", "subject_class": "young woman"})
    l1 = create_lora(s.db_path, {"name": "tdduy (step 1472)", "base_model": "MOSS Image", "source": "hf_private", "filename": "tdduy_step1472.safetensors", "trigger_words": ["tdduy"]})
    l2 = create_lora(s.db_path, {"name": "trieudang_moss (step 1260)", "base_model": "MOSS Image", "source": "hf_private", "filename": "trieudang_moss_step1260.safetensors", "trigger_words": ["trieudang"]})
    now = utc_now_iso()
    create_train_job(
        s.db_path,
        {
            "id": "tr_duy",
            "dataset_id": "ds-duy",
            "dataset_name": "Duy",
            "trigger_word": "tdduy",
            "lora_name": "tdduy",
            "base_model_id": "moss",
            "mode": "character",
            "steps": 1500,
            "save_every": 100,
            "sample_every": 100,
            "lr": 1e-4,
            "lora_rank": 16,
            "resolution": 1024,
            "quantize_type": "int8",
            "status": "completed",
            "saved_lora_id": l1["id"],
            "created_at": now,
            "updated_at": now,
        },
    )
    create_train_job(
        s.db_path,
        {
            "id": "tr_td",
            "dataset_id": "ds-td",
            "dataset_name": "trieudang",
            "trigger_word": "trieudang",
            "lora_name": "trieudang_moss",
            "base_model_id": "moss",
            "mode": "character",
            "steps": 1500,
            "save_every": 100,
            "sample_every": 100,
            "lr": 1e-4,
            "lora_rank": 16,
            "resolution": 1024,
            "quantize_type": "int8",
            "status": "completed",
            "saved_lora_id": l2["id"],
            "created_at": now,
            "updated_at": now,
        },
    )

    img_dir = studio_images_dir(s.db_path)
    (img_dir / "pair.png").write_bytes(b"\x89PNG\r\n\x1a\npair")
    im = create_studio_image(
        s.db_path,
        {
            "filename": "pair.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "prompt": "tdduy and trieudang",
            "loras": [
                {"id": l1["id"], "name": l1["name"], "filename": l1["filename"], "strength": 1.15},
                {"id": l2["id"], "name": l2["name"], "filename": l2["filename"], "strength": 1.2},
            ],
            "width": 1152,
            "height": 896,
            "steps": 30,
            "cfg": 4.0,
            "seed": 1,
        },
    )

    # Face 0 (left) matches trieudang, Face 1 (right) matches Duy (swapped order vs LoRAs!)
    vec_td = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec_duy = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fake_face_td = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    fake_face_duy = np.array([0.6, 0.8, 0.0], dtype=np.float32)

    monkeypatch.setattr(
        fl,
        "get_dataset_anchors",
        lambda db_path, ds_id: ([vec_duy], 0.64, ["d.png"]) if ds_id == "ds-duy" else ([vec_td], 0.55, ["t.png"]),
    )
    monkeypatch.setattr(
        fl,
        "_get_all_face_embeddings",
        lambda db_path, fpath: [fake_face_td, fake_face_duy],
    )

    res = fl.score_studio_images_likeness(s.db_path, [im])
    entry = res["scores"][str(im["id"])]
    assert len(entry["characters"]) == 2
    by_ds = {c["dataset_id"]: c for c in entry["characters"]}
    assert by_ds["ds-duy"]["face_index"] == 1
    assert by_ds["ds-td"]["face_index"] == 0
    assert by_ds["ds-duy"]["lora_id"] == l1["id"]
    assert by_ds["ds-td"]["lora_id"] == l2["id"]
    assert by_ds["ds-duy"]["score"] == 0.8
    assert by_ds["ds-td"]["score"] == 0.8
    assert entry["score"] == 0.8
    assert entry["dataset_name"] == "Duy + trieudang"


def test_gender_constrained_face_matching(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from PIL import Image
    from backend.db import create_dataset
    from backend.services import face_likeness as fl

    s = _settings(tmp_path)
    init_db(s.db_path)
    create_dataset(s.db_path, {"id": "ds-m", "name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"})
    create_dataset(s.db_path, {"id": "ds-f", "name": "TD", "trigger_word": "trieudang", "subject_class": "young woman"})
    create_dataset(s.db_path, {"id": "ds-u", "name": "Obj", "trigger_word": "obj", "subject_class": ""})

    assert fl._infer_dataset_gender(s.db_path, "ds-m") == "male"
    assert fl._infer_dataset_gender(s.db_path, "ds-f") == "female"
    assert fl._infer_dataset_gender(s.db_path, "ds-u") is None

    img_path = tmp_path / "scene.png"
    Image.new("RGB", (600, 400), (100, 100, 100)).save(img_path)

    # Face 0 (left) is woman (p_male=0.05); Face 1 (right) is man (p_male=0.92).
    # Intentionally give INVERTED noisy AdaFace embeddings (sim=0.10 to wrong dataset).
    class _FakeScorer:
        model_id = "adaface_ir101"

        def _ensure_loaded(self):
            return None

        def _detect_all_raw(self, rgb):
            return [
                (np.array([50.0, 50.0, 150.0, 170.0]), np.zeros((5, 2)), 0.9),
                (np.array([350.0, 60.0, 450.0, 180.0]), np.zeros((5, 2)), 0.9),
            ]

        def predict_gender_age(self, rgb, bbox):
            return (0.05, 24.0) if bbox[0] < 200 else (0.92, 28.0)

        def _embed_crop(self, aligned, order):
            # Face 0 vs Face 1 distinguished by call counter
            idx = _FakeScorer.calls
            _FakeScorer.calls += 1
            # Calls 0,1 = Face 0 (left woman); Calls 2,3 = Face 1 (right man)
            if idx < 2:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    _FakeScorer.calls = 0
    monkeypatch.setattr(fl, "_get_scorer", lambda db_path: _FakeScorer())
    monkeypatch.setattr(fl, "_align_face_112", lambda rgb, kps: np.zeros((112, 112, 3), dtype=np.uint8))
    # Inverted noisy anchors: male anchor slightly closer to Face 0, female slightly closer to Face 1
    monkeypatch.setattr(
        fl,
        "get_dataset_anchors",
        lambda db_path, ds_id: (
            ([np.array([0.15, 0.0, 0.988], dtype=np.float32)], 0.6, ["m.png"])
            if ds_id == "ds-m"
            else ([np.array([0.0, 0.15, 0.988], dtype=np.float32)], 0.55, ["f.png"])
        ),
    )

    faces = [
        {"index": 0, "bbox": [50.0, 50.0, 150.0, 170.0]},
        {"index": 1, "bbox": [350.0, 60.0, 450.0, 180.0]},
    ]
    assigned = fl.match_faces_to_datasets(s.db_path, img_path, faces, ["ds-m", "ds-f"])
    assert assigned == [1, 0]  # ds-m -> Face 1 (man), ds-f -> Face 0 (woman)


def test_pass1_cache_lifecycle_and_redraw(tmp_path: Path, monkeypatch) -> None:
    import io
    import json
    from PIL import Image
    from backend.db import create_dataset, create_lora, update_dataset
    from backend.models import FaceRedrawTarget, StudioFaceRedrawRequest, StudioLoraSpec
    import backend.services.studio_service as ss

    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_p1",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX PRO 4000 Blackwell",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.57,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_p1",
            "comfy_url": "https://pod_p1-8188.proxy.runpod.net",
            "agent_url": "https://pod_p1-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_dataset(s.db_path, {"id": "d-m", "name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"})
    create_dataset(s.db_path, {"id": "d-f", "name": "TD", "trigger_word": "trieudang", "subject_class": "young woman"})
    update_dataset(s.db_path, "d-m", appearance_profile="a young Asian man")
    update_dataset(s.db_path, "d-f", appearance_profile="a young Asian woman")
    l1 = create_lora(s.db_path, {"name": "tdduy", "base_model": "MOSS Image", "source": "hf_private", "filename": "tdduy.safetensors", "trigger_words": ["tdduy"]})
    l2 = create_lora(s.db_path, {"name": "trieudang", "base_model": "MOSS Image", "source": "hf_private", "filename": "trieudang.safetensors", "trigger_words": ["trieudang"]})

    def _png(color: tuple[int, int, int], size: tuple[int, int] = (1152, 896)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="PNG")
        return buf.getvalue()

    pass1_png = _png((10, 20, 30))
    pass2_a_png = _png((200, 40, 40), (768, 768))
    pass2_b_png = _png((40, 200, 40), (768, 768))
    view_seq = [pass1_png, pass2_a_png, pass2_b_png]
    uploaded_crops: list[tuple[int, int, int]] = []
    call_n = {"n": 0}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofs_moss_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["tdduy.safetensors", "trieudang.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderBypassModelOnly":
            return httpx.Response(200, json={"LoraLoaderBypassModelOnly": {}})
        if req.url.path == "/object_info/SkipLayerGuidanceDiTSimple":
            return httpx.Response(200, json={"SkipLayerGuidanceDiTSimple": {}})
        if req.url.path == "/upload/image":
            raw = req.content
            png_start = raw.find(b"\x89PNG")
            if png_start >= 0:
                png_end = raw.find(b"IEND\xaeB`\x82", png_start)
                if png_end > png_start:
                    with Image.open(io.BytesIO(raw[png_start : png_end + 8])) as up_im:
                        uploaded_crops.append(up_im.convert("RGB").getpixel((384, 384)))
            return httpx.Response(200, json={"name": "up_c.png", "subfolder": ""})
        if req.url.path == "/prompt":
            call_n["n"] += 1
            return httpx.Response(200, json={"prompt_id": f"p_{call_n['n']}"})
        if req.url.path.startswith("/history/p_"):
            pid = req.url.path.split("/")[-1]
            return httpx.Response(200, json={pid: {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=view_seq.pop(0), headers={"content-type": "image/png"})
        return httpx.Response(404)

    monkeypatch.setattr(
        ss,
        "detect_faces_in_image",
        lambda db_path, img_path, max_faces=6: {
            "width": 1152,
            "height": 896,
            "faces": [
                {"index": 0, "bbox": [180.0, 140.0, 340.0, 320.0], "norm_bbox": [0.15, 0.15, 0.3, 0.35], "score": 0.92},
                {"index": 1, "bbox": [700.0, 150.0, 860.0, 330.0], "norm_bbox": [0.6, 0.16, 0.75, 0.36], "score": 0.91},
            ],
        },
    )
    monkeypatch.setattr(ss, "match_faces_to_datasets", lambda db_path, img_path, faces, ds_ids: [0, 1])

    job = start_studio_generation(
        s,
        StudioGenerateRequest(
            mode="create",
            preset_id="moss-image-sft-int8",
            prompt="tdduy and trieudang",
            loras=[
                StudioLoraSpec(id=l1["id"], name=l1["name"], filename=l1["filename"], strength=1.15),
                StudioLoraSpec(id=l2["id"], name=l2["name"], filename=l2["filename"], strength=1.2),
            ],
            two_character_mode=True,
            aspect_ratio="4:3",
            count=1,
            steps=30,
            cfg=4.0,
            seed=10,
            pod_id="pod_p1",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done"
    created = job["created_images"][0]
    p1_path = ss._pass1_cache_path(s.db_path, created["filename"])
    assert p1_path.exists()
    with Image.open(p1_path) as pim:
        assert pim.convert("RGB").getpixel((260, 230)) == (10, 20, 30)

    # detect_studio_image_faces reports has_clean_pass1 == True
    det_res = ss.detect_studio_image_faces(s, created["id"])
    assert det_res["has_clean_pass1"] is True

    # Redraw ONLY face 0: must crop from clean Pass 1 (10,20,30) while preserving face 1 (40,200,40)
    uploaded_crops.clear()
    view_seq.extend([_png((250, 250, 40), (768, 768))])
    rj = ss.start_studio_face_redraw(
        s,
        created["id"],
        StudioFaceRedrawRequest(
            targets=[FaceRedrawTarget(face_index=0, bbox=[180.0, 140.0, 340.0, 320.0], lora_id=l2["id"], strength=1.15)],
            pod_id="pod_p1",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert rj["status"] == "done"
    assert uploaded_crops == [(10, 20, 30)]
    redrawn_1 = rj["created_images"][0]
    with Image.open(ss.resolve_safe_studio_file(s.db_path, redrawn_1["filename"])) as rim:
        assert rim.convert("RGB").getpixel((260, 230)) == (250, 250, 40)
        assert rim.convert("RGB").getpixel((780, 240)) == (40, 200, 40)

    # Redraw ALL 2 faces: base resets cleanly to Pass 1 (10,20,30)
    uploaded_crops.clear()
    view_seq.extend([_png((100, 100, 250), (768, 768)), _png((250, 100, 250), (768, 768))])
    rj2 = ss.start_studio_face_redraw(
        s,
        created["id"],
        StudioFaceRedrawRequest(
            targets=[
                FaceRedrawTarget(face_index=0, bbox=[180.0, 140.0, 340.0, 320.0], lora_id=l2["id"], strength=1.15),
                FaceRedrawTarget(face_index=1, bbox=[700.0, 150.0, 860.0, 330.0], lora_id=l1["id"], strength=1.15),
            ],
            pod_id="pod_p1",
        ),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert rj2["status"] == "done"
    assert uploaded_crops == [(10, 20, 30), (10, 20, 30)]

    # Removing original studio image also removes hidden Pass 1 cache file
    assert remove_studio_image(s, created["id"]) is True
    assert not p1_path.exists()


def test_runpod_hourly_rate_extraction_and_blackwell_table(tmp_path: Path) -> None:
    from backend.models import PodLaunchRequest
    from backend.services.pod_orchestrator import launch_pod_session
    from backend.services.runpod_client import RunPodClient, estimate_hourly_rate, extract_pod_hourly_rate

    assert extract_pod_hourly_rate({"cost": 0.57}) == 0.57
    assert extract_pod_hourly_rate({"costPerHr": 0.72}) == 0.72
    assert extract_pod_hourly_rate({"cost_per_hr": 0.58}) == 0.58
    assert extract_pod_hourly_rate({"cost": 0}) is None
    assert extract_pod_hourly_rate(None) is None
    assert estimate_hourly_rate("NVIDIA RTX PRO 4000 Blackwell", "SECURE") == 0.57
    assert estimate_hourly_rate("NVIDIA RTX PRO 4500 Blackwell", "SECURE") == 0.72

    s = _settings(tmp_path)
    init_db(s.db_path)

    def fake_runpod(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/v2/pods":
            return httpx.Response(
                200,
                json={"id": "pod_rate_1", "desiredStatus": "RUNNING", "cost": 0.58},
            )
        return httpx.Response(404)

    session = launch_pod_session(
        s,
        PodLaunchRequest(
            preset_id="moss-image-sft-int8",
            gpu_id="NVIDIA RTX PRO 4000 Blackwell",
            cloud="SECURE",
        ),
        runpod_client=RunPodClient("fake_key", transport=httpx.MockTransport(fake_runpod)),
    )
    assert session["hourly_rate_usd"] == 0.58


def test_studio_hires_multi_lora_runs_clean_base_at_025_and_preserves_metadata(tmp_path: Path) -> None:
    import json
    from backend.db import create_dataset, create_lora, create_studio_image, update_dataset
    from backend.models import StudioHiresRequest
    from backend.services.studio_service import start_studio_hires, studio_images_dir

    s = _settings(tmp_path)
    init_db(s.db_path)
    now = utc_now_iso()
    create_pod_session(
        s.db_path,
        {
            "pod_id": "pod_hr_2c",
            "name": "tpl-studio-moss",
            "gpu_id": "NVIDIA RTX PRO 4500 Blackwell",
            "cloud": "SECURE",
            "hourly_rate_usd": 0.72,
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "agent_token": "tok_hr2",
            "comfy_url": "https://pod_hr_2c-8188.proxy.runpod.net",
            "agent_url": "https://pod_hr_2c-8189.proxy.runpod.net",
            "status": "ready",
            "disk_gb": 45,
            "auto_stop_at": now,
            "idle_terminate_minutes": 8,
            "created_at": now,
            "last_activity_at": now,
        },
    )
    create_dataset(s.db_path, {"id": "ds-m2", "name": "Duy", "trigger_word": "tdduy", "subject_class": "young man"})
    create_dataset(s.db_path, {"id": "ds-f2", "name": "trieudang", "trigger_word": "trieudang", "subject_class": "young woman"})
    update_dataset(s.db_path, "ds-m2", appearance_profile="a young Asian man with short black hair")
    update_dataset(s.db_path, "ds-f2", appearance_profile="a young Asian woman with long dark brown hair")
    l1 = create_lora(s.db_path, {"name": "tdduy", "base_model": "MOSS Image", "source": "hf_private", "filename": "tdduy.safetensors", "trigger_words": ["tdduy"]})
    l2 = create_lora(s.db_path, {"name": "trieudang", "base_model": "MOSS Image", "source": "hf_private", "filename": "trieudang.safetensors", "trigger_words": ["trieudang"]})

    img_dir = studio_images_dir(s.db_path)
    (img_dir / "two_orig.png").write_bytes(b"\x89PNG\r\n\x1a\norig")
    orig_loras = [
        {"id": l1["id"], "name": "tdduy", "filename": "tdduy.safetensors", "strength": 1.15},
        {"id": l2["id"], "name": "trieudang", "filename": "trieudang.safetensors", "strength": 1.2},
    ]
    orig_row = create_studio_image(
        s.db_path,
        {
            "filename": "two_orig.png",
            "mode": "create",
            "preset_id": "moss-image-sft-int8",
            "preset_name": "MOSS-Image SFT (INT8)",
            "prompt": "A man tdduy and a woman trieudang standing together",
            "negative_prompt": "blurry",
            "loras": orig_loras,
            "width": 1152,
            "height": 896,
            "steps": 30,
            "cfg": 4.0,
            "seed": 42,
        },
    )

    submitted_wf: dict[str, object] = {}

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/UNETLoader":
            return httpx.Response(200, json={"UNETLoader": {"input": {"required": {"unet_name": [["snofs_moss_int8_convrot.safetensors"]]}}}})
        if req.url.path == "/object_info/CLIPLoader":
            return httpx.Response(200, json={"CLIPLoader": {"input": {"required": {"clip_name": [["qwen3.5_9b.safetensors"]]}}}})
        if req.url.path == "/object_info/VAELoader":
            return httpx.Response(200, json={"VAELoader": {"input": {"required": {"vae_name": [["flux2-vae.safetensors"]]}}}})
        if req.url.path == "/object_info/LoraLoaderModelOnly":
            return httpx.Response(200, json={"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [[]]}}}})
        if req.url.path == "/object_info/LoraLoaderBypassModelOnly":
            return httpx.Response(200, json={"LoraLoaderBypassModelOnly": {}})
        if req.url.path == "/object_info/SkipLayerGuidanceDiTSimple":
            return httpx.Response(200, json={"SkipLayerGuidanceDiTSimple": {}})
        if req.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "up_hr2.png", "subfolder": ""})
        if req.url.path == "/prompt":
            submitted_wf.update(json.loads(req.content.decode())["prompt"])
            return httpx.Response(200, json={"prompt_id": "p_hr_2"})
        if req.url.path == "/history/p_hr_2":
            return httpx.Response(200, json={"p_hr_2": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "hr2.png", "subfolder": "", "type": "output"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nhr2", headers={"content-type": "image/png"})
        return httpx.Response(404)

    job = start_studio_hires(
        s,
        orig_row["id"],
        StudioHiresRequest(scale=1.5, denoise=0.30, pod_id="pod_hr_2c"),
        comfy_transport=httpx.MockTransport(comfy_handler),
        sync_for_test=True,
    )
    assert job["status"] == "done", job.get("errors")
    assert "10" not in submitted_wf
    assert submitted_wf["21"]["inputs"]["width"] == 1728  # type: ignore[index]
    assert submitted_wf["21"]["inputs"]["height"] == 1344  # type: ignore[index]
    assert submitted_wf["7"]["inputs"]["denoise"] == 0.25  # type: ignore[index]
    p_text = submitted_wf["4"]["inputs"]["text"]  # type: ignore[index]
    assert "tdduy" not in p_text and "trieudang" not in p_text
    assert "short black hair" in p_text and "long dark brown hair" in p_text

    hr_img = next(x for x in list_all_studio_images(s) if x["id"] != orig_row["id"])
    assert len(hr_img["loras"]) == 2
    assert {l["id"] for l in hr_img["loras"]} == {l1["id"], l2["id"]}
    assert hr_img["prompt"] == "A man tdduy and a woman trieudang standing together"
