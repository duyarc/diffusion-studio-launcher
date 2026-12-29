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
    assert job["status"] == "done"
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
    assert job["status"] == "done"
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
    assert job["status"] == "done"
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
