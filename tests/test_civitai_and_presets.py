"""Unit tests for Civitai lookup, SQLite presets/LoRAs, and bootstrap manifest builder."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.db import attach_shared_arch_deps, create_lora, get_preset, init_db, list_loras, list_presets
from backend.services.civitai_lookup import parse_civitai_model_id, parse_civitai_url, resolve_civitai_model
from backend.services.pod_orchestrator import build_bootstrap_manifest


def test_parse_civitai_model_id() -> None:
    assert parse_civitai_model_id("https://civitai.red/models/2458426/anima") == 2458426
    assert parse_civitai_model_id("https://civitai.com/models/1864281") == 1864281
    assert parse_civitai_model_id("  1330309 ") == 1330309
    assert parse_civitai_url("https://civitai.red/models/2458426/anima?modelVersionId=3499121") == (2458426, 3499121)
    assert parse_civitai_url("1330309") == (1330309, None)
    with pytest.raises(ValueError):
        parse_civitai_model_id("https://example.com/not-civitai")


def test_resolve_civitai_model_filters_safetensors() -> None:
    sample = {
        "id": 999001,
        "name": "Demo Style",
        "type": "LORA",
        "creator": {"username": "artist_demo"},
        "modelVersions": [
            {
                "id": 777001,
                "name": "v1.0",
                "baseModel": "MOSS Image",
                "trainedWords": ["demo_style"],
                "images": [
                    {"url": "https://image.civitai.com/vid.mp4", "nsfwLevel": 1},
                    {"url": "https://image.civitai.com/safe.jpg", "nsfwLevel": 1},
                    {"url": "https://image.civitai.com/other.jpg", "nsfwLevel": 4},
                ],
                "files": [
                    {"name": "weights.ckpt", "sizeKB": 1000, "hashes": {}},
                    {
                        "name": "demo_style_v1.safetensors",
                        "sizeKB": 204800,
                        "hashes": {"SHA256": "abc123def"},
                        "downloadUrl": "https://civitai.com/api/download/models/777001",
                        "metadata": {"format": "SafeTensor"},
                    },
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/models/999001"
        assert request.headers.get("Authorization") == "Bearer civ_key"
        return httpx.Response(200, json=sample)

    res = resolve_civitai_model(
        "https://civitai.red/models/999001/demo-style",
        api_key="civ_key",
        transport=httpx.MockTransport(handler),
    )
    assert res["model_id"] == 999001
    assert res["preview_url"] == "https://image.civitai.com/safe.jpg"
    assert len(res["versions"]) == 1
    assert len(res["versions"][0]["files"]) == 1
    f0 = res["versions"][0]["files"][0]
    assert f0["filename"] == "demo_style_v1.safetensors"
    assert f0["sha256"] == "ABC123DEF"
    assert f0["size_bytes"] == 204800 * 1024


def test_db_seeds_and_manifest_prefers_hf_private(tmp_path: Path) -> None:
    db_path = tmp_path / "studio.db"
    init_db(db_path)

    presets = list_presets(db_path)
    ids = {p["id"] for p in presets}
    assert {"moss-image-sft-int8", "z-image-turbo", "qwen-image-edit", "flux2-klein-9b"}.issubset(ids)

    moss = get_preset(db_path, "moss-image-sft-int8")
    assert moss is not None

    lora_cached = create_lora(
        db_path,
        {
            "name": "Cached Style",
            "base_model": "MOSS Image",
            "source": "civitai",
            "civitai_version_id": 111,
            "filename": "cached_style.safetensors",
            "sha256": "deadbeef",
            "mirrored_hf_path": "loras/cached_style.safetensors",
        },
    )
    lora_fresh = create_lora(
        db_path,
        {
            "name": "Fresh Style",
            "base_model": "MOSS Image",
            "source": "civitai",
            "civitai_version_id": 222,
            "filename": "fresh_style.safetensors",
        },
    )
    assert len(list_loras(db_path, base_model="MOSS Image")) == 2

    manifest = build_bootstrap_manifest(
        moss,
        [lora_cached, lora_fresh],
        hf_private_repo="me/private-models",
        mirror_to_hf_private=True,
    )
    lora_items = [it for it in manifest["items"] if it["target_folder"] == "loras"]
    assert lora_items[0]["source"] == "hf_private"
    assert lora_items[0]["repo_id"] == "me/private-models"
    assert lora_items[0]["repo_filename"] == "loras/cached_style.safetensors"
    assert lora_items[0]["mirror_to_hf_private"] is False

    assert lora_items[1]["source"] == "civitai"
    assert lora_items[1]["civitai_version_id"] == 222
    assert lora_items[1]["mirror_to_hf_private"] is True
    assert lora_items[1]["mirror_path_in_repo"] == "loras/fresh_style.safetensors"


def test_resolve_prefers_query_version_and_attaches_shared_deps() -> None:
    sample = {
        "id": 888001,
        "name": "Demo Modular Checkpoint",
        "type": "Checkpoint",
        "modelVersions": [
            {"id": 100, "name": "v1.0", "baseModel": "MOSS Image", "images": [], "files": []},
            {
                "id": 200,
                "name": "v2.0",
                "baseModel": "MOSS Image",
                "images": [{"url": "https://image.civitai.com/v2.jpg", "nsfwLevel": 1}],
                "files": [
                    {"name": "demo_bf16.safetensors", "sizeKB": 10000, "hashes": {"SHA256": "111"}},
                    {"name": "demo_int8.safetensors", "sizeKB": 5000, "hashes": {"SHA256": "222"}},
                ],
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=sample)

    res = resolve_civitai_model(
        "https://civitai.red/models/888001/demo?modelVersionId=200",
        transport=httpx.MockTransport(handler),
    )
    assert res["versions"][0]["version_id"] == 200
    assert len(res["versions"][0]["files"]) == 2
    assert res["preview_url"] == "https://image.civitai.com/v2.jpg"

    merged = attach_shared_arch_deps(
        "MOSS Image",
        [{"source": "civitai", "target_folder": "diffusion_models", "filename": "demo_int8.safetensors"}],
    )
    folders = [f["target_folder"] for f in merged]
    assert folders == ["diffusion_models", "text_encoders", "vae"]

    klein9 = attach_shared_arch_deps(
        "Flux.2 Klein 9B",
        [{"source": "civitai", "target_folder": "diffusion_models", "filename": "klein9b_custom.safetensors"}],
    )
    assert [f["filename"] for f in klein9] == [
        "klein9b_custom.safetensors",
        "qwen_3_8b_fp8mixed.safetensors",
        "flux2-vae.safetensors",
    ]
    assert klein9[1]["repo_id"] == "Comfy-Org/Flux-2-Klein-9B"
    assert klein9[2]["repo_id"] == "Comfy-Org/Flux-2-Klein-9B"
