"""Presets, Saved LoRAs, and Civitai model metadata resolver endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.config import Settings, get_settings
from backend.db import (
    SHARED_ARCH_DEPS,
    attach_shared_arch_deps,
    create_lora,
    delete_lora,
    delete_preset,
    get_lora,
    list_loras,
    list_presets,
    upsert_preset,
)
from backend.models import (
    CivitaiResolveRequest,
    CivitaiResolveResponse,
    PresetCreateRequest,
    PresetOut,
    SavedLoraCreateRequest,
    SavedLoraOut,
)
from backend.services.civitai_lookup import resolve_civitai_model

router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/presets/shared-deps")
def api_shared_deps() -> dict[str, list[dict]]:
    return SHARED_ARCH_DEPS


@router.get("/presets", response_model=list[PresetOut])
def api_list_presets(settings: Settings = Depends(get_settings)) -> list[PresetOut]:
    return [PresetOut(**p) for p in list_presets(settings.db_path)]


@router.post("/presets", response_model=PresetOut)
def api_create_preset(
    payload: PresetCreateRequest,
    settings: Settings = Depends(get_settings),
) -> PresetOut:
    data = payload.model_dump()
    if data.pop("auto_attach_shared_deps", False):
        data["files"] = attach_shared_arch_deps(data["base_model"], data["files"])
    saved = upsert_preset(settings.db_path, data)
    return PresetOut(**saved)


@router.delete("/presets/{preset_id}")
def api_delete_preset(preset_id: str, settings: Settings = Depends(get_settings)) -> dict[str, bool]:
    deleted = delete_preset(settings.db_path, preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Custom preset not found (built-ins cannot be deleted)")
    return {"ok": True}


@router.get("/loras", response_model=list[SavedLoraOut])
def api_list_loras(
    base_model: str | None = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> list[SavedLoraOut]:
    return [SavedLoraOut(**r) for r in list_loras(settings.db_path, base_model=base_model)]


@router.post("/loras", response_model=SavedLoraOut)
def api_create_lora(
    payload: SavedLoraCreateRequest,
    settings: Settings = Depends(get_settings),
) -> SavedLoraOut:
    saved = create_lora(settings.db_path, payload.model_dump())
    return SavedLoraOut(**saved)


def _delete_hf_private_file(settings: Settings, path_in_repo: str) -> tuple[bool, str | None]:
    token = settings.hf_token.strip()
    repo = settings.hf_private_repo.strip()
    clean_path = path_in_repo.strip().lstrip("/")
    if not token or not repo or not clean_path:
        return False, None
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import EntryNotFoundError

        api = HfApi(token=token)
        try:
            api.delete_file(
                path_in_repo=clean_path,
                repo_id=repo,
                repo_type="model",
                commit_message=f"Delete LoRA {Path(clean_path).name}",
            )
            return True, None
        except EntryNotFoundError:
            return False, None
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "404" in low or "not found" in low:
            return False, None
        return False, msg[:240]


@router.delete("/loras/{lora_id}")
def api_delete_lora(lora_id: int, settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    lora = get_lora(settings.db_path, lora_id)
    if not lora:
        raise HTTPException(status_code=404, detail="Saved LoRA not found")

    repo = settings.hf_private_repo.strip()
    hf_path = (lora.get("mirrored_hf_path") or "").strip().lstrip("/")
    if (
        not hf_path
        and repo
        and lora.get("source") == "hf_private"
        and (lora.get("hf_repo_id") or "").strip() == repo
    ):
        hf_path = (lora.get("hf_filename") or "").strip().lstrip("/")

    delete_lora(settings.db_path, lora_id)

    hf_deleted = False
    hf_error: str | None = None
    if hf_path:
        remaining_paths = {
            ((r.get("mirrored_hf_path") or "").strip().lstrip("/"))
            or (
                (r.get("hf_filename") or "").strip().lstrip("/")
                if repo and r.get("source") == "hf_private" and (r.get("hf_repo_id") or "").strip() == repo
                else ""
            )
            for r in list_loras(settings.db_path)
        }
        if hf_path not in remaining_paths:
            hf_deleted, hf_error = _delete_hf_private_file(settings, hf_path)

    return {
        "ok": True,
        "hf_deleted": hf_deleted,
        "hf_path": hf_path or None,
        "hf_error": hf_error,
    }


@router.post("/civitai/resolve", response_model=CivitaiResolveResponse)
def api_resolve_civitai(
    payload: CivitaiResolveRequest,
    settings: Settings = Depends(get_settings),
) -> CivitaiResolveResponse:
    try:
        resolved = resolve_civitai_model(payload.url_or_id, api_key=settings.civitai_api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Civitai lookup failed: {exc}") from exc
    return CivitaiResolveResponse(**resolved)
