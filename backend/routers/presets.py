"""Presets, Saved LoRAs, and Civitai model metadata resolver endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.config import Settings, get_settings
from backend.db import (
    SHARED_ARCH_DEPS,
    attach_shared_arch_deps,
    create_lora,
    delete_lora,
    delete_preset,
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


@router.delete("/loras/{lora_id}")
def api_delete_lora(lora_id: int, settings: Settings = Depends(get_settings)) -> dict[str, bool]:
    deleted = delete_lora(settings.db_path, lora_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Saved LoRA not found")
    return {"ok": True}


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
