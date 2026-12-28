"""Pod templates CRUD and 1-click launch endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from backend.config import Settings, get_settings
from backend.db import (
    delete_pod_template,
    get_pod_template,
    get_preset,
    list_pod_templates,
    upsert_pod_template,
)
from backend.models import PodSessionOut, PodTemplateOut, PodTemplateUpsertRequest
from backend.services.pod_orchestrator import (
    NoGpuAvailableError,
    enrich_pod_template,
    launch_pod_from_template,
)
from backend.services.runpod_client import RunPodError

router = APIRouter(prefix="/api/templates", tags=["templates"])


@router.get("", response_model=list[PodTemplateOut])
def api_list_templates(settings: Settings = Depends(get_settings)) -> list[PodTemplateOut]:
    rows = list_pod_templates(settings.db_path)
    return [PodTemplateOut(**enrich_pod_template(settings.db_path, r)) for r in rows]


@router.post("", response_model=PodTemplateOut)
def api_upsert_template(
    payload: PodTemplateUpsertRequest,
    settings: Settings = Depends(get_settings),
) -> PodTemplateOut:
    if not get_preset(settings.db_path, payload.preset_id):
        raise HTTPException(status_code=404, detail=f"Preset not found: {payload.preset_id}")
    saved = upsert_pod_template(settings.db_path, payload.model_dump())
    return PodTemplateOut(**enrich_pod_template(settings.db_path, saved))


@router.delete("/{template_id}")
def api_delete_template(
    template_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, bool]:
    existing = get_pod_template(settings.db_path, template_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Template not found")
    if existing.get("is_builtin"):
        raise HTTPException(status_code=400, detail="Cannot delete built-in template")
    ok = delete_pod_template(settings.db_path, template_id)
    return {"ok": ok}


@router.post("/{template_id}/launch", response_model=PodSessionOut)
def api_launch_template(
    template_id: str,
    settings: Settings = Depends(get_settings),
) -> PodSessionOut | JSONResponse:
    try:
        sess = launch_pod_from_template(settings, template_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NoGpuAvailableError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "detail": exc.message,
                "code": "NO_GPU_AVAILABLE",
                "tried": exc.tried,
                "available_gpus": exc.available_gpus,
            },
        )
    except RunPodError as exc:
        raise HTTPException(status_code=exc.status_code if exc.status_code < 500 else 502, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Launch failed: {exc}") from exc
    return PodSessionOut(**sess)
