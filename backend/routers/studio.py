"""REST API router for Tab 3: Studio image creation and editing (/api/studio)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from backend.config import Settings, get_settings
from backend.db import list_studio_images
from backend.models import (
    StudioFaceRedrawRequest,
    StudioGenerateRequest,
    StudioHiresRequest,
    StudioImageOut,
    StudioInpaintRequest,
)
from backend.services.face_likeness import score_studio_images_likeness
from backend.services.nsfw_detector import scan_unclassified_studio_images
from backend.services.studio_service import (
    cancel_studio_job,
    detect_studio_image_faces,
    get_studio_job_status,
    list_all_studio_images,
    remove_studio_image,
    resolve_safe_studio_file,
    start_studio_face_redraw,
    start_studio_generation,
    start_studio_hires,
    start_studio_inpaint,
)

router = APIRouter(prefix="/api/studio", tags=["studio"])


@router.get("/images", response_model=list[StudioImageOut])
def api_list_studio_images(
    q: str = Query(default=""),
    lora: str = Query(default=""),
    mode: str = Query(default=""),
    settings: Settings = Depends(get_settings),
) -> list[StudioImageOut]:
    return [StudioImageOut(**r) for r in list_all_studio_images(settings, q=q, lora=lora, mode=mode)]


@router.get("/likeness")
def api_get_studio_likeness(
    limit: int = Query(default=60, ge=1, le=200),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        imgs = list_studio_images(settings.db_path, limit=limit)
        return score_studio_images_likeness(settings.db_path, imgs)
    except Exception as exc:
        return {"model": "", "error": str(exc)[:300], "scores": {}}


@router.get("/nsfw")
def api_get_studio_nsfw(
    limit: int = Query(default=120, ge=1, le=200),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        imgs = list_studio_images(settings.db_path, limit=limit)
        return scan_unclassified_studio_images(settings.db_path, imgs)
    except Exception as exc:
        return {"error": str(exc)[:300], "scores": {}}


@router.get("/file/{filename}")
def api_get_studio_file(
    filename: str,
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    try:
        path = resolve_safe_studio_file(settings.db_path, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@router.delete("/images/{image_id}")
def api_delete_studio_image(
    image_id: int,
    settings: Settings = Depends(get_settings),
) -> dict[str, bool]:
    ok = remove_studio_image(settings, image_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Image not found")
    return {"ok": True}


@router.post("/generate")
def api_generate_studio(
    payload: StudioGenerateRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return start_studio_generation(settings, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/images/{image_id}/hires")
def api_hires_studio_image(
    image_id: int,
    payload: StudioHiresRequest | None = None,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    req = payload or StudioHiresRequest()
    try:
        return start_studio_hires(settings, image_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/images/{image_id}/faces")
def api_detect_studio_image_faces(
    image_id: int,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return detect_studio_image_faces(settings, image_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/images/{image_id}/face-redraw")
def api_face_redraw_studio_image(
    image_id: int,
    payload: StudioFaceRedrawRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return start_studio_face_redraw(settings, image_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/images/{image_id}/inpaint")
def api_inpaint_studio_image(
    image_id: int,
    payload: StudioInpaintRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return start_studio_inpaint(settings, image_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/job")
def api_get_studio_job() -> dict[str, Any]:
    return {"job": get_studio_job_status()}


@router.post("/job/cancel")
def api_cancel_studio_job() -> dict[str, Any]:
    ok = cancel_studio_job()
    return {"ok": ok, "job": get_studio_job_status()}
