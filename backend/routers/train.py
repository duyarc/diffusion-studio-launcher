"""REST API router for MOSS-Image LoRA training jobs (/api/train)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from backend.config import Settings, get_settings
from backend.db import get_train_job
from backend.models import TrainJobOut, TrainPublishRequest, TrainStartRequest
from backend.services.face_likeness import score_train_job_likeness
from backend.services.train_service import (
    get_train_sample_path,
    list_all_train_jobs,
    poll_train_job,
    publish_train_checkpoint,
    remove_train_job,
    start_train_job,
    stop_train_job,
)

router = APIRouter(prefix="/api/train", tags=["train"])


@router.get("/jobs", response_model=list[TrainJobOut])
def api_list_train_jobs(settings: Settings = Depends(get_settings)) -> list[TrainJobOut]:
    return [TrainJobOut(**j) for j in list_all_train_jobs(settings)]


@router.get("/jobs/{job_id}", response_model=TrainJobOut)
def api_get_train_job(job_id: str, settings: Settings = Depends(get_settings)) -> TrainJobOut:
    try:
        return TrainJobOut(**poll_train_job(settings, job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/likeness")
def api_get_train_job_likeness(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    job = get_train_job(settings.db_path, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Train job not found: {job_id}")
    try:
        return score_train_job_likeness(settings.db_path, job)
    except Exception as exc:
        return {"enabled": False, "error": str(exc)[:300], "steps": {}}


@router.post("/start", response_model=TrainJobOut)
def api_start_train_job(
    payload: TrainStartRequest,
    settings: Settings = Depends(get_settings),
) -> TrainJobOut:
    try:
        return TrainJobOut(**start_train_job(settings, payload))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/stop", response_model=TrainJobOut)
def api_stop_train_job(job_id: str, settings: Settings = Depends(get_settings)) -> TrainJobOut:
    try:
        return TrainJobOut(**stop_train_job(settings, job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/publish")
def api_publish_train_checkpoint(
    job_id: str,
    payload: TrainPublishRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return publish_train_checkpoint(settings, job_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/sample/{filename}")
def api_get_train_sample(
    job_id: str,
    filename: str,
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    try:
        path = get_train_sample_path(settings, job_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path)


@router.delete("/jobs/{job_id}")
def api_delete_train_job(job_id: str, settings: Settings = Depends(get_settings)) -> dict[str, bool]:
    return {"ok": remove_train_job(settings, job_id)}
