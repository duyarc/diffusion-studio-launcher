"""RunPod session lifecycle and live hot-load endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse

from backend.config import Settings, get_settings
from backend.db import list_pod_sessions
from backend.models import (
    HotLoadLoraRequest,
    PodLaunchRequest,
    PodLiveStatusResponse,
    PodSessionOut,
)
from backend.services.pod_orchestrator import (
    NoGpuAvailableError,
    _strip_secret_session,
    cleanup_stopped_pods,
    get_pod_live_status,
    hot_load_lora,
    launch_pod_session,
    list_remote_runpod_pods,
    terminate_pod_session,
)
from backend.services.runpod_client import GPU_HOURLY_RATES, RunPodError, fetch_available_gpus

router = APIRouter(prefix="/api/pods", tags=["pods"])


@router.get("/gpus")
def api_list_gpus() -> dict[str, Any]:
    return {"gpus": GPU_HOURLY_RATES}


@router.get("/available-gpus")
def api_available_gpus(
    min_vram_gb: int = Query(default=24, ge=8, le=192),
    refresh: bool = Query(default=False),
) -> dict[str, Any]:
    return {"gpus": fetch_available_gpus(min_vram_gb=min_vram_gb, nvidia_only=True, refresh=refresh)}


@router.get("/remote")
def api_list_remote_pods(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    if not settings.runpod_api_key.strip():
        return {"pods": [], "error": "RUNPOD_API_KEY is not configured"}
    try:
        pods = list_remote_runpod_pods(settings)
        return {"pods": pods, "error": None}
    except RunPodError as exc:
        raise HTTPException(status_code=exc.status_code if exc.status_code < 500 else 502, detail=exc.message) from exc


@router.post("/cleanup-stopped")
def api_cleanup_stopped_pods(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    try:
        return cleanup_stopped_pods(settings)
    except RunPodError as exc:
        raise HTTPException(status_code=exc.status_code if exc.status_code < 500 else 502, detail=exc.message) from exc


@router.get("", response_model=list[PodSessionOut])
def api_list_pods(
    active_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    settings: Settings = Depends(get_settings),
) -> list[PodSessionOut]:
    rows = list_pod_sessions(settings.db_path, active_only=active_only, limit=limit)
    return [PodSessionOut(**_strip_secret_session(r)) for r in rows]


@router.post("/launch", response_model=PodSessionOut)
def api_launch_pod(
    payload: PodLaunchRequest,
    settings: Settings = Depends(get_settings),
) -> PodSessionOut | JSONResponse:
    try:
        sess = launch_pod_session(settings, payload)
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


@router.get("/{pod_id}/status", response_model=PodLiveStatusResponse)
def api_pod_status(
    pod_id: str,
    settings: Settings = Depends(get_settings),
) -> PodLiveStatusResponse:
    try:
        live = get_pod_live_status(settings, pod_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PodLiveStatusResponse(**live)


@router.post("/{pod_id}/sync-lora")
def api_sync_lora(
    pod_id: str,
    payload: HotLoadLoraRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return hot_load_lora(settings, pod_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hot-load failed: {exc}") from exc


@router.delete("/{pod_id}")
def api_terminate_pod(
    pod_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return terminate_pod_session(settings, pod_id)
    except RunPodError as exc:
        raise HTTPException(status_code=exc.status_code if exc.status_code < 500 else 502, detail=exc.message) from exc
