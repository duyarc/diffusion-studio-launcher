"""Health & configuration readiness endpoint (never exposes secrets)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.config import Settings, get_settings
from backend.db import list_pod_sessions
from backend.models import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    active_pods = list_pod_sessions(settings.db_path, active_only=True)
    return HealthResponse(
        ok=True,
        runpod_configured=bool(settings.runpod_api_key.strip()),
        civitai_configured=bool(settings.civitai_api_key.strip()),
        hf_token_configured=bool(settings.hf_token.strip()),
        hf_private_repo=settings.hf_private_repo.strip() or None,
        default_image=settings.runpod_default_image,
        default_gpu=settings.runpod_default_gpu,
        default_cloud=settings.runpod_default_cloud.upper(),
        default_disk_gb=settings.runpod_default_disk_gb,
        auto_stop_minutes=settings.runpod_auto_stop_minutes,
        idle_terminate_minutes=settings.idle_terminate_minutes,
        active_pods_count=len(active_pods),
    )
