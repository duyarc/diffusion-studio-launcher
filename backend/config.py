"""Application settings loaded from .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    runpod_api_key: str = ""
    runpod_api_base: str = "https://api.runpod.io/v2"
    runpod_default_image: str = "runpod/comfyui:1.3.3-comfyuiv0.30.0-cuda12.8"
    runpod_default_gpu: str = "NVIDIA GeForce RTX 4090"
    runpod_default_cloud: str = "COMMUNITY"
    runpod_default_disk_gb: int = 45
    runpod_auto_stop_minutes: int = 30
    idle_terminate_minutes: int = 5

    civitai_api_key: str = ""
    hf_token: str = ""
    hf_private_repo: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    app_host: str = "127.0.0.1"
    app_port: int = 8780
    db_path: Path = Path("data/studio.db")


@lru_cache
def get_settings() -> Settings:
    return Settings()
