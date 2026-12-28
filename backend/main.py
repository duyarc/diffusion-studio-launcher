"""FastAPI entrypoint for Diffusion Studio Launcher."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from backend.config import get_settings
from backend.db import init_db
from backend.routers import datasets, health, pods, presets, studio, templates, train
from backend.services.pod_orchestrator import IdleWatchdog

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    init_db(settings.db_path)
    watchdog = IdleWatchdog(settings, interval_s=30.0)
    watchdog.start()
    try:
        yield
    finally:
        watchdog.stop()


app = FastAPI(
    title="Diffusion Studio Launcher",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(presets.router)
app.include_router(pods.router)
app.include_router(templates.router)
app.include_router(datasets.router)
app.include_router(train.router)
app.include_router(studio.router)


@app.get("/", response_class=HTMLResponse)
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)
