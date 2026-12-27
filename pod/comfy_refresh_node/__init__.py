"""Minimal ComfyUI custom node exposing POST /studio/refresh-models to hot-reload model lists."""

from __future__ import annotations

from typing import Any

NODE_CLASS_MAPPINGS: dict[str, Any] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}


def refresh_model_cache() -> dict[str, Any]:
    """Clear ComfyUI filename caches and return current model listings."""
    import folder_paths  # type: ignore

    cache = getattr(folder_paths, "filename_list_cache", None)
    if isinstance(cache, dict):
        cache.clear()

    def _safe_list(folder: str) -> list[str]:
        try:
            return list(folder_paths.get_filename_list(folder))
        except Exception:
            return []

    return {
        "ok": True,
        "loras": _safe_list("loras"),
        "diffusion_models": _safe_list("diffusion_models"),
        "checkpoints": _safe_list("checkpoints"),
        "text_encoders": _safe_list("text_encoders"),
        "vae": _safe_list("vae"),
    }


def _register_routes() -> None:
    try:
        from aiohttp import web  # type: ignore
        from server import PromptServer  # type: ignore
    except Exception:
        return

    server_instance = getattr(PromptServer, "instance", None)
    if server_instance is None:
        return

    @server_instance.routes.post("/studio/refresh-models")
    async def studio_refresh_models(_request: Any) -> Any:
        return web.json_response(refresh_model_cache())


_register_routes()
