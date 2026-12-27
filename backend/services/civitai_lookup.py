"""Civitai REST API v1 model resolver (supports civitai.com, civitai.red, or raw ID)."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

import httpx

_MODEL_URL_RE = re.compile(r"civitai\.(?:com|red)/models/(\d+)", re.IGNORECASE)
_DIGITS_RE = re.compile(r"^\s*(\d+)\s*$")


def parse_civitai_url(url_or_id: str) -> tuple[int, int | None]:
    """Extract (model_id, optional modelVersionId) from a Civitai URL or raw ID."""
    raw = str(url_or_id or "").strip()
    m_url = _MODEL_URL_RE.search(raw)
    if m_url:
        model_id = int(m_url.group(1))
        parsed = urllib.parse.urlsplit(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        ver_raw = (qs.get("modelVersionId") or qs.get("modelversionid") or [None])[0]
        ver_id = int(ver_raw) if ver_raw and str(ver_raw).isdigit() else None
        return model_id, ver_id
    m_num = _DIGITS_RE.match(raw)
    if m_num:
        return int(m_num.group(1)), None
    raise ValueError(f"Could not parse a Civitai model ID from: {url_or_id!r}")


def parse_civitai_model_id(url_or_id: str) -> int:
    model_id, _ = parse_civitai_url(url_or_id)
    return model_id


def _pick_preview_url(images: list[dict[str, Any]]) -> str | None:
    if not images:
        return None
    # Prefer a standard image over video, and lower rating level first for safe thumbnails
    img_candidates = [
        im for im in images if isinstance(im, dict) and str(im.get("url") or "").strip()
    ]
    if not img_candidates:
        return None
    non_video = [
        im for im in img_candidates if not str(im.get("url", "")).lower().endswith((".mp4", ".webm"))
    ]
    pool = non_video or img_candidates
    pool.sort(key=lambda im: int(im.get("nsfwLevel") or 99))
    return str(pool[0]["url"])


def resolve_civitai_model(
    url_or_id: str,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    model_id, preferred_version_id = parse_civitai_url(url_or_id)
    headers = {"User-Agent": "DiffusionStudioLauncher/0.1"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    with httpx.Client(timeout=15.0, follow_redirects=True, transport=transport) as client:
        resp = client.get(f"https://civitai.com/api/v1/models/{model_id}", headers=headers)
        resp.raise_for_status()
        data = resp.json()

    versions: list[dict[str, Any]] = []
    first_preview: str | None = None
    for ver in data.get("modelVersions") or []:
        if not isinstance(ver, dict):
            continue
        ver_preview = _pick_preview_url(ver.get("images") or [])
        if first_preview is None and ver_preview:
            first_preview = ver_preview

        files_out: list[dict[str, Any]] = []
        for f in ver.get("files") or []:
            if not isinstance(f, dict):
                continue
            name = str(f.get("name") or "").strip()
            if not name.lower().endswith(".safetensors"):
                continue
            size_kb = f.get("sizeKB")
            size_bytes = int(round(float(size_kb) * 1024)) if size_kb is not None else None
            hashes = f.get("hashes") or {}
            sha256 = str(hashes.get("SHA256") or "").strip().upper() or None
            fmt = str((f.get("metadata") or {}).get("format") or "SafeTensor")
            files_out.append(
                {
                    "filename": name,
                    "size_bytes": size_bytes,
                    "sha256": sha256,
                    "download_url": f.get("downloadUrl") or ver.get("downloadUrl"),
                    "format": fmt,
                }
            )
        versions.append(
            {
                "version_id": int(ver["id"]),
                "name": str(ver.get("name") or f"v{ver['id']}"),
                "base_model": str(ver.get("baseModel") or "Other"),
                "trained_words": [str(w) for w in (ver.get("trainedWords") or []) if str(w).strip()],
                "preview_url": ver_preview,
                "files": files_out,
            }
        )

    if preferred_version_id is not None:
        versions.sort(key=lambda v: 0 if v["version_id"] == preferred_version_id else 1)
        if versions and versions[0]["version_id"] == preferred_version_id and versions[0].get("preview_url"):
            first_preview = versions[0]["preview_url"]

    return {
        "model_id": int(data.get("id") or model_id),
        "name": str(data.get("name") or f"Model {model_id}"),
        "type": str(data.get("type") or "Other"),
        "creator": (data.get("creator") or {}).get("username") if isinstance(data.get("creator"), dict) else None,
        "preview_url": first_preview,
        "versions": versions,
    }
