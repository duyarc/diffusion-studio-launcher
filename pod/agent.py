"""Cloud Pod Helper Agent (port 8189) for parallel model syncing, mirroring, and ComfyUI control."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

ALLOWED_MODEL_FOLDERS: frozenset[str] = frozenset(
    {
        "diffusion_models",
        "checkpoints",
        "loras",
        "text_encoders",
        "vae",
        "inpaint",
        "upscale_models",
        "controlnet",
        "ipadapter",
        "clip_vision",
    }
)

COMFY_BASE_URL = os.getenv("COMFY_BASE_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_MODELS_DIR = Path(os.getenv("COMFY_MODELS_DIR", "/opt/ComfyUI/models")).resolve()
HF_CACHE_DIR = os.getenv("HF_HOME", "/tmp/hf_cache")
MAX_WORKERS = max(1, int(os.getenv("AGENT_SYNC_WORKERS", "3")))

app = FastAPI(title="Diffusion Studio Pod Agent", version="0.1.0")


class SyncItem(BaseModel):
    source: Literal["hf_public", "hf_private", "civitai", "direct_url"]
    target_folder: str
    filename: str
    repo_id: str | None = None
    repo_filename: str | None = None
    civitai_version_id: int | None = None
    download_url: str | None = None
    url: str | None = None
    expected_sha256: str | None = None
    mirror_to_hf_private: bool = False
    mirror_path_in_repo: str | None = None


class SyncRequest(BaseModel):
    items: list[SyncItem] = Field(min_length=1)
    refresh_comfy: bool = True


class MirrorRequest(BaseModel):
    target_folder: str
    filename: str
    mirror_path_in_repo: str | None = None


class _JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.last_activity_ts: float = time.monotonic()

    def touch(self) -> None:
        with self._lock:
            self.last_activity_ts = time.monotonic()

    def create_job(self, items: list[SyncItem], refresh_comfy: bool) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        item_states = [
            {
                "index": idx,
                "source": it.source,
                "target_folder": it.target_folder,
                "filename": it.filename,
                "status": "queued",
                "error": None,
                "mirrored_hf_path": None,
                "size_bytes": None,
                "elapsed_s": 0.0,
            }
            for idx, it in enumerate(items)
        ]
        job = {
            "job_id": job_id,
            "status": "running",
            "refresh_comfy": refresh_comfy,
            "comfy_refreshed": False,
            "created_at": now,
            "finished_at": None,
            "items": item_states,
        }
        with self._lock:
            self.jobs[job_id] = job
            self.last_activity_ts = time.monotonic()
        return job

    def update_item(self, job_id: str, index: int, **updates: Any) -> None:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            job["items"][index].update(updates)
            self.last_activity_ts = time.monotonic()

    def finish_job(self, job_id: str, comfy_refreshed: bool) -> None:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            has_fail = any(i["status"] == "failed" for i in job["items"])
            job["status"] = "failed" if has_fail else "done"
            job["comfy_refreshed"] = comfy_refreshed
            job["finished_at"] = time.time()
            self.last_activity_ts = time.monotonic()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            return {**job, "items": [dict(i) for i in job["items"]]}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [{**j, "items": [dict(i) for i in j["items"]]} for j in ordered]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self.jobs.values() if j["status"] == "running")

    def idle_seconds(self) -> float:
        with self._lock:
            return max(0.0, time.monotonic() - self.last_activity_ts)


store = _JobStore()


def verify_auth(authorization: str | None = Header(default=None)) -> None:
    expected = os.getenv("POD_AGENT_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    provided = authorization.split(" ", 1)[1].strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid bearer token")


def resolve_safe_target(target_folder: str, filename: str) -> Path:
    folder = str(target_folder or "").strip().strip("/\\")
    if folder not in ALLOWED_MODEL_FOLDERS:
        raise ValueError(f"Unsupported target folder: {folder!r}")
    clean_name = str(filename or "").strip()
    if not clean_name or "/" in clean_name or "\\" in clean_name or clean_name in {".", ".."}:
        raise ValueError(f"Invalid filename: {filename!r}")
    base_dir = COMFY_MODELS_DIR.resolve()
    target = (base_dir / folder / clean_name).resolve()
    if base_dir not in target.parents:
        raise ValueError("Path traversal rejected")
    return target


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _download_from_hf(item: SyncItem, target: Path) -> None:
    if not item.repo_id or not item.repo_filename:
        raise ValueError("repo_id and repo_filename are required for Hugging Face sources")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    token = os.getenv("HF_TOKEN") if item.source == "hf_private" else None
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=item.repo_id,
        filename=item.repo_filename,
        token=token or None,
        cache_dir=HF_CACHE_DIR,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")
    shutil.copy2(downloaded, tmp_path)
    tmp_path.replace(target)


def _download_http_stream(url: str, target: Path, headers: dict[str, str] | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".part")
    with httpx.stream(
        "GET",
        url,
        headers=headers or {},
        follow_redirects=True,
        timeout=httpx.Timeout(600.0, connect=30.0),
    ) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
    tmp_path.replace(target)


_TOKEN_REDACT_RE = re.compile(r"([?&]token=)[^&\s\"']+", re.IGNORECASE)


def _redact_secrets(text: str) -> str:
    return _TOKEN_REDACT_RE.sub(r"\1***", str(text or ""))


def _build_civitai_download_url(item: SyncItem, api_key: str | None) -> str:
    base_url = (item.download_url or "").strip()
    if not base_url:
        if not item.civitai_version_id:
            raise ValueError("civitai_version_id or download_url is required for civitai source")
        base_url = f"https://civitai.com/api/download/models/{int(item.civitai_version_id)}"
    if api_key:
        parsed = urllib.parse.urlsplit(base_url)
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        qs["token"] = [api_key]
        new_query = urllib.parse.urlencode(qs, doseq=True)
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))
    return base_url


def _download_with_aria2_or_http(url: str, target: Path, bearer_token: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    if shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "1M",
            "--allow-overwrite=true",
            "--file-allocation=none",
            "--auto-file-renaming=false",
            "-d",
            str(target.parent),
            "-o",
            target.name,
        ]
        if bearer_token:
            cmd.extend(["--header", f"Authorization: Bearer {bearer_token}"])
        cmd.append(url)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
            raise RuntimeError(f"aria2c failed ({proc.returncode}): {_redact_secrets(err_tail)}")
        return
    _download_http_stream(url, target, headers=headers)


def _upload_to_hf_private(file_path: Path, path_in_repo: str) -> str:
    token = os.getenv("HF_TOKEN", "").strip()
    repo_id = os.getenv("HF_PRIVATE_REPO", "").strip()
    if not token or not repo_id:
        raise ValueError("HF_TOKEN and HF_PRIVATE_REPO must be set to mirror to Hugging Face Private")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(file_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
    )
    return path_in_repo


def _refresh_comfyui() -> bool:
    try:
        r = httpx.post(f"{COMFY_BASE_URL}/studio/refresh-models", timeout=5.0)
        if r.status_code == 200:
            return True
    except Exception:
        pass
    try:
        r2 = httpx.get(f"{COMFY_BASE_URL}/object_info/LoraLoader", timeout=5.0)
        return r2.status_code == 200
    except Exception:
        return False


def _process_sync_item(job_id: str, index: int, item: SyncItem) -> None:
    t0 = time.monotonic()
    try:
        target = resolve_safe_target(item.target_folder, item.filename)
        expected_hash = (item.expected_sha256 or "").strip().upper() or None

        already_ok = False
        if target.exists() and target.stat().st_size > 0:
            if expected_hash:
                actual = compute_sha256(target)
                already_ok = actual == expected_hash
            else:
                already_ok = True

        mirrored_path: str | None = None
        if already_ok:
            status = "skipped"
        else:
            store.update_item(job_id, index, status="downloading")
            if item.source in ("hf_public", "hf_private"):
                _download_from_hf(item, target)
            elif item.source == "civitai":
                token = os.getenv("CIVITAI_API_KEY", "").strip() or None
                url = _build_civitai_download_url(item, token)
                # Pass ?token= instead of Authorization header so Cloudflare R2 redirects do not fail with 400
                _download_with_aria2_or_http(url, target, bearer_token=None)
            elif item.source == "direct_url":
                if not item.url:
                    raise ValueError("url is required for direct_url source")
                _download_with_aria2_or_http(item.url, target)
            else:
                raise ValueError(f"Unsupported source: {item.source}")

            if expected_hash:
                actual_hash = compute_sha256(target)
                if actual_hash != expected_hash:
                    target.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch: expected {expected_hash[:12]}, got {actual_hash[:12]}")
            status = "done"

        if item.mirror_to_hf_private and item.source != "hf_private":
            store.update_item(job_id, index, status="mirroring")
            repo_path = (item.mirror_path_in_repo or f"{item.target_folder}/{item.filename}").lstrip("/")
            mirrored_path = _upload_to_hf_private(target, repo_path)

        store.update_item(
            job_id,
            index,
            status=status,
            size_bytes=target.stat().st_size if target.exists() else None,
            mirrored_hf_path=mirrored_path,
            elapsed_s=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        store.update_item(
            job_id,
            index,
            status="failed",
            error=str(exc),
            elapsed_s=round(time.monotonic() - t0, 2),
        )


def _run_sync_job(job_id: str, items: list[SyncItem], refresh_comfy: bool) -> None:
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(1, len(items)))) as pool:
        futures = [pool.submit(_process_sync_item, job_id, idx, it) for idx, it in enumerate(items)]
        for fut in futures:
            fut.result()
    refreshed = _refresh_comfyui() if refresh_comfy else False
    store.finish_job(job_id, comfy_refreshed=refreshed)


def _query_gpu_info() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return None


@app.get("/ping")
def ping() -> dict[str, bool]:
    return {"ok": True}


@app.get("/health", dependencies=[Depends(verify_auth)])
def health() -> dict[str, Any]:
    comfy_ready = False
    queue_running = 0
    queue_pending = 0
    try:
        r = httpx.get(f"{COMFY_BASE_URL}/system_stats", timeout=2.0)
        comfy_ready = r.status_code == 200
    except Exception:
        comfy_ready = False

    if comfy_ready:
        try:
            q = httpx.get(f"{COMFY_BASE_URL}/queue", timeout=2.0)
            if q.status_code == 200:
                data = q.json()
                queue_running = len(data.get("queue_running") or [])
                queue_pending = len(data.get("queue_pending") or [])
                if queue_running > 0 or queue_pending > 0:
                    store.touch()
        except Exception:
            pass

    usage_target = COMFY_MODELS_DIR if COMFY_MODELS_DIR.exists() else Path(".")
    disk_free_gb = round(shutil.disk_usage(usage_target).free / (1024**3), 2)
    return {
        "ok": True,
        "comfy_ready": comfy_ready,
        "comfy_queue_running": queue_running,
        "comfy_queue_pending": queue_pending,
        "active_jobs": store.active_count(),
        "disk_free_gb": disk_free_gb,
        "idle_seconds": round(store.idle_seconds(), 1),
        "gpu_info": _query_gpu_info(),
    }


@app.get("/models", dependencies=[Depends(verify_auth)])
def list_models() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for folder in sorted(ALLOWED_MODEL_FOLDERS):
        folder_path = COMFY_MODELS_DIR / folder
        if not folder_path.exists():
            continue
        for entry in sorted(folder_path.iterdir()):
            if (
                entry.is_file()
                and not entry.name.endswith(".part")
                and not entry.name.startswith("put_")
                and entry.stat().st_size > 0
            ):
                items.append(
                    {
                        "folder": folder,
                        "filename": entry.name,
                        "size_bytes": entry.stat().st_size,
                    }
                )
    return {"models": items}


@app.post("/sync", dependencies=[Depends(verify_auth)])
def start_sync(payload: SyncRequest) -> dict[str, Any]:
    for item in payload.items:
        try:
            resolve_safe_target(item.target_folder, item.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = store.create_job(payload.items, payload.refresh_comfy)
    t = threading.Thread(
        target=_run_sync_job,
        args=(job["job_id"], payload.items, payload.refresh_comfy),
        daemon=True,
    )
    t.start()
    return {"job_id": job["job_id"], "status": job["status"], "items_count": len(payload.items)}


@app.get("/jobs", dependencies=[Depends(verify_auth)])
def list_jobs() -> dict[str, Any]:
    return {"jobs": store.list_jobs()}


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_auth)])
def get_job(job_id: str) -> dict[str, Any]:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/mirror", dependencies=[Depends(verify_auth)])
def mirror_model(payload: MirrorRequest) -> dict[str, Any]:
    try:
        target = resolve_safe_target(payload.target_folder, payload.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target.exists():
        raise HTTPException(status_code=404, detail="Model file not found on Pod")
    repo_path = (payload.mirror_path_in_repo or f"{payload.target_folder}/{payload.filename}").lstrip("/")
    uploaded = _upload_to_hf_private(target, repo_path)
    store.touch()
    return {"ok": True, "mirrored_hf_path": uploaded}
