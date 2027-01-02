"""Studio orchestration service for Tab 3 (MOSS-Image T2I + FLUX.2 Klein 9B Edit)."""

from __future__ import annotations

import base64
import io
import random
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from backend.config import Settings
from backend.db import (
    create_studio_image,
    delete_studio_image,
    get_lora,
    get_pod_session,
    get_preset,
    get_studio_image,
    list_datasets,
    list_loras,
    list_pod_sessions,
    list_studio_images,
    list_train_jobs,
)
from backend.models import (
    HotLoadLoraRequest,
    StudioFaceRedrawRequest,
    StudioGenerateRequest,
    StudioHiresRequest,
    StudioInpaintRequest,
)
from backend.services.caption_service import extract_dataset_appearance_profile
from backend.services.comfy_client import (
    ComfyClient,
    build_flux2_edit_workflow,
    build_moss_hires_workflow,
    build_moss_t2i_workflow,
)
from backend.services.face_likeness import detect_faces_in_image, match_faces_to_datasets
from backend.services.nsfw_detector import detect_nsfw_file
from backend.services.pod_orchestrator import hot_load_lora


def _detect_nsfw_safe(db_path: Path, image_path: Path) -> tuple[bool | None, float | None]:
    try:
        res = detect_nsfw_file(db_path, image_path)
        return bool(res["is_nsfw"]), float(res["score"])
    except Exception:
        return None, None

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "3:4": (896, 1152),
    "4:3": (1152, 896),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
}

_STUDIO_LOCK = threading.Lock()
_STUDIO_JOB: dict[str, Any] | None = None


def studio_images_dir(db_path: Path) -> Path:
    d = db_path.parent / "studio" / "images"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_safe_studio_file(db_path: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid filename")
    root = studio_images_dir(db_path).resolve()
    target = (root / filename).resolve()
    target.relative_to(root)
    return target


def decorate_studio_image(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["url"] = f"/api/studio/file/{row['filename']}"
    return out


def _decode_data_url(raw: str) -> tuple[bytes, str]:
    s = (raw or "").strip()
    ext = "png"
    if s.startswith("data:") and "," in s:
        header, b64 = s.split(",", 1)
        low = header.lower()
        if "jpeg" in low or "jpg" in low:
            ext = "jpg"
        elif "webp" in low:
            ext = "webp"
    else:
        b64 = s
    return base64.b64decode(b64), ext


def _resolve_studio_pod(settings: Settings, pod_id: str | None) -> tuple[str, str]:
    sessions = [
        s
        for s in list_pod_sessions(settings.db_path, active_only=True, limit=20)
        if "train" not in str(s.get("name") or "").lower()
    ]
    if pod_id:
        chosen = next((s for s in sessions if s["pod_id"] == pod_id), None)
        if not chosen:
            raise ValueError(f"Pod {pod_id} không ở trạng thái sẵn sàng cho Tạo & Sửa.")
        return chosen["pod_id"], chosen["comfy_url"]
    if not sessions:
        raise RuntimeError("Chưa có Pod Studio nào đang chạy.")
    ready = next((s for s in sessions if s.get("status") == "ready"), sessions[0])
    return ready["pod_id"], ready["comfy_url"]


def _ensure_loras_on_pod(
    settings: Settings,
    pod_id: str,
    lora_specs: list[Any],
    available_loras: list[str],
    *,
    agent_transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    avail_set = {str(x) for x in available_loras}
    avail_lower = {str(x).lower(): str(x) for x in available_loras}
    resolved: list[dict[str, Any]] = []
    sess = get_pod_session(settings.db_path, pod_id)

    for spec in lora_specs:
        if isinstance(spec, dict):
            fname = str(spec.get("filename") or "").strip()
            name = str(spec.get("name") or "").strip()
            saved_id = spec.get("id")
            strength = float(spec.get("strength", 0.9))
        else:
            fname = str(spec.filename or "").strip()
            name = str(spec.name or "").strip()
            saved_id = spec.id
            strength = float(spec.strength)
        if saved_id is not None:
            found = get_lora(settings.db_path, int(saved_id))
            if found:
                fname = fname or str(found["filename"])
                name = name or str(found["name"])
        if not fname:
            continue

        matched = fname if fname in avail_set else avail_lower.get(fname.lower())
        if not matched and saved_id is not None and sess:
            res = hot_load_lora(
                settings,
                pod_id,
                HotLoadLoraRequest(saved_lora_id=int(saved_id), mirror_to_hf_private=False),
                agent_transport=agent_transport,
            )
            job_id = str((res.get("job") or {}).get("job_id") or "")
            if job_id:
                headers = {"Authorization": f"Bearer {sess['agent_token']}"}
                agent_url = sess["agent_url"].rstrip("/")
                deadline = time.monotonic() + 90.0
                with httpx.Client(timeout=6.0, transport=agent_transport) as http:
                    while time.monotonic() < deadline:
                        jr = http.get(f"{agent_url}/jobs/{job_id}", headers=headers)
                        if jr.status_code == 200:
                            jdata = jr.json()
                            if jdata.get("status") in ("done", "failed"):
                                if jdata.get("status") == "failed":
                                    raise RuntimeError(f"Tải LoRA {name or fname} thất bại.")
                                break
                        time.sleep(1.5)
            matched = fname
        elif not matched:
            matched = fname

        resolved.append(
            {
                "id": saved_id,
                "name": name or matched,
                "filename": matched,
                "strength": strength,
            }
        )
    return resolved


def get_studio_job_status() -> dict[str, Any] | None:
    with _STUDIO_LOCK:
        if not _STUDIO_JOB:
            return None
        return {k: v for k, v in _STUDIO_JOB.items() if k != "cancel_event"}


def cancel_studio_job() -> bool:
    with _STUDIO_LOCK:
        if not _STUDIO_JOB or _STUDIO_JOB.get("status") != "running":
            return False
        _STUDIO_JOB["cancel_event"].set()
        _STUDIO_JOB["status"] = "cancelling"
        return True


def list_all_studio_images(
    settings: Settings,
    *,
    q: str = "",
    lora: str = "",
    mode: str = "",
) -> list[dict[str, Any]]:
    return [decorate_studio_image(r) for r in list_studio_images(settings.db_path, q=q, lora=lora, mode=mode)]


def studio_pass1_cache_dir(db_path: Path) -> Path:
    d = (db_path.parent / "studio" / "pass1_cache").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pass1_cache_path(db_path: Path, filename: str) -> Path:
    return studio_pass1_cache_dir(db_path) / Path(filename).name


def _find_clean_pass1_path(db_path: Path, row: dict[str, Any]) -> Path | None:
    cur: dict[str, Any] | None = row
    seen: set[int] = set()
    for _ in range(4):
        if not cur:
            return None
        cand = _pass1_cache_path(db_path, str(cur.get("filename") or ""))
        if cand.name and cand.exists():
            return cand
        src_id = cur.get("source_image_id")
        if src_id is None:
            return None
        sid = int(src_id)
        if sid in seen:
            return None
        seen.add(sid)
        cur = get_studio_image(db_path, sid)
    return None


def remove_studio_image(settings: Settings, image_id: int) -> bool:
    row = get_studio_image(settings.db_path, image_id)
    if not row:
        return False
    try:
        path = resolve_safe_studio_file(settings.db_path, row["filename"])
        path.unlink(missing_ok=True)
    except Exception:
        pass
    try:
        _pass1_cache_path(settings.db_path, row["filename"]).unlink(missing_ok=True)
    except Exception:
        pass
    return delete_studio_image(settings.db_path, image_id)


def start_studio_generation(
    settings: Settings,
    req: StudioGenerateRequest,
    *,
    comfy_transport: httpx.BaseTransport | None = None,
    agent_transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    global _STUDIO_JOB
    with _STUDIO_LOCK:
        if _STUDIO_JOB and _STUDIO_JOB.get("status") in ("running", "cancelling"):
            raise RuntimeError("Đang tạo ảnh khác, vui lòng chờ xong hoặc dừng trước.")

    preset = get_preset(settings.db_path, req.preset_id)
    preset_name = preset["name"] if preset else req.preset_id
    pod_id, comfy_url = _resolve_studio_pod(settings, req.pod_id)

    width, height = ASPECT_RATIOS.get(req.aspect_ratio, (896, 1152))
    steps = int(req.steps) if req.steps is not None else (25 if req.mode == "create" else 8)
    cfg = float(req.cfg) if req.cfg is not None else (2.5 if req.mode == "create" else 1.0)

    source_bytes: bytes | None = None
    source_ext = "png"
    mask_bytes: bytes | None = None
    if req.mode == "edit":
        if req.source_image_id is not None:
            src_row = get_studio_image(settings.db_path, req.source_image_id)
            if not src_row:
                raise KeyError("Không tìm thấy ảnh gốc trong Gallery.")
            src_path = resolve_safe_studio_file(settings.db_path, src_row["filename"])
            if not src_path.exists():
                raise FileNotFoundError("File ảnh gốc không còn trên ổ đĩa.")
            source_bytes = src_path.read_bytes()
            source_ext = src_path.suffix.lstrip(".") or "png"
        elif req.source_image_b64:
            source_bytes, source_ext = _decode_data_url(req.source_image_b64)
        else:
            raise ValueError("Chế độ Sửa ảnh cần chọn hoặc tải lên 1 ảnh gốc.")
        if req.mask_image_b64:
            mask_bytes, _ = _decode_data_url(req.mask_image_b64)

    cancel_ev = threading.Event()
    job_state: dict[str, Any] = {
        "job_id": uuid.uuid4().hex[:10],
        "mode": req.mode,
        "pod_id": pod_id,
        "status": "running",
        "completed": 0,
        "total": int(req.count),
        "current_label": "Đang chuẩn bị model trên Pod...",
        "errors": [],
        "created_images": [],
        "cancel_event": cancel_ev,
    }
    with _STUDIO_LOCK:
        _STUDIO_JOB = job_state

    def _run() -> None:
        img_dir = studio_images_dir(settings.db_path)
        try:
            client = ComfyClient(comfy_url, transport=comfy_transport)
            if req.mode == "create":
                models = client.detect_moss_models()
                use_lora_bypass = bool(
                    any(k in models["unet_name"].lower() for k in ("int8", "convrot", "fp8"))
                    and models.get("supports_lora_bypass")
                )
                use_slg = bool(models.get("supports_slg"))
                use_steps = int(req.steps) if req.steps is not None else (30 if use_slg else 25)
                use_cfg = float(req.cfg) if req.cfg is not None else (4.0 if use_slg else 2.5)
                use_two_char = bool(req.two_character_mode and len(req.loras) >= 2)
                active_loras: list[dict[str, Any]] = []
                if req.loras:
                    with _STUDIO_LOCK:
                        job_state["current_label"] = "Đang đồng bộ LoRA lên Pod..."
                    sync_specs = req.loras[:2] if use_two_char else req.loras
                    active_loras = _ensure_loras_on_pod(
                        settings,
                        pod_id,
                        sync_specs,
                        models.get("available_loras") or [],
                        agent_transport=agent_transport,
                    )
                char_profiles: list[dict[str, str]] = []
                pass1_prompt = req.prompt.strip()
                if use_two_char:
                    train_jobs = list_train_jobs(settings.db_path, limit=100)
                    ds_by_id = {d["id"]: d for d in list_datasets(settings.db_path)}
                    for item in active_loras[:2]:
                        char_profiles.append(
                            _resolve_lora_character_profile(settings, item, train_jobs, ds_by_id)
                        )
                    pass1_prompt = _rewrite_pass1_two_char_prompt(req.prompt.strip(), char_profiles)
                for idx in range(int(req.count)):
                    if cancel_ev.is_set():
                        with _STUDIO_LOCK:
                            job_state["status"] = "cancelled"
                            job_state["current_label"] = "Đã dừng"
                        return
                    with _STUDIO_LOCK:
                        job_state["current_label"] = (
                            f"Pass 1 · Tạo bố cục ({idx + 1}/{req.count})..."
                            if use_two_char
                            else f"Đang tạo ảnh ({idx + 1}/{req.count})..."
                        )
                    use_seed = (int(req.seed) + idx) if req.seed is not None else random.randint(1, 2**31 - 1)
                    wf = build_moss_t2i_workflow(
                        unet_name=models["unet_name"],
                        clip_name=models["clip_name"],
                        vae_name=models["vae_name"],
                        prompt=pass1_prompt,
                        negative_prompt=req.negative_prompt.strip(),
                        loras=[] if use_two_char else active_loras,
                        width=width,
                        height=height,
                        steps=use_steps,
                        cfg=use_cfg,
                        seed=use_seed,
                        use_lora_bypass=use_lora_bypass,
                        use_slg=use_slg,
                        sampler_name=("res_multistep" if use_slg else "er_sde"),
                    )
                    try:
                        png_bytes = client.queue_and_fetch_image(wf)
                        fname = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                        out_path = img_dir / fname
                        out_path.write_bytes(png_bytes)
                        if use_two_char:
                            pass1_path = _pass1_cache_path(settings.db_path, fname)
                            pass1_path.write_bytes(png_bytes)
                            if cancel_ev.is_set():
                                out_path.unlink(missing_ok=True)
                                pass1_path.unlink(missing_ok=True)
                                with _STUDIO_LOCK:
                                    job_state["status"] = "cancelled"
                                    job_state["current_label"] = "Đã dừng"
                                return
                            det = detect_faces_in_image(settings.db_path, out_path, max_faces=6)
                            faces = det.get("faces") or []
                            if faces:
                                ds_ids = [p.get("dataset_id") or None for p in char_profiles[:2]]
                                assigned = match_faces_to_datasets(settings.db_path, out_path, faces, ds_ids)
                                redraw_targets: list[tuple[list[float], dict[str, Any], dict[str, str]]] = []
                                for slot_i, f_idx in enumerate(assigned):
                                    if f_idx is None or f_idx >= len(faces):
                                        continue
                                    redraw_targets.append((faces[f_idx]["bbox"], active_loras[slot_i], char_profiles[slot_i]))
                                if redraw_targets:
                                    with Image.open(out_path) as base_pil:
                                        base_img = ImageOps.exif_transpose(base_pil).convert("RGB")
                                    def _set_p2_label(lbl: str) -> None:
                                        with _STUDIO_LOCK:
                                            job_state["current_label"] = lbl
                                    png_bytes = _run_face_redraw_passes(
                                        client,
                                        base_img,
                                        redraw_targets,
                                        models=models,
                                        steps=use_steps,
                                        cfg=use_cfg,
                                        denoise=0.58,
                                        crop_size=768,
                                        seed=use_seed,
                                        use_lora_bypass=use_lora_bypass,
                                        use_slg=use_slg,
                                        status_cb=_set_p2_label,
                                        all_scene_bboxes=[f["bbox"] for f in faces],
                                        scene_prompt=req.prompt.strip(),
                                    )
                                    out_path.write_bytes(png_bytes)
                        is_nsfw, nsfw_score = _detect_nsfw_safe(settings.db_path, out_path)
                        row = create_studio_image(
                            settings.db_path,
                            {
                                "filename": fname,
                                "mode": "create",
                                "preset_id": req.preset_id,
                                "preset_name": preset_name,
                                "prompt": req.prompt.strip(),
                                "negative_prompt": req.negative_prompt.strip(),
                                "loras": active_loras,
                                "width": width,
                                "height": height,
                                "steps": use_steps,
                                "cfg": use_cfg,
                                "seed": use_seed,
                                "source_image_id": None,
                                "is_nsfw": is_nsfw,
                                "nsfw_score": nsfw_score,
                            },
                        )
                        with _STUDIO_LOCK:
                            job_state["created_images"].append(decorate_studio_image(row))
                    except Exception as exc:
                        with _STUDIO_LOCK:
                            job_state["errors"].append(str(exc))
                    with _STUDIO_LOCK:
                        job_state["completed"] = idx + 1
            else:
                assert source_bytes is not None
                models = client.detect_flux2_models()
                src_mime = "image/jpeg" if source_ext in ("jpg", "jpeg") else f"image/{source_ext}"
                src_name = client.upload_image(f"studio_src_{uuid.uuid4().hex[:6]}.{source_ext}", source_bytes, content_type=src_mime)
                mask_name: str | None = None
                if mask_bytes:
                    upload_mask_bytes = _invert_mask_alpha_for_comfy(mask_bytes)
                    mask_name = client.upload_image(f"studio_mask_{uuid.uuid4().hex[:6]}.png", upload_mask_bytes, content_type="image/png")

                for idx in range(int(req.count)):
                    if cancel_ev.is_set():
                        with _STUDIO_LOCK:
                            job_state["status"] = "cancelled"
                            job_state["current_label"] = "Đã dừng"
                        return
                    with _STUDIO_LOCK:
                        job_state["current_label"] = f"Đang sửa ảnh ({idx + 1}/{req.count})..."
                    use_seed = (int(req.seed) + idx) if req.seed is not None else random.randint(1, 2**31 - 1)
                    wf = build_flux2_edit_workflow(
                        unet_name=models["unet_name"],
                        clip_name=models["clip_name"],
                        vae_name=models["vae_name"],
                        source_filename=src_name,
                        mask_filename=mask_name,
                        prompt=req.prompt.strip(),
                        negative_prompt=req.negative_prompt.strip(),
                        width=width,
                        height=height,
                        steps=steps,
                        cfg=cfg,
                        seed=use_seed,
                    )
                    try:
                        png_bytes = client.queue_and_fetch_image(wf)
                        fname = f"edit_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                        out_path = img_dir / fname
                        out_path.write_bytes(png_bytes)
                        is_nsfw, nsfw_score = _detect_nsfw_safe(settings.db_path, out_path)
                        row = create_studio_image(
                            settings.db_path,
                            {
                                "filename": fname,
                                "mode": "edit",
                                "preset_id": req.preset_id,
                                "preset_name": preset_name,
                                "prompt": req.prompt.strip(),
                                "negative_prompt": req.negative_prompt.strip(),
                                "loras": [],
                                "width": width,
                                "height": height,
                                "steps": steps,
                                "cfg": cfg,
                                "seed": use_seed,
                                "source_image_id": req.source_image_id,
                                "is_nsfw": is_nsfw,
                                "nsfw_score": nsfw_score,
                            },
                        )
                        with _STUDIO_LOCK:
                            job_state["created_images"].append(decorate_studio_image(row))
                    except Exception as exc:
                        with _STUDIO_LOCK:
                            job_state["errors"].append(str(exc))
                    with _STUDIO_LOCK:
                        job_state["completed"] = idx + 1

            with _STUDIO_LOCK:
                job_state["status"] = "done" if not job_state["errors"] else "done_with_errors"
                job_state["current_label"] = "Hoàn tất"
        except Exception as exc:
            with _STUDIO_LOCK:
                job_state["status"] = "failed"
                job_state["current_label"] = str(exc)
                job_state["errors"].append(str(exc))

    if sync_for_test:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name="studio-gen")
        t.start()

    return get_studio_job_status() or {}


def _calc_hires_dims(width: int, height: int, scale: float = 1.5) -> tuple[int, int]:
    """Compute target dimensions aligned to multiples of 16, capped at ~2.65 MP for 20 GB VRAM safety."""
    w = max(64, int(round((float(width) * float(scale)) / 16.0)) * 16)
    h = max(64, int(round((float(height) * float(scale)) / 16.0)) * 16)
    max_pixels = 2_650_000
    if w * h > max_pixels:
        ratio = (max_pixels / float(w * h)) ** 0.5
        w = max(64, int((w * ratio) // 16) * 16)
        h = max(64, int((h * ratio) // 16) * 16)
    return w, h


def start_studio_hires(
    settings: Settings,
    image_id: int,
    req: StudioHiresRequest,
    *,
    comfy_transport: httpx.BaseTransport | None = None,
    agent_transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    """Upscale an existing Studio image using MOSS-Image Hires Fix while preserving its exact LoRAs."""
    global _STUDIO_JOB
    with _STUDIO_LOCK:
        if _STUDIO_JOB and _STUDIO_JOB.get("status") in ("running", "cancelling"):
            raise RuntimeError("Đang xử lý ảnh khác, vui lòng chờ xong hoặc dừng trước.")

    src_row = get_studio_image(settings.db_path, image_id)
    if not src_row:
        raise KeyError("Không tìm thấy ảnh gốc trong Gallery.")
    src_path = resolve_safe_studio_file(settings.db_path, src_row["filename"])
    if not src_path.exists():
        raise FileNotFoundError("File ảnh gốc không còn trên ổ đĩa.")
    src_w = int(src_row["width"])
    src_h = int(src_row["height"])
    if src_w * src_h >= 2_200_000:
        raise ValueError("Ảnh này đã ở độ phân giải cao.")

    source_bytes = src_path.read_bytes()
    source_ext = src_path.suffix.lstrip(".") or "png"
    target_w, target_h = _calc_hires_dims(src_w, src_h, req.scale)
    pod_id, comfy_url = _resolve_studio_pod(settings, req.pod_id)

    cancel_ev = threading.Event()
    job_state: dict[str, Any] = {
        "job_id": uuid.uuid4().hex[:10],
        "mode": "hires",
        "pod_id": pod_id,
        "status": "running",
        "completed": 0,
        "total": 1,
        "current_label": f"Đang phóng to {target_w}×{target_h}...",
        "errors": [],
        "created_images": [],
        "cancel_event": cancel_ev,
    }
    with _STUDIO_LOCK:
        _STUDIO_JOB = job_state

    def _run() -> None:
        img_dir = studio_images_dir(settings.db_path)
        try:
            client = ComfyClient(comfy_url, transport=comfy_transport)
            models = client.detect_moss_models()
            use_lora_bypass = bool(
                any(k in models["unet_name"].lower() for k in ("int8", "convrot", "fp8"))
                and models.get("supports_lora_bypass")
            )
            use_slg = bool(models.get("supports_slg"))
            orig_loras = list(src_row.get("loras") or [])
            is_multi_lora = len(orig_loras) >= 2
            raw_prompt = str(src_row.get("prompt") or "")
            if is_multi_lora:
                workflow_loras: list[dict[str, Any]] = []
                saved_loras = orig_loras
                use_denoise = min(float(req.denoise), 0.25)
                train_jobs = list_train_jobs(settings.db_path, limit=100)
                ds_by_id = {d["id"]: d for d in list_datasets(settings.db_path)}
                profiles = [
                    _resolve_lora_character_profile(
                        settings, item, train_jobs, ds_by_id, extract_missing=False
                    )
                    for item in orig_loras
                    if isinstance(item, dict)
                ]
                hires_prompt = _rewrite_pass1_two_char_prompt(raw_prompt, profiles)
            else:
                active_loras: list[dict[str, Any]] = []
                if orig_loras:
                    with _STUDIO_LOCK:
                        job_state["current_label"] = "Đang đồng bộ LoRA lên Pod..."
                    active_loras = _ensure_loras_on_pod(
                        settings,
                        pod_id,
                        orig_loras,
                        models.get("available_loras") or [],
                        agent_transport=agent_transport,
                    )
                workflow_loras = active_loras
                saved_loras = active_loras
                use_denoise = float(req.denoise)
                hires_prompt = raw_prompt
            if cancel_ev.is_set():
                with _STUDIO_LOCK:
                    job_state["status"] = "cancelled"
                    job_state["current_label"] = "Đã dừng"
                return
            src_mime = "image/jpeg" if source_ext in ("jpg", "jpeg") else f"image/{source_ext}"
            src_name = client.upload_image(
                f"studio_hires_src_{uuid.uuid4().hex[:6]}.{source_ext}",
                source_bytes,
                content_type=src_mime,
            )
            use_steps = int(src_row.get("steps") or (30 if use_slg else 25))
            use_cfg = float(src_row.get("cfg") or (4.0 if use_slg else 2.5))
            use_seed = int(src_row.get("seed") or random.randint(1, 2**31 - 1))
            with _STUDIO_LOCK:
                job_state["current_label"] = f"Đang phóng to {target_w}×{target_h}..."
            wf = build_moss_hires_workflow(
                unet_name=models["unet_name"],
                clip_name=models["clip_name"],
                vae_name=models["vae_name"],
                source_filename=src_name,
                prompt=hires_prompt,
                negative_prompt=str(src_row.get("negative_prompt") or ""),
                loras=workflow_loras,
                width=target_w,
                height=target_h,
                steps=use_steps,
                cfg=use_cfg,
                denoise=use_denoise,
                seed=use_seed,
                use_lora_bypass=use_lora_bypass,
                use_slg=use_slg,
                sampler_name=("res_multistep" if use_slg else "er_sde"),
            )
            png_bytes = client.queue_and_fetch_image(wf, timeout_s=300.0)
            fname = f"hires_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            out_path = img_dir / fname
            out_path.write_bytes(png_bytes)
            is_nsfw, nsfw_score = _detect_nsfw_safe(settings.db_path, out_path)
            row = create_studio_image(
                settings.db_path,
                {
                    "filename": fname,
                    "mode": "create",
                    "preset_id": src_row["preset_id"],
                    "preset_name": src_row["preset_name"],
                    "prompt": raw_prompt,
                    "negative_prompt": str(src_row.get("negative_prompt") or ""),
                    "loras": saved_loras,
                    "width": target_w,
                    "height": target_h,
                    "steps": use_steps,
                    "cfg": use_cfg,
                    "seed": use_seed,
                    "source_image_id": image_id,
                    "is_nsfw": is_nsfw,
                    "nsfw_score": nsfw_score,
                },
            )
            with _STUDIO_LOCK:
                job_state["created_images"].append(decorate_studio_image(row))
                job_state["completed"] = 1
                job_state["status"] = "done"
                job_state["current_label"] = "Hoàn tất"
        except Exception as exc:
            with _STUDIO_LOCK:
                job_state["status"] = "failed"
                job_state["current_label"] = str(exc)
                job_state["errors"].append(str(exc))

    if sync_for_test:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name="studio-hires")
        t.start()

    return get_studio_job_status() or {}


def _resolve_lora_character_profile(
    settings: Settings,
    lora_item: dict[str, Any],
    train_jobs: list[dict[str, Any]],
    datasets_by_id: dict[str, dict[str, Any]],
    *,
    extract_missing: bool = True,
) -> dict[str, str]:
    lora_id = lora_item.get("id")
    lora_fname = str(lora_item.get("filename") or "").strip().lower()
    lora_name = str(lora_item.get("name") or "").strip().lower()
    saved_row = get_lora(settings.db_path, int(lora_id)) if lora_id is not None else None
    tws = [str(w).strip() for w in ((saved_row or {}).get("trigger_words") or []) if str(w).strip()]
    tw_lowers = {w.lower() for w in tws}

    matched_ds: dict[str, Any] | None = None
    for j in train_jobs:
        if str(j.get("mode") or "character") == "style":
            continue
        ds_id = str(j.get("dataset_id") or "")
        if not ds_id or ds_id not in datasets_by_id:
            continue
        j_lora_name = str(j.get("lora_name") or "").strip().lower()
        if lora_id is not None and j.get("saved_lora_id") == lora_id:
            matched_ds = datasets_by_id[ds_id]
            break
        if j_lora_name and (lora_fname.startswith(j_lora_name) or lora_name.startswith(j_lora_name)):
            matched_ds = datasets_by_id[ds_id]
            break
    if not matched_ds and tw_lowers:
        for d in datasets_by_id.values():
            if str(d.get("trigger_word") or "").strip().lower() in tw_lowers:
                matched_ds = d
                break

    if not matched_ds:
        return {
            "dataset_id": "",
            "trigger_word": tws[0] if tws else "",
            "subject_class": "",
            "appearance_profile": "",
        }

    ds_id = str(matched_ds["id"])
    prof = str(matched_ds.get("appearance_profile") or "").strip()
    if not prof and extract_missing:
        try:
            prof = extract_dataset_appearance_profile(settings, ds_id, force=False)
            matched_ds["appearance_profile"] = prof
        except Exception:
            prof = ""
    return {
        "dataset_id": ds_id,
        "trigger_word": str(matched_ds.get("trigger_word") or (tws[0] if tws else "")).strip(),
        "subject_class": str(matched_ds.get("subject_class") or "").strip(),
        "appearance_profile": prof,
    }


_PROPER_DEMONYMS = (
    "Southeast Asian",
    "East Asian",
    "Vietnamese",
    "Asian",
    "European",
    "African",
    "Korean",
    "Japanese",
    "Chinese",
)


def _format_desc_for_position(desc: str, prefix: str, start_idx: int) -> str:
    d = desc.strip().rstrip(".")
    if not d:
        return ""
    if re.search(r"\b(?:a|an)\s+(?:[a-z]+\s+){0,2}$", prefix, re.IGNORECASE):
        d = re.sub(r"^(?:a|an)\s+", "", d, flags=re.IGNORECASE)
    is_sent_start = start_idx == 0 or prefix.rstrip().endswith((".", "!", "?"))
    if is_sent_start:
        return d[0].upper() + d[1:]
    for dem in _PROPER_DEMONYMS:
        if d.startswith(dem):
            return d
    return d[0].lower() + d[1:]


def _rewrite_pass1_two_char_prompt(prompt: str, profiles: list[dict[str, str]]) -> str:
    """Deterministically replace character trigger words with SFW physical descriptions for Pass 1."""
    out = str(prompt or "").strip()
    if not out or not profiles:
        return out
    replaced_any = False
    fallback_descs: list[str] = []
    for p in profiles:
        tw = str(p.get("trigger_word") or "").strip()
        desc = str(p.get("appearance_profile") or p.get("subject_class") or "").strip().rstrip(".")
        if not desc:
            continue
        fallback_descs.append(desc)
        if not tw:
            continue
        pat_full = re.compile(
            rf"(?:\ba\s+)?(?:young\s+)?(?:man|woman|boy|girl)?\s*\b{re.escape(tw)}\b",
            re.IGNORECASE,
        )
        if pat_full.search(out):
            def _sub(match: re.Match[str], _desc: str = desc) -> str:
                return _format_desc_for_position(_desc, match.string[: match.start()], match.start())

            out = pat_full.sub(_sub, out, count=1)
            replaced_any = True
    if not replaced_any and fallback_descs:
        out = f"Two people: {' and '.join(fallback_descs)}. {out}"
    return re.sub(r"\s{2,}", " ", out).strip()


_PASS2_LIGHTING_KEYWORDS = (
    "35mm", "film", "grain", "light", "lamp", "sun", "night", "dawn", "dusk",
    "golden", "shadow", "warm", "cool", "neon", "window", "candle", "moody",
    "dim", "bright", "overcast", "editorial", "cinematic", "vintage", "rooftop",
    "train", "cafe", "bedroom", "outdoor", "indoor", "rain", "bokeh", "flash",
)

_PASS2_APPEARANCE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"\bluminous\s+fair\s+ivory\s+skin\b", "natural fair skin with subtle pores and realistic skin texture"),
    (r"\bfair\s+ivory\s+skin\b", "natural fair skin with subtle pores and realistic skin texture"),
    (r"\bluminous\b", "natural"),
    (r"\bporcelain\b", "natural"),
    (r"\bivory\b", "fair"),
    (r"\bsilky\b", "natural"),
    (r"\bplush\b", "soft"),
    (r"\bflawless\b", "natural"),
    (r"\bairbrushed\b", "unretouched"),
    (r"\bphotorealistic\b", "candid film photograph"),
)

_PASS2_NEGATIVE_PROMPT = (
    "plastic skin, waxy skin, airbrushed, smooth doll face, beauty filter, "
    "over-smoothed, porcelain skin, CGI, 3d render, worst quality, blurry, watermark, distorted face"
)


def _sanitize_pass2_appearance(text: str) -> str:
    out = str(text or "").strip()
    if not out:
        return ""
    for pat, repl in _PASS2_APPEARANCE_REPLACEMENTS:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip()


def _extract_scene_lighting_cue(scene_prompt: str, trigger_words: list[str] | None = None) -> str:
    raw = str(scene_prompt or "").strip()
    if not raw:
        return "matching surrounding scene lighting and natural film grain"
    tw_list = [str(w).strip() for w in (trigger_words or []) if str(w).strip()]
    clauses = re.split(r"[.;\n,]+", raw)
    matched: list[str] = []
    seen: set[str] = set()
    total_len = 0
    for c in clauses:
        cl = c.strip()
        if not cl:
            continue
        low = cl.lower()
        if not any(k in low for k in _PASS2_LIGHTING_KEYWORDS):
            continue
        for tw in tw_list:
            cl = re.sub(rf"\b{re.escape(tw)}\b", "", cl, flags=re.IGNORECASE)
        cl = re.sub(r"\s{2,}", " ", cl).strip(" ,.-")
        if not cl:
            continue
        key = cl.lower()
        if key in seen:
            continue
        if total_len + len(cl) > 200 and matched:
            break
        seen.add(key)
        matched.append(cl)
        total_len += len(cl) + 2
    if not matched:
        return "matching surrounding scene lighting and natural film grain"
    return ", ".join(matched)


def _match_patch_color_to_reference(
    patch: Image.Image,
    ref: Image.Image,
    region_mask: Image.Image,
    *,
    strength: float = 0.45,
) -> Image.Image:
    p_arr = np.asarray(patch.convert("RGB"), dtype=np.float32)
    r_arr = np.asarray(ref.convert("RGB").resize(patch.size, Image.Resampling.LANCZOS), dtype=np.float32)
    m_arr = np.asarray(region_mask.convert("L").resize(patch.size, Image.Resampling.NEAREST)) > 128
    if int(m_arr.sum()) < 32:
        return patch
    p_sel = p_arr[m_arr]
    r_sel = r_arr[m_arr]
    p_std = p_sel.std(axis=0)
    r_std = r_sel.std(axis=0)
    if float(r_std.mean()) < 3.0 or float(p_std.mean()) < 3.0:
        return patch
    p_mean = p_sel.mean(axis=0)
    r_mean = r_sel.mean(axis=0)
    scale = np.clip(r_std / np.maximum(p_std, 1.0), 0.75, 1.35)
    matched = (p_arr - p_mean) * scale + r_mean
    blended = np.clip(p_arr * (1.0 - float(strength)) + matched * float(strength), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _invert_mask_alpha_for_comfy(mask_bytes: bytes) -> bytes:
    """ComfyUI LoadImageMask(channel='alpha') reads (1 - alpha); invert browser mask alpha."""
    try:
        with Image.open(io.BytesIO(mask_bytes)) as im:
            rgba = im.convert("RGBA")
            r, g, b, a = rgba.split()
            inv_a = ImageOps.invert(a)
            out_img = Image.merge("RGBA", (r, g, b, inv_a))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return mask_bytes


def _decode_and_crop_mask_region(
    img: Image.Image,
    mask_bytes: bytes,
    *,
    target_size: int = 768,
    pad_scale: float = 2.2,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Extract painted mask region, crop a square context window around it, and feather the mask."""
    w, h = img.size
    with Image.open(io.BytesIO(mask_bytes)) as raw_mask:
        if "A" in raw_mask.getbands():
            alpha = raw_mask.getchannel("A")
        else:
            alpha = raw_mask.convert("L")
        mask_l = alpha.resize((w, h), Image.Resampling.LANCZOS)
    mask_arr = np.asarray(mask_l) > 16
    ys, xs = np.where(mask_arr)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Chưa tô vùng cần sửa trên ảnh.")
    mx1, mx2 = int(xs.min()), int(xs.max())
    my1, my2 = int(ys.min()), int(ys.max())
    mw = max(16.0, float(mx2 - mx1 + 1))
    mh = max(16.0, float(my2 - my1 + 1))
    cx = (mx1 + mx2) * 0.5
    cy = (my1 + my2) * 0.5
    side = min(float(min(w, h)), max(max(mw, mh) * float(pad_scale), 256.0))
    half = side * 0.5
    left = cx - half
    top = cy - half
    if left < 0:
        left = 0.0
    if top < 0:
        top = 0.0
    if left + side > w:
        left = float(w) - side
    if top + side > h:
        top = float(h) - side
    ix1 = max(0, int(round(left)))
    iy1 = max(0, int(round(top)))
    ix2 = min(w, max(ix1 + 16, int(round(left + side))))
    iy2 = min(h, max(iy1 + 16, int(round(top + side))))
    cw = max(1, ix2 - ix1)
    ch = max(1, iy2 - iy1)
    t_size = max(512, min(1024, (int(target_size) // 16) * 16))
    crop_pil = img.crop((ix1, iy1, ix2, iy2)).resize((t_size, t_size), Image.Resampling.LANCZOS)
    mask_crop_l = mask_l.crop((ix1, iy1, ix2, iy2))
    blur_r = max(4, int(min(cw, ch) * 0.035))
    mask_crop_l = mask_crop_l.filter(ImageFilter.GaussianBlur(radius=blur_r))
    return crop_pil, mask_crop_l, (ix1, iy1, ix2, iy2)


def _composite_masked_crop(
    base_img: Image.Image,
    redrawn_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask_crop_l: Image.Image,
) -> Image.Image:
    """Blend redrawn crop back strictly inside mask_crop_l, keeping exterior pixels bit-identical."""
    ix1, iy1, ix2, iy2 = crop_box
    cw = max(1, ix2 - ix1)
    ch = max(1, iy2 - iy1)
    patch = redrawn_crop.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
    base_region = base_img.crop((ix1, iy1, ix2, iy2))
    border_mask = ImageOps.invert(mask_crop_l.convert("L"))
    patch = _match_patch_color_to_reference(patch, base_region, border_mask, strength=0.35)
    out = base_img.copy()
    out.paste(patch, (ix1, iy1), mask_crop_l.convert("L"))
    return out


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _crop_face_region(
    img: Image.Image,
    bbox: list[float],
    target_size: int = 768,
    pad_scale: float = 2.35,
    other_bboxes: list[list[float]] | None = None,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop a square head+hair+neck region around bbox and resize to target_size (multiple of 16)."""
    w, h = img.size
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(16.0, x2 - x1)
    bh = max(16.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5 - 0.12 * bh
    base_side = max(bw, bh) * float(pad_scale)
    side = base_side
    if other_bboxes:
        min_dist = float("inf")
        for ob in other_bboxes:
            ox1, oy1, ox2, oy2 = [float(v) for v in ob]
            ocx = (ox1 + ox2) * 0.5
            ocy = (oy1 + oy2) * 0.5
            dist = ((cx - ocx) ** 2 + (cy - ocy) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
        if min_dist < base_side * 0.9:
            side = min(base_side, max(max(bw, bh) * 1.55, min_dist * 1.85))
    side = min(side, float(min(w, h)))
    half = side * 0.5
    left = cx - half
    top = cy - half
    if left < 0:
        left = 0.0
    if top < 0:
        top = 0.0
    if left + side > w:
        left = float(w) - side
    if top + side > h:
        top = float(h) - side
    ix1 = max(0, int(round(left)))
    iy1 = max(0, int(round(top)))
    ix2 = min(w, max(ix1 + 16, int(round(left + side))))
    iy2 = min(h, max(iy1 + 16, int(round(top + side))))
    t_size = max(512, min(1024, (int(target_size) // 16) * 16))
    cropped = img.crop((ix1, iy1, ix2, iy2)).resize((t_size, t_size), Image.Resampling.LANCZOS)
    return cropped, (ix1, iy1, ix2, iy2)


def _composite_face_crop(
    base_img: Image.Image,
    redrawn_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    face_bbox: list[float] | None = None,
    exclude_bboxes: list[list[float]] | None = None,
) -> Image.Image:
    """Blend redrawn_crop smoothly back onto base_img using a tight head mask that protects other faces."""
    ix1, iy1, ix2, iy2 = crop_box
    cw = max(1, ix2 - ix1)
    ch = max(1, iy2 - iy1)
    patch = redrawn_crop.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
    mask = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(mask)
    if face_bbox is not None:
        fx1, fy1, fx2, fy2 = [float(v) for v in face_bbox]
        fbw = max(16.0, fx2 - fx1)
        fbh = max(16.0, fy2 - fy1)
        ex1 = max(int(cw * 0.06), int(round((fx1 - ix1) - 0.38 * fbw)))
        ex2 = min(int(cw * 0.94), int(round((fx2 - ix1) + 0.38 * fbw)))
        ey1 = max(int(ch * 0.06), int(round((fy1 - iy1) - 0.55 * fbh)))
        ey2 = min(int(ch * 0.94), int(round((fy2 - iy1) + 0.25 * fbh)))
        if ex2 <= ex1:
            ex1, ex2 = int(cw * 0.12), max(int(cw * 0.12) + 1, int(cw * 0.88))
        if ey2 <= ey1:
            ey1, ey2 = int(ch * 0.12), max(int(ch * 0.12) + 1, int(ch * 0.88))
        draw.ellipse((ex1, ey1, ex2, ey2), fill=255)
    else:
        mx = int(cw * 0.12)
        my = int(ch * 0.12)
        draw.ellipse((mx, my, max(mx + 1, cw - mx), max(my + 1, ch - my)), fill=255)

    if exclude_bboxes:
        for ob in exclude_bboxes:
            ox1, oy1, ox2, oy2 = [float(v) for v in ob]
            obw = max(1.0, ox2 - ox1)
            obh = max(1.0, oy2 - oy1)
            lx1 = int(round((ox1 - ix1) - 0.12 * obw))
            ly1 = int(round((oy1 - iy1) - 0.15 * obh))
            lx2 = int(round((ox2 - ix1) + 0.12 * obw))
            ly2 = int(round((oy2 - iy1) + 0.15 * obh))
            if lx2 > lx1 and ly2 > ly1:
                draw.ellipse((lx1, ly1, lx2, ly2), fill=0)

    blur_r = max(6, int(min(cw, ch) * 0.05))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

    if exclude_bboxes:
        guard = Image.new("L", (cw, ch), 255)
        gdraw = ImageDraw.Draw(guard)
        for ob in exclude_bboxes:
            ox1, oy1, ox2, oy2 = [float(v) for v in ob]
            lx1 = int(round(ox1 - ix1))
            ly1 = int(round(oy1 - iy1))
            lx2 = int(round(ox2 - ix1))
            ly2 = int(round(oy2 - iy1))
            if lx2 > lx1 and ly2 > ly1:
                gdraw.rectangle((lx1, ly1, lx2, ly2), fill=0)
        guard = guard.filter(ImageFilter.GaussianBlur(radius=2))
        gdraw_hard = ImageDraw.Draw(guard)
        for ob in exclude_bboxes:
            ox1, oy1, ox2, oy2 = [float(v) for v in ob]
            obw = max(1.0, ox2 - ox1)
            obh = max(1.0, oy2 - oy1)
            hx1 = int(round((ox1 - ix1) + 0.05 * obw))
            hy1 = int(round((oy1 - iy1) + 0.05 * obh))
            hx2 = int(round((ox2 - ix1) - 0.05 * obw))
            hy2 = int(round((oy2 - iy1) - 0.05 * obh))
            if hx2 > hx1 and hy2 > hy1:
                gdraw_hard.rectangle((hx1, hy1, hx2, hy2), fill=0)
        mask = ImageChops.multiply(mask, guard)

    base_region = base_img.crop((ix1, iy1, ix2, iy2))
    patch = _match_patch_color_to_reference(patch, base_region, mask, strength=0.45)
    out = base_img.copy()
    out.paste(patch, (ix1, iy1), mask)
    return out


def _run_face_redraw_passes(
    client: ComfyClient,
    base_img: Image.Image,
    targets_with_profiles: list[tuple[list[float], dict[str, Any], dict[str, str]]],
    *,
    models: dict[str, Any],
    steps: int,
    cfg: float,
    denoise: float,
    crop_size: int,
    seed: int,
    use_lora_bypass: bool,
    use_slg: bool,
    status_cb: Callable[[str], None] | None = None,
    all_scene_bboxes: list[list[float]] | None = None,
    crop_source_img: Image.Image | None = None,
    scene_prompt: str = "",
) -> bytes:
    """Run sequential single-LoRA img2img redraws from a clean base image and composite without overlap."""
    working = base_img.convert("RGB").copy()
    if crop_source_img is not None:
        cand = crop_source_img.convert("RGB")
        source_clean = cand if cand.size == working.size else working.copy()
    else:
        source_clean = working.copy()
    scene_boxes = list(all_scene_bboxes) if all_scene_bboxes else [b for b, _, _ in targets_with_profiles]
    pass2_cfg = min(float(cfg), 2.8)
    tw_all = [str(p.get("trigger_word") or "") for _, _, p in targets_with_profiles]
    lighting_cue = _extract_scene_lighting_cue(scene_prompt, tw_all)
    total = len(targets_with_profiles)
    for i, (bbox, lora_item, profile) in enumerate(targets_with_profiles):
        if status_cb:
            name_lbl = lora_item.get("name") or profile.get("trigger_word") or f"#{i + 1}"
            status_cb(f"Pass 2 · Vẽ mặt {i + 1}/{total} ({name_lbl})...")
        other_bboxes = [ob for ob in scene_boxes if _bbox_iou(ob, bbox) < 0.5]
        crop_pil, crop_box = _crop_face_region(
            source_clean,
            bbox,
            target_size=crop_size,
            other_bboxes=other_bboxes,
        )
        buf = io.BytesIO()
        crop_pil.save(buf, format="PNG")
        up_name = client.upload_image(
            f"studio_face_{uuid.uuid4().hex[:6]}_{i}.png",
            buf.getvalue(),
            content_type="image/png",
        )
        p_parts = [
            str(profile.get("trigger_word") or "").strip(),
            str(profile.get("subject_class") or "").strip(),
            _sanitize_pass2_appearance(str(profile.get("appearance_profile") or "")).rstrip("."),
            lighting_cue,
            "raw candid photograph, natural skin pores, unretouched realistic skin texture, subtle imperfections, sharp focus on eyes",
        ]
        face_prompt = ", ".join(p for p in p_parts if p)
        wf = build_moss_hires_workflow(
            unet_name=models["unet_name"],
            clip_name=models["clip_name"],
            vae_name=models["vae_name"],
            source_filename=up_name,
            prompt=face_prompt,
            negative_prompt=_PASS2_NEGATIVE_PROMPT,
            loras=[lora_item],
            width=crop_pil.size[0],
            height=crop_pil.size[1],
            steps=steps,
            cfg=pass2_cfg,
            denoise=float(denoise),
            seed=int(seed) + i + 1,
            use_lora_bypass=use_lora_bypass,
            use_slg=use_slg,
            sampler_name=("res_multistep" if use_slg else "er_sde"),
        )
        out_bytes = client.queue_and_fetch_image(wf)
        with Image.open(io.BytesIO(out_bytes)) as redrawn_pil:
            working = _composite_face_crop(
                working,
                redrawn_pil,
                crop_box,
                face_bbox=bbox,
                exclude_bboxes=other_bboxes,
            )
    final_buf = io.BytesIO()
    working.save(final_buf, format="PNG")
    return final_buf.getvalue()


def detect_studio_image_faces(settings: Settings, image_id: int) -> dict[str, Any]:
    row = get_studio_image(settings.db_path, image_id)
    if not row:
        raise KeyError("Không tìm thấy ảnh trong Gallery.")
    img_path = resolve_safe_studio_file(settings.db_path, row["filename"])
    if not img_path.exists():
        raise FileNotFoundError("File ảnh không còn trên ổ đĩa.")
    clean_p1 = _find_clean_pass1_path(settings.db_path, row)
    det = detect_faces_in_image(settings.db_path, img_path, max_faces=6)
    faces = det.get("faces") or []
    img_loras = [l for l in (row.get("loras") or []) if isinstance(l, dict) and l.get("id") is not None]
    suggested: list[int | None] = [None] * len(faces)
    if faces and img_loras:
        train_jobs = list_train_jobs(settings.db_path, limit=100)
        ds_by_id = {d["id"]: d for d in list_datasets(settings.db_path)}
        ds_ids: list[str | None] = []
        for l in img_loras:
            prof = _resolve_lora_character_profile(
                settings, l, train_jobs, ds_by_id, extract_missing=False
            )
            ds_ids.append(prof.get("dataset_id") or None)
        match_img_path = img_path
        match_faces = faces
        if clean_p1 and clean_p1.exists():
            try:
                p1_det = detect_faces_in_image(settings.db_path, clean_p1, max_faces=6)
                p1_faces = p1_det.get("faces") or []
                if len(p1_faces) == len(faces):
                    match_img_path = clean_p1
                    match_faces = p1_faces
            except Exception:
                pass
        assigned = match_faces_to_datasets(settings.db_path, match_img_path, match_faces, ds_ids)
        for slot_i, f_idx in enumerate(assigned):
            if f_idx is not None and 0 <= f_idx < len(suggested):
                suggested[f_idx] = int(img_loras[slot_i]["id"])
    return {
        "image_id": image_id,
        "width": det["width"],
        "height": det["height"],
        "faces": faces,
        "suggested_lora_ids": suggested,
        "has_clean_pass1": bool(clean_p1 is not None),
    }


def start_studio_face_redraw(
    settings: Settings,
    image_id: int,
    req: StudioFaceRedrawRequest,
    *,
    comfy_transport: httpx.BaseTransport | None = None,
    agent_transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    global _STUDIO_JOB
    with _STUDIO_LOCK:
        if _STUDIO_JOB and _STUDIO_JOB.get("status") in ("running", "cancelling"):
            raise RuntimeError("Đang tạo ảnh khác, vui lòng chờ xong hoặc dừng trước.")

    src_row = get_studio_image(settings.db_path, image_id)
    if not src_row:
        raise KeyError("Không tìm thấy ảnh gốc trong Gallery.")
    src_path = resolve_safe_studio_file(settings.db_path, src_row["filename"])
    if not src_path.exists():
        raise FileNotFoundError("File ảnh gốc không còn trên ổ đĩa.")

    active_targets = [t for t in req.targets if t.lora_id is not None and float(t.strength) > 0]
    if not active_targets:
        raise ValueError("Cần chọn ít nhất 1 khuôn mặt gắn LoRA để vẽ lại.")

    pod_id, comfy_url = _resolve_studio_pod(settings, req.pod_id)
    src_bytes = src_path.read_bytes()

    lora_specs: list[dict[str, Any]] = []
    seen_lora_ids: set[int] = set()
    for t in active_targets:
        saved = get_lora(settings.db_path, int(t.lora_id))  # type: ignore[arg-type]
        if not saved:
            raise KeyError(f"Không tìm thấy LoRA #{t.lora_id}.")
        if int(saved["id"]) not in seen_lora_ids:
            seen_lora_ids.add(int(saved["id"]))
            lora_specs.append(
                {
                    "id": int(saved["id"]),
                    "name": saved["name"],
                    "filename": saved["filename"],
                    "strength": float(t.strength),
                }
            )

    cancel_ev = threading.Event()
    job_state: dict[str, Any] = {
        "job_id": uuid.uuid4().hex[:10],
        "mode": "face_redraw",
        "pod_id": pod_id,
        "status": "running",
        "completed": 0,
        "total": len(active_targets),
        "current_label": "Đang chuẩn bị vẽ lại khuôn mặt...",
        "errors": [],
        "created_images": [],
        "cancel_event": cancel_ev,
    }
    with _STUDIO_LOCK:
        _STUDIO_JOB = job_state

    def _run() -> None:
        img_dir = studio_images_dir(settings.db_path)
        try:
            client = ComfyClient(comfy_url, transport=comfy_transport)
            models = client.detect_moss_models()
            use_lora_bypass = bool(
                any(k in models["unet_name"].lower() for k in ("int8", "convrot", "fp8"))
                and models.get("supports_lora_bypass")
            )
            use_slg = bool(models.get("supports_slg"))
            with _STUDIO_LOCK:
                job_state["current_label"] = "Đang đồng bộ LoRA lên Pod..."
            synced_loras = _ensure_loras_on_pod(
                settings,
                pod_id,
                lora_specs,
                models.get("available_loras") or [],
                agent_transport=agent_transport,
            )
            synced_by_id = {int(l["id"]): l for l in synced_loras if l.get("id") is not None}

            train_jobs = list_train_jobs(settings.db_path, limit=100)
            ds_by_id = {d["id"]: d for d in list_datasets(settings.db_path)}
            targets_with_profiles: list[tuple[list[float], dict[str, Any], dict[str, str]]] = []
            used_loras: list[dict[str, Any]] = []
            for t in active_targets:
                base_l = synced_by_id[int(t.lora_id)]  # type: ignore[arg-type]
                item = {**base_l, "strength": float(t.strength)}
                prof = _resolve_lora_character_profile(settings, item, train_jobs, ds_by_id)
                targets_with_profiles.append((list(t.bbox), item, prof))
                used_loras.append(item)

            use_steps = int(req.steps or src_row.get("steps") or (30 if use_slg else 25))
            use_cfg = float(req.cfg or src_row.get("cfg") or (4.0 if use_slg else 2.5))
            use_seed = int(req.seed if req.seed is not None else (src_row.get("seed") or random.randint(1, 2**31 - 1)))

            with Image.open(io.BytesIO(src_bytes)) as pil_src:
                src_img = ImageOps.exif_transpose(pil_src).convert("RGB")

            def _set_lbl(lbl: str) -> None:
                with _STUDIO_LOCK:
                    job_state["current_label"] = lbl

            all_scene_bboxes: list[list[float]] | None = None
            try:
                det_scene = detect_faces_in_image(settings.db_path, src_path, max_faces=6)
                detected_boxes = [f["bbox"] for f in (det_scene.get("faces") or [])]
                if detected_boxes:
                    all_scene_bboxes = detected_boxes
            except Exception:
                all_scene_bboxes = None

            base_img = src_img
            crop_source_img: Image.Image | None = None
            clean_p1 = _find_clean_pass1_path(settings.db_path, src_row)
            if clean_p1 and clean_p1.exists():
                try:
                    with Image.open(clean_p1) as pil_p1:
                        p1_img = ImageOps.exif_transpose(pil_p1).convert("RGB")
                    if p1_img.size == src_img.size:
                        crop_source_img = p1_img
                        if all_scene_bboxes and len(active_targets) >= len(all_scene_bboxes):
                            base_img = p1_img
                except Exception:
                    crop_source_img = None

            out_bytes = _run_face_redraw_passes(
                client,
                base_img,
                targets_with_profiles,
                models=models,
                steps=use_steps,
                cfg=use_cfg,
                denoise=float(req.denoise),
                crop_size=int(req.crop_size),
                seed=use_seed,
                use_lora_bypass=use_lora_bypass,
                use_slg=use_slg,
                status_cb=_set_lbl,
                all_scene_bboxes=all_scene_bboxes,
                crop_source_img=crop_source_img,
                scene_prompt=str(src_row.get("prompt") or ""),
            )
            fname = f"faces_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            out_path = img_dir / fname
            out_path.write_bytes(out_bytes)
            is_nsfw, nsfw_score = _detect_nsfw_safe(settings.db_path, out_path)
            row = create_studio_image(
                settings.db_path,
                {
                    "filename": fname,
                    "mode": "create",
                    "preset_id": src_row["preset_id"],
                    "preset_name": src_row["preset_name"],
                    "prompt": str(src_row.get("prompt") or ""),
                    "negative_prompt": str(src_row.get("negative_prompt") or ""),
                    "loras": used_loras,
                    "width": int(base_img.size[0]),
                    "height": int(base_img.size[1]),
                    "steps": use_steps,
                    "cfg": use_cfg,
                    "seed": use_seed,
                    "source_image_id": image_id,
                    "is_nsfw": is_nsfw,
                    "nsfw_score": nsfw_score,
                },
            )
            with _STUDIO_LOCK:
                job_state["created_images"].append(decorate_studio_image(row))
                job_state["completed"] = len(active_targets)
                job_state["status"] = "done"
                job_state["current_label"] = "Hoàn tất"
        except Exception as exc:
            with _STUDIO_LOCK:
                job_state["status"] = "failed"
                job_state["current_label"] = str(exc)
                job_state["errors"].append(str(exc))

    if sync_for_test:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name="studio-face-redraw")
        t.start()

    return get_studio_job_status() or {}


def start_studio_inpaint(
    settings: Settings,
    image_id: int,
    req: StudioInpaintRequest,
    *,
    comfy_transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    """Run local masked MOSS crop-inpaint on the active MOSS Pod and save new Gallery image(s)."""
    global _STUDIO_JOB
    with _STUDIO_LOCK:
        if _STUDIO_JOB and _STUDIO_JOB.get("status") in ("running", "cancelling"):
            raise RuntimeError("Đang xử lý ảnh khác, vui lòng chờ xong hoặc dừng trước.")

    src_row = get_studio_image(settings.db_path, image_id)
    if not src_row:
        raise KeyError("Không tìm thấy ảnh gốc trong Gallery.")
    src_path = resolve_safe_studio_file(settings.db_path, src_row["filename"])
    if not src_path.exists():
        raise FileNotFoundError("File ảnh gốc không còn trên ổ đĩa.")

    mask_bytes, _ = _decode_data_url(req.mask_image_b64)
    with Image.open(src_path) as pil_src:
        src_img = ImageOps.exif_transpose(pil_src).convert("RGB")
    crop_pil, mask_crop_l, crop_box = _decode_and_crop_mask_region(
        src_img,
        mask_bytes,
        target_size=int(req.crop_size),
    )

    pod_id, comfy_url = _resolve_studio_pod(settings, req.pod_id)

    cancel_ev = threading.Event()
    job_state: dict[str, Any] = {
        "job_id": uuid.uuid4().hex[:10],
        "mode": "edit",
        "pod_id": pod_id,
        "status": "running",
        "completed": 0,
        "total": int(req.count),
        "current_label": f"Đang sửa vùng (1/{req.count})...",
        "errors": [],
        "created_images": [],
        "cancel_event": cancel_ev,
    }
    with _STUDIO_LOCK:
        _STUDIO_JOB = job_state

    def _run() -> None:
        img_dir = studio_images_dir(settings.db_path)
        try:
            client = ComfyClient(comfy_url, transport=comfy_transport)
            models = client.detect_moss_models()
            use_lora_bypass = bool(
                any(k in models["unet_name"].lower() for k in ("int8", "convrot", "fp8"))
                and models.get("supports_lora_bypass")
            )
            use_slg = bool(models.get("supports_slg"))
            crop_buf = io.BytesIO()
            crop_pil.save(crop_buf, format="PNG")
            up_name = client.upload_image(
                f"studio_inpaint_{uuid.uuid4().hex[:6]}.png",
                crop_buf.getvalue(),
                content_type="image/png",
            )
            lighting_cue = _extract_scene_lighting_cue(str(src_row.get("prompt") or ""))
            user_prompt = req.prompt.strip()
            if user_prompt:
                inpaint_prompt = (
                    f"{user_prompt.rstrip('.')}, {lighting_cue}, "
                    "raw candid photograph, natural anatomy, realistic texture, seamless lighting and film grain"
                )
            else:
                inpaint_prompt = (
                    "natural realistic human hand with five well-proportioned fingers, natural skin texture, "
                    f"{lighting_cue}, raw candid photograph, seamless lighting and film grain"
                )
            neg_base = (
                "extra fingers, fused fingers, deformed hand, mutated hands, missing fingers, "
                "bad anatomy, plastic skin, waxy, blurry, watermark"
            )
            neg_prompt = f"{neg_base}, {req.negative_prompt.strip()}" if req.negative_prompt.strip() else neg_base
            use_steps = int(req.steps or (30 if use_slg else 25))
            use_cfg = min(float(req.cfg or 3.0), 3.2)
            base_seed = int(req.seed) if req.seed is not None else random.randint(1, 2**31 - 1)
            orig_loras = list(src_row.get("loras") or [])

            for idx in range(int(req.count)):
                if cancel_ev.is_set():
                    with _STUDIO_LOCK:
                        job_state["status"] = "cancelled"
                        job_state["current_label"] = "Đã dừng"
                    return
                with _STUDIO_LOCK:
                    job_state["current_label"] = f"Đang sửa vùng ({idx + 1}/{req.count})..."
                use_seed = base_seed + idx
                wf = build_moss_hires_workflow(
                    unet_name=models["unet_name"],
                    clip_name=models["clip_name"],
                    vae_name=models["vae_name"],
                    source_filename=up_name,
                    prompt=inpaint_prompt,
                    negative_prompt=neg_prompt,
                    loras=[],
                    width=crop_pil.size[0],
                    height=crop_pil.size[1],
                    steps=use_steps,
                    cfg=use_cfg,
                    denoise=float(req.denoise),
                    seed=use_seed,
                    use_lora_bypass=use_lora_bypass,
                    use_slg=use_slg,
                    sampler_name=("res_multistep" if use_slg else "er_sde"),
                )
                try:
                    redrawn_bytes = client.queue_and_fetch_image(wf)
                    with Image.open(io.BytesIO(redrawn_bytes)) as redrawn_pil:
                        composited = _composite_masked_crop(src_img, redrawn_pil, crop_box, mask_crop_l)
                    out_buf = io.BytesIO()
                    composited.save(out_buf, format="PNG")
                    fname = f"inpaint_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                    out_path = img_dir / fname
                    out_path.write_bytes(out_buf.getvalue())
                    is_nsfw, nsfw_score = _detect_nsfw_safe(settings.db_path, out_path)
                    row = create_studio_image(
                        settings.db_path,
                        {
                            "filename": fname,
                            "mode": "edit",
                            "preset_id": src_row["preset_id"],
                            "preset_name": src_row["preset_name"],
                            "prompt": user_prompt or str(src_row.get("prompt") or ""),
                            "negative_prompt": req.negative_prompt.strip(),
                            "loras": orig_loras,
                            "width": int(src_img.size[0]),
                            "height": int(src_img.size[1]),
                            "steps": use_steps,
                            "cfg": use_cfg,
                            "seed": use_seed,
                            "source_image_id": image_id,
                            "is_nsfw": is_nsfw,
                            "nsfw_score": nsfw_score,
                        },
                    )
                    with _STUDIO_LOCK:
                        job_state["created_images"].append(decorate_studio_image(row))
                except Exception as exc:
                    with _STUDIO_LOCK:
                        job_state["errors"].append(str(exc))
                with _STUDIO_LOCK:
                    job_state["completed"] = idx + 1

            with _STUDIO_LOCK:
                job_state["status"] = "done" if not job_state["errors"] else "done_with_errors"
                job_state["current_label"] = "Hoàn tất"
        except Exception as exc:
            with _STUDIO_LOCK:
                job_state["status"] = "failed"
                job_state["current_label"] = str(exc)
                job_state["errors"].append(str(exc))

    if sync_for_test:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name="studio-inpaint")
        t.start()

    return get_studio_job_status() or {}
