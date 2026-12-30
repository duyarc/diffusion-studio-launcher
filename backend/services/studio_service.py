"""Studio orchestration service for Tab 3 (MOSS-Image T2I + FLUX.2 Klein 9B Edit)."""

from __future__ import annotations

import base64
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings
from backend.db import (
    create_studio_image,
    delete_studio_image,
    get_lora,
    get_pod_session,
    get_preset,
    get_studio_image,
    list_pod_sessions,
    list_studio_images,
)
from backend.models import HotLoadLoraRequest, StudioGenerateRequest, StudioHiresRequest
from backend.services.comfy_client import (
    ComfyClient,
    build_flux2_edit_workflow,
    build_moss_hires_workflow,
    build_moss_t2i_workflow,
)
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


def remove_studio_image(settings: Settings, image_id: int) -> bool:
    row = get_studio_image(settings.db_path, image_id)
    if not row:
        return False
    try:
        path = resolve_safe_studio_file(settings.db_path, row["filename"])
        path.unlink(missing_ok=True)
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
                active_loras: list[dict[str, Any]] = []
                if req.loras:
                    with _STUDIO_LOCK:
                        job_state["current_label"] = "Đang đồng bộ LoRA lên Pod..."
                    active_loras = _ensure_loras_on_pod(
                        settings,
                        pod_id,
                        req.loras,
                        models.get("available_loras") or [],
                        agent_transport=agent_transport,
                    )
                for idx in range(int(req.count)):
                    if cancel_ev.is_set():
                        with _STUDIO_LOCK:
                            job_state["status"] = "cancelled"
                            job_state["current_label"] = "Đã dừng"
                        return
                    with _STUDIO_LOCK:
                        job_state["current_label"] = f"Đang tạo ảnh ({idx + 1}/{req.count})..."
                    use_seed = (int(req.seed) + idx) if req.seed is not None else random.randint(1, 2**31 - 1)
                    wf = build_moss_t2i_workflow(
                        unet_name=models["unet_name"],
                        clip_name=models["clip_name"],
                        vae_name=models["vae_name"],
                        prompt=req.prompt.strip(),
                        negative_prompt=req.negative_prompt.strip(),
                        loras=active_loras,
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
                    mask_name = client.upload_image(f"studio_mask_{uuid.uuid4().hex[:6]}.png", mask_bytes, content_type="image/png")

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
                prompt=str(src_row.get("prompt") or ""),
                negative_prompt=str(src_row.get("negative_prompt") or ""),
                loras=active_loras,
                width=target_w,
                height=target_h,
                steps=use_steps,
                cfg=use_cfg,
                denoise=float(req.denoise),
                seed=use_seed,
                use_lora_bypass=use_lora_bypass,
                use_slg=use_slg,
                sampler_name=("res_multistep" if use_slg else "er_sde"),
            )
            png_bytes = client.queue_and_fetch_image(wf)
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
                    "prompt": str(src_row.get("prompt") or ""),
                    "negative_prompt": str(src_row.get("negative_prompt") or ""),
                    "loras": active_loras,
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
