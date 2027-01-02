"""Dataset storage, shot packs, caption .txt sync, and background FLUX.2 Klein 9B batch generation."""

from __future__ import annotations

import mimetypes
import random
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings
from backend.db import (
    create_dataset_image,
    get_dataset,
    get_dataset_image,
    list_dataset_images,
    list_pod_sessions,
    update_dataset,
    update_dataset_image,
)
from backend.models import DatasetGenerateRequest
from backend.services.comfy_client import ComfyClient, build_flux2_multiref_workflow

SHOT_PACKS: dict[str, dict[str, Any]] = {
    "balanced_18": {
        "id": "balanced_18",
        "name": "Cân bằng (18 ảnh)",
        "shots": [
            # 6 Close-up
            {"label": "Cận mặt chính diện", "shot_type": "closeup", "angle_tag": "front", "width": 896, "height": 1152, "gen_desc": "close-up portrait facing camera, neutral expression, soft diffused indoor daylight, plain light grey wall, natural skin texture, photorealistic", "caption_desc": "close-up portrait looking directly at the camera, neutral expression, soft indoor daylight, plain light grey background"},
            {"label": "Cận mặt 3/4 trái", "shot_type": "closeup", "angle_tag": "three_quarter", "width": 896, "height": 1152, "gen_desc": "close-up portrait, head turned three-quarter view to the left, calm expression, natural window light from the side, shallow depth of field, photorealistic", "caption_desc": "close-up three-quarter portrait facing slightly left, calm expression, soft window light, blurred indoor background"},
            {"label": "Cận mặt 3/4 phải", "shot_type": "closeup", "angle_tag": "three_quarter", "width": 896, "height": 1152, "gen_desc": "close-up portrait, head turned three-quarter view to the right, slight gentle smile, warm afternoon sunlight, soft bokeh background, photorealistic", "caption_desc": "close-up three-quarter portrait facing slightly right, gentle smile, warm afternoon sunlight, soft bokeh background"},
            {"label": "Cận mặt nghiêng 90°", "shot_type": "closeup", "angle_tag": "profile", "width": 896, "height": 1152, "gen_desc": "side profile close-up portrait facing left, clean silhouette, soft overcast outdoor daylight, blurred minimalist building background, photorealistic", "caption_desc": "side profile close-up portrait facing left, soft overcast outdoor light, blurred minimalist background"},
            {"label": "Cận mặt cười nhẹ", "shot_type": "closeup", "angle_tag": "front", "width": 896, "height": 1152, "gen_desc": "close-up outdoor portrait, natural warm smile, golden hour backlight, park greenery softly blurred behind, photorealistic", "caption_desc": "close-up outdoor portrait smiling warmly, golden hour sunlight, softly blurred green foliage"},
            {"label": "Cận mặt ngước nhẹ", "shot_type": "closeup", "angle_tag": "three_quarter", "width": 896, "height": 1152, "gen_desc": "close-up portrait looking slightly upward toward a window, serene expression, bright natural rim lighting, clean neutral room background, photorealistic", "caption_desc": "close-up portrait looking slightly upward toward window light, serene expression, bright natural lighting"},
            # 6 Medium shot
            {"label": "Bán thân · Cafe", "shot_type": "medium", "angle_tag": "front", "width": 896, "height": 1152, "gen_desc": "medium shot sitting at a sunlit cafe table wearing a plain white cotton t-shirt, relaxed posture, coffee cup on table, soft natural daylight, photorealistic", "caption_desc": "medium shot sitting at a cafe table wearing a plain white cotton t-shirt, natural daylight, coffee cup on table"},
            {"label": "Bán thân · Denim", "shot_type": "medium", "angle_tag": "three_quarter", "width": 896, "height": 1152, "gen_desc": "medium shot on a city sidewalk wearing a blue denim jacket over a grey top, three-quarter angle, natural overcast daylight, photorealistic", "caption_desc": "medium shot standing on a city sidewalk wearing a blue denim jacket over a grey top, overcast daylight"},
            {"label": "Bán thân · Sơ mi", "shot_type": "medium", "angle_tag": "front", "width": 896, "height": 1152, "gen_desc": "medium shot in a bright modern office wearing a tailored light blue button-up shirt, clean glass wall background, even natural lighting, photorealistic", "caption_desc": "medium shot in a bright modern office wearing a light blue button-up shirt, even natural lighting"},
            {"label": "Bán thân · Len ấm", "shot_type": "medium", "angle_tag": "three_quarter", "width": 896, "height": 1152, "gen_desc": "medium shot in a cozy apartment wearing a dark knit turtleneck sweater, warm indoor lamp lighting, wooden bookshelf softly blurred behind, photorealistic", "caption_desc": "medium shot indoors wearing a dark knit turtleneck sweater, warm lamp lighting, blurred wooden bookshelf"},
            {"label": "Bán thân · Studio", "shot_type": "medium", "angle_tag": "front", "width": 896, "height": 1152, "gen_desc": "medium studio portrait wearing a minimalist black crew-neck top, seamless off-white backdrop, soft studio key light, photorealistic", "caption_desc": "medium studio portrait wearing a minimalist black crew-neck top, seamless off-white backdrop, soft studio lighting"},
            {"label": "Bán thân · Công viên", "shot_type": "medium", "angle_tag": "profile", "width": 896, "height": 1152, "gen_desc": "medium shot standing in a quiet park wearing a casual beige zip-up hoodie, looking off-camera, dappled sunlight through trees, photorealistic", "caption_desc": "medium shot in a park wearing a beige zip-up hoodie, looking to the side, dappled sunlight through trees"},
            # 6 Full body
            {"label": "Toàn thân · Tối giản", "shot_type": "full", "angle_tag": "front", "width": 832, "height": 1216, "gen_desc": "full-body standing portrait facing camera in front of a clean concrete wall, wearing a casual navy sweater and dark trousers with white sneakers, soft daylight, photorealistic", "caption_desc": "full-body standing portrait against a concrete wall, wearing a navy sweater, dark trousers, and white sneakers, soft daylight"},
            {"label": "Toàn thân · Bước đi", "shot_type": "full", "angle_tag": "three_quarter", "width": 832, "height": 1216, "gen_desc": "full-body candid shot walking along a quiet tree-lined street in late afternoon, wearing an olive trench coat and jeans, warm sunlight, photorealistic", "caption_desc": "full-body candid shot walking along a tree-lined street, wearing an olive trench coat and jeans, late afternoon sun"},
            {"label": "Toàn thân · Ngồi ghế", "shot_type": "full", "angle_tag": "three_quarter", "width": 832, "height": 1216, "gen_desc": "full-body shot seated relaxed on a wooden chair in an outdoor cafe courtyard, wearing a cream blouse and tailored slacks, natural soft shade, photorealistic", "caption_desc": "full-body shot seated on a wooden chair outdoors, wearing a cream blouse and tailored slacks, soft natural shade"},
            {"label": "Toàn thân · Xoay người", "shot_type": "full", "angle_tag": "three_quarter", "width": 832, "height": 1216, "gen_desc": "full-body shot in a bright minimalist loft studio, body turned three-quarter angle looking toward camera, wearing a charcoal blazer and straight pants, window light, photorealistic", "caption_desc": "full-body shot in a bright minimalist room, three-quarter stance wearing a charcoal blazer and straight pants, window light"},
            {"label": "Toàn thân · Công viên", "shot_type": "full", "angle_tag": "front", "width": 832, "height": 1216, "gen_desc": "full-body shot standing on a sunlit park pathway wearing a simple casual dress or linen shirt outfit, relaxed hands, natural afternoon light, photorealistic", "caption_desc": "full-body shot standing on a sunlit park pathway wearing a casual linen outfit, natural afternoon light"},
            {"label": "Toàn thân · Góc nghiêng", "shot_type": "full", "angle_tag": "profile", "width": 832, "height": 1216, "gen_desc": "full-body side-profile standing near a large glass window in a contemporary gallery hallway, wearing a minimalist black coat, soft diffused natural light, photorealistic", "caption_desc": "full-body side-profile standing near a large window in a modern hallway, wearing a minimalist black coat, diffused natural light"},
        ],
    },
    "portrait_10": {
        "id": "portrait_10",
        "name": "Cận mặt + Bán thân (10 ảnh)",
        "shots": [],  # populated below from balanced_18
    },
}
SHOT_PACKS["portrait_10"]["shots"] = SHOT_PACKS["balanced_18"]["shots"][:10]


_JOBS_LOCK = threading.Lock()
_DATASET_JOBS: dict[str, dict[str, Any]] = {}


def slugify_id(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")[:48]
    return slug or f"ds-{uuid.uuid4().hex[:6]}"


def safe_filename(raw: str, default_ext: str = ".png") -> str:
    base = Path(str(raw or "image")).name
    base = re.sub(r"[^a-zA-Z0-9._\-]+", "_", base).strip("._")
    if not base:
        base = f"img_{uuid.uuid4().hex[:8]}{default_ext}"
    if "." not in base:
        base += default_ext
    return base[:140]


def dataset_dir(db_path: Path, dataset_id: str) -> Path:
    safe_id = re.sub(r"[^a-z0-9\-_]", "", dataset_id.lower())
    return (db_path.parent / "datasets" / safe_id).resolve()


def dataset_images_dir(db_path: Path, dataset_id: str) -> Path:
    d = dataset_dir(db_path, dataset_id) / "images"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_safe_file(db_path: Path, dataset_id: str, filename: str) -> Path:
    base = dataset_images_dir(db_path, dataset_id).resolve()
    target = (base / Path(filename).name).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Invalid filename")
    return target


def write_caption_txt(images_dir: Path, filename: str, caption: str) -> None:
    stem = Path(filename).stem
    txt_path = (images_dir / f"{stem}.txt").resolve()
    if not txt_path.is_relative_to(images_dir.resolve()):
        raise ValueError("Invalid caption path")
    txt_path.write_text((caption or "").strip(), encoding="utf-8")


def delete_dataset_files(db_path: Path, dataset_id: str) -> None:
    root = (db_path.parent / "datasets").resolve()
    target = dataset_dir(db_path, dataset_id)
    if target.exists() and target.is_relative_to(root):
        shutil.rmtree(target, ignore_errors=True)


def decorate_image(dataset_id: str, row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["url"] = f"/api/datasets/{dataset_id}/file/{row['filename']}"
    return out


def _copy_upright_image(src: Path, dst: Path) -> None:
    """Copy image to dst, physically baking EXIF orientation so trainers never see sideways faces."""
    try:
        from PIL import Image, ImageOps

        with Image.open(src) as im:
            exif = im.getexif()
            orient = exif.get(274) if exif else None
            if orient in (2, 3, 4, 5, 6, 7, 8):
                fixed = ImageOps.exif_transpose(im)
                ext = dst.suffix.lower()
                if ext in (".jpg", ".jpeg"):
                    if fixed.mode not in ("RGB", "L"):
                        fixed = fixed.convert("RGB")
                    fixed.save(dst, format="JPEG", quality=96, subsampling=0)
                else:
                    fixed.save(dst)
                return
    except Exception:
        pass
    shutil.copy2(src, dst)


def prepare_dataset_export(db_path: Path, dataset_id: str) -> dict[str, Any]:
    ds = get_dataset(db_path, dataset_id)
    if not ds:
        raise KeyError(f"Dataset not found: {dataset_id}")
    images = list_dataset_images(db_path, dataset_id)
    selected = [im for im in images if im.get("is_selected")]
    src_dir = dataset_images_dir(db_path, dataset_id)
    export_dir = (dataset_dir(db_path, dataset_id) / "export").resolve()
    if export_dir.exists():
        shutil.rmtree(export_dir, ignore_errors=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    trigger = ds["trigger_word"].strip()
    exported = 0
    for im in selected:
        src = src_dir / im["filename"]
        if not src.exists():
            continue
        _copy_upright_image(src, export_dir / src.name)
        caption = (im.get("caption") or "").strip()
        if not caption:
            parts = [trigger]
            subj = (ds.get("subject_class") or "").strip()
            if subj:
                parts.append(subj)
            if im.get("shot_type"):
                parts.append(f"{im['shot_type']} shot")
            if im.get("angle_tag"):
                parts.append(f"{im['angle_tag'].replace('_', ' ')} view")
            caption = ", ".join(parts)
        (export_dir / f"{src.stem}.txt").write_text(caption, encoding="utf-8")
        exported += 1

    return {
        "ok": True,
        "dataset_id": dataset_id,
        "trigger_word": trigger,
        "image_count": exported,
        "export_dir": str(export_dir),
    }


def _resolve_active_comfy_url(settings: Settings, pod_id: str | None) -> tuple[str, str]:
    sessions = list_pod_sessions(settings.db_path, active_only=True, limit=20)
    if pod_id:
        chosen = next((s for s in sessions if s["pod_id"] == pod_id), None)
        if not chosen:
            raise ValueError(f"Pod {pod_id} không ở trạng thái hoạt động.")
        return chosen["pod_id"], chosen["comfy_url"]
    if not sessions:
        raise RuntimeError("Chưa có Pod nào đang chạy. Hãy bật Template 'Dataset · FLUX.2 Klein 9B' ở tab Templates.")
    ready = next((s for s in sessions if s.get("status") == "ready"), sessions[0])
    return ready["pod_id"], ready["comfy_url"]


def _build_flux_prompt(ref_count: int, gen_desc: str, subject_class: str = "") -> str:
    refs = ", ".join(f"image {i + 1}" for i in range(max(1, ref_count)))
    subj = (subject_class or "").strip() or "person"
    return f"Same {subj} as {refs}, preserving exact facial identity and features. {gen_desc}"


def _build_shot_list(trigger: str, req: DatasetGenerateRequest) -> list[dict[str, Any]]:
    if req.custom_prompts:
        shots = []
        for idx, raw in enumerate(req.custom_prompts, 1):
            line = str(raw or "").strip()
            if not line:
                continue
            shots.append(
                {
                    "label": f"Custom #{idx}",
                    "shot_type": "medium",
                    "angle_tag": "custom",
                    "width": 896,
                    "height": 1152,
                    "gen_desc": line,
                    "caption_desc": line,
                }
            )
        if not shots:
            raise ValueError("Danh sách prompt tùy chỉnh đang trống.")
        return shots
    pack = SHOT_PACKS.get(req.pack_id)
    if not pack:
        raise ValueError(f"Không tìm thấy gói góc chụp: {req.pack_id}")
    return list(pack["shots"])


def get_dataset_job_status(dataset_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        job = _DATASET_JOBS.get(dataset_id)
        if not job:
            return None
        return {k: v for k, v in job.items() if k != "cancel_event"}


def cancel_dataset_job(dataset_id: str) -> bool:
    with _JOBS_LOCK:
        job = _DATASET_JOBS.get(dataset_id)
        if not job or job.get("status") != "running":
            return False
        job["cancel_event"].set()
        job["status"] = "cancelling"
        return True


def start_dataset_generation(
    settings: Settings,
    dataset_id: str,
    req: DatasetGenerateRequest,
    *,
    comfy_transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise KeyError(f"Dataset not found: {dataset_id}")

    with _JOBS_LOCK:
        existing = _DATASET_JOBS.get(dataset_id)
        if existing and existing.get("status") in ("running", "cancelling"):
            raise RuntimeError("Dataset này đang chạy tác vụ sinh ảnh.")

    all_images = list_dataset_images(settings.db_path, dataset_id)
    anchors = [im for im in all_images if im.get("is_anchor")][:4]
    if not anchors:
        raise ValueError("Cần chọn ít nhất 1 ảnh gốc làm Anchor (tối đa 4).")

    pod_id, comfy_url = _resolve_active_comfy_url(settings, req.pod_id)
    shots = _build_shot_list(ds["trigger_word"], req)
    update_dataset(settings.db_path, dataset_id, pack_id=req.pack_id)

    cancel_ev = threading.Event()
    job_state: dict[str, Any] = {
        "job_id": uuid.uuid4().hex[:10],
        "dataset_id": dataset_id,
        "pod_id": pod_id,
        "status": "running",
        "completed": 0,
        "total": len(shots),
        "current_label": "Đang chuẩn bị model trên Pod...",
        "errors": [],
        "cancel_event": cancel_ev,
    }
    with _JOBS_LOCK:
        _DATASET_JOBS[dataset_id] = job_state

    def _run() -> None:
        img_dir = dataset_images_dir(settings.db_path, dataset_id)
        trigger = ds["trigger_word"].strip()
        subject_class = (ds.get("subject_class") or "").strip()
        try:
            client = ComfyClient(comfy_url, transport=comfy_transport)
            models = client.detect_flux2_models()

            ref_names: list[str] = []
            for a in anchors:
                path = resolve_safe_file(settings.db_path, dataset_id, a["filename"])
                if not path.exists():
                    continue
                mime = mimetypes.guess_type(path.name)[0] or "image/png"
                up_name = client.upload_image(f"ds_{dataset_id}_{path.name}", path.read_bytes(), content_type=mime)
                ref_names.append(up_name)
            if not ref_names:
                raise RuntimeError("Không tìm thấy file ảnh Anchor trên máy local.")

            for idx, shot in enumerate(shots):
                if cancel_ev.is_set():
                    with _JOBS_LOCK:
                        job_state["status"] = "cancelled"
                        job_state["current_label"] = "Đã dừng"
                    return

                with _JOBS_LOCK:
                    job_state["current_label"] = f"{shot['label']} ({idx + 1}/{len(shots)})"

                prompt_text = _build_flux_prompt(len(ref_names), shot["gen_desc"], subject_class=subject_class)
                caption_prefix = f"{trigger}, {subject_class}" if subject_class else trigger
                caption_text = f"{caption_prefix}, {shot['caption_desc']}"
                seed = random.randint(1, 2**31 - 1)
                wf = build_flux2_multiref_workflow(
                    unet_name=models["unet_name"],
                    clip_name=models["clip_name"],
                    vae_name=models["vae_name"],
                    ref_filenames=ref_names,
                    prompt=prompt_text,
                    width=int(shot["width"]),
                    height=int(shot["height"]),
                    steps=int(req.steps),
                    cfg=float(req.cfg),
                    seed=seed,
                )
                try:
                    png_bytes = client.queue_and_fetch_image(wf)
                    fname = f"gen_{idx + 1:02d}_{uuid.uuid4().hex[:6]}.png"
                    (img_dir / fname).write_bytes(png_bytes)
                    write_caption_txt(img_dir, fname, caption_text)
                    create_dataset_image(
                        settings.db_path,
                        {
                            "dataset_id": dataset_id,
                            "filename": fname,
                            "kind": "generated",
                            "shot_label": shot["label"],
                            "angle_tag": shot["angle_tag"],
                            "shot_type": shot["shot_type"],
                            "width": int(shot["width"]),
                            "height": int(shot["height"]),
                            "flags": [],
                            "is_anchor": False,
                            "is_selected": True,
                            "caption": caption_text,
                            "prompt": prompt_text,
                            "seed": seed,
                        },
                    )
                except Exception as exc:
                    with _JOBS_LOCK:
                        job_state["errors"].append(f"{shot['label']}: {exc}")

                with _JOBS_LOCK:
                    job_state["completed"] = idx + 1

            with _JOBS_LOCK:
                job_state["status"] = "done" if not job_state["errors"] else "done_with_errors"
                job_state["current_label"] = "Hoàn tất"
        except Exception as exc:
            with _JOBS_LOCK:
                job_state["status"] = "failed"
                job_state["current_label"] = str(exc)
                job_state["errors"].append(str(exc))

    if sync_for_test:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name=f"ds-gen-{dataset_id}")
        t.start()

    return get_dataset_job_status(dataset_id) or {}


def regenerate_dataset_image(
    settings: Settings,
    dataset_id: str,
    image_id: int,
    *,
    pod_id: str | None = None,
    steps: int = 8,
    cfg: float = 1.0,
    comfy_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    im = get_dataset_image(settings.db_path, image_id)
    if not im or im["dataset_id"] != dataset_id:
        raise KeyError("Image not found")
    all_images = list_dataset_images(settings.db_path, dataset_id)
    anchors = [a for a in all_images if a.get("is_anchor")][:4]
    if not anchors:
        raise ValueError("Cần ít nhất 1 ảnh Anchor để tạo lại.")

    _, comfy_url = _resolve_active_comfy_url(settings, pod_id)
    client = ComfyClient(comfy_url, transport=comfy_transport)
    models = client.detect_flux2_models()

    ref_names: list[str] = []
    for a in anchors:
        p = resolve_safe_file(settings.db_path, dataset_id, a["filename"])
        if p.exists():
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            ref_names.append(client.upload_image(f"ds_{dataset_id}_{p.name}", p.read_bytes(), content_type=mime))

    prompt = (im.get("prompt") or "").strip() or _build_flux_prompt(len(ref_names), im.get("caption") or "portrait")
    seed = random.randint(1, 2**31 - 1)
    wf = build_flux2_multiref_workflow(
        unet_name=models["unet_name"],
        clip_name=models["clip_name"],
        vae_name=models["vae_name"],
        ref_filenames=ref_names,
        prompt=prompt,
        width=int(im.get("width") or 896),
        height=int(im.get("height") or 1152),
        steps=int(steps),
        cfg=float(cfg),
        seed=seed,
    )
    png_bytes = client.queue_and_fetch_image(wf)
    dest = resolve_safe_file(settings.db_path, dataset_id, im["filename"])
    dest.write_bytes(png_bytes)
    updated = update_dataset_image(settings.db_path, image_id, seed=seed)
    return decorate_image(dataset_id, updated or im)
