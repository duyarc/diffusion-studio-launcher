"""Character LoRA auto-captioning via Gemini Vision (preferred) with HF Router fallback."""

from __future__ import annotations

import base64
import io
import mimetypes
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings
from backend.db import get_dataset, is_default_short_caption, list_dataset_images, update_dataset, update_dataset_image
from backend.services.dataset_service import dataset_images_dir, write_caption_txt

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

HF_ROUTER_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_VLM_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "google/gemma-3-12b-it",
)

CHARACTER_CAPTION_SYSTEM_PROMPT = (
    "You write concise training captions for a character LoRA dataset. "
    "Describe ONLY variable, non-identity attributes visible in the image: "
    "shot framing and camera angle, hairstyle and hair accessories (bows, clips, ribbons, ties), "
    "exact clothing items, colors and fabrics, jewelry or accessories, pose and expression, "
    "lighting, and background setting. "
    "NEVER describe permanent facial features (eyes, nose, lips, jawline, face shape, skin tone), "
    "ethnicity, age, gender, or any person name. "
    "Output ONE concise comma-separated English phrase (25-45 words). "
    "No intro text, no quotes, no bullet points, no markdown, no trailing period."
)

_USER_CAPTION_PROMPT = (
    "Write the comma-separated training caption focusing on clothing, "
    "hairstyle/accessories, jewelry, pose, expression, lighting, and background."
)

_CAPTION_LOCK = threading.Lock()
_CAPTION_JOBS: dict[str, dict[str, Any]] = {}


def encode_image_b64(image_path: Path, max_side: int = 768) -> tuple[str, str]:
    """Return (mime_type, base64_data), downscaling with Pillow when available."""
    try:
        from PIL import Image, ImageOps  # type: ignore[import-not-found]

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return "image/jpeg", b64
    except Exception:
        mime, _ = mimetypes.guess_type(str(image_path))
        if not mime or not mime.startswith("image/"):
            mime = "image/jpeg"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return mime, b64


def encode_image_data_url(image_path: Path, max_side: int = 768) -> str:
    """Encode image as a base64 data URL."""
    mime, b64 = encode_image_b64(image_path, max_side=max_side)
    return f"data:{mime};base64,{b64}"


def clean_vlm_caption(raw: str, trigger_word: str, subject_class: str = "") -> str:
    """Strip reasoning tags, formatting noise, and duplicate trigger/class prefixes."""
    txt = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = txt.strip("`\"'“”‘’-*• ").rstrip(".").strip()
    txt = re.sub(r"^(?:caption|description)\s*:\s*", "", txt, flags=re.IGNORECASE).strip()

    tw = (trigger_word or "").strip()
    sc = (subject_class or "").strip()

    prefixes = [p for p in (f"{tw}, {sc}" if (tw and sc) else "", tw, sc) if p]
    changed = True
    while changed and txt:
        changed = False
        low = txt.lower()
        for pref in prefixes:
            pl = pref.lower()
            if low == pl:
                txt = ""
                changed = True
                break
            if low.startswith(pl + ","):
                txt = txt[len(pl) + 1 :].strip().lstrip(",").strip()
                changed = True
                break
            if low.startswith(pl + " "):
                txt = txt[len(pl) :].strip().lstrip(",").strip()
                changed = True
                break

    txt = txt.rstrip(".").strip()
    head = f"{tw}, {sc}" if (tw and sc) else (tw or sc)
    if head and txt:
        return f"{head}, {txt}"
    return head or txt


def _build_gemini_model_list(preferred: str = "") -> tuple[str, ...]:
    ordered: list[str] = []
    for m in (preferred.strip(), *DEFAULT_GEMINI_MODELS):
        if m and m not in ordered:
            ordered.append(m)
    return tuple(ordered)


def caption_single_image(
    image_path: Path,
    *,
    hf_token: str = "",
    gemini_api_key: str = "",
    gemini_models: tuple[str, ...] = DEFAULT_GEMINI_MODELS,
    trigger_word: str,
    subject_class: str = "",
    models: tuple[str, ...] = DEFAULT_VLM_MODELS,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 45.0,
) -> tuple[str, str]:
    """Call Gemini Vision first (when configured), falling back to HF Inference Router."""
    mime, b64 = encode_image_b64(image_path)
    data_url = f"data:{mime};base64,{b64}"
    empty_head = f"{trigger_word}, {subject_class}" if subject_class else trigger_word
    errors: list[str] = []

    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        gem_key = gemini_api_key.strip()
        if gem_key:
            gem_headers = {
                "x-goog-api-key": gem_key,
                "Content-Type": "application/json",
            }
            gem_payload = {
                "system_instruction": {"parts": [{"text": CHARACTER_CAPTION_SYSTEM_PROMPT}]},
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inline_data": {"mime_type": mime, "data": b64}},
                            {"text": _USER_CAPTION_PROMPT},
                        ],
                    }
                ],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 200},
            }
            for model_id in gemini_models:
                url = f"{GEMINI_API_BASE}/{model_id}:generateContent"
                backoffs = (0.0, 0.0) if transport is not None else (4.0, 8.0)
                for attempt in range(len(backoffs) + 1):
                    try:
                        resp = client.post(url, headers=gem_headers, json=gem_payload)
                        if resp.status_code == 429 and attempt < len(backoffs):
                            if backoffs[attempt] > 0:
                                time.sleep(backoffs[attempt])
                            continue
                        if resp.status_code != 200:
                            errors.append(f"{model_id}: HTTP {resp.status_code} {resp.text[:140]}")
                            break
                        body = resp.json()
                        cands = body.get("candidates") or []
                        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                        content = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
                        cleaned = clean_vlm_caption(content, trigger_word, subject_class)
                        if not cleaned or cleaned == empty_head:
                            errors.append(f"{model_id}: empty caption")
                            break
                        return cleaned, model_id
                    except Exception as exc:
                        errors.append(f"{model_id}: {exc}")
                        break

        tok = hf_token.strip()
        if tok:
            hf_headers = {
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/json",
            }
            for model_id in models:
                payload = {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": CHARACTER_CAPTION_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": _USER_CAPTION_PROMPT},
                            ],
                        },
                    ],
                    "temperature": 0.2,
                    "max_tokens": 180,
                }
                try:
                    resp = client.post(HF_ROUTER_CHAT_URL, headers=hf_headers, json=payload)
                    if resp.status_code != 200:
                        errors.append(f"{model_id}: HTTP {resp.status_code} {resp.text[:140]}")
                        continue
                    body = resp.json()
                    choices = body.get("choices") or []
                    msg = (choices[0].get("message") or {}) if choices else {}
                    content = msg.get("content") or ""
                    if isinstance(content, list):
                        content = " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
                    cleaned = clean_vlm_caption(str(content), trigger_word, subject_class)
                    if not cleaned or cleaned == empty_head:
                        errors.append(f"{model_id}: empty caption")
                        continue
                    return cleaned, model_id
                except Exception as exc:
                    errors.append(f"{model_id}: {exc}")
                    continue

    raise RuntimeError(" ; ".join(errors) or "Không thể tạo caption từ Gemini hoặc HF Router.")


APPEARANCE_PROFILE_SYSTEM_PROMPT = (
    "Summarize ONLY persistent physical appearance of this person across the reference photos "
    "(gender, age range, ethnicity, hair length/color/style, face shape, skin tone, body build) "
    "in ONE concise English noun phrase of 14-24 words starting with a lowercase article "
    "(e.g. 'a young Asian man in his twenties with fair skin, short black hair, oval face shape, and lean build'), "
    "with no trailing period. "
    "If a subject class hint is provided, stay strictly consistent with that age range and gender "
    "(never describe someone as 'middle-aged' or 'older' if the hint says 'young'). "
    "Strictly EXCLUDE clothing, accessories, glasses if inconsistent, background, expression, and lighting. "
    "Output only the phrase."
)


def _pick_profile_reference_images(all_imgs: list[dict[str, Any]], img_dir: Path) -> list[Path]:
    selected = [im for im in all_imgs if im.get("is_selected")] or list(all_imgs)
    picked: list[Path] = []
    seen: set[int] = set()
    for st in ("closeup", "medium", "full"):
        for im in selected:
            if int(im["id"]) in seen:
                continue
            if str(im.get("shot_type") or "").lower() == st:
                p = img_dir / im["filename"]
                if p.exists():
                    picked.append(p)
                    seen.add(int(im["id"]))
                    break
    if len(picked) < 3:
        for im in selected:
            if int(im["id"]) in seen:
                continue
            p = img_dir / im["filename"]
            if p.exists():
                picked.append(p)
                seen.add(int(im["id"]))
            if len(picked) >= 3:
                break
    return picked[:3]


def extract_dataset_appearance_profile(
    settings: Settings,
    dataset_id: str,
    *,
    force: bool = False,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 45.0,
) -> str:
    """Extract and cache a concise SFW physical appearance description for a dataset."""
    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise KeyError(f"Dataset not found: {dataset_id}")
    cached = str(ds.get("appearance_profile") or "").strip()
    if cached and not force:
        return cached
    gem_key = settings.gemini_api_key.strip()
    img_dir = dataset_images_dir(settings.db_path, dataset_id)
    refs = _pick_profile_reference_images(list_dataset_images(settings.db_path, dataset_id), img_dir)
    if not gem_key or not refs:
        return cached or str(ds.get("subject_class") or "").strip()

    parts_in: list[dict[str, Any]] = []
    for p in refs:
        mime, b64 = encode_image_b64(p)
        parts_in.append({"inline_data": {"mime_type": mime, "data": b64}})
    subj = str(ds.get("subject_class") or "").strip()
    hint = f" Subject class hint: '{subj}' (stay strictly consistent with this age range and gender)." if subj else ""
    parts_in.append({"text": f"Describe the persistent physical appearance of the person in these photos.{hint}"})

    gem_headers = {
        "x-goog-api-key": gem_key,
        "Content-Type": "application/json",
    }
    gem_payload = {
        "system_instruction": {"parts": [{"text": APPEARANCE_PROFILE_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts_in}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 120},
    }
    gemini_models = _build_gemini_model_list(settings.gemini_model)
    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        for model_id in gemini_models:
            url = f"{GEMINI_API_BASE}/{model_id}:generateContent"
            try:
                resp = client.post(url, headers=gem_headers, json=gem_payload)
                if resp.status_code != 200:
                    continue
                body = resp.json()
                cands = body.get("candidates") or []
                parts_out = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                raw = " ".join(str(x.get("text") or "") for x in parts_out if isinstance(x, dict))
                cleaned = re.sub(r"\s+", " ", raw).strip().strip('"\'`.,;:')
                if cleaned:
                    cleaned = cleaned[:380]
                    update_dataset(settings.db_path, dataset_id, appearance_profile=cleaned)
                    return cleaned
            except Exception:
                continue
    return cached or str(ds.get("subject_class") or "").strip()


def get_caption_job_status(dataset_id: str) -> dict[str, Any] | None:
    with _CAPTION_LOCK:
        job = _CAPTION_JOBS.get(dataset_id)
        if not job:
            return None
        return {k: v for k, v in job.items() if k != "cancel_flag"}


def cancel_caption_job(dataset_id: str) -> bool:
    with _CAPTION_LOCK:
        job = _CAPTION_JOBS.get(dataset_id)
        if not job or job["status"] not in ("running", "cancelling"):
            return False
        job["cancel_flag"].set()
        job["status"] = "cancelling"
        return True


def start_dataset_auto_caption(
    settings: Settings,
    dataset_id: str,
    *,
    only_selected: bool = True,
    only_default_captions: bool = False,
    image_ids: list[int] | None = None,
    models: tuple[str, ...] = DEFAULT_VLM_MODELS,
    transport: httpx.BaseTransport | None = None,
    sync_for_test: bool = False,
) -> dict[str, Any]:
    gem_key = settings.gemini_api_key.strip()
    token = settings.hf_token.strip()
    if not gem_key and not token:
        raise ValueError("Chưa cấu hình GEMINI_API_KEY hoặc HF_TOKEN trong .env.")

    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise KeyError(f"Dataset not found: {dataset_id}")

    with _CAPTION_LOCK:
        cur = _CAPTION_JOBS.get(dataset_id)
        if cur and cur["status"] in ("running", "cancelling"):
            raise RuntimeError("Đang chạy tự ghi caption cho bộ ảnh này.")

    all_imgs = list_dataset_images(settings.db_path, dataset_id)
    if image_ids is not None:
        id_set = {int(i) for i in image_ids}
        targets = [im for im in all_imgs if int(im["id"]) in id_set]
    elif only_selected:
        targets = [im for im in all_imgs if im.get("is_selected")]
    else:
        targets = list(all_imgs)

    if only_default_captions and image_ids is None:
        tw = str(ds.get("trigger_word") or "")
        sc = str(ds.get("subject_class") or "")
        targets = [im for im in targets if is_default_short_caption(im.get("caption") or "", tw, sc)]
        if not targets:
            return {
                "dataset_id": dataset_id,
                "status": "done",
                "total": 0,
                "completed": 0,
                "failed": 0,
                "model_used": None,
                "error": None,
            }

    if not targets:
        raise ValueError("Không có ảnh nào được chọn để tự ghi caption.")

    cancel_flag = threading.Event()
    job: dict[str, Any] = {
        "dataset_id": dataset_id,
        "status": "running",
        "total": len(targets),
        "completed": 0,
        "failed": 0,
        "model_used": None,
        "error": None,
        "cancel_flag": cancel_flag,
    }
    with _CAPTION_LOCK:
        _CAPTION_JOBS[dataset_id] = job

    img_dir = dataset_images_dir(settings.db_path, dataset_id)
    trigger_word = str(ds.get("trigger_word") or "").strip()
    subject_class = str(ds.get("subject_class") or "").strip()
    gemini_models = _build_gemini_model_list(settings.gemini_model)

    def _run_one(im: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        if cancel_flag.is_set():
            raise RuntimeError("cancelled")
        path = img_dir / im["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Missing image file: {im['filename']}")
        cap, model_id = caption_single_image(
            path,
            hf_token=token,
            gemini_api_key=gem_key,
            gemini_models=gemini_models,
            trigger_word=trigger_word,
            subject_class=subject_class,
            models=models,
            transport=transport,
        )
        return im, cap, model_id

    def _worker() -> None:
        last_err: str | None = None
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(_run_one, im) for im in targets]
                for fut in as_completed(futures):
                    if cancel_flag.is_set():
                        continue
                    try:
                        im, cap, model_id = fut.result()
                        update_dataset_image(settings.db_path, int(im["id"]), caption=cap)
                        write_caption_txt(img_dir, im["filename"], cap)
                        with _CAPTION_LOCK:
                            job["completed"] += 1
                            job["model_used"] = model_id
                    except Exception as exc:
                        if str(exc) == "cancelled":
                            continue
                        last_err = str(exc)[:300]
                        with _CAPTION_LOCK:
                            job["failed"] += 1
                            job["error"] = last_err
        finally:
            with _CAPTION_LOCK:
                if cancel_flag.is_set():
                    job["status"] = "cancelled"
                elif job["completed"] == 0 and job["failed"] > 0:
                    job["status"] = "error"
                    job["error"] = last_err or "Không thể tạo caption."
                else:
                    job["status"] = "done"

    if sync_for_test:
        _worker()
    else:
        t = threading.Thread(target=_worker, daemon=True, name=f"autocap-{dataset_id[:12]}")
        t.start()

    return get_caption_job_status(dataset_id) or {}
