"""Dataset Manager & FLUX.2 Klein 9B multi-reference batch generation endpoints."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from backend.config import Settings, get_settings
from backend.db import (
    create_dataset,
    create_dataset_image,
    delete_dataset,
    delete_dataset_image,
    get_dataset,
    get_dataset_image,
    list_dataset_images,
    list_datasets,
    update_dataset,
    update_dataset_image,
)
from backend.models import (
    DatasetAutoCaptionRequest,
    DatasetCreateRequest,
    DatasetGenerateRequest,
    DatasetImageOut,
    DatasetImagePatchRequest,
    DatasetOut,
    DatasetPatchRequest,
)
from backend.services.caption_service import (
    cancel_caption_job,
    extract_dataset_appearance_profile,
    get_caption_job_status,
    start_dataset_auto_caption,
)
from backend.services.dataset_service import (
    SHOT_PACKS,
    cancel_dataset_job,
    dataset_images_dir,
    decorate_image,
    delete_dataset_files,
    get_dataset_job_status,
    prepare_dataset_export,
    regenerate_dataset_image,
    resolve_safe_file,
    safe_filename,
    slugify_id,
    start_dataset_generation,
    write_caption_txt,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/packs")
def api_list_packs() -> dict[str, Any]:
    return {
        "packs": [
            {"id": p["id"], "name": p["name"], "count": len(p["shots"])}
            for p in SHOT_PACKS.values()
        ]
    }


@router.get("", response_model=list[DatasetOut])
def api_list_datasets(settings: Settings = Depends(get_settings)) -> list[DatasetOut]:
    return [DatasetOut(**r) for r in list_datasets(settings.db_path)]


@router.post("", response_model=DatasetOut)
def api_create_dataset(
    payload: DatasetCreateRequest,
    settings: Settings = Depends(get_settings),
) -> DatasetOut:
    ds_id = payload.id or f"{slugify_id(payload.name)}-{uuid.uuid4().hex[:4]}"
    if get_dataset(settings.db_path, ds_id):
        raise HTTPException(status_code=409, detail=f"Dataset id already exists: {ds_id}")
    created = create_dataset(
        settings.db_path,
        {
            "id": ds_id,
            "name": payload.name.strip(),
            "trigger_word": payload.trigger_word.strip(),
            "subject_class": payload.subject_class.strip(),
        },
    )
    dataset_images_dir(settings.db_path, ds_id)
    return DatasetOut(**created)


@router.get("/{dataset_id}")
def api_get_dataset(
    dataset_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    images = [decorate_image(dataset_id, im) for im in list_dataset_images(settings.db_path, dataset_id)]
    return {
        "dataset": DatasetOut(**ds).model_dump(),
        "images": images,
        "job": get_dataset_job_status(dataset_id),
    }


def _rewrite_caption_prefix(
    caption: str,
    old_trigger: str,
    old_class: str,
    new_trigger: str,
    new_class: str,
) -> str:
    cap = (caption or "").strip()
    new_prefix = f"{new_trigger}, {new_class}" if new_class else new_trigger
    if not cap:
        return new_prefix

    candidates: list[str] = []
    if old_trigger and old_class:
        candidates.append(f"{old_trigger}, {old_class}")
    if old_trigger:
        candidates.append(old_trigger)

    for pref in candidates:
        if cap == pref:
            return new_prefix
        if cap.startswith(pref + ","):
            rest = cap[len(pref) + 1 :].strip()
            return f"{new_prefix}, {rest}" if rest else new_prefix
        if cap.startswith(pref + " "):
            rest = cap[len(pref) :].strip().lstrip(",").strip()
            return f"{new_prefix}, {rest}" if rest else new_prefix
    return cap


@router.patch("/{dataset_id}", response_model=DatasetOut)
def api_patch_dataset(
    dataset_id: str,
    payload: DatasetPatchRequest,
    settings: Settings = Depends(get_settings),
) -> DatasetOut:
    existing = get_dataset(settings.db_path, dataset_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Dataset not found")
    updates: dict[str, Any] = {}
    if payload.name is not None and payload.name.strip():
        updates["name"] = payload.name.strip()
    old_trigger = existing["trigger_word"].strip()
    old_class = (existing.get("subject_class") or "").strip()
    new_trigger = payload.trigger_word.strip() if payload.trigger_word is not None else old_trigger
    new_class = payload.subject_class.strip() if payload.subject_class is not None else old_class
    if payload.trigger_word is not None and new_trigger:
        updates["trigger_word"] = new_trigger
        if (
            payload.name is None
            and new_trigger != old_trigger
            and existing["name"].strip().lower() in ("dataset mới", "dataset moi", "new dataset")
        ):
            updates["name"] = new_trigger
    if payload.subject_class is not None:
        updates["subject_class"] = new_class
    if payload.appearance_profile is not None:
        updates["appearance_profile"] = payload.appearance_profile.strip()
    if updates:
        update_dataset(settings.db_path, dataset_id, **updates)

    if new_trigger and (new_trigger != old_trigger or new_class != old_class):
        img_dir = dataset_images_dir(settings.db_path, dataset_id)
        for im in list_dataset_images(settings.db_path, dataset_id):
            cap = (im.get("caption") or "").strip()
            new_cap = _rewrite_caption_prefix(cap, old_trigger, old_class, new_trigger, new_class)
            if new_cap != cap:
                update_dataset_image(settings.db_path, im["id"], caption=new_cap)
                write_caption_txt(img_dir, im["filename"], new_cap)

    return DatasetOut(**get_dataset(settings.db_path, dataset_id))  # type: ignore[arg-type]


@router.delete("/{dataset_id}")
def api_delete_dataset(
    dataset_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, bool]:
    if not get_dataset(settings.db_path, dataset_id):
        raise HTTPException(status_code=404, detail="Dataset not found")
    cancel_dataset_job(dataset_id)
    ok = delete_dataset(settings.db_path, dataset_id)
    delete_dataset_files(settings.db_path, dataset_id)
    return {"ok": ok}


@router.post("/{dataset_id}/upload", response_model=list[DatasetImageOut])
async def api_upload_dataset_images(
    dataset_id: str,
    files: list[UploadFile] = File(...),
    metadata_json: str = Form(default="[]"),
    settings: Settings = Depends(get_settings),
) -> list[DatasetImageOut]:
    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        metas = json.loads(metadata_json) if metadata_json else []
        if not isinstance(metas, list):
            metas = []
    except json.JSONDecodeError:
        metas = []

    img_dir = dataset_images_dir(settings.db_path, dataset_id)
    created: list[DatasetImageOut] = []
    trigger = ds["trigger_word"].strip()
    subject_class = (ds.get("subject_class") or "").strip()

    for idx, uf in enumerate(files):
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        orig = safe_filename(uf.filename or f"source_{idx + 1}.png")
        unique_name = f"src_{uuid.uuid4().hex[:6]}_{orig}"
        dest = resolve_safe_file(settings.db_path, dataset_id, unique_name)
        content = await uf.read()
        dest.write_bytes(content)

        angle_tag = str(meta.get("angle_tag") or "")
        shot_type = str(meta.get("shot_type") or "")
        shot_label = str(meta.get("shot_label") or Path(orig).stem[:40])
        flags = [str(x) for x in (meta.get("flags") or [])]
        default_caption = (meta.get("caption") or "").strip()
        if not default_caption:
            parts = [trigger]
            if subject_class:
                parts.append(subject_class)
            if shot_type:
                parts.append(f"{shot_type} shot")
            if angle_tag:
                parts.append(f"{angle_tag.replace('_', ' ')} view")
            default_caption = ", ".join(parts)

        write_caption_txt(img_dir, unique_name, default_caption)
        row = create_dataset_image(
            settings.db_path,
            {
                "dataset_id": dataset_id,
                "filename": unique_name,
                "kind": "source",
                "shot_label": shot_label,
                "angle_tag": angle_tag,
                "shot_type": shot_type,
                "blur_score": float(meta["blur_score"]) if meta.get("blur_score") is not None else None,
                "width": int(meta["width"]) if meta.get("width") is not None else None,
                "height": int(meta["height"]) if meta.get("height") is not None else None,
                "flags": flags,
                "is_anchor": bool(meta.get("is_anchor", False)),
                "is_selected": bool(meta.get("is_selected", True)),
                "caption": default_caption,
                "prompt": "",
                "seed": None,
            },
        )
        created.append(DatasetImageOut(**decorate_image(dataset_id, row)))

    return created


@router.patch("/{dataset_id}/images/{image_id}", response_model=DatasetImageOut)
def api_patch_dataset_image(
    dataset_id: str,
    image_id: int,
    payload: DatasetImagePatchRequest,
    settings: Settings = Depends(get_settings),
) -> DatasetImageOut:
    im = get_dataset_image(settings.db_path, image_id)
    if not im or im["dataset_id"] != dataset_id:
        raise HTTPException(status_code=404, detail="Image not found")
    updates = payload.model_dump(exclude_unset=True)
    if updates:
        updated = update_dataset_image(settings.db_path, image_id, **updates)
        if "caption" in updates and updated:
            write_caption_txt(dataset_images_dir(settings.db_path, dataset_id), updated["filename"], updated["caption"])
        im = updated or im
    return DatasetImageOut(**decorate_image(dataset_id, im))


@router.delete("/{dataset_id}/images/{image_id}")
def api_delete_dataset_image(
    dataset_id: str,
    image_id: int,
    settings: Settings = Depends(get_settings),
) -> dict[str, bool]:
    im = get_dataset_image(settings.db_path, image_id)
    if not im or im["dataset_id"] != dataset_id:
        raise HTTPException(status_code=404, detail="Image not found")
    img_path = resolve_safe_file(settings.db_path, dataset_id, im["filename"])
    txt_path = img_path.with_suffix(".txt")
    for p in (img_path, txt_path):
        if p.exists():
            p.unlink(missing_ok=True)
    return {"ok": delete_dataset_image(settings.db_path, image_id)}


@router.post("/{dataset_id}/images/{image_id}/replace-file", response_model=DatasetImageOut)
async def api_replace_dataset_image_file(
    dataset_id: str,
    image_id: int,
    file: UploadFile = File(...),
    width: int | None = Form(default=None),
    height: int | None = Form(default=None),
    shot_type: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
) -> DatasetImageOut:
    im = get_dataset_image(settings.db_path, image_id)
    if not im or im["dataset_id"] != dataset_id:
        raise HTTPException(status_code=404, detail="Image not found")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")
    img_path = resolve_safe_file(settings.db_path, dataset_id, im["filename"])
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(raw)

    updates: dict[str, Any] = {}
    if width is not None and width > 0:
        updates["width"] = int(width)
    if height is not None and height > 0:
        updates["height"] = int(height)
    if shot_type is not None and shot_type.strip():
        updates["shot_type"] = shot_type.strip()
    if width is not None and height is not None and width > 0 and height > 0:
        flags = list(im.get("flags") or [])
        if min(int(width), int(height)) >= 512:
            flags = [f for f in flags if f != "small"]
        elif "small" not in flags:
            flags.append("small")
        updates["flags"] = flags

    if updates:
        updated = update_dataset_image(settings.db_path, image_id, **updates)
        im = updated or im
    return DatasetImageOut(**decorate_image(dataset_id, im))


@router.get("/{dataset_id}/file/{filename}")
def api_get_dataset_file(
    dataset_id: str,
    filename: str,
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    try:
        path = resolve_safe_file(settings.db_path, dataset_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@router.post("/{dataset_id}/generate")
def api_generate_dataset(
    dataset_id: str,
    payload: DatasetGenerateRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return start_dataset_generation(settings, dataset_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{dataset_id}/generate/cancel")
def api_cancel_dataset_generation(dataset_id: str) -> dict[str, Any]:
    ok = cancel_dataset_job(dataset_id)
    return {"ok": ok, "job": get_dataset_job_status(dataset_id)}


@router.post("/{dataset_id}/appearance-profile", response_model=DatasetOut)
def api_refresh_dataset_appearance_profile(
    dataset_id: str,
    settings: Settings = Depends(get_settings),
) -> DatasetOut:
    try:
        extract_dataset_appearance_profile(settings, dataset_id, force=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ds = get_dataset(settings.db_path, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DatasetOut(**ds)


@router.post("/{dataset_id}/auto-caption")
def api_auto_caption_dataset(
    dataset_id: str,
    payload: DatasetAutoCaptionRequest | None = None,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    body = payload or DatasetAutoCaptionRequest()
    try:
        return start_dataset_auto_caption(
            settings,
            dataset_id,
            only_selected=body.only_selected,
            only_default_captions=body.only_default_captions,
            image_ids=body.image_ids,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{dataset_id}/auto-caption/status")
def api_auto_caption_status(dataset_id: str) -> dict[str, Any]:
    return {"job": get_caption_job_status(dataset_id)}


@router.post("/{dataset_id}/auto-caption/cancel")
def api_auto_caption_cancel(dataset_id: str) -> dict[str, Any]:
    ok = cancel_caption_job(dataset_id)
    return {"ok": ok, "job": get_caption_job_status(dataset_id)}


@router.post("/{dataset_id}/images/{image_id}/regenerate", response_model=DatasetImageOut)
def api_regenerate_dataset_image(
    dataset_id: str,
    image_id: int,
    pod_id: str | None = Query(default=None),
    steps: int = Query(default=8, ge=4, le=40),
    cfg: float = Query(default=1.0, ge=1.0, le=10.0),
    settings: Settings = Depends(get_settings),
) -> DatasetImageOut:
    try:
        res = regenerate_dataset_image(settings, dataset_id, image_id, pod_id=pod_id, steps=steps, cfg=cfg)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return DatasetImageOut(**res)


@router.post("/{dataset_id}/prepare-export")
def api_prepare_export(
    dataset_id: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    try:
        return prepare_dataset_export(settings.db_path, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
