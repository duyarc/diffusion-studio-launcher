"""Local orchestration service for ostris/ai-toolkit MOSS-Image LoRA training."""

from __future__ import annotations

import io
import json
import re
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from backend.config import Settings
from backend.db import (
    create_lora,
    create_train_job,
    delete_train_job,
    get_dataset,
    get_pod_session,
    get_train_job,
    list_loras,
    list_pod_sessions,
    list_train_jobs,
    update_train_job,
    utc_now_iso,
)
from backend.models import TrainPublishRequest, TrainStartRequest
from backend.services.dataset_service import prepare_dataset_export
from backend.services.pod_orchestrator import terminate_pod_session
from backend.services.runpod_client import RunPodClient


def sanitize_lora_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    return cleaned[:48] or "moss_lora"


def train_job_dir(db_path: Path, job_id: str) -> Path:
    d = db_path.parent / "train" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def train_samples_dir(db_path: Path, job_id: str) -> Path:
    d = train_job_dir(db_path, job_id) / "samples"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _detect_subject_gender(subject_class: str) -> str:
    tokens = set(re.findall(r"[a-z]+", (subject_class or "").lower()))
    if tokens & {"woman", "women", "female", "girl", "lady", "mother", "bride"}:
        return "female"
    if tokens & {"man", "men", "male", "boy", "guy", "gentleman", "father", "groom"}:
        return "male"
    return "neutral"


def _build_sample_prompts(trigger_word: str, subject_class: str, mode: str) -> list[str]:
    tw = (trigger_word or "ohwx").strip()
    sc = (subject_class or "").strip()
    char_prefix = f"{tw}, {sc}" if sc else tw
    if mode == "style":
        return [
            f"{tw}, cozy sunlit coffee shop interior with wooden tables and warm light",
            f"{tw}, portrait of a young woman standing on a rainy city street at dusk",
            f"{tw}, scenic mountain lake at golden hour, dramatic reflections",
        ]
    gender = _detect_subject_gender(sc)
    if gender == "female":
        return [
            f"{char_prefix}, close-up editorial portrait looking directly at camera, calm natural gaze with subtle closed-mouth smile, wearing a white V-neck blouse with slightly open neckline, soft window daylight, clean neutral wall background, photorealistic",
            f"{char_prefix}, medium shot at three-quarter angle in a sunlit cafe, wearing a relaxed white linen button-up shirt with top buttons casually unbuttoned showing a subtle open neckline, natural soft expression, shallow depth of field, photorealistic",
            f"{char_prefix}, full body shot standing outdoors on a quiet sunlit city street, wearing a fitted white square-neck top with subtle low neckline and high-waisted light blue jeans, soft golden hour light, natural candid pose, photorealistic",
        ]
    if gender == "male":
        return [
            f"{char_prefix}, close-up editorial portrait looking directly at camera, calm confident natural gaze, wearing a clean crew-neck white cotton t-shirt, soft window daylight, clean neutral wall background, photorealistic",
            f"{char_prefix}, medium shot at three-quarter angle in a sunlit cafe, wearing a relaxed white linen button-down shirt with top collar button open, natural expression, shallow depth of field, photorealistic",
            f"{char_prefix}, full body shot standing outdoors on a quiet sunlit city street, wearing a fitted white cotton t-shirt and straight-leg dark blue jeans with clean sneakers, soft golden hour light, natural candid pose, photorealistic",
        ]
    return [
        f"{char_prefix}, close-up editorial portrait looking directly at camera, calm natural gaze, wearing a clean crew-neck white cotton t-shirt, soft window daylight, clean neutral wall background, photorealistic",
        f"{char_prefix}, medium shot at three-quarter angle in a sunlit cafe, wearing a relaxed white linen button-up shirt, natural expression, shallow depth of field, photorealistic",
        f"{char_prefix}, full body shot standing outdoors on a quiet sunlit city street, wearing a simple white t-shirt and relaxed blue jeans, soft golden hour light, natural candid pose, photorealistic",
    ]


def build_moss_aitoolkit_yaml(
    *,
    run_name: str,
    trigger_word: str,
    dataset_dir: str,
    train_workspace: str = "/tmp/train_workspace",
    base_model_id: str = "OpenMOSS-Team/MOSS-Image-SFT",
    mode: str = "character",
    steps: int = 1500,
    save_every: int = 250,
    sample_every: int = 250,
    lr: float = 1.5e-4,
    lora_rank: int = 32,
    resolution: int = 1024,
    quantize_type: str = "convrot8",
    subject_class: str = "",
) -> str:
    """Build verified ostris/ai-toolkit YAML config for arch=moss_image."""
    tw = (trigger_word or "ohwx").strip()
    prompts = _build_sample_prompts(tw, subject_class, mode)

    model_cfg: dict[str, Any] = {
        "name_or_path": base_model_id,
        "arch": "moss_image",
        "quantize": bool(quantize_type),
        "quantize_te": True,
        "qtype_te": "convrot8" if quantize_type == "convrot8" else "qfloat8",
        "low_vram": True,
        "model_kwargs": {
            "uncond_skip_layers": [22],
        },
    }
    if quantize_type:
        model_cfg["qtype"] = quantize_type

    if mode == "character":
        res_buckets = sorted({768, int(resolution)}) if int(resolution) >= 768 else [int(resolution)]
    else:
        res_buckets = sorted({512, 768, int(resolution)})
    cfg: dict[str, Any] = {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": f"{train_workspace.rstrip('/')}/output",
                    "device": "cuda:0",
                    "trigger_word": tw,
                    "network": {
                        "type": "lora",
                        "linear": int(lora_rank),
                        "linear_alpha": int(lora_rank),
                        "network_kwargs": {
                            "ignore_if_contains": ["layers.22."],
                        },
                    },
                    "save": {
                        "dtype": "bf16",
                        "save_every": int(save_every),
                        "max_step_saves_to_keep": 10,
                        "push_to_hub": False,
                    },
                    "datasets": [
                        {
                            "folder_path": dataset_dir,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "shuffle_tokens": False,
                            "cache_latents_to_disk": True,
                            "cache_text_embeddings": True,
                            "resolution": res_buckets,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": int(steps),
                        "gradient_accumulation_steps": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "cache_text_embeddings": True,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "timestep_type": "shift",
                        "optimizer": "adamw8bit",
                        "lr": float(lr),
                        "lr_scheduler": "cosine",
                        "dtype": "bf16",
                    },
                    "model": model_cfg,
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": int(sample_every),
                        "width": 896,
                        "height": 1152,
                        "prompts": prompts,
                        "neg": "",
                        "seed": 42,
                        "walk_seed": True,
                        "guidance_scale": 3.0,
                        "sample_steps": 30,
                    },
                }
            ],
        },
    }
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def _align_fizgig_clean_end_epochs(raw_epochs: int, sample_every_epochs: int = 3) -> int:
    """Snap max_epochs onto a multiple of sample_every_epochs (multiple of 3 -> 40% #1)
    so the final checkpoint avoids 11% layout-refresh epochs AND always generates final samples."""
    e = max(10, min(150, int(raw_epochs)))
    unit = max(3, int(sample_every_epochs))
    if unit % 3 != 0:
        unit = max(3, round(unit / 3) * 3)
    snapped = max(unit, round(e / unit) * unit)
    while snapped > 150 and snapped - unit >= unit:
        snapped -= unit
    while snapped < 10 and snapped + unit <= 150:
        snapped += unit
    return snapped


def _align_fizgig_interval_epochs(raw_interval: int) -> int:
    """Snap save/sample intervals >= 3 to multiples of 3 so milestones avoid 11% refresh epochs."""
    val = max(1, int(raw_interval))
    if val < 3:
        return val
    return max(3, round(val / 3) * 3)


def build_moss_fizgig_config(
    *,
    run_name: str,
    trigger_word: str,
    dataset_dir: str,
    image_count: int,
    base_model_id: str = "OpenMOSS-Team/MOSS-Image-Base",
    mode: str = "character",
    steps: int = 1500,
    save_every: int = 250,
    sample_every: int = 250,
    lr: float = 1.4e-4,
    lora_rank: int = 32,
    resolution: int = 1024,
    quantize_type: str = "convrot8",
    subject_class: str = "",
) -> dict[str, Any]:
    """Build verified Fizgig headless CLI config for MOSS-Image LoRA training."""
    prompts = _build_sample_prompts(trigger_word, subject_class, mode)

    num_images = max(1, int(image_count or 1))
    save_every_epochs = _align_fizgig_interval_epochs(max(1, round(int(save_every) / num_images)))
    sample_every_epochs = _align_fizgig_interval_epochs(max(1, round(int(sample_every) / num_images)))
    raw_max_epochs = max(10, min(150, round(int(steps) / num_images)))
    max_epochs = _align_fizgig_clean_end_epochs(raw_max_epochs, sample_every_epochs)
    effective_total_steps = max_epochs * num_images

    bm = (base_model_id or "OpenMOSS-Team/MOSS-Image-Base").strip()
    if bm == "OpenMOSS-Team/MOSS-Image-SFT":
        dit_spec = {
            "repo_id": "Comfy-Org/MOSS-Image",
            "filename": "diffusion_models/moss_image_sft_int8_convrot.safetensors",
            "use_token": False,
        }
        preview_dit_spec = None
        lora_sft = True
    elif bm.endswith(".safetensors") and bm.count("/") >= 2:
        parts = bm.split("/")
        dit_spec = {
            "repo_id": "/".join(parts[:2]),
            "filename": "/".join(parts[2:]),
            "use_token": True,
        }
        preview_dit_spec = None
        lora_sft = True
    else:
        dit_spec = {
            "repo_id": "Comfy-Org/MOSS-Image",
            "filename": "diffusion_models/moss_image_base_bf16.safetensors",
            "use_token": False,
        }
        preview_dit_spec = {
            "repo_id": "Comfy-Org/MOSS-Image",
            "filename": "diffusion_models/moss_image_sft_int8_convrot.safetensors",
            "use_token": False,
        }
        lora_sft = False

    is_char = mode != "style"
    return {
        "engine": "fizgig",
        "run_name": run_name,
        "dataset_dir": dataset_dir,
        "steps_per_epoch": num_images,
        "max_epochs": max_epochs,
        "total_steps": effective_total_steps,
        "save_every_epochs": save_every_epochs,
        "sample_every_epochs": sample_every_epochs,
        "lr": float(lr if not is_char else 1.4e-4),
        "lora_rank": int(lora_rank),
        "resolution": int(resolution),
        "precision": "bf16" if quantize_type == "" else "auto",
        "optimizer_type": "muon" if is_char else "came",
        "optimizer_args": (
            "adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5"
            if is_char
            else ""
        ),
        "adaptive_lr": is_char,
        "adaptive_lr_min": 1e-4,
        "adaptive_lr_max": 2e-4,
        "ema_decay": 0.98 if is_char else 0.0,
        "lownoise_pct": "11:7:40:8:3",
        "lora_sft": lora_sft,
        "face_boost": bool(is_char and int(resolution) >= 896),
        "dit": dit_spec,
        "preview_dit": preview_dit_spec,
        "vae": {
            "repo_id": "Comfy-Org/MOSS-Image",
            "filename": "vae/flux2-vae_small.safetensors",
            "use_token": False,
        },
        "text_encoder": {
            "repo_id": "Comfy-Org/MOSS-Image",
            "filename": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
            "use_token": False,
        },
        "prompts": prompts,
    }


def _decorate_samples(job_id: str, raw_samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decorated: list[dict[str, Any]] = []
    for grp in raw_samples or []:
        imgs = []
        for im in grp.get("images") or []:
            fname = str(im.get("filename") or "")
            if not fname:
                continue
            imgs.append(
                {
                    "filename": fname,
                    "prompt_idx": int(im.get("prompt_idx") or 0),
                    "url": f"/api/train/jobs/{job_id}/sample/{fname}",
                }
            )
        decorated.append({"step": int(grp.get("step") or 0), "images": imgs})
    return decorated


def _resolve_train_pod(settings: Settings, pod_id: str | None) -> dict[str, Any]:
    if pod_id:
        sess = get_pod_session(settings.db_path, pod_id)
        if not sess:
            raise ValueError(f"Pod {pod_id} không tồn tại.")
        if sess.get("status") in ("terminated", "stopped"):
            raise ValueError(f"Pod {pod_id} đã dừng.")
        return sess
    active = list_pod_sessions(settings.db_path, active_only=True, limit=20)
    train_sess = next((s for s in active if "train" in str(s.get("name") or "").lower()), None)
    if train_sess:
        return train_sess
    if not active:
        raise RuntimeError("Chưa có Pod Train nào đang chạy.")
    return next((s for s in active if s.get("status") == "ready"), active[0])


def _agent_headers(session: dict[str, Any]) -> dict[str, str]:
    tok = (session.get("agent_token") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _pack_export_zip(export_dir: Path) -> bytes:
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".txt"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(export_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in allowed:
                zf.write(p, arcname=p.name)
    return buf.getvalue()


def _parse_elapsed_s(job: dict[str, Any]) -> float:
    try:
        start = datetime.fromisoformat(str(job["created_at"]).replace("Z", "+00:00"))
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        end_raw = job.get("finished_at")
        end = datetime.fromisoformat(str(end_raw).replace("Z", "+00:00")) if end_raw else datetime.now(timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        return round(max(0.0, (end - start).total_seconds()), 1)
    except Exception:
        return 0.0


def _cache_new_samples(
    settings: Settings,
    job_id: str,
    run_name: str,
    samples: list[dict[str, Any]],
    session: dict[str, Any],
    *,
    agent_transport: httpx.BaseTransport | None = None,
) -> None:
    sdir = train_samples_dir(settings.db_path, job_id)
    agent_url = session["agent_url"].rstrip("/")
    headers = _agent_headers(session)
    with httpx.Client(timeout=10.0, transport=agent_transport) as http:
        for grp in samples:
            for im in grp.get("images") or []:
                fname = str(im.get("filename") or "")
                if not fname or "/" in fname or "\\" in fname or ".." in fname:
                    continue
                dest = sdir / fname
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                try:
                    r = http.get(f"{agent_url}/train/sample/{run_name}/{fname}", headers=headers)
                    if r.status_code == 200 and r.content:
                        dest.write_bytes(r.content)
                except Exception:
                    continue


def start_train_job(
    settings: Settings,
    req: TrainStartRequest,
    *,
    agent_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    ds = get_dataset(settings.db_path, req.dataset_id)
    if not ds:
        raise KeyError(f"Dataset not found: {req.dataset_id}")

    exported = prepare_dataset_export(settings.db_path, req.dataset_id)
    if int(exported.get("image_count") or 0) <= 0:
        raise ValueError("Dataset chưa có ảnh nào được chọn (tick ✓) để train.")

    session = _resolve_train_pod(settings, req.pod_id)
    lora_name = sanitize_lora_name(req.lora_name)
    job_id = f"tr_{uuid.uuid4().hex[:8]}"

    job = create_train_job(
        settings.db_path,
        {
            "id": job_id,
            "dataset_id": ds["id"],
            "dataset_name": ds["name"],
            "trigger_word": ds["trigger_word"],
            "lora_name": lora_name,
            "base_model_id": req.base_model_id,
            "mode": req.mode,
            "steps": req.steps,
            "save_every": req.save_every,
            "sample_every": req.sample_every,
            "lr": req.lr,
            "lora_rank": req.lora_rank,
            "resolution": req.resolution,
            "quantize_type": req.quantize_type,
            "pod_id": session["pod_id"],
            "status": "uploading",
        },
    )

    agent_url = session["agent_url"].rstrip("/")
    headers = _agent_headers(session)
    try:
        zip_bytes = _pack_export_zip(Path(exported["export_dir"]))
        with httpx.Client(timeout=120.0, transport=agent_transport) as http:
            r_up = http.post(
                f"{agent_url}/train/dataset",
                headers=headers,
                data={"job_id": job_id},
                files={"file": (f"{ds['id']}.zip", zip_bytes, "application/zip")},
            )
            r_up.raise_for_status()
            dataset_dir = str(r_up.json().get("dataset_dir") or f"/tmp/train_workspace/datasets/{job_id}")
            train_ws = str(Path(dataset_dir).parent.parent).replace("\\", "/")
            if not train_ws.startswith("/"):
                train_ws = "/tmp/train_workspace"

            cfg_yaml = build_moss_aitoolkit_yaml(
                run_name=lora_name,
                trigger_word=ds["trigger_word"],
                dataset_dir=dataset_dir,
                train_workspace=train_ws,
                base_model_id=req.base_model_id,
                mode=req.mode,
                steps=req.steps,
                save_every=req.save_every,
                sample_every=req.sample_every,
                lr=req.lr,
                lora_rank=req.lora_rank,
                resolution=req.resolution,
                quantize_type=req.quantize_type,
                subject_class=(req.subject_class or ds.get("subject_class") or "").strip(),
            )

            fizgig_cfg = build_moss_fizgig_config(
                run_name=lora_name,
                trigger_word=ds["trigger_word"],
                dataset_dir=dataset_dir,
                image_count=int(exported["image_count"]),
                base_model_id=req.base_model_id,
                mode=req.mode,
                steps=req.steps,
                save_every=req.save_every,
                sample_every=req.sample_every,
                lr=req.lr,
                lora_rank=req.lora_rank,
                resolution=req.resolution,
                quantize_type=req.quantize_type,
                subject_class=(req.subject_class or ds.get("subject_class") or "").strip(),
            )
            effective_total_steps = int(fizgig_cfg["total_steps"])

            r_st = http.post(
                f"{agent_url}/train/start",
                headers=headers,
                json={
                    "job_id": job_id,
                    "run_name": lora_name,
                    "engine": "fizgig",
                    "fizgig_config": fizgig_cfg,
                    "config_yaml": cfg_yaml,
                    "total_steps": effective_total_steps,
                    "auto_publish_hf_prefix": (
                        f"loras/{lora_name}"
                        if (settings.hf_private_repo and settings.hf_token)
                        else None
                    ),
                },
            )
            r_st.raise_for_status()

        updated = update_train_job(
            settings.db_path,
            job_id,
            status="running",
            steps=effective_total_steps,
            error=None,
        ) or job
        return {
            **updated,
            "logs_tail": [],
            "elapsed_s": _parse_elapsed_s(updated),
            "pod_cost_usd": float(session.get("estimated_cost_usd") or 0.0),
            "pod_stage": session.get("status"),
        }
    except Exception as exc:
        update_train_job(
            settings.db_path,
            job_id,
            status="failed",
            error=str(exc)[:400],
            finished_at=utc_now_iso(),
        )
        raise


def _delete_hf_private_file(settings: Settings, path_in_repo: str) -> tuple[bool, str | None]:
    token = settings.hf_token.strip()
    repo = settings.hf_private_repo.strip()
    clean_path = path_in_repo.strip().lstrip("/")
    if not token or not repo or not clean_path:
        return False, None
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import EntryNotFoundError

        api = HfApi(token=token)
        try:
            api.delete_file(
                path_in_repo=clean_path,
                repo_id=repo,
                repo_type="model",
                commit_message=f"Auto-prune low AdaFace LoRA {Path(clean_path).name}",
            )
            return True, None
        except EntryNotFoundError:
            return False, None
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "404" in low or "not found" in low:
            return False, None
        return False, msg[:240]


def _select_auto_published_by_adaface(
    entries: list[dict[str, Any]],
    likeness: dict[str, Any],
    expected_sample_counts: dict[int, int],
    existing_paths: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int | None, list[str]]:
    if not likeness.get("enabled"):
        return entries, [], None, []
    best_step = likeness.get("best_step")
    steps_map = likeness.get("steps") or {}
    if best_step is None:
        return entries, [], None, []
    best_info = steps_map.get(str(int(best_step))) or {}
    raw_best_score = best_info.get("score")
    if raw_best_score is None or float(raw_best_score) < 0.42:
        return entries, [], None, []
    best_score = float(raw_best_score)
    best_step_int = int(best_step)

    kept: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    notes: list[str] = []

    for entry in entries:
        step = int(entry.get("step") or 0)
        path = str(entry.get("mirrored_hf_path") or "").strip()
        if step == best_step_int or path in existing_paths:
            kept.append(entry)
            continue

        step_info = steps_map.get(str(step)) or {}
        per_image = step_info.get("per_image") or []
        valid_scores = [p["score"] for p in per_image if isinstance(p, dict) and p.get("score") is not None]
        expected_n = int(expected_sample_counts.get(step, 0))
        if (
            (expected_n > 0 and len(per_image) < expected_n)
            or len(valid_scores) < 2
            or step_info.get("score") is None
        ):
            kept.append(entry)
            continue

        score = float(step_info["score"])
        if score < 0.35 or (score < 0.40 and (best_score - score) >= 0.08):
            pruned.append(entry)
            notes.append(
                f"step {step} ({round(score * 100)}% vs đỉnh {round(best_score * 100)}% ở step {best_step_int})"
            )
        else:
            kept.append(entry)

    if not kept and entries:
        fallback_keep = max(entries, key=lambda e: int(e.get("step") or 0))
        kept = [fallback_keep]
        pruned = [e for e in pruned if e is not fallback_keep]

    preferred_step = best_step_int if any(int(e.get("step") or 0) == best_step_int for e in kept) else None
    return kept, pruned, preferred_step, notes


def _register_auto_published_loras(
    settings: Settings,
    job: dict[str, Any],
    auto_pub: dict[str, Any],
    fallback_step: int,
    samples: list[dict[str, Any]] | None = None,
) -> tuple[int | None, int, list[str]]:
    raw_entries = auto_pub.get("all_uploaded")
    entries = (
        [e for e in raw_entries if isinstance(e, dict) and e.get("mirrored_hf_path")]
        if isinstance(raw_entries, list)
        else []
    )
    if not entries:
        entries = [auto_pub]
    existing_by_path = {
        (r.get("mirrored_hf_path") or "").strip(): r
        for r in list_loras(settings.db_path)
        if (r.get("mirrored_hf_path") or "").strip()
    }
    filter_logs: list[str] = []
    preferred_step: int | None = None
    kept_entries = entries

    if (
        str(job.get("mode") or "character") != "style"
        and len(entries) > 1
        and samples
    ):
        try:
            from backend.services.face_likeness import score_train_job_likeness

            expected_sample_counts = {
                int(g.get("step") or 0): len(g.get("images") or [])
                for g in samples
            }
            likeness = score_train_job_likeness(settings.db_path, {**job, "samples": samples})
            kept_entries, pruned_entries, preferred_step, notes = _select_auto_published_by_adaface(
                entries,
                likeness,
                expected_sample_counts,
                set(existing_by_path.keys()),
            )
            for entry, note in zip(pruned_entries, notes):
                path = str(entry["mirrored_hf_path"]).strip()
                deleted, err = _delete_hf_private_file(settings, path)
                if deleted:
                    filter_logs.append(f"[adaface-filter] Auto-deleted low checkpoint: {note}")
                elif err:
                    filter_logs.append(f"[adaface-filter] Skipped delete ({err}): {note}")
                else:
                    filter_logs.append(f"[adaface-filter] Pruned (already absent on HF): {note}")
        except Exception as exc:
            filter_logs.append(f"[adaface-filter] Scoring skipped: {str(exc)[:160]}")

    selected_lora_id: int | None = None
    selected_step_num = 0
    for entry in kept_entries:
        uploaded_path = str(entry["mirrored_hf_path"]).strip()
        step_num = int(entry.get("step") or fallback_step or job.get("steps") or 0)
        if uploaded_path in existing_by_path:
            lora = existing_by_path[uploaded_path]
        else:
            lora = create_lora(
                settings.db_path,
                {
                    "name": f"{job['lora_name']} (step {step_num})",
                    "base_model": "MOSS Image",
                    "source": "hf_private",
                    "hf_repo_id": settings.hf_private_repo,
                    "hf_filename": uploaded_path,
                    "filename": Path(uploaded_path).name,
                    "sha256": entry.get("sha256"),
                    "size_bytes": entry.get("size_bytes"),
                    "trigger_words": [job["trigger_word"]],
                    "mirrored_hf_path": uploaded_path,
                },
            )
            existing_by_path[uploaded_path] = lora
        if preferred_step is not None and step_num == preferred_step:
            selected_step_num = step_num
            selected_lora_id = int(lora["id"])
        elif selected_step_num != preferred_step and step_num >= selected_step_num:
            selected_step_num = step_num
            selected_lora_id = int(lora["id"])
    return selected_lora_id, selected_step_num, filter_logs


def _fetch_hf_run_meta(settings: Settings, job_id: str) -> dict[str, Any] | None:
    token = settings.hf_token.strip()
    repo = settings.hf_private_repo.strip()
    if not token or not repo:
        return None
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo,
            filename=f"train_runs/{job_id}/meta.json",
            repo_type="model",
            token=token,
        )
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _download_hf_sample_file(settings: Settings, job_id: str, filename: str, dest: Path) -> bool:
    token = settings.hf_token.strip()
    repo = settings.hf_private_repo.strip()
    if not token or not repo:
        return False
    try:
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(
            repo_id=repo,
            filename=f"train_runs/{job_id}/samples/{filename}",
            repo_type="model",
            token=token,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest.exists() and dest.stat().st_size > 0
    except Exception:
        return False


def sync_train_job_from_hf(settings: Settings, job: dict[str, Any]) -> dict[str, Any]:
    """Pull archived samples, run metadata, and auto-published LoRAs from HF Private."""
    job_id = str(job["id"])
    meta = _fetch_hf_run_meta(settings, job_id)
    if not meta:
        return job

    raw_samples = list(meta.get("samples") or [])
    sdir = train_samples_dir(settings.db_path, job_id)
    for grp in raw_samples:
        for im in grp.get("images") or []:
            fname = str(im.get("filename") or "")
            if not fname or "/" in fname or "\\" in fname or ".." in fname:
                continue
            dest = sdir / fname
            if dest.exists() and dest.stat().st_size > 0:
                continue
            _download_hf_sample_file(settings, job_id, fname, dest)

    decorated = _decorate_samples(job_id, raw_samples)
    remote_status = str(meta.get("status") or "completed")
    updates: dict[str, Any] = {
        "status": remote_status,
        "current_step": int(meta.get("current_step") or job.get("current_step") or 0),
        "loss": meta.get("loss") if meta.get("loss") is not None else job.get("loss"),
        "checkpoints": list(meta.get("checkpoints") or job.get("checkpoints") or []),
        "samples": decorated or _decorate_samples(job_id, job.get("samples") or []),
        "logs_tail": list(meta.get("logs_tail") or job.get("logs_tail") or []),
    }
    if remote_status in ("completed", "failed", "cancelled") and not job.get("finished_at"):
        updates["finished_at"] = utc_now_iso()
    auto_pub = meta.get("auto_published")
    if isinstance(auto_pub, dict) and auto_pub.get("mirrored_hf_path"):
        last_lora_id, last_step_num, filter_logs = _register_auto_published_loras(
            settings,
            job,
            auto_pub,
            int(meta.get("current_step") or job.get("steps") or 0),
            samples=updates["samples"],
        )
        if filter_logs:
            updates["logs_tail"] = list(updates.get("logs_tail") or []) + filter_logs
        if last_lora_id is not None:
            updates["saved_lora_id"] = last_lora_id
            updates["saved_step"] = last_step_num
    updated = update_train_job(settings.db_path, job_id, **updates) or job
    return updated


def list_all_train_jobs(settings: Settings) -> list[dict[str, Any]]:
    jobs = list_train_jobs(settings.db_path, limit=30)
    out: list[dict[str, Any]] = []
    for j in jobs:
        sess = get_pod_session(settings.db_path, j["pod_id"]) if j.get("pod_id") else None
        if j.get("status") in ("uploading", "running") and (not sess or sess.get("status") in ("terminated", "stopped")):
            j = sync_train_job_from_hf(settings, j)
        out.append(
            {
                **j,
                "samples": _decorate_samples(j["id"], j.get("samples") or []),
                "logs_tail": list(j.get("logs_tail") or []),
                "elapsed_s": _parse_elapsed_s(j),
                "pod_cost_usd": float(sess.get("estimated_cost_usd") or 0.0) if sess else 0.0,
                "pod_stage": sess.get("status") if sess else None,
            }
        )
    return out


def poll_train_job(
    settings: Settings,
    job_id: str,
    *,
    agent_transport: httpx.BaseTransport | None = None,
    runpod_client: RunPodClient | None = None,
) -> dict[str, Any]:
    job = get_train_job(settings.db_path, job_id)
    if not job:
        raise KeyError(f"Train job not found: {job_id}")

    sess = get_pod_session(settings.db_path, job["pod_id"]) if job.get("pod_id") else None
    logs_tail: list[str] = []
    elapsed_s = _parse_elapsed_s(job)

    synced_live = False
    if sess and sess.get("status") not in ("terminated", "stopped") and job["status"] in ("uploading", "running"):
        try:
            with httpx.Client(timeout=6.0, transport=agent_transport) as http:
                r = http.get(f"{sess['agent_url'].rstrip('/')}/train/status", headers=_agent_headers(sess))
            if r.status_code == 200:
                synced_live = True
                st = r.json()
                raw_samples = list(st.get("samples") or [])
                decorated = _decorate_samples(job_id, raw_samples)
                _cache_new_samples(
                    settings,
                    job_id,
                    job["lora_name"],
                    raw_samples,
                    sess,
                    agent_transport=agent_transport,
                )
                remote_status = str(st.get("status") or job["status"])
                if remote_status == "idle":
                    remote_status = job["status"]
                updates: dict[str, Any] = {
                    "status": remote_status,
                    "current_step": int(st.get("current_step") or 0),
                    "loss": st.get("loss"),
                    "checkpoints": list(st.get("checkpoints") or []),
                    "samples": decorated,
                    "error": st.get("error"),
                    "logs_tail": list(st.get("logs_tail") or []),
                }
                if remote_status in ("completed", "failed", "cancelled") and not job.get("finished_at"):
                    updates["finished_at"] = utc_now_iso()
                auto_pub = st.get("auto_published")
                if isinstance(auto_pub, dict) and auto_pub.get("mirrored_hf_path"):
                    last_lora_id, last_step_num, filter_logs = _register_auto_published_loras(
                        settings,
                        job,
                        auto_pub,
                        int(st.get("current_step") or job.get("steps") or 0),
                        samples=updates["samples"],
                    )
                    if filter_logs:
                        updates["logs_tail"] = list(updates.get("logs_tail") or []) + filter_logs
                    if last_lora_id is not None:
                        updates["saved_lora_id"] = last_lora_id
                        updates["saved_step"] = last_step_num
                job = update_train_job(settings.db_path, job_id, **updates) or job
                logs_tail = list(updates.get("logs_tail") or [])
                elapsed_s = float(st.get("elapsed_s") or elapsed_s)
                if (
                    remote_status == "completed"
                    and isinstance(auto_pub, dict)
                    and auto_pub.get("mirrored_hf_path")
                    and updates.get("saved_lora_id") is not None
                    and sess.get("status") not in ("terminated", "stopped")
                ):
                    try:
                        terminate_pod_session(
                            settings,
                            sess["pod_id"],
                            runpod_client=runpod_client,
                        )
                        sess = get_pod_session(settings.db_path, job["pod_id"]) or sess
                        stop_line = "[auto-stop] Terminated train pod after HF sync completed"
                        logs_tail = list(logs_tail) + [stop_line]
                        job = update_train_job(settings.db_path, job_id, logs_tail=logs_tail) or job
                    except Exception:
                        pass
        except Exception:
            pass

    if not synced_live and job["status"] in ("uploading", "running"):
        job = sync_train_job_from_hf(settings, job)
    elif not synced_live:
        job["samples"] = _decorate_samples(job_id, job.get("samples") or [])

    return {
        **job,
        "logs_tail": logs_tail or list(job.get("logs_tail") or []),
        "elapsed_s": elapsed_s,
        "pod_cost_usd": float(sess.get("estimated_cost_usd") or 0.0) if sess else 0.0,
        "pod_stage": sess.get("status") if sess else None,
    }


def stop_train_job(
    settings: Settings,
    job_id: str,
    *,
    agent_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    job = get_train_job(settings.db_path, job_id)
    if not job:
        raise KeyError(f"Train job not found: {job_id}")
    sess = get_pod_session(settings.db_path, job["pod_id"]) if job.get("pod_id") else None
    if sess and sess.get("status") not in ("terminated", "stopped"):
        try:
            with httpx.Client(timeout=8.0, transport=agent_transport) as http:
                http.post(f"{sess['agent_url'].rstrip('/')}/train/stop", headers=_agent_headers(sess))
        except Exception:
            pass
    updated = update_train_job(
        settings.db_path,
        job_id,
        status="cancelled",
        finished_at=job.get("finished_at") or utc_now_iso(),
    ) or job
    return {
        **updated,
        "samples": _decorate_samples(job_id, updated.get("samples") or []),
        "logs_tail": [],
        "elapsed_s": _parse_elapsed_s(updated),
        "pod_cost_usd": float(sess.get("estimated_cost_usd") or 0.0) if sess else 0.0,
        "pod_stage": sess.get("status") if sess else None,
    }


def publish_train_checkpoint(
    settings: Settings,
    job_id: str,
    req: TrainPublishRequest,
    *,
    agent_transport: httpx.BaseTransport | None = None,
    runpod_client: RunPodClient | None = None,
) -> dict[str, Any]:
    job = get_train_job(settings.db_path, job_id)
    if not job:
        raise KeyError(f"Train job not found: {job_id}")
    if not settings.hf_private_repo or not settings.hf_token:
        raise ValueError("Thiếu cấu hình HF_PRIVATE_REPO hoặc HF_TOKEN trong .env.")
    if not job.get("pod_id"):
        raise ValueError("Job này không gắn với Pod nào.")
    sess = get_pod_session(settings.db_path, job["pod_id"])
    if not sess or sess.get("status") in ("terminated", "stopped"):
        raise ValueError("Pod train đã dừng — không thể tải checkpoint.")

    hf_repo_path = f"loras/{job['lora_name']}_step{req.step}.safetensors"
    with httpx.Client(timeout=300.0, transport=agent_transport) as http:
        r = http.post(
            f"{sess['agent_url'].rstrip('/')}/train/publish",
            headers=_agent_headers(sess),
            json={
                "run_name": job["lora_name"],
                "filename": req.filename,
                "hf_repo_path": hf_repo_path,
            },
        )
        r.raise_for_status()
        res = r.json()

    uploaded_path = str(res.get("mirrored_hf_path") or hf_repo_path)
    lora = create_lora(
        settings.db_path,
        {
            "name": f"{job['lora_name']} (step {req.step})",
            "base_model": "MOSS Image",
            "source": "hf_private",
            "hf_repo_id": settings.hf_private_repo,
            "hf_filename": uploaded_path,
            "filename": Path(uploaded_path).name,
            "sha256": res.get("sha256"),
            "size_bytes": res.get("size_bytes"),
            "trigger_words": [job["trigger_word"]],
            "mirrored_hf_path": uploaded_path,
        },
    )
    updated_job = update_train_job(
        settings.db_path,
        job_id,
        saved_lora_id=int(lora["id"]),
        saved_step=int(req.step),
    ) or job

    pod_terminated = False
    if req.terminate_pod and job.get("pod_id"):
        try:
            terminate_pod_session(settings, job["pod_id"], runpod_client=runpod_client)
            pod_terminated = True
        except Exception:
            pod_terminated = False

    return {
        "ok": True,
        "lora": lora,
        "job": {
            **updated_job,
            "samples": _decorate_samples(job_id, updated_job.get("samples") or []),
            "logs_tail": [],
            "elapsed_s": _parse_elapsed_s(updated_job),
            "pod_cost_usd": float(sess.get("estimated_cost_usd") or 0.0),
            "pod_stage": "terminated" if pod_terminated else sess.get("status"),
        },
        "pod_terminated": pod_terminated,
    }


def get_train_sample_path(
    settings: Settings,
    job_id: str,
    filename: str,
    *,
    agent_transport: httpx.BaseTransport | None = None,
) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid filename")
    job = get_train_job(settings.db_path, job_id)
    if not job:
        raise KeyError(f"Train job not found: {job_id}")
    sdir = train_samples_dir(settings.db_path, job_id)
    local_path = (sdir / filename).resolve()
    local_path.relative_to(sdir.resolve())
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    sess = get_pod_session(settings.db_path, job["pod_id"]) if job.get("pod_id") else None
    if not sess or sess.get("status") in ("terminated", "stopped"):
        raise FileNotFoundError("Sample image not found locally and training pod is stopped")

    with httpx.Client(timeout=15.0, transport=agent_transport) as http:
        r = http.get(
            f"{sess['agent_url'].rstrip('/')}/train/sample/{job['lora_name']}/{filename}",
            headers=_agent_headers(sess),
        )
    if r.status_code != 200:
        raise FileNotFoundError(f"Sample image not found on pod (HTTP {r.status_code})")
    local_path.write_bytes(r.content)
    return local_path


def remove_train_job(settings: Settings, job_id: str) -> bool:
    ok = delete_train_job(settings.db_path, job_id)
    job_dir = settings.db_path.parent / "train" / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    return ok
