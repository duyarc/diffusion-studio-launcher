"""SQLite storage layer for presets, saved LoRAs, and RunPod session history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "moss-image-sft-int8",
        "name": "MOSS-Image SFT (INT8)",
        "base_model": "MOSS Image",
        "description": "Official OpenMOSS 5B DiT quantized INT8 + Qwen3.5-9B W4A8 encoder + FLUX.2 VAE. Strong typography and JSON layout control.",
        "recommended_gpu": "NVIDIA GeForce RTX 4090",
        "estimated_vram_gb": 16,
        "files": [
            {
                "source": "hf_public",
                "target_folder": "diffusion_models",
                "filename": "moss_image_sft_int8_convrot.safetensors",
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_filename": "diffusion_models/moss_image_sft_int8_convrot.safetensors",
                "size_label": "~5.3 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "text_encoders",
                "filename": "qwen3.5_9b_w4a8_gptq.safetensors",
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_filename": "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
                "size_label": "~5.5 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "vae",
                "filename": "flux2-vae.safetensors",
                "repo_id": "Comfy-Org/MOSS-Image",
                "repo_filename": "vae/flux2-vae.safetensors",
                "size_label": "~0.3 GB",
            },
        ],
    },
    {
        "id": "z-image-turbo",
        "name": "Z-Image Turbo (6B, 8-step)",
        "base_model": "ZImageTurbo",
        "description": "Fast 8-step Apache 2.0 foundation model from Tongyi-MAI. Add or replace diffusion model weights via the importer if you prefer a community fine-tune.",
        "recommended_gpu": "NVIDIA GeForce RTX 4090",
        "estimated_vram_gb": 16,
        "files": [
            {
                "source": "hf_public",
                "target_folder": "diffusion_models",
                "filename": "z_image_turbo_int8_convrot.safetensors",
                "repo_id": "Comfy-Org/Z-Image-Turbo",
                "repo_filename": "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
                "size_label": "~6.0 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "text_encoders",
                "filename": "qwen_3_4b_fp8_mixed.safetensors",
                "repo_id": "Comfy-Org/Z-Image-Turbo",
                "repo_filename": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                "size_label": "~4.0 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "vae",
                "filename": "ae.safetensors",
                "repo_id": "Comfy-Org/Z-Image-Turbo",
                "repo_filename": "split_files/vae/ae.safetensors",
                "size_label": "~0.3 GB",
            },
        ],
    },
    {
        "id": "qwen-image-edit",
        "name": "Qwen-Image-Edit (FP8)",
        "base_model": "Qwen",
        "description": "Instruction-based image editing model paired with Krita AI Diffusion. Strong layout preservation and bilingual text rendering.",
        "recommended_gpu": "NVIDIA GeForce RTX 4090",
        "estimated_vram_gb": 22,
        "files": [
            {
                "source": "hf_public",
                "target_folder": "diffusion_models",
                "filename": "qwen_image_edit_fp8_e4m3fn.safetensors",
                "repo_id": "Comfy-Org/Qwen-Image-Edit",
                "repo_filename": "split_files/diffusion_models/qwen_image_edit_fp8_e4m3fn.safetensors",
                "size_label": "~19.0 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "text_encoders",
                "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "repo_id": "Comfy-Org/Qwen-Image",
                "repo_filename": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "size_label": "~8.8 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "vae",
                "filename": "qwen_image_vae.safetensors",
                "repo_id": "Comfy-Org/Qwen-Image",
                "repo_filename": "split_files/vae/qwen_image_vae.safetensors",
                "size_label": "~0.25 GB",
            },
        ],
    },
    {
        "id": "flux2-klein-9b",
        "name": "FLUX.2 Klein 4B",
        "base_model": "Flux.2 Klein 4B",
        "description": "Compact fast Apache 2.0 FLUX.2 generation and editing preset (official Comfy-Org repo). Replace weights via importer for 9B community models.",
        "recommended_gpu": "NVIDIA GeForce RTX 4090",
        "estimated_vram_gb": 16,
        "files": [
            {
                "source": "hf_public",
                "target_folder": "vae",
                "filename": "flux2-vae.safetensors",
                "repo_id": "Comfy-Org/Flux-2-Klein-4B",
                "repo_filename": "split_files/vae/flux2-vae.safetensors",
                "size_label": "~0.3 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "text_encoders",
                "filename": "qwen_3_4b.safetensors",
                "repo_id": "Comfy-Org/Flux-2-Klein-4B",
                "repo_filename": "split_files/text_encoders/qwen_3_4b.safetensors",
                "size_label": "~7.5 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "diffusion_models",
                "filename": "flux-2-klein-4b.safetensors",
                "repo_id": "Comfy-Org/Flux-2-Klein-4B",
                "repo_filename": "split_files/diffusion_models/flux-2-klein-4b.safetensors",
                "size_label": "~8.0 GB",
            },
        ],
    },
    {
        "id": "flux2-klein-9b-fp8",
        "name": "FLUX.2 Klein 9B (FP8)",
        "base_model": "Flux.2 Klein 9B",
        "description": "Fast 9B multi-reference generation & editing preset (requires HF access for BFL FP8 or replace with Civitai Klein 9B checkpoint).",
        "recommended_gpu": "NVIDIA RTX A5000",
        "estimated_vram_gb": 22,
        "files": [
            {
                "source": "hf_public",
                "target_folder": "diffusion_models",
                "filename": "flux-2-klein-9b-fp8.safetensors",
                "repo_id": "black-forest-labs/FLUX.2-klein-9b-fp8",
                "repo_filename": "flux-2-klein-9b-fp8.safetensors",
                "size_label": "~9.4 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "text_encoders",
                "filename": "qwen_3_8b_fp8mixed.safetensors",
                "repo_id": "Comfy-Org/Flux-2-Klein-9B",
                "repo_filename": "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
                "size_label": "~8.0 GB",
            },
            {
                "source": "hf_public",
                "target_folder": "vae",
                "filename": "flux2-vae.safetensors",
                "repo_id": "Comfy-Org/Flux-2-Klein-9B",
                "repo_filename": "split_files/vae/flux2-vae.safetensors",
                "size_label": "~0.3 GB",
            },
        ],
    },
]


BUILTIN_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "tpl-dataset-klein9b",
        "name": "Dataset · FLUX.2 Klein 9B",
        "role": "dataset",
        "preset_id": "flux2-klein-9b-fp8",
        "lora_ids": [],
        "gpu_id": "NVIDIA RTX A5000",
        "cloud": "SECURE",
        "disk_gb": 45,
        "auto_stop_minutes": 30,
        "idle_terminate_minutes": 5,
        "auto_fallback": True,
        "max_fallback_price_usd": 0.75,
        "mirror_to_hf_private": True,
        "include_krita": False,
        "image_override": None,
        "network_volume_id": None,
        "network_volume_mount_path": "/workspace",
        "datacenter_id": None,
    },
    {
        "id": "tpl-studio-moss",
        "name": "Studio · MOSS-Image",
        "role": "studio",
        "preset_id": "moss-image-sft-int8",
        "lora_ids": [],
        "gpu_id": "NVIDIA RTX PRO 4000 Blackwell",
        "cloud": "SECURE",
        "disk_gb": 45,
        "auto_stop_minutes": 120,
        "idle_terminate_minutes": 8,
        "auto_fallback": True,
        "max_fallback_price_usd": 0.65,
        "mirror_to_hf_private": True,
        "include_krita": False,
        "image_override": None,
        "network_volume_id": None,
        "network_volume_mount_path": "/workspace",
        "datacenter_id": None,
    },
    {
        "id": "tpl-train-moss",
        "name": "Train · Fizgig MOSS",
        "role": "train",
        "preset_id": "moss-image-sft-int8",
        "lora_ids": [],
        "gpu_id": "NVIDIA A40",
        "cloud": "SECURE",
        "disk_gb": 75,
        "auto_stop_minutes": 120,
        "idle_terminate_minutes": 2,
        "auto_fallback": True,
        "max_fallback_price_usd": 0.90,
        "mirror_to_hf_private": True,
        "include_krita": False,
        "image_override": "ghcr.io/shootthesound/fizgig:latest",
        "network_volume_id": None,
        "network_volume_mount_path": "/workspace",
        "datacenter_id": None,
    },
    {
        "id": "tpl-krita-full",
        "name": "Krita · Full Nodes",
        "role": "krita",
        "preset_id": "moss-image-sft-int8",
        "lora_ids": [],
        "gpu_id": "NVIDIA RTX A5000",
        "cloud": "SECURE",
        "disk_gb": 45,
        "auto_stop_minutes": 30,
        "idle_terminate_minutes": 10,
        "auto_fallback": True,
        "max_fallback_price_usd": 0.75,
        "mirror_to_hf_private": True,
        "include_krita": True,
        "image_override": None,
        "network_volume_id": None,
        "network_volume_mount_path": "/workspace",
        "datacenter_id": None,
    },
]


SHARED_ARCH_DEPS: dict[str, list[dict[str, Any]]] = {
    "moss image": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen3.5_9b_w4a8_gptq.safetensors",
            "repo_id": "Comfy-Org/MOSS-Image",
            "repo_filename": "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
            "size_label": "~5.5 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "flux2-vae.safetensors",
            "repo_id": "Comfy-Org/MOSS-Image",
            "repo_filename": "vae/flux2-vae.safetensors",
            "size_label": "~0.3 GB",
        },
    ],
    "zimageturbo": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen_3_4b_fp8_mixed.safetensors",
            "repo_id": "Comfy-Org/Z-Image-Turbo",
            "repo_filename": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
            "size_label": "~4.0 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "ae.safetensors",
            "repo_id": "Comfy-Org/Z-Image-Turbo",
            "repo_filename": "split_files/vae/ae.safetensors",
            "size_label": "~0.3 GB",
        },
    ],
    "qwen": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "repo_id": "Comfy-Org/Qwen-Image",
            "repo_filename": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "size_label": "~8.8 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "repo_id": "Comfy-Org/Qwen-Image",
            "repo_filename": "split_files/vae/qwen_image_vae.safetensors",
            "size_label": "~0.25 GB",
        },
    ],
    "qwen 2.1": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "repo_id": "Comfy-Org/Qwen-Image",
            "repo_filename": "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "size_label": "~8.8 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "qwen_image_vae.safetensors",
            "repo_id": "Comfy-Org/Qwen-Image",
            "repo_filename": "split_files/vae/qwen_image_vae.safetensors",
            "size_label": "~0.25 GB",
        },
    ],
    "flux.2 klein 4b": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen_3_4b.safetensors",
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "repo_filename": "split_files/text_encoders/qwen_3_4b.safetensors",
            "size_label": "~7.5 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "flux2-vae.safetensors",
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "repo_filename": "split_files/vae/flux2-vae.safetensors",
            "size_label": "~0.3 GB",
        },
    ],
    "flux.2 klein 9b": [
        {
            "source": "hf_public",
            "target_folder": "text_encoders",
            "filename": "qwen_3_8b_fp8mixed.safetensors",
            "repo_id": "Comfy-Org/Flux-2-Klein-9B",
            "repo_filename": "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
            "size_label": "~8.0 GB",
        },
        {
            "source": "hf_public",
            "target_folder": "vae",
            "filename": "flux2-vae.safetensors",
            "repo_id": "Comfy-Org/Flux-2-Klein-9B",
            "repo_filename": "split_files/vae/flux2-vae.safetensors",
            "size_label": "~0.3 GB",
        },
    ],
}


def attach_shared_arch_deps(base_model: str, files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append official HF public text_encoder + vae files if missing for a modular checkpoint preset."""
    key = str(base_model or "").strip().lower()
    deps = SHARED_ARCH_DEPS.get(key)
    if not deps:
        return list(files)
    existing_folders = {str(f.get("target_folder") or "") for f in files}
    if "diffusion_models" not in existing_folders and "checkpoints" not in existing_folders:
        return list(files)
    merged = list(files)
    for dep in deps:
        if dep["target_folder"] not in existing_folders:
            merged.append(dict(dep))
    return merged


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS presets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                recommended_gpu TEXT NOT NULL DEFAULT 'NVIDIA GeForce RTX 4090',
                estimated_vram_gb INTEGER NOT NULL DEFAULT 24,
                files_json TEXT NOT NULL,
                is_builtin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS saved_loras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                source TEXT NOT NULL,
                civitai_model_id INTEGER,
                civitai_version_id INTEGER,
                hf_repo_id TEXT,
                hf_filename TEXT,
                filename TEXT NOT NULL,
                sha256 TEXT,
                size_bytes INTEGER,
                preview_url TEXT,
                trigger_words_json TEXT NOT NULL DEFAULT '[]',
                mirrored_hf_path TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pod_sessions (
                pod_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                gpu_id TEXT NOT NULL,
                cloud TEXT NOT NULL,
                hourly_rate_usd REAL NOT NULL,
                preset_id TEXT NOT NULL,
                preset_name TEXT NOT NULL,
                agent_token TEXT NOT NULL,
                comfy_url TEXT NOT NULL,
                agent_url TEXT NOT NULL,
                status TEXT NOT NULL,
                disk_gb INTEGER NOT NULL,
                auto_stop_at TEXT NOT NULL,
                idle_terminate_minutes INTEGER NOT NULL,
                bootstrap_job_id TEXT,
                created_at TEXT NOT NULL,
                terminated_at TEXT,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                last_activity_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pod_templates (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'studio',
                preset_id TEXT NOT NULL,
                lora_ids_json TEXT NOT NULL DEFAULT '[]',
                gpu_id TEXT NOT NULL DEFAULT 'NVIDIA RTX A5000',
                cloud TEXT NOT NULL DEFAULT 'SECURE',
                disk_gb INTEGER NOT NULL DEFAULT 45,
                auto_stop_minutes INTEGER NOT NULL DEFAULT 30,
                idle_terminate_minutes INTEGER NOT NULL DEFAULT 15,
                auto_fallback INTEGER NOT NULL DEFAULT 1,
                max_fallback_price_usd REAL NOT NULL DEFAULT 0.75,
                mirror_to_hf_private INTEGER NOT NULL DEFAULT 1,
                include_krita INTEGER NOT NULL DEFAULT 0,
                image_override TEXT,
                network_volume_id TEXT,
                network_volume_mount_path TEXT NOT NULL DEFAULT '/workspace',
                datacenter_id TEXT,
                is_builtin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                trigger_word TEXT NOT NULL,
                subject_class TEXT NOT NULL DEFAULT '',
                appearance_profile TEXT NOT NULL DEFAULT '',
                pack_id TEXT NOT NULL DEFAULT 'balanced_18',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dataset_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'source',
                shot_label TEXT NOT NULL DEFAULT '',
                angle_tag TEXT NOT NULL DEFAULT '',
                shot_type TEXT NOT NULL DEFAULT '',
                blur_score REAL,
                width INTEGER,
                height INTEGER,
                flags_json TEXT NOT NULL DEFAULT '[]',
                is_anchor INTEGER NOT NULL DEFAULT 0,
                is_selected INTEGER NOT NULL DEFAULT 1,
                caption TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL DEFAULT '',
                seed INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS train_jobs (
                id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                trigger_word TEXT NOT NULL,
                lora_name TEXT NOT NULL,
                base_model_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                steps INTEGER NOT NULL,
                save_every INTEGER NOT NULL,
                sample_every INTEGER NOT NULL,
                lr REAL NOT NULL,
                lora_rank INTEGER NOT NULL,
                resolution INTEGER NOT NULL,
                quantize_type TEXT NOT NULL,
                pod_id TEXT,
                status TEXT NOT NULL,
                current_step INTEGER NOT NULL DEFAULT 0,
                loss REAL,
                samples_json TEXT NOT NULL DEFAULT '[]',
                checkpoints_json TEXT NOT NULL DEFAULT '[]',
                saved_lora_id INTEGER,
                saved_step INTEGER,
                error TEXT,
                logs_tail_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finished_at TEXT
            );

            CREATE TABLE IF NOT EXISTS studio_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'create',
                preset_id TEXT NOT NULL,
                preset_name TEXT NOT NULL,
                prompt TEXT NOT NULL,
                negative_prompt TEXT NOT NULL DEFAULT '',
                loras_json TEXT NOT NULL DEFAULT '[]',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                cfg REAL NOT NULL,
                seed INTEGER NOT NULL,
                source_image_id INTEGER,
                is_nsfw INTEGER,
                nsfw_score REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                image_key TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                embedding_json TEXT,
                has_face INTEGER NOT NULL DEFAULT 0,
                face_score REAL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            UPDATE pod_templates
            SET name = 'Train · Fizgig MOSS',
                image_override = 'ghcr.io/shootthesound/fizgig:latest',
                disk_gb = CASE WHEN disk_gb < 75 THEN 75 ELSE disk_gb END
            WHERE id = 'tpl-train-moss' AND is_builtin = 1
              AND (image_override IS NULL OR image_override = '' OR image_override LIKE '%aitoolkit%')
            """
        )
        conn.execute(
            """
            UPDATE pod_templates
            SET image_override = NULL
            WHERE id IN ('tpl-dataset-klein9b', 'tpl-studio-moss')
              AND is_builtin = 1
              AND image_override LIKE '%aitoolkit%'
            """
        )
        try:
            conn.execute("ALTER TABLE train_jobs ADD COLUMN logs_tail_json TEXT NOT NULL DEFAULT '[]'")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE datasets ADD COLUMN subject_class TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE datasets ADD COLUMN appearance_profile TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE studio_images ADD COLUMN is_nsfw INTEGER")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE studio_images ADD COLUMN nsfw_score REAL")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            """
            UPDATE pod_templates
            SET auto_stop_minutes = 120, idle_terminate_minutes = 2
            WHERE id = 'tpl-train-moss' AND is_builtin = 1
              AND auto_stop_minutes = 60
            """
        )
        conn.execute(
            """
            UPDATE pod_templates
            SET idle_terminate_minutes = 2
            WHERE id = 'tpl-train-moss' AND is_builtin = 1
              AND idle_terminate_minutes = 10
            """
        )
        conn.execute(
            """
            UPDATE pod_templates
            SET auto_stop_minutes = 120
            WHERE id = 'tpl-studio-moss' AND is_builtin = 1
              AND auto_stop_minutes = 30
            """
        )
        conn.execute(
            """
            UPDATE pod_templates
            SET gpu_id = 'NVIDIA RTX PRO 4000 Blackwell',
                max_fallback_price_usd = CASE WHEN max_fallback_price_usd > 0.65 THEN 0.65 ELSE max_fallback_price_usd END
            WHERE id = 'tpl-studio-moss' AND is_builtin = 1
              AND gpu_id IN ('NVIDIA RTX A5000', 'NVIDIA RTX PRO 4500 Blackwell')
            """
        )
        now = utc_now_iso()
        for tpl in BUILTIN_TEMPLATES:
            conn.execute(
                """
                INSERT OR IGNORE INTO pod_templates
                (id, name, role, preset_id, lora_ids_json, gpu_id, cloud, disk_gb,
                 auto_stop_minutes, idle_terminate_minutes, auto_fallback, max_fallback_price_usd,
                 mirror_to_hf_private, include_krita, image_override, network_volume_id,
                 network_volume_mount_path, datacenter_id, is_builtin, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    tpl["id"],
                    tpl["name"],
                    tpl["role"],
                    tpl["preset_id"],
                    json.dumps(tpl.get("lora_ids") or []),
                    tpl["gpu_id"],
                    tpl["cloud"],
                    int(tpl["disk_gb"]),
                    int(tpl["auto_stop_minutes"]),
                    int(tpl["idle_terminate_minutes"]),
                    1 if tpl.get("auto_fallback", True) else 0,
                    float(tpl.get("max_fallback_price_usd", 0.75)),
                    1 if tpl.get("mirror_to_hf_private", True) else 0,
                    1 if tpl.get("include_krita", False) else 0,
                    tpl.get("image_override"),
                    tpl.get("network_volume_id"),
                    tpl.get("network_volume_mount_path") or "/workspace",
                    tpl.get("datacenter_id"),
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE pod_templates
                SET idle_terminate_minutes = ?
                WHERE id = ? AND is_builtin = 1 AND idle_terminate_minutes = 15
                """,
                (int(tpl["idle_terminate_minutes"]), tpl["id"]),
            )
        for preset in BUILTIN_PRESETS:
            existing_row = conn.execute(
                "SELECT files_json, is_builtin FROM presets WHERE id = ?",
                (preset["id"],),
            ).fetchone()
            if existing_row is None:
                conn.execute(
                    """
                    INSERT INTO presets
                    (id, name, base_model, description, recommended_gpu, estimated_vram_gb, files_json, is_builtin, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        preset["id"],
                        preset["name"],
                        preset["base_model"],
                        preset["description"],
                        preset["recommended_gpu"],
                        preset["estimated_vram_gb"],
                        json.dumps(preset["files"]),
                        now,
                    ),
                )
            elif existing_row["is_builtin"]:
                old_files = json.loads(existing_row["files_json"])
                old_mirrors = {f.get("filename"): f.get("mirrored_hf_path") for f in old_files if f.get("mirrored_hf_path")}
                refreshed_files = []
                for f in preset["files"]:
                    fc = dict(f)
                    if fc["filename"] in old_mirrors:
                        fc["mirrored_hf_path"] = old_mirrors[fc["filename"]]
                    refreshed_files.append(fc)
                conn.execute(
                    """
                    UPDATE presets
                    SET name = ?, base_model = ?, description = ?, estimated_vram_gb = ?, files_json = ?
                    WHERE id = ? AND is_builtin = 1
                    """,
                    (
                        preset["name"],
                        preset["base_model"],
                        preset["description"],
                        preset["estimated_vram_gb"],
                        json.dumps(refreshed_files),
                        preset["id"],
                    ),
                )

        # Migrate custom presets that still carry invalid Comfy-Org/MOSS-Image split_files/ prefixes
        custom_rows = conn.execute("SELECT id, files_json FROM presets WHERE is_builtin = 0").fetchall()
        for crow in custom_rows:
            cfiles = json.loads(crow["files_json"])
            changed = False
            for f in cfiles:
                repo = f.get("repo_id")
                rf = str(f.get("repo_filename") or "")
                if repo == "Comfy-Org/MOSS-Image" and rf.startswith("split_files/"):
                    f["repo_filename"] = rf[len("split_files/") :]
                    changed = True
                elif repo == "Comfy-Org/z_image_turbo":
                    f["repo_id"] = "Comfy-Org/Z-Image-Turbo"
                    changed = True
                elif repo == "Comfy-Org/Qwen-Image_ComfyUI":
                    f["repo_id"] = "Comfy-Org/Qwen-Image"
                    changed = True
                elif repo == "Comfy-Org/Qwen-Image-Edit_ComfyUI":
                    f["repo_id"] = "Comfy-Org/Qwen-Image-Edit"
                    changed = True
            if changed:
                conn.execute(
                    "UPDATE presets SET files_json = ? WHERE id = ?",
                    (json.dumps(cfiles), crow["id"]),
                )
        conn.commit()


def _row_to_preset(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "base_model": row["base_model"],
        "description": row["description"],
        "recommended_gpu": row["recommended_gpu"],
        "estimated_vram_gb": int(row["estimated_vram_gb"]),
        "files": json.loads(row["files_json"]),
        "is_builtin": bool(row["is_builtin"]),
        "created_at": row["created_at"],
    }


def list_presets(db_path: Path) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM presets ORDER BY is_builtin DESC, created_at DESC"
        ).fetchall()
        return [_row_to_preset(r) for r in rows]


def get_preset(db_path: Path, preset_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM presets WHERE id = ?", (preset_id,)).fetchone()
        return _row_to_preset(row) if row else None


def upsert_preset(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO presets
            (id, name, base_model, description, recommended_gpu, estimated_vram_gb, files_json, is_builtin, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                base_model = excluded.base_model,
                description = excluded.description,
                recommended_gpu = excluded.recommended_gpu,
                estimated_vram_gb = excluded.estimated_vram_gb,
                files_json = excluded.files_json
            """,
            (
                data["id"],
                data["name"],
                data["base_model"],
                data.get("description", ""),
                data.get("recommended_gpu", "NVIDIA GeForce RTX 4090"),
                int(data.get("estimated_vram_gb", 24)),
                json.dumps(data["files"]),
                now,
            ),
        )
        conn.commit()
    return get_preset(db_path, data["id"])  # type: ignore[return-value]


def delete_preset(db_path: Path, preset_id: str) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM presets WHERE id = ? AND is_builtin = 0", (preset_id,))
        conn.commit()
        return cur.rowcount > 0


def update_preset_file_mirror_path(
    db_path: Path,
    preset_id: str,
    filename: str,
    mirrored_hf_path: str,
) -> bool:
    """Persist mirrored HF Private repo path on matching file inside a preset's files_json."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT files_json FROM presets WHERE id = ?", (preset_id,)).fetchone()
        if not row:
            return False
        files = json.loads(row["files_json"])
        changed = False
        for f in files:
            if f.get("filename") == filename and f.get("mirrored_hf_path") != mirrored_hf_path:
                f["mirrored_hf_path"] = mirrored_hf_path
                changed = True
        if changed:
            conn.execute(
                "UPDATE presets SET files_json = ? WHERE id = ?",
                (json.dumps(files), preset_id),
            )
            conn.commit()
        return changed


def _row_to_lora(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "base_model": row["base_model"],
        "source": row["source"],
        "civitai_model_id": row["civitai_model_id"],
        "civitai_version_id": row["civitai_version_id"],
        "hf_repo_id": row["hf_repo_id"],
        "hf_filename": row["hf_filename"],
        "filename": row["filename"],
        "sha256": row["sha256"],
        "size_bytes": row["size_bytes"],
        "preview_url": row["preview_url"],
        "trigger_words": json.loads(row["trigger_words_json"] or "[]"),
        "mirrored_hf_path": row["mirrored_hf_path"],
        "created_at": row["created_at"],
    }


def list_loras(db_path: Path, base_model: str | None = None) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        if base_model:
            rows = conn.execute(
                "SELECT * FROM saved_loras WHERE lower(base_model) = lower(?) ORDER BY id DESC",
                (base_model,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM saved_loras ORDER BY id DESC").fetchall()
        return [_row_to_lora(r) for r in rows]


def get_lora(db_path: Path, lora_id: int) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM saved_loras WHERE id = ?", (lora_id,)).fetchone()
        return _row_to_lora(row) if row else None


def create_lora(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_loras
            (name, base_model, source, civitai_model_id, civitai_version_id, hf_repo_id, hf_filename,
             filename, sha256, size_bytes, preview_url, trigger_words_json, mirrored_hf_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["name"],
                data["base_model"],
                data.get("source", "civitai"),
                data.get("civitai_model_id"),
                data.get("civitai_version_id"),
                data.get("hf_repo_id"),
                data.get("hf_filename"),
                data["filename"],
                (data.get("sha256") or "").upper() or None,
                data.get("size_bytes"),
                data.get("preview_url"),
                json.dumps(data.get("trigger_words") or []),
                data.get("mirrored_hf_path"),
                now,
            ),
        )
        conn.commit()
        new_id = int(cur.lastrowid)
    return get_lora(db_path, new_id)  # type: ignore[return-value]


def update_lora_mirror_path(db_path: Path, lora_id: int, mirrored_hf_path: str) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE saved_loras SET mirrored_hf_path = ? WHERE id = ?",
            (mirrored_hf_path, lora_id),
        )
        conn.commit()


def update_lora_mirror_by_filename(db_path: Path, filename: str, mirrored_hf_path: str) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE saved_loras SET mirrored_hf_path = ? WHERE filename = ? AND (mirrored_hf_path IS NULL OR mirrored_hf_path != ?)",
            (mirrored_hf_path, filename, mirrored_hf_path),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_lora(db_path: Path, lora_id: int) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM saved_loras WHERE id = ?", (lora_id,))
        conn.commit()
        return cur.rowcount > 0


def create_pod_session(db_path: Path, session: dict[str, Any]) -> dict[str, Any]:
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO pod_sessions
            (pod_id, name, gpu_id, cloud, hourly_rate_usd, preset_id, preset_name, agent_token,
             comfy_url, agent_url, status, disk_gb, auto_stop_at, idle_terminate_minutes,
             bootstrap_job_id, created_at, terminated_at, estimated_cost_usd, last_activity_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session["pod_id"],
                session["name"],
                session["gpu_id"],
                session["cloud"],
                float(session["hourly_rate_usd"]),
                session["preset_id"],
                session["preset_name"],
                session["agent_token"],
                session["comfy_url"],
                session["agent_url"],
                session["status"],
                int(session["disk_gb"]),
                session["auto_stop_at"],
                int(session["idle_terminate_minutes"]),
                session.get("bootstrap_job_id"),
                session["created_at"],
                session.get("terminated_at"),
                float(session.get("estimated_cost_usd", 0.0)),
                session["last_activity_at"],
            ),
        )
        conn.commit()
    return get_pod_session(db_path, session["pod_id"])  # type: ignore[return-value]


def get_pod_session(db_path: Path, pod_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM pod_sessions WHERE pod_id = ?", (pod_id,)).fetchone()
        return dict(row) if row else None


def list_pod_sessions(db_path: Path, active_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        if active_only:
            rows = conn.execute(
                "SELECT * FROM pod_sessions WHERE status NOT IN ('terminated', 'stopped', 'error') ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM pod_sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def update_pod_session(db_path: Path, pod_id: str, **updates: Any) -> None:
    if not updates:
        return
    cols = ", ".join(f"{k} = ?" for k in updates.keys())
    values = list(updates.values()) + [pod_id]
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE pod_sessions SET {cols} WHERE pod_id = ?", values)
        conn.commit()


def _row_to_template(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "role": row["role"],
        "preset_id": row["preset_id"],
        "lora_ids": [int(x) for x in json.loads(row["lora_ids_json"] or "[]")],
        "gpu_id": row["gpu_id"],
        "cloud": row["cloud"],
        "disk_gb": int(row["disk_gb"]),
        "auto_stop_minutes": int(row["auto_stop_minutes"]),
        "idle_terminate_minutes": int(row["idle_terminate_minutes"]),
        "auto_fallback": bool(row["auto_fallback"]),
        "max_fallback_price_usd": float(row["max_fallback_price_usd"]),
        "mirror_to_hf_private": bool(row["mirror_to_hf_private"]),
        "include_krita": bool(row["include_krita"]),
        "image_override": row["image_override"] or None,
        "network_volume_id": row["network_volume_id"] or None,
        "network_volume_mount_path": row["network_volume_mount_path"] or "/workspace",
        "datacenter_id": row["datacenter_id"] or None,
        "is_builtin": bool(row["is_builtin"]),
        "created_at": row["created_at"],
    }


def list_pod_templates(db_path: Path) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM pod_templates ORDER BY is_builtin DESC, role ASC, name ASC"
        ).fetchall()
        return [_row_to_template(r) for r in rows]


def get_pod_template(db_path: Path, template_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM pod_templates WHERE id = ?", (template_id,)).fetchone()
        return _row_to_template(row) if row else None


def upsert_pod_template(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    image_override = (data.get("image_override") or "").strip() or None
    net_vol_id = (data.get("network_volume_id") or "").strip() or None
    net_vol_path = (data.get("network_volume_mount_path") or "/workspace").strip() or "/workspace"
    dc_id = (data.get("datacenter_id") or "").strip() or None
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO pod_templates
            (id, name, role, preset_id, lora_ids_json, gpu_id, cloud, disk_gb,
             auto_stop_minutes, idle_terminate_minutes, auto_fallback, max_fallback_price_usd,
             mirror_to_hf_private, include_krita, image_override, network_volume_id,
             network_volume_mount_path, datacenter_id, is_builtin, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                role = excluded.role,
                preset_id = excluded.preset_id,
                lora_ids_json = excluded.lora_ids_json,
                gpu_id = excluded.gpu_id,
                cloud = excluded.cloud,
                disk_gb = excluded.disk_gb,
                auto_stop_minutes = excluded.auto_stop_minutes,
                idle_terminate_minutes = excluded.idle_terminate_minutes,
                auto_fallback = excluded.auto_fallback,
                max_fallback_price_usd = excluded.max_fallback_price_usd,
                mirror_to_hf_private = excluded.mirror_to_hf_private,
                include_krita = excluded.include_krita,
                image_override = excluded.image_override,
                network_volume_id = excluded.network_volume_id,
                network_volume_mount_path = excluded.network_volume_mount_path,
                datacenter_id = excluded.datacenter_id
            """,
            (
                data["id"],
                data["name"],
                data.get("role", "studio"),
                data["preset_id"],
                json.dumps([int(x) for x in (data.get("lora_ids") or [])]),
                data.get("gpu_id", "NVIDIA RTX A5000"),
                str(data.get("cloud", "SECURE")).upper(),
                int(data.get("disk_gb", 45)),
                int(data.get("auto_stop_minutes", 30)),
                int(data.get("idle_terminate_minutes", 15)),
                1 if data.get("auto_fallback", True) else 0,
                float(data.get("max_fallback_price_usd", 0.75)),
                1 if data.get("mirror_to_hf_private", True) else 0,
                1 if data.get("include_krita", False) else 0,
                image_override,
                net_vol_id,
                net_vol_path,
                dc_id,
                now,
            ),
        )
        conn.commit()
    return get_pod_template(db_path, data["id"])  # type: ignore[return-value]


def delete_pod_template(db_path: Path, template_id: str) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM pod_templates WHERE id = ? AND is_builtin = 0", (template_id,))
        conn.commit()
        return cur.rowcount > 0


def _row_to_dataset_image(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "dataset_id": row["dataset_id"],
        "filename": row["filename"],
        "kind": row["kind"],
        "shot_label": row["shot_label"] or "",
        "angle_tag": row["angle_tag"] or "",
        "shot_type": row["shot_type"] or "",
        "blur_score": float(row["blur_score"]) if row["blur_score"] is not None else None,
        "width": int(row["width"]) if row["width"] is not None else None,
        "height": int(row["height"]) if row["height"] is not None else None,
        "flags": [str(x) for x in json.loads(row["flags_json"] or "[]")],
        "is_anchor": bool(row["is_anchor"]),
        "is_selected": bool(row["is_selected"]),
        "caption": row["caption"] or "",
        "prompt": row["prompt"] or "",
        "seed": int(row["seed"]) if row["seed"] is not None else None,
        "created_at": row["created_at"],
    }


_DEFAULT_CAPTION_BOILERPLATE = frozenset(
    {
        "closeup shot",
        "close-up shot",
        "medium shot",
        "full shot",
        "full body shot",
        "front view",
        "three quarter view",
        "three-quarter view",
        "side view",
        "side profile",
        "side profile view",
        "profile view",
        "portrait",
        "original",
        "photo",
    }
)


def is_default_short_caption(
    caption: str,
    trigger_word: str = "",
    subject_class: str = "",
) -> bool:
    """Return True when caption only contains trigger/class prefix and boilerplate shot/angle tags."""
    raw = str(caption or "").strip().lower()
    if not raw:
        return True
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    tw = str(trigger_word or "").strip().lower()
    sc = str(subject_class or "").strip().lower()
    while parts:
        head = parts[0]
        if (tw and head == tw) or (sc and head == sc):
            parts.pop(0)
            continue
        break
    if not parts:
        return True
    return all(p in _DEFAULT_CAPTION_BOILERPLATE for p in parts)


def _enrich_dataset_row(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    imgs = conn.execute(
        "SELECT kind, is_anchor, is_selected, flags_json, caption FROM dataset_images WHERE dataset_id = ?",
        (row["id"],),
    ).fetchall()
    src_n = sum(1 for r in imgs if r["kind"] == "source")
    gen_n = sum(1 for r in imgs if r["kind"] == "generated")
    sel_n = sum(1 for r in imgs if r["is_selected"])
    anc_n = sum(1 for r in imgs if r["is_anchor"])
    flg_n = sum(1 for r in imgs if json.loads(r["flags_json"] or "[]"))
    subj = (row["subject_class"] or "") if "subject_class" in row.keys() else ""
    app_prof = (row["appearance_profile"] or "") if "appearance_profile" in row.keys() else ""
    uncap_n = sum(
        1
        for r in imgs
        if r["is_selected"]
        and is_default_short_caption(r["caption"] or "", row["trigger_word"] or "", subj)
    )
    return {
        "id": row["id"],
        "name": row["name"],
        "trigger_word": row["trigger_word"],
        "subject_class": subj,
        "appearance_profile": app_prof,
        "pack_id": row["pack_id"],
        "source_count": src_n,
        "generated_count": gen_n,
        "selected_count": sel_n,
        "uncaptioned_selected_count": uncap_n,
        "anchor_count": anc_n,
        "flagged_count": flg_n,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_datasets(db_path: Path) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY updated_at DESC").fetchall()
        return [_enrich_dataset_row(conn, r) for r in rows]


def get_dataset(db_path: Path, dataset_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _enrich_dataset_row(conn, row) if row else None


def create_dataset(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO datasets (id, name, trigger_word, subject_class, pack_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["id"],
                data["name"],
                data["trigger_word"],
                (data.get("subject_class") or "").strip(),
                data.get("pack_id", "balanced_18"),
                now,
                now,
            ),
        )
        conn.commit()
    return get_dataset(db_path, data["id"])  # type: ignore[return-value]


def update_dataset(db_path: Path, dataset_id: str, **updates: Any) -> None:
    if not updates:
        return
    updates["updated_at"] = utc_now_iso()
    cols = ", ".join(f"{k} = ?" for k in updates.keys())
    values = list(updates.values()) + [dataset_id]
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE datasets SET {cols} WHERE id = ?", values)
        conn.commit()


def delete_dataset(db_path: Path, dataset_id: str) -> bool:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM dataset_images WHERE dataset_id = ?", (dataset_id,))
        cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        conn.commit()
        return cur.rowcount > 0


def list_dataset_images(db_path: Path, dataset_id: str) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM dataset_images WHERE dataset_id = ? ORDER BY kind DESC, id ASC",
            (dataset_id,),
        ).fetchall()
        return [_row_to_dataset_image(r) for r in rows]


def get_dataset_image(db_path: Path, image_id: int) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM dataset_images WHERE id = ?", (image_id,)).fetchone()
        return _row_to_dataset_image(row) if row else None


def create_dataset_image(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO dataset_images
            (dataset_id, filename, kind, shot_label, angle_tag, shot_type, blur_score,
             width, height, flags_json, is_anchor, is_selected, caption, prompt, seed, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["dataset_id"],
                data["filename"],
                data.get("kind", "source"),
                data.get("shot_label", ""),
                data.get("angle_tag", ""),
                data.get("shot_type", ""),
                data.get("blur_score"),
                data.get("width"),
                data.get("height"),
                json.dumps(data.get("flags") or []),
                1 if data.get("is_anchor", False) else 0,
                1 if data.get("is_selected", True) else 0,
                data.get("caption", ""),
                data.get("prompt", ""),
                data.get("seed"),
                now,
            ),
        )
        conn.execute("UPDATE datasets SET updated_at = ? WHERE id = ?", (now, data["dataset_id"]))
        conn.commit()
        new_id = int(cur.lastrowid)
    return get_dataset_image(db_path, new_id)  # type: ignore[return-value]


def update_dataset_image(db_path: Path, image_id: int, **updates: Any) -> dict[str, Any] | None:
    if not updates:
        return get_dataset_image(db_path, image_id)
    mapped: dict[str, Any] = {}
    for k, v in updates.items():
        if k == "flags":
            mapped["flags_json"] = json.dumps(list(v or []))
        elif k in ("is_anchor", "is_selected"):
            mapped[k] = 1 if v else 0
        else:
            mapped[k] = v
    cols = ", ".join(f"{k} = ?" for k in mapped.keys())
    values = list(mapped.values()) + [image_id]
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE dataset_images SET {cols} WHERE id = ?", values)
        conn.commit()
    return get_dataset_image(db_path, image_id)


def delete_dataset_image(db_path: Path, image_id: int) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM dataset_images WHERE id = ?", (image_id,))
        conn.commit()
        return cur.rowcount > 0


def _row_to_train_job(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "dataset_name": row["dataset_name"],
        "trigger_word": row["trigger_word"],
        "lora_name": row["lora_name"],
        "base_model_id": row["base_model_id"],
        "mode": row["mode"],
        "steps": int(row["steps"]),
        "save_every": int(row["save_every"]),
        "sample_every": int(row["sample_every"]),
        "lr": float(row["lr"]),
        "lora_rank": int(row["lora_rank"]),
        "resolution": int(row["resolution"]),
        "quantize_type": row["quantize_type"] or "",
        "pod_id": row["pod_id"] or None,
        "status": row["status"],
        "current_step": int(row["current_step"] or 0),
        "loss": float(row["loss"]) if row["loss"] is not None else None,
        "samples": json.loads(row["samples_json"] or "[]"),
        "checkpoints": json.loads(row["checkpoints_json"] or "[]"),
        "saved_lora_id": int(row["saved_lora_id"]) if row["saved_lora_id"] is not None else None,
        "saved_step": int(row["saved_step"]) if row["saved_step"] is not None else None,
        "error": row["error"] or None,
        "logs_tail": json.loads(row["logs_tail_json"] or "[]") if "logs_tail_json" in row.keys() else [],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "finished_at": row["finished_at"] or None,
    }


def list_train_jobs(db_path: Path, limit: int = 30) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM train_jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_train_job(r) for r in rows]


def get_train_job(db_path: Path, job_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM train_jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_train_job(row) if row else None


def get_latest_train_job_for_pod(db_path: Path, pod_id: str) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM train_jobs WHERE pod_id = ? ORDER BY created_at DESC LIMIT 1",
            (pod_id,),
        ).fetchone()
        return _row_to_train_job(row) if row else None


def create_train_job(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO train_jobs
            (id, dataset_id, dataset_name, trigger_word, lora_name, base_model_id, mode,
             steps, save_every, sample_every, lr, lora_rank, resolution, quantize_type,
             pod_id, status, current_step, loss, samples_json, checkpoints_json,
             saved_lora_id, saved_step, error, created_at, updated_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["id"],
                data["dataset_id"],
                data["dataset_name"],
                data["trigger_word"],
                data["lora_name"],
                data.get("base_model_id", "OpenMOSS-Team/MOSS-Image-Base"),
                data.get("mode", "character"),
                int(data.get("steps", 1200)),
                int(data.get("save_every", 200)),
                int(data.get("sample_every", 200)),
                float(data.get("lr", 1e-4)),
                int(data.get("lora_rank", 16)),
                int(data.get("resolution", 1024)),
                str(data.get("quantize_type", "qfloat8")),
                data.get("pod_id"),
                data.get("status", "uploading"),
                int(data.get("current_step", 0)),
                data.get("loss"),
                json.dumps(data.get("samples") or []),
                json.dumps(data.get("checkpoints") or []),
                data.get("saved_lora_id"),
                data.get("saved_step"),
                data.get("error"),
                now,
                now,
                data.get("finished_at"),
            ),
        )
        conn.commit()
    return get_train_job(db_path, data["id"])  # type: ignore[return-value]


def update_train_job(db_path: Path, job_id: str, **updates: Any) -> dict[str, Any] | None:
    if not updates:
        return get_train_job(db_path, job_id)
    mapped: dict[str, Any] = {"updated_at": utc_now_iso()}
    for k, v in updates.items():
        if k == "samples":
            mapped["samples_json"] = json.dumps(v or [])
        elif k == "checkpoints":
            mapped["checkpoints_json"] = json.dumps(v or [])
        elif k == "logs_tail":
            mapped["logs_tail_json"] = json.dumps(list(v or [])[-120:])
        else:
            mapped[k] = v
    cols = ", ".join(f"{k} = ?" for k in mapped.keys())
    values = list(mapped.values()) + [job_id]
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE train_jobs SET {cols} WHERE id = ?", values)
        conn.commit()
    return get_train_job(db_path, job_id)


def delete_train_job(db_path: Path, job_id: str) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM train_jobs WHERE id = ?", (job_id,))
        conn.commit()
        return cur.rowcount > 0


def _row_to_studio_image(row: sqlite3.Row) -> dict[str, Any]:
    keys = set(row.keys())
    raw_nsfw = row["is_nsfw"] if "is_nsfw" in keys else None
    raw_score = row["nsfw_score"] if "nsfw_score" in keys else None
    return {
        "id": int(row["id"]),
        "filename": row["filename"],
        "mode": row["mode"] or "create",
        "preset_id": row["preset_id"],
        "preset_name": row["preset_name"],
        "prompt": row["prompt"],
        "negative_prompt": row["negative_prompt"] or "",
        "loras": json.loads(row["loras_json"] or "[]"),
        "width": int(row["width"]),
        "height": int(row["height"]),
        "steps": int(row["steps"]),
        "cfg": float(row["cfg"]),
        "seed": int(row["seed"]),
        "source_image_id": int(row["source_image_id"]) if row["source_image_id"] is not None else None,
        "is_nsfw": bool(raw_nsfw) if raw_nsfw is not None else None,
        "nsfw_score": float(raw_score) if raw_score is not None else None,
        "created_at": row["created_at"],
    }


def list_studio_images(
    db_path: Path,
    *,
    q: str = "",
    lora: str = "",
    mode: str = "",
    limit: int = 120,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if q.strip():
        clauses.append("LOWER(prompt) LIKE ?")
        params.append(f"%{q.strip().lower()}%")
    if lora.strip():
        clauses.append("LOWER(loras_json) LIKE ?")
        params.append(f"%{lora.strip().lower()}%")
    if mode.strip() in ("create", "edit"):
        clauses.append("mode = ?")
        params.append(mode.strip())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM studio_images {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_studio_image(r) for r in rows]


def get_studio_image(db_path: Path, image_id: int) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM studio_images WHERE id = ?", (image_id,)).fetchone()
        return _row_to_studio_image(row) if row else None


def create_studio_image(db_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now_iso()
    raw_nsfw = data.get("is_nsfw")
    nsfw_int = (1 if raw_nsfw else 0) if raw_nsfw is not None else None
    raw_score = data.get("nsfw_score")
    nsfw_score = float(raw_score) if raw_score is not None else None
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO studio_images
            (filename, mode, preset_id, preset_name, prompt, negative_prompt,
             loras_json, width, height, steps, cfg, seed, source_image_id,
             is_nsfw, nsfw_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["filename"],
                data.get("mode", "create"),
                data["preset_id"],
                data["preset_name"],
                data["prompt"],
                data.get("negative_prompt", ""),
                json.dumps(data.get("loras") or []),
                int(data.get("width", 896)),
                int(data.get("height", 1152)),
                int(data.get("steps", 25)),
                float(data.get("cfg", 2.5)),
                int(data.get("seed", 0)),
                data.get("source_image_id"),
                nsfw_int,
                nsfw_score,
                now,
            ),
        )
        conn.commit()
        new_id = int(cur.lastrowid)
    return get_studio_image(db_path, new_id)  # type: ignore[return-value]


def update_studio_image_nsfw(
    db_path: Path,
    image_id: int,
    is_nsfw: bool,
    nsfw_score: float,
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE studio_images SET is_nsfw = ?, nsfw_score = ? WHERE id = ?",
            (1 if is_nsfw else 0, float(nsfw_score), int(image_id)),
        )
        conn.commit()


def delete_studio_image(db_path: Path, image_id: int) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM studio_images WHERE id = ?", (image_id,))
        conn.commit()
        return cur.rowcount > 0


def get_face_embedding(
    db_path: Path,
    image_key: str,
    model_id: str,
    mtime_ns: int,
) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT image_key, model_id, mtime_ns, embedding_json, has_face, face_score, created_at
            FROM face_embeddings
            WHERE image_key = ? AND model_id = ? AND mtime_ns = ?
            """,
            (image_key, model_id, int(mtime_ns)),
        ).fetchone()
    if not row:
        return None
    emb = json.loads(row["embedding_json"]) if row["embedding_json"] else None
    return {
        "image_key": row["image_key"],
        "model_id": row["model_id"],
        "mtime_ns": int(row["mtime_ns"]),
        "embedding": emb,
        "has_face": bool(row["has_face"]),
        "face_score": float(row["face_score"]) if row["face_score"] is not None else None,
        "created_at": row["created_at"],
    }


def upsert_face_embedding(
    db_path: Path,
    image_key: str,
    model_id: str,
    mtime_ns: int,
    embedding: list[float] | None,
    has_face: bool,
    face_score: float | None = None,
) -> None:
    now = utc_now_iso()
    emb_json = json.dumps(embedding) if embedding is not None else None
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO face_embeddings
                (image_key, model_id, mtime_ns, embedding_json, has_face, face_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_key) DO UPDATE SET
                model_id = excluded.model_id,
                mtime_ns = excluded.mtime_ns,
                embedding_json = excluded.embedding_json,
                has_face = excluded.has_face,
                face_score = excluded.face_score,
                created_at = excluded.created_at
            """,
            (
                image_key,
                model_id,
                int(mtime_ns),
                emb_json,
                1 if has_face else 0,
                float(face_score) if face_score is not None else None,
                now,
            ),
        )
        conn.commit()
