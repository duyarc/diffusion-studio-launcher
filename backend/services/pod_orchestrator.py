"""Pod lifecycle orchestrator, bootstrap manifest builder, and idle auto-terminator."""

from __future__ import annotations

import base64
import json
import secrets
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings
from backend.db import (
    create_lora,
    create_pod_session,
    get_lora,
    get_pod_session,
    get_pod_template,
    get_preset,
    list_pod_sessions,
    update_lora_mirror_by_filename,
    update_lora_mirror_path,
    update_pod_session,
    update_preset_file_mirror_path,
    utc_now_iso,
)
from backend.models import HotLoadLoraRequest, PodLaunchRequest
from backend.services.civitai_lookup import resolve_civitai_model
from backend.services.runpod_client import (
    RunPodClient,
    RunPodError,
    build_proxy_urls,
    estimate_hourly_rate,
    extract_pod_hourly_rate,
    fetch_available_gpus,
    is_gpu_unavailable_error,
)


class NoGpuAvailableError(RuntimeError):
    """Raised when primary and auto-fallback GPUs are unavailable."""

    def __init__(
        self,
        message: str,
        *,
        tried: list[dict[str, Any]],
        available_gpus: list[dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.message = message
        self.tried = tried
        self.available_gpus = available_gpus


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_POD_AGENT_FILE = _PROJECT_ROOT / "pod" / "agent.py"
_TRAIN_AGENT_FILE = _PROJECT_ROOT / "pod" / "train_agent.py"
_REFRESH_NODE_FILE = _PROJECT_ROOT / "pod" / "comfy_refresh_node" / "__init__.py"
_LAUNCH_LOCK = threading.Lock()

KRITA_COMMON_MODELS: list[dict[str, Any]] = [
    {
        "source": "hf_public",
        "target_folder": "inpaint",
        "filename": "MAT_Places512_G_fp16.safetensors",
        "repo_id": "Acly/MAT",
        "repo_filename": "MAT_Places512_G_fp16.safetensors",
    },
    {
        "source": "hf_public",
        "target_folder": "upscale_models",
        "filename": "2x_DF2K_Redux_RealPLKSRLayerNorm_450k_fp16.safetensors",
        "repo_id": "Acly/PLKSR",
        "repo_filename": "2x_DF2K_Redux_RealPLKSRLayerNorm_450k_fp16.safetensors",
    },
    {
        "source": "hf_public",
        "target_folder": "upscale_models",
        "filename": "4x_DF2K_Redux_RealPLKSRLayerNorm_50k_fp16.safetensors",
        "repo_id": "Acly/PLKSR",
        "repo_filename": "4x_DF2K_Redux_RealPLKSRLayerNorm_50k_fp16.safetensors",
    },
]

_FAST_BOOT_SCRIPT = r"""set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/tmp/hf_cache

COMFY_DIR=""
for d in /comfyui /opt/ComfyUI /workspace/ComfyUI /ComfyUI /root/ComfyUI; do
  if [ -f "$d/main.py" ]; then COMFY_DIR="$d"; break; fi
done
if [ -z "$COMFY_DIR" ]; then
  COMFY_DIR="$(find / -maxdepth 3 -iname "main.py" \( -ipath "*comfyui*" \) 2>/dev/null | head -n 1 | xargs -r dirname || true)"
fi
if [ -z "$COMFY_DIR" ]; then
  echo "[fast-boot] Cloning ComfyUI into /opt/ComfyUI..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI
  COMFY_DIR="/opt/ComfyUI"
fi
export COMFY_MODELS_DIR="$COMFY_DIR/models"
if [ "${USE_NETWORK_VOLUME:-0}" = "1" ] && [ -d "${NETWORK_VOLUME_PATH:-/workspace}" ]; then
  export HF_HOME="${NETWORK_VOLUME_PATH:-/workspace}/hf_cache"
  VOL_MODELS="${NETWORK_VOLUME_PATH:-/workspace}/models"
  mkdir -p "$HF_HOME" "$VOL_MODELS"
  if [ ! -L "$COMFY_DIR/models" ]; then
    cp -rn "$COMFY_DIR/models/." "$VOL_MODELS/" 2>/dev/null || true
    rm -rf "$COMFY_DIR/models"
    ln -s "$VOL_MODELS" "$COMFY_DIR/models"
  fi
  export COMFY_MODELS_DIR="$VOL_MODELS"
  echo "[fast-boot] Using Network Volume models at $COMFY_MODELS_DIR"
fi
echo "[fast-boot] COMFY_DIR=$COMFY_DIR"

PY=""
for cand in "$COMFY_DIR/.venv/bin/python" /opt/venv/bin/python /opt/conda/bin/python /usr/local/bin/python3 python3 python; do
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    if "$cand" -c "import torch" >/dev/null 2>&1; then PY="$cand"; break; fi
  fi
done
if [ -z "$PY" ]; then PY="$(command -v python3 || command -v python)"; fi
echo "[fast-boot] PY=$PY"

mkdir -p /tmp/studio-agent "$HF_HOME" "$COMFY_DIR/custom_nodes/diffusion_studio_refresh" \
  "$COMFY_MODELS_DIR/diffusion_models" "$COMFY_MODELS_DIR/checkpoints" "$COMFY_MODELS_DIR/loras" \
  "$COMFY_MODELS_DIR/text_encoders" "$COMFY_MODELS_DIR/vae" "$COMFY_MODELS_DIR/inpaint" \
  "$COMFY_MODELS_DIR/upscale_models" "$COMFY_MODELS_DIR/controlnet" "$COMFY_MODELS_DIR/ipadapter" "$COMFY_MODELS_DIR/clip_vision"

COMFY_REFRESH_DEST="$COMFY_DIR/custom_nodes/diffusion_studio_refresh/__init__.py" "$PY" -c 'import base64, os, pathlib; pathlib.Path("/tmp/studio-agent/agent.py").write_bytes(base64.b64decode(os.environ["POD_AGENT_B64"])); pathlib.Path(os.environ["COMFY_REFRESH_DEST"]).write_bytes(base64.b64decode(os.environ["REFRESH_NODE_B64"]))'

if ! "$PY" -c "import fastapi, uvicorn, httpx, huggingface_hub, hf_xet" >/dev/null 2>&1; then
  echo "[fast-boot] Installing lightweight agent deps..."
  "$PY" -m pip install -q --no-cache-dir --timeout 30 --retries 2 fastapi uvicorn httpx "huggingface_hub>=0.29" hf-xet
fi

if ! command -v aria2c >/dev/null 2>&1 || ! command -v gcc >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    MISSING_PKGS=""
    command -v aria2c >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS aria2"
    command -v gcc >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS gcc"
    echo "[fast-boot] Installing system packages:$MISSING_PKGS"
    (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $MISSING_PKGS >/dev/null 2>&1) || true
  fi
fi

# Auto-upgrade ComfyUI in-place BEFORE /sync so hf-xet never starves GitHub/PyPI
if ! grep -q "moss_image" "$COMFY_DIR/comfy/model_detection.py" 2>/dev/null; then
  echo "[fast-boot] Upgrading ComfyUI to latest master for MOSS-Image / int8_convrot support..."
  if curl -fSL --connect-timeout 10 --max-time 60 --retry 2 --retry-delay 2 \
      -o /tmp/comfy_master.tar.gz \
      https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz; then
    tar -xzf /tmp/comfy_master.tar.gz --strip-components=1 -C "$COMFY_DIR"
    rm -f /tmp/comfy_master.tar.gz
  else
    echo "[fast-boot] WARNING: ComfyUI master tarball download failed; continuing with baked version"
  fi
  if [ -f "$COMFY_DIR/requirements.txt" ]; then
    grep -vE '^(torch|torchvision|torchaudio)([=<>!~ ]|$)' "$COMFY_DIR/requirements.txt" > /tmp/comfy_req_notorch.txt
    "$PY" -m pip install -q --no-cache-dir --timeout 30 --retries 2 -r /tmp/comfy_req_notorch.txt || true
  fi
fi

# Clone all 4 required Krita AI Diffusion custom nodes if requested by template
if [ "${INCLUDE_KRITA_NODES:-1}" = "1" ]; then
  echo "[fast-boot] Installing Krita AI Diffusion custom nodes..."
  for pair in \
    "comfyui-inpaint-nodes:https://github.com/Acly/comfyui-inpaint-nodes.git" \
    "comfyui-tooling-nodes:https://github.com/Acly/comfyui-tooling-nodes.git" \
    "ComfyUI_IPAdapter_plus:https://github.com/cubiq/ComfyUI_IPAdapter_plus.git" \
    "comfyui_controlnet_aux:https://github.com/Fannovel16/comfyui_controlnet_aux.git"; do
    name="${pair%%:*}"
    url="${pair#*:}"
    if [ ! -d "$COMFY_DIR/custom_nodes/$name" ]; then
      timeout 45 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=20 clone --depth 1 "$url" "$COMFY_DIR/custom_nodes/$name" >/dev/null 2>&1 || true
    fi
  done
  if ! "$PY" -c "import einops, timm, skimage, cv2, fvcore, yacs" >/dev/null 2>&1; then
    "$PY" -m pip install -q --no-cache-dir --timeout 30 --retries 2 einops timm scikit-image opencv-python-headless fvcore yacs || true
  fi
else
  echo "[fast-boot] Skipping Krita custom nodes (Fast-Boot web mode)"
fi

# Start Pod Agent (:8189), ComfyUI (:8188), and trigger /sync in parallel with ComfyUI boot
echo "[fast-boot] Starting Pod Agent on :8189..."
"$PY" -m uvicorn agent:app --app-dir /tmp/studio-agent --host 0.0.0.0 --port 8189 &
AGENT_PID=$!
COMFY_PID=""
trap 'kill "$AGENT_PID" ${COMFY_PID:+"$COMFY_PID"} 2>/dev/null || true' TERM INT

echo "[fast-boot] Starting ComfyUI on :8188..."
"$PY" "$COMFY_DIR/main.py" --listen 0.0.0.0 --port 8188 --enable-cors-header "*" &
COMFY_PID=$!

if [ -n "${BOOTSTRAP_MANIFEST_B64:-}" ]; then
  (
    for _ in $(seq 1 60); do
      if curl -sf http://127.0.0.1:8189/ping >/dev/null 2>&1; then break; fi
      sleep 0.5
    done
    MANIFEST_JSON=$(printf '%s' "$BOOTSTRAP_MANIFEST_B64" | base64 -d)
    AUTH_ARGS=()
    if [ -n "${POD_AGENT_TOKEN:-}" ]; then AUTH_ARGS=(-H "Authorization: Bearer ${POD_AGENT_TOKEN}"); fi
    curl -sf -X POST "http://127.0.0.1:8189/sync" -H "Content-Type: application/json" "${AUTH_ARGS[@]}" -d "$MANIFEST_JSON" || echo "[bootstrap] /sync failed"
  ) &
fi

wait -n "$AGENT_PID" "$COMFY_PID"
"""


_TRAIN_BOOT_SCRIPT = r"""set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/tmp/hf_cache
export TRAIN_WORKSPACE=/tmp/train_workspace

if [ "${USE_NETWORK_VOLUME:-0}" = "1" ] && [ -d "${NETWORK_VOLUME_PATH:-/workspace}" ]; then
  export HF_HOME="${NETWORK_VOLUME_PATH:-/workspace}/hf_cache"
fi

AITK_DIR=""
for d in /app/ai-toolkit /workspace/ai-toolkit /opt/ai-toolkit /ai-toolkit; do
  if [ -f "$d/run.py" ]; then AITK_DIR="$d"; break; fi
done
if [ -z "$AITK_DIR" ]; then
  echo "[train-boot] Cloning ostris/ai-toolkit into /opt/ai-toolkit..."
  git clone --depth 1 https://github.com/ostris/ai-toolkit.git /opt/ai-toolkit
  AITK_DIR="/opt/ai-toolkit"
fi
echo "[train-boot] Updating ai-toolkit for latest moss_image fixes..."
timeout 45 git -C "$AITK_DIR" pull --ff-only || true
export AITK_DIR
echo "[train-boot] AITK_DIR=$AITK_DIR"

PY=""
for cand in "$AITK_DIR/venv/bin/python" "$AITK_DIR/.venv/bin/python" /opt/venv/bin/python /opt/conda/bin/python /usr/local/bin/python3 python3 python; do
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    if "$cand" -c "import torch" >/dev/null 2>&1; then PY="$cand"; break; fi
  fi
done
if [ -z "$PY" ]; then PY="$(command -v python3 || command -v python)"; fi
echo "[train-boot] PY=$PY"

mkdir -p /tmp/studio-train-agent "$HF_HOME" "$TRAIN_WORKSPACE/datasets" "$TRAIN_WORKSPACE/configs" "$TRAIN_WORKSPACE/output"
"$PY" -c 'import base64, os, pathlib; pathlib.Path("/tmp/studio-train-agent/train_agent.py").write_bytes(base64.b64decode(os.environ["TRAIN_AGENT_B64"]))'

if ! "$PY" -c "import fastapi, uvicorn, multipart, yaml, huggingface_hub, hf_xet" >/dev/null 2>&1; then
  echo "[train-boot] Installing lightweight train agent deps..."
  "$PY" -m pip install -q --no-cache-dir --timeout 30 --retries 2 fastapi uvicorn python-multipart pyyaml "huggingface_hub>=0.29" hf-xet
fi

echo "[train-boot] Starting Training Agent on :8189..."
exec "$PY" -m uvicorn train_agent:app --app-dir /tmp/studio-train-agent --host 0.0.0.0 --port 8189
"""


_FIZGIG_BOOT_SCRIPT = r"""set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/tmp/hf_cache
export TRAIN_WORKSPACE=/tmp/train_workspace
export FIZGIG_DIR=/opt/Fizgig
export TRAIN_ENGINE=fizgig

if [ "${USE_NETWORK_VOLUME:-0}" = "1" ] && [ -d "${NETWORK_VOLUME_PATH:-/workspace}" ]; then
  export HF_HOME="${NETWORK_VOLUME_PATH:-/workspace}/hf_cache"
fi

if [ ! -f "$FIZGIG_DIR/src/fizgig/families/train.py" ]; then
  echo "[fizgig-boot] Cloning shootthesound/Fizgig into $FIZGIG_DIR..."
  git clone --depth 1 https://github.com/shootthesound/Fizgig.git "$FIZGIG_DIR"
else
  echo "[fizgig-boot] Updating Fizgig..."
  timeout 45 git -C "$FIZGIG_DIR" pull --ff-only || true
fi

PY=""
for cand in /opt/venv/bin/python "$FIZGIG_DIR/venv/bin/python" /usr/local/bin/python3 python3 python; do
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    if "$cand" -c "import torch" >/dev/null 2>&1; then PY="$cand"; break; fi
  fi
done
if [ -z "$PY" ]; then PY="$(command -v python3 || command -v python)"; fi
echo "[fizgig-boot] PY=$PY"

mkdir -p /tmp/studio-train-agent "$HF_HOME" "$TRAIN_WORKSPACE/datasets" "$TRAIN_WORKSPACE/configs" "$TRAIN_WORKSPACE/output" "$TRAIN_WORKSPACE/models"
"$PY" -c 'import base64, os, pathlib; pathlib.Path("/tmp/studio-train-agent/train_agent.py").write_bytes(base64.b64decode(os.environ["TRAIN_AGENT_B64"]))'

if ! "$PY" -c "import fastapi, uvicorn, multipart, yaml, huggingface_hub, hf_xet" >/dev/null 2>&1; then
  echo "[fizgig-boot] Installing lightweight train agent deps..."
  "$PY" -m pip install -q --no-cache-dir --timeout 30 --retries 2 fastapi uvicorn python-multipart pyyaml "huggingface_hub>=0.29" hf-xet
fi

echo "[fizgig-boot] Starting Fizgig Training Agent on :8189..."
exec "$PY" -m uvicorn train_agent:app --app-dir /tmp/studio-train-agent --host 0.0.0.0 --port 8189
"""


def _is_official_runpod_comfy_image(image: str) -> bool:
    low = (image or "").strip().lower()
    return low.startswith("runpod/comfyui") or low.startswith("docker.io/runpod/comfyui")


def _is_train_image(image: str) -> bool:
    low = (image or "").strip().lower()
    return "fizgig" in low or "aitoolkit" in low or "ai-toolkit" in low


def _build_train_boot_injection(
    *,
    image: str = "",
    network_volume_path: str | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    agent_b64 = base64.b64encode(_TRAIN_AGENT_FILE.read_bytes()).decode("ascii")
    env_extra: dict[str, str] = {"TRAIN_AGENT_B64": agent_b64}
    if network_volume_path and network_volume_path.strip():
        env_extra["USE_NETWORK_VOLUME"] = "1"
        env_extra["NETWORK_VOLUME_PATH"] = network_volume_path.strip()
    script = _FIZGIG_BOOT_SCRIPT if "fizgig" in (image or "").lower() else _TRAIN_BOOT_SCRIPT
    return env_extra, ["/bin/bash", "-c"], [script]


def _build_fast_boot_injection(
    *,
    include_krita_nodes: bool = True,
    network_volume_path: str | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    agent_b64 = base64.b64encode(_POD_AGENT_FILE.read_bytes()).decode("ascii")
    refresh_b64 = base64.b64encode(_REFRESH_NODE_FILE.read_bytes()).decode("ascii")
    env_extra: dict[str, str] = {
        "POD_AGENT_B64": agent_b64,
        "REFRESH_NODE_B64": refresh_b64,
        "INCLUDE_KRITA_NODES": "1" if include_krita_nodes else "0",
    }
    if network_volume_path and network_volume_path.strip():
        env_extra["USE_NETWORK_VOLUME"] = "1"
        env_extra["NETWORK_VOLUME_PATH"] = network_volume_path.strip()
    return env_extra, ["/bin/bash", "-c"], [_FAST_BOOT_SCRIPT]


def enrich_pod_template(db_path: Path, tpl: dict[str, Any]) -> dict[str, Any]:
    out = dict(tpl)
    preset = get_preset(db_path, tpl["preset_id"])
    out["preset_name"] = preset["name"] if preset else tpl["preset_id"]
    has_vol = bool((tpl.get("network_volume_id") or "").strip())
    out["storage_mode"] = "network_volume" if has_vol else "hf_cache"
    if has_vol:
        out["estimated_cold_start_s"] = 20
    elif tpl.get("include_krita"):
        out["estimated_cold_start_s"] = 90
    else:
        out["estimated_cold_start_s"] = 50
    return out


def launch_pod_from_template(
    settings: Settings,
    template_id: str,
    *,
    runpod_client: RunPodClient | None = None,
    graphql_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    tpl = get_pod_template(settings.db_path, template_id)
    if not tpl:
        raise KeyError(f"Pod template not found: {template_id}")
    req = PodLaunchRequest(
        preset_id=tpl["preset_id"],
        lora_ids=list(tpl.get("lora_ids") or []),
        gpu_id=tpl.get("gpu_id"),
        cloud=tpl.get("cloud"),
        disk_gb=int(tpl.get("disk_gb") or 45),
        auto_stop_minutes=int(tpl.get("auto_stop_minutes") or 30),
        idle_terminate_minutes=int(tpl.get("idle_terminate_minutes") or 0),
        mirror_to_hf_private=bool(tpl.get("mirror_to_hf_private", True)),
        image_override=tpl.get("image_override"),
        name=(tpl["id"] if str(tpl["id"]).startswith("tpl-") else f"tpl-{tpl['id']}")[:64],
        auto_fallback=bool(tpl.get("auto_fallback", True)),
        max_fallback_price_usd=float(tpl.get("max_fallback_price_usd") or 0.75),
        include_krita_common=bool(tpl.get("include_krita", False)),
        include_krita_nodes=bool(tpl.get("include_krita", False)),
        template_id=template_id,
        network_volume_id=tpl.get("network_volume_id"),
        network_volume_mount_path=tpl.get("network_volume_mount_path") or "/workspace",
        datacenter_id=tpl.get("datacenter_id"),
    )
    return launch_pod_session(
        settings,
        req,
        runpod_client=runpod_client,
        graphql_transport=graphql_transport,
    )


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _compute_cost_usd(session: dict[str, Any], now_dt: datetime | None = None) -> float:
    start_dt = _parse_iso(session.get("created_at"))
    if not start_dt:
        return float(session.get("estimated_cost_usd") or 0.0)
    end_dt = _parse_iso(session.get("terminated_at")) or now_dt or datetime.now(timezone.utc)
    seconds = max(0.0, (end_dt - start_dt).total_seconds())
    hourly = float(session.get("hourly_rate_usd") or 0.0)
    return round((seconds / 3600.0) * hourly, 4)


def _strip_secret_session(session: dict[str, Any]) -> dict[str, Any]:
    out = dict(session)
    out.pop("agent_token", None)
    return out


def build_bootstrap_manifest(
    preset: dict[str, Any],
    loras: list[dict[str, Any]],
    *,
    hf_private_repo: str = "",
    mirror_to_hf_private: bool = False,
    include_krita_common: bool = True,
) -> dict[str, Any]:
    """Build parallel sync manifest; prefer HF Private mirror when already cached."""
    items: list[dict[str, Any]] = []
    private_repo = hf_private_repo.strip()
    seen_targets: set[tuple[str, str]] = set()

    for f in preset.get("files") or []:
        item = dict(f)
        item.pop("size_label", None)
        if item.get("mirrored_hf_path") and private_repo:
            item["source"] = "hf_private"
            item["repo_id"] = private_repo
            item["repo_filename"] = item["mirrored_hf_path"]
            item["mirror_to_hf_private"] = False
        elif mirror_to_hf_private and private_repo and item.get("source") in ("civitai", "direct_url"):
            item["mirror_to_hf_private"] = True
            item["mirror_path_in_repo"] = item.get("mirror_path_in_repo") or f"{item['target_folder']}/{item['filename']}"
        items.append(item)
        seen_targets.add((str(item.get("target_folder") or ""), str(item.get("filename") or "")))

    for lora in loras:
        mirrored = (lora.get("mirrored_hf_path") or "").strip()
        if mirrored and private_repo:
            items.append(
                {
                    "source": "hf_private",
                    "target_folder": "loras",
                    "filename": lora["filename"],
                    "repo_id": private_repo,
                    "repo_filename": mirrored,
                    "expected_sha256": lora.get("sha256"),
                    "mirror_to_hf_private": False,
                }
            )
        elif lora.get("source") in ("hf_public", "hf_private") and lora.get("hf_repo_id") and lora.get("hf_filename"):
            items.append(
                {
                    "source": lora["source"],
                    "target_folder": "loras",
                    "filename": lora["filename"],
                    "repo_id": lora["hf_repo_id"],
                    "repo_filename": lora["hf_filename"],
                    "expected_sha256": lora.get("sha256"),
                    "mirror_to_hf_private": bool(mirror_to_hf_private and private_repo and lora["source"] != "hf_private"),
                    "mirror_path_in_repo": f"loras/{lora['filename']}",
                }
            )
        elif lora.get("civitai_version_id"):
            items.append(
                {
                    "source": "civitai",
                    "target_folder": "loras",
                    "filename": lora["filename"],
                    "civitai_version_id": int(lora["civitai_version_id"]),
                    "expected_sha256": lora.get("sha256"),
                    "mirror_to_hf_private": bool(mirror_to_hf_private and private_repo),
                    "mirror_path_in_repo": f"loras/{lora['filename']}",
                }
            )

    if include_krita_common:
        for km in KRITA_COMMON_MODELS:
            key = (km["target_folder"], km["filename"])
            if key not in seen_targets:
                items.append(dict(km))
                seen_targets.add(key)

    return {"items": items, "refresh_comfy": True}


def launch_pod_session(
    settings: Settings,
    request: PodLaunchRequest,
    *,
    runpod_client: RunPodClient | None = None,
    graphql_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    tpl: dict[str, Any] | None = None
    if request.template_id:
        tpl = get_pod_template(settings.db_path, request.template_id)
        if not tpl:
            raise KeyError(f"Pod template not found: {request.template_id}")

    preset = get_preset(settings.db_path, request.preset_id)
    if not preset:
        raise KeyError(f"Preset not found: {request.preset_id}")

    lora_ids = list(request.lora_ids) if request.lora_ids else list((tpl or {}).get("lora_ids") or [])
    loras: list[dict[str, Any]] = []
    for lid in lora_ids:
        found = get_lora(settings.db_path, lid)
        if found:
            loras.append(found)

    primary_gpu = (request.gpu_id or (tpl or {}).get("gpu_id") or settings.runpod_default_gpu).strip()
    primary_cloud = (request.cloud or (tpl or {}).get("cloud") or settings.runpod_default_cloud).upper()
    disk_gb = int(request.disk_gb or (tpl or {}).get("disk_gb") or settings.runpod_default_disk_gb)
    auto_stop_min = int(request.auto_stop_minutes or (tpl or {}).get("auto_stop_minutes") or settings.runpod_auto_stop_minutes)
    idle_min = (
        int((tpl or {}).get("idle_terminate_minutes", settings.idle_terminate_minutes))
        if request.idle_terminate_minutes is None
        else int(request.idle_terminate_minutes)
    )
    image = (request.image_override or (tpl or {}).get("image_override") or settings.runpod_default_image).strip()
    pod_name = (request.name or f"studio-{preset['id']}").strip()[:64]
    net_vol_id = (request.network_volume_id or (tpl or {}).get("network_volume_id") or "").strip() or None
    net_vol_path = (request.network_volume_mount_path or (tpl or {}).get("network_volume_mount_path") or "/workspace").strip() or "/workspace"
    dc_id = (request.datacenter_id or (tpl or {}).get("datacenter_id") or "").strip() or None
    datacenter_ids = [dc_id] if dc_id else None
    include_krita_common = bool(request.include_krita_common)
    include_krita_nodes = (
        bool(request.include_krita_nodes)
        if request.include_krita_nodes is not None
        else include_krita_common
    )

    want_train = _is_train_image(image) or ("train" in pod_name.lower())
    with _LAUNCH_LOCK:
        existing_active = list_pod_sessions(settings.db_path, active_only=True, limit=50)
        reusable = None
        for s in existing_active:
            if s.get("status") in ("terminated", "stopped", "error"):
                continue
            s_is_train = "train" in str(s.get("name") or "").lower()
            if want_train and s_is_train:
                reusable = s
                break
            if (
                (not want_train)
                and (not s_is_train)
                and s.get("preset_id") == preset["id"]
                and s.get("name") == pod_name
            ):
                reusable = s
                break
        if reusable is not None:
            out = _strip_secret_session(reusable)
            out["reused"] = True
            out["fallback_used"] = False
            out["requested_gpu_id"] = primary_gpu
            out["requested_cloud"] = primary_cloud
            out["fallback_message"] = None
            return out

        agent_token = secrets.token_urlsafe(24)
        now_dt = datetime.now(timezone.utc)
        stop_at = (now_dt + timedelta(minutes=auto_stop_min)).strftime("%Y-%m-%dT%H:%M:%SZ")

        env: dict[str, str] = {
            "POD_AGENT_TOKEN": agent_token,
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
        if settings.civitai_api_key:
            env["CIVITAI_API_KEY"] = settings.civitai_api_key
        if settings.hf_token:
            env["HF_TOKEN"] = settings.hf_token
        if settings.hf_private_repo:
            env["HF_PRIVATE_REPO"] = settings.hf_private_repo

        client = runpod_client or RunPodClient(settings.runpod_api_key, settings.runpod_api_base)
        entrypoint: list[str] | None = None
        cmd: list[str] | None = None
        if _is_train_image(image):
            tb_env, entrypoint, cmd = _build_train_boot_injection(
                image=image,
                network_volume_path=(net_vol_path if net_vol_id else None),
            )
            env.update(tb_env)
        else:
            manifest = build_bootstrap_manifest(
                preset,
                loras,
                hf_private_repo=settings.hf_private_repo,
                mirror_to_hf_private=request.mirror_to_hf_private,
                include_krita_common=include_krita_common,
            )
            env["BOOTSTRAP_MANIFEST_B64"] = base64.b64encode(json.dumps(manifest).encode("utf-8")).decode("ascii")
            if _is_official_runpod_comfy_image(image):
                fb_env, entrypoint, cmd = _build_fast_boot_injection(
                    include_krita_nodes=include_krita_nodes,
                    network_volume_path=(net_vol_path if net_vol_id else None),
                )
                env.update(fb_env)

        tried: list[dict[str, Any]] = []
        created: dict[str, Any] | None = None
        chosen_gpu = primary_gpu
        chosen_cloud = primary_cloud
        chosen_rate = estimate_hourly_rate(primary_gpu, primary_cloud)
        fallback_used = False
        fallback_message: str | None = None

        try:
            created = client.create_pod(
                name=pod_name,
                image=image,
                gpu_id=primary_gpu,
                cloud=primary_cloud,
                disk_gb=disk_gb,
                stop_at=stop_at,
                env=env,
                entrypoint=entrypoint,
                cmd=cmd,
                network_volume_id=net_vol_id,
                network_volume_mount_path=net_vol_path,
                datacenter_ids=datacenter_ids,
            )
        except RunPodError as primary_exc:
            if not is_gpu_unavailable_error(primary_exc):
                raise
            tried.append(
                {
                    "gpu_id": primary_gpu,
                    "cloud": primary_cloud,
                    "price_per_hr": chosen_rate,
                    "error": primary_exc.message,
                }
            )
            min_vram = max(24, int(preset.get("estimated_vram_gb") or 24))
            available = fetch_available_gpus(
                min_vram_gb=min_vram,
                nvidia_only=True,
                refresh=True,
                transport=graphql_transport,
            )
            allow_fallback = request.auto_fallback and (not net_vol_id or bool(dc_id))
            if allow_fallback:
                candidates = [
                    g
                    for g in available
                    if (g["gpu_id"], g["cloud"]) != (primary_gpu, primary_cloud)
                    and not g.get("is_mig")
                    and g["stock_status"] != "Unknown"
                    and (primary_cloud != "SECURE" or g["cloud"] == "SECURE")
                    and float(g["price_per_hr"]) <= float(request.max_fallback_price_usd)
                ][:4]
                for cand in candidates:
                    try:
                        created = client.create_pod(
                            name=pod_name,
                            image=image,
                            gpu_id=cand["gpu_id"],
                            cloud=cand["cloud"],
                            disk_gb=disk_gb,
                            stop_at=stop_at,
                            env=env,
                            entrypoint=entrypoint,
                            cmd=cmd,
                            network_volume_id=net_vol_id,
                            network_volume_mount_path=net_vol_path,
                            datacenter_ids=datacenter_ids,
                        )
                        chosen_gpu = cand["gpu_id"]
                        chosen_cloud = cand["cloud"]
                        chosen_rate = float(cand["price_per_hr"])
                        fallback_used = True
                        fallback_message = (
                            f"{primary_gpu} ({primary_cloud}) đang hết máy — "
                            f"đã tự chuyển sang {chosen_gpu} ({chosen_cloud}) · ${chosen_rate:.2f}/h."
                        )
                        break
                    except RunPodError as fb_exc:
                        if not is_gpu_unavailable_error(fb_exc):
                            raise
                        tried.append(
                            {
                                "gpu_id": cand["gpu_id"],
                                "cloud": cand["cloud"],
                                "price_per_hr": float(cand["price_per_hr"]),
                                "error": fb_exc.message,
                            }
                        )

            if created is None:
                msg = (
                    f"Không tạo được {primary_gpu} ({primary_cloud})"
                    + (" và các GPU auto-fallback trong ngưỡng giá." if request.auto_fallback else ".")
                    + " Hãy chọn một GPU đang còn trống bên dưới."
                )
                raise NoGpuAvailableError(msg, tried=tried, available_gpus=available)

        pod_id = str(created.get("id") or "")
        if not pod_id:
            raise RuntimeError(f"RunPod did not return a pod id: {created}")

        api_rate = extract_pod_hourly_rate(created)
        if api_rate is not None:
            chosen_rate = api_rate

        comfy_url, agent_url = build_proxy_urls(pod_id)
        now_iso = now_dt.isoformat()
        session = create_pod_session(
            settings.db_path,
            {
                "pod_id": pod_id,
                "name": pod_name,
                "gpu_id": chosen_gpu,
                "cloud": chosen_cloud,
                "hourly_rate_usd": chosen_rate,
                "preset_id": preset["id"],
                "preset_name": preset["name"],
                "agent_token": agent_token,
                "comfy_url": comfy_url,
                "agent_url": agent_url,
                "status": str(created.get("desiredStatus") or created.get("status") or "RUNNING").lower(),
                "disk_gb": disk_gb,
                "auto_stop_at": stop_at,
                "idle_terminate_minutes": idle_min,
                "bootstrap_job_id": None,
                "created_at": now_iso,
                "terminated_at": None,
                "estimated_cost_usd": 0.0,
                "last_activity_at": now_iso,
            },
        )
    out = _strip_secret_session(session)
    out["reused"] = False
    out["fallback_used"] = fallback_used
    out["requested_gpu_id"] = primary_gpu
    out["requested_cloud"] = primary_cloud
    out["fallback_message"] = fallback_message
    return out


def get_pod_live_status(
    settings: Settings,
    pod_id: str,
    *,
    runpod_client: RunPodClient | None = None,
    agent_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    session = get_pod_session(settings.db_path, pod_id)
    if not session:
        raise KeyError(f"Pod session not found: {pod_id}")

    now_dt = datetime.now(timezone.utc)
    start_dt = _parse_iso(session["created_at"]) or now_dt
    end_ref = _parse_iso(session.get("terminated_at")) or now_dt
    elapsed_s = round(max(0.0, (end_ref - start_dt).total_seconds()), 1)

    if session["status"] in ("terminated", "stopped"):
        return {
            "session": _strip_secret_session(session),
            "stage": session["status"],
            "runpod_status": session["status"].upper(),
            "elapsed_seconds": elapsed_s,
        }

    runpod_status: str | None = None
    restart_count = 0
    error_msg: str | None = None
    client = runpod_client or (
        RunPodClient(settings.runpod_api_key, settings.runpod_api_base)
        if settings.runpod_api_key
        else None
    )
    if client:
        try:
            rp = client.get_pod(pod_id)
            runpod_status = str(rp.get("desiredStatus") or rp.get("status") or "").upper() or None
            restart_count = int((rp.get("restarts") or {}).get("count") or 0)
            api_rate = extract_pod_hourly_rate(rp)
            if api_rate is not None and abs(api_rate - float(session.get("hourly_rate_usd") or 0.0)) > 0.005:
                update_pod_session(settings.db_path, pod_id, hourly_rate_usd=api_rate)
                session["hourly_rate_usd"] = api_rate
        except Exception as exc:
            error_msg = str(exc)

    agent_reachable = False
    comfy_ready = False
    queue_running = 0
    queue_pending = 0
    active_jobs = 0
    disk_free_gb: float | None = None
    idle_seconds: float | None = None
    gpu_info: str | None = None
    pod_mode: str = "comfy"
    training_status: str | None = None
    jobs: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []

    headers = {"Authorization": f"Bearer {session['agent_token']}"}
    agent_url = session["agent_url"].rstrip("/")
    try:
        with httpx.Client(timeout=4.0, transport=agent_transport) as http:
            hr = http.get(f"{agent_url}/health", headers=headers)
            if hr.status_code == 200:
                agent_reachable = True
                hdata = hr.json()
                pod_mode = str(hdata.get("mode") or "comfy")
                training_status = hdata.get("training_status")
                comfy_ready = bool(hdata.get("comfy_ready"))
                queue_running = int(hdata.get("comfy_queue_running") or 0)
                queue_pending = int(hdata.get("comfy_queue_pending") or 0)
                active_jobs = int(hdata.get("active_jobs") or 0)
                disk_free_gb = hdata.get("disk_free_gb")
                idle_seconds = hdata.get("idle_seconds")
                gpu_info = hdata.get("gpu_info")

                jr = http.get(f"{agent_url}/jobs", headers=headers)
                if jr.status_code == 200:
                    jobs = list(jr.json().get("jobs") or [])

                mr = http.get(f"{agent_url}/models", headers=headers)
                if mr.status_code == 200:
                    models = list(mr.json().get("models") or [])
    except Exception:
        agent_reachable = False

    # Sync newly completed HF mirrors back to local presets / saved_loras catalog
    if jobs and settings.hf_private_repo:
        for job in jobs:
            for item in job.get("items") or []:
                mp = item.get("mirrored_hf_path")
                fname = item.get("filename")
                if not mp or not fname:
                    continue
                if item.get("target_folder") == "loras":
                    update_lora_mirror_by_filename(settings.db_path, fname, mp)
                else:
                    update_preset_file_mirror_path(
                        settings.db_path,
                        session["preset_id"],
                        fname,
                        mp,
                    )

    if runpod_status in ("EXITED", "STOPPED"):
        stage = "stopped"
    elif runpod_status in ("TERMINATED", "DELETED"):
        stage = "terminated"
    elif not agent_reachable:
        stage = "provisioning"
    elif pod_mode == "train":
        stage = "ready"
    elif active_jobs > 0:
        stage = "syncing_models"
    elif not comfy_ready:
        stage = "starting_comfy"
    else:
        stage = "ready"

    if restart_count >= 2 and not comfy_ready and not error_msg:
        error_msg = (
            f"Container đang crash-loop ({restart_count} lần restart — node GPU có thể bị lỗi CUDA/driver). "
            "Hãy Terminate và chọn GPU khác hoặc chuyển sang SECURE Cloud."
        )

    latest_row = get_pod_session(settings.db_path, pod_id)
    if latest_row and latest_row.get("status") in ("terminated", "stopped"):
        return {
            "session": _strip_secret_session(latest_row),
            "stage": latest_row["status"],
            "runpod_status": latest_row["status"].upper(),
            "elapsed_seconds": elapsed_s,
        }

    cost_usd = _compute_cost_usd(session, now_dt=now_dt)
    updates: dict[str, Any] = {"estimated_cost_usd": cost_usd, "status": stage}
    if active_jobs > 0 or queue_running > 0 or queue_pending > 0:
        updates["last_activity_at"] = now_dt.isoformat()
    if stage == "terminated":
        updates["terminated_at"] = now_dt.isoformat()
    update_pod_session(settings.db_path, pod_id, **updates)
    updated_session = get_pod_session(settings.db_path, pod_id) or session

    return {
        "session": _strip_secret_session(updated_session),
        "stage": stage,
        "runpod_status": runpod_status,
        "agent_reachable": agent_reachable,
        "comfy_ready": comfy_ready,
        "comfy_queue_running": queue_running,
        "comfy_queue_pending": queue_pending,
        "active_jobs": active_jobs,
        "disk_free_gb": disk_free_gb,
        "idle_seconds": idle_seconds,
        "gpu_info": gpu_info,
        "elapsed_seconds": elapsed_s,
        "restart_count": restart_count,
        "jobs": jobs,
        "models": models,
        "pod_mode": pod_mode,
        "training_status": training_status,
        "error": error_msg,
    }


def hot_load_lora(
    settings: Settings,
    pod_id: str,
    req: HotLoadLoraRequest,
    *,
    agent_transport: httpx.BaseTransport | None = None,
    civitai_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    session = get_pod_session(settings.db_path, pod_id)
    if not session:
        raise KeyError(f"Pod session not found: {pod_id}")

    saved_lora: dict[str, Any] | None = None
    sync_item: dict[str, Any]

    if req.saved_lora_id is not None:
        saved_lora = get_lora(settings.db_path, req.saved_lora_id)
        if not saved_lora:
            raise KeyError(f"Saved LoRA not found: {req.saved_lora_id}")
        private_repo = settings.hf_private_repo.strip()
        if saved_lora.get("mirrored_hf_path") and private_repo:
            sync_item = {
                "source": "hf_private",
                "target_folder": "loras",
                "filename": saved_lora["filename"],
                "repo_id": private_repo,
                "repo_filename": saved_lora["mirrored_hf_path"],
                "expected_sha256": saved_lora.get("sha256"),
                "mirror_to_hf_private": False,
            }
        elif saved_lora.get("source") in ("hf_public", "hf_private") and saved_lora.get("hf_repo_id"):
            sync_item = {
                "source": saved_lora["source"],
                "target_folder": "loras",
                "filename": saved_lora["filename"],
                "repo_id": saved_lora["hf_repo_id"],
                "repo_filename": saved_lora["hf_filename"],
                "expected_sha256": saved_lora.get("sha256"),
                "mirror_to_hf_private": bool(req.mirror_to_hf_private and private_repo),
                "mirror_path_in_repo": f"loras/{saved_lora['filename']}",
            }
        else:
            sync_item = {
                "source": "civitai",
                "target_folder": "loras",
                "filename": saved_lora["filename"],
                "civitai_version_id": int(saved_lora["civitai_version_id"]),
                "expected_sha256": saved_lora.get("sha256"),
                "mirror_to_hf_private": bool(req.mirror_to_hf_private and private_repo),
                "mirror_path_in_repo": f"loras/{saved_lora['filename']}",
            }
    elif req.hf_repo_id and req.hf_filename:
        fname = req.filename or req.hf_filename.split("/")[-1]
        sync_item = {
            "source": "hf_public",
            "target_folder": "loras",
            "filename": fname,
            "repo_id": req.hf_repo_id,
            "repo_filename": req.hf_filename,
            "mirror_to_hf_private": bool(req.mirror_to_hf_private and settings.hf_private_repo),
            "mirror_path_in_repo": f"loras/{fname}",
        }
    elif req.civitai_url_or_id:
        resolved = resolve_civitai_model(
            req.civitai_url_or_id,
            api_key=settings.civitai_api_key,
            transport=civitai_transport,
        )
        versions = resolved.get("versions") or []
        if not versions:
            raise ValueError("Civitai model has no downloadable versions")
        chosen = next(
            (v for v in versions if req.civitai_version_id and v["version_id"] == req.civitai_version_id),
            versions[0],
        )
        files = chosen.get("files") or []
        if not files:
            raise ValueError("Selected Civitai version has no .safetensors files")
        f0 = files[0]
        fname = req.filename or f0["filename"]
        saved_lora = create_lora(
            settings.db_path,
            {
                "name": f"{resolved['name']} — {chosen['name']}",
                "base_model": chosen["base_model"],
                "source": "civitai",
                "civitai_model_id": resolved["model_id"],
                "civitai_version_id": chosen["version_id"],
                "filename": fname,
                "sha256": f0.get("sha256"),
                "size_bytes": f0.get("size_bytes"),
                "preview_url": chosen.get("preview_url") or resolved.get("preview_url"),
                "trigger_words": chosen.get("trained_words") or [],
            },
        )
        sync_item = {
            "source": "civitai",
            "target_folder": "loras",
            "filename": fname,
            "civitai_version_id": chosen["version_id"],
            "expected_sha256": f0.get("sha256"),
            "mirror_to_hf_private": bool(req.mirror_to_hf_private and settings.hf_private_repo),
            "mirror_path_in_repo": f"loras/{fname}",
        }
    else:
        raise ValueError("Provide saved_lora_id, civitai_url_or_id, or hf_repo_id + hf_filename")

    headers = {"Authorization": f"Bearer {session['agent_token']}"}
    agent_url = session["agent_url"].rstrip("/")
    with httpx.Client(timeout=10.0, transport=agent_transport) as http:
        resp = http.post(
            f"{agent_url}/sync",
            headers=headers,
            json={"items": [sync_item], "refresh_comfy": True},
        )
        resp.raise_for_status()
        result = resp.json()

    if saved_lora and sync_item.get("mirror_to_hf_private") and sync_item.get("mirror_path_in_repo"):
        update_lora_mirror_path(settings.db_path, saved_lora["id"], sync_item["mirror_path_in_repo"])

    update_pod_session(settings.db_path, pod_id, last_activity_at=utc_now_iso())
    return {"ok": True, "job": result, "item": sync_item, "saved_lora_id": saved_lora["id"] if saved_lora else None}


def list_remote_runpod_pods(
    settings: Settings,
    *,
    runpod_client: RunPodClient | None = None,
) -> list[dict[str, Any]]:
    """List every pod currently existing on the RunPod account and reconcile local DB."""
    client = runpod_client or RunPodClient(settings.runpod_api_key, settings.runpod_api_base)
    raw = client.list_pods()
    raw_pods = raw.get("pods") if isinstance(raw, dict) else raw
    if not isinstance(raw_pods, list):
        raw_pods = []

    normalized: list[dict[str, Any]] = []
    remote_ids: set[str] = set()
    for p in raw_pods:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or "").strip()
        if not pid:
            continue
        remote_ids.add(pid)
        gpu_obj = p.get("gpu") if isinstance(p.get("gpu"), dict) else {}
        comfy_url, _ = build_proxy_urls(pid)
        normalized.append(
            {
                "pod_id": pid,
                "name": str(p.get("name") or pid),
                "status": str(p.get("status") or p.get("desiredStatus") or "UNKNOWN").upper(),
                "gpu_id": str(gpu_obj.get("id") or p.get("gpuId") or "—"),
                "cloud": str(p.get("cloud") or "—").upper(),
                "disk_gb": int(p.get("disk") or 0),
                "cost_per_hr": float(p.get("cost") or 0.0),
                "image": str(p.get("image") or ""),
                "created_at": str(p.get("createdAt") or ""),
                "comfy_url": comfy_url,
            }
        )

    # Reconcile local DB: mark any non-terminated local pod absent on RunPod as terminated
    now_iso = utc_now_iso()
    for local in list_pod_sessions(settings.db_path, limit=200):
        if local.get("status") != "terminated" and local["pod_id"] not in remote_ids:
            update_pod_session(
                settings.db_path,
                local["pod_id"],
                status="terminated",
                terminated_at=local.get("terminated_at") or now_iso,
            )

    return normalized


def terminate_pod_session(
    settings: Settings,
    pod_id: str,
    *,
    runpod_client: RunPodClient | None = None,
) -> dict[str, Any]:
    """Terminate any pod (tracked or untracked) on RunPod; tolerate 404 if already deleted."""
    session = get_pod_session(settings.db_path, pod_id)

    client = runpod_client or RunPodClient(settings.runpod_api_key, settings.runpod_api_base)
    if settings.runpod_api_key or runpod_client is not None:
        try:
            client.terminate_pod(pod_id)
        except RunPodError as exc:
            if exc.status_code != 404:
                raise

    now_dt = datetime.now(timezone.utc)
    if session:
        cost = _compute_cost_usd(session, now_dt=now_dt)
        update_pod_session(
            settings.db_path,
            pod_id,
            status="terminated",
            terminated_at=now_dt.isoformat(),
            estimated_cost_usd=cost,
        )
        updated = get_pod_session(settings.db_path, pod_id) or session
        return {
            "ok": True,
            "pod_id": pod_id,
            "status": "terminated",
            "session": _strip_secret_session(updated),
        }

    return {
        "ok": True,
        "pod_id": pod_id,
        "status": "terminated",
        "session": None,
    }


def cleanup_stopped_pods(
    settings: Settings,
    *,
    runpod_client: RunPodClient | None = None,
) -> dict[str, Any]:
    """Terminate every pod on the RunPod account currently in EXITED or STOPPED state."""
    remote_pods = list_remote_runpod_pods(settings, runpod_client=runpod_client)
    terminated: list[str] = []
    for p in remote_pods:
        if p["status"] in ("EXITED", "STOPPED"):
            terminate_pod_session(settings, p["pod_id"], runpod_client=runpod_client)
            terminated.append(p["pod_id"])
    return {"ok": True, "terminated": terminated, "count": len(terminated)}


class IdleWatchdog:
    """Background daemon that auto-terminates idle ready Pods to keep storage/compute at $0."""

    def __init__(self, settings: Settings, interval_s: float = 30.0) -> None:
        self.settings = settings
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="idle-watchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _auto_rescue_train_pod(
        self,
        sess: dict[str, Any],
        *,
        agent_transport: httpx.BaseTransport | None = None,
    ) -> bool:
        """Auto-upload latest unsaved checkpoint to HF Private before a train pod stops."""
        if not self.settings.hf_private_repo or not self.settings.hf_token:
            return False
        from backend.db import get_latest_train_job_for_pod
        from backend.models import TrainPublishRequest
        from backend.services.train_service import poll_train_job, publish_train_checkpoint

        job = get_latest_train_job_for_pod(self.settings.db_path, sess["pod_id"])
        if not job or job.get("saved_lora_id") is not None:
            return False
        try:
            polled = poll_train_job(self.settings, job["id"], agent_transport=agent_transport)
            if polled.get("saved_lora_id") is not None:
                return True
            ckpts = polled.get("checkpoints") or []
            if not ckpts:
                return False
            latest = ckpts[-1]
            publish_train_checkpoint(
                self.settings,
                job["id"],
                TrainPublishRequest(
                    step=int(latest["step"]),
                    filename=str(latest["filename"]),
                    terminate_pod=False,
                ),
                agent_transport=agent_transport,
            )
            return True
        except Exception:
            return False

    def run_once(
        self,
        *,
        runpod_client: RunPodClient | None = None,
        agent_transport: httpx.BaseTransport | None = None,
    ) -> list[str]:
        terminated: list[str] = []
        now_dt = datetime.now(timezone.utc)
        active = list_pod_sessions(self.settings.db_path, active_only=True)
        for sess in active:
            idle_min = int(sess.get("idle_terminate_minutes") or 0)
            is_train_name = "train" in str(sess.get("name") or "").lower()
            try:
                live = get_pod_live_status(
                    self.settings,
                    sess["pod_id"],
                    runpod_client=runpod_client,
                    agent_transport=agent_transport,
                )
            except Exception:
                continue
            is_train = live.get("pod_mode") == "train" or is_train_name
            if live.get("stage") == "stopped" or live.get("runpod_status") in ("EXITED", "STOPPED"):
                try:
                    if is_train:
                        self._auto_rescue_train_pod(sess, agent_transport=agent_transport)
                    terminate_pod_session(
                        self.settings,
                        sess["pod_id"],
                        runpod_client=runpod_client,
                    )
                    terminated.append(sess["pod_id"])
                except Exception:
                    continue
                continue
            if live.get("stage") != "ready":
                continue

            # Pre-stop safety rescue: if RunPod auto_stop_at is <= 3m away, save latest checkpoint now
            if is_train:
                auto_stop_dt = _parse_iso(sess.get("auto_stop_at"))
                if auto_stop_dt and (auto_stop_dt - now_dt).total_seconds() <= 180.0:
                    self._auto_rescue_train_pod(sess, agent_transport=agent_transport)

            if idle_min <= 0:
                continue
            if live.get("active_jobs", 0) > 0:
                continue
            if live.get("comfy_queue_running", 0) > 0 or live.get("comfy_queue_pending", 0) > 0:
                continue
            idle_s = live.get("idle_seconds")
            if idle_s is None:
                continue
            if float(idle_s) >= idle_min * 60.0:
                try:
                    if is_train:
                        self._auto_rescue_train_pod(sess, agent_transport=agent_transport)
                    terminate_pod_session(
                        self.settings,
                        sess["pod_id"],
                        runpod_client=runpod_client,
                    )
                    terminated.append(sess["pod_id"])
                except Exception:
                    continue

        # Also clean up pods already marked "stopped" locally before the watchdog tick
        for sess in list_pod_sessions(self.settings.db_path, active_only=False, limit=15):
            if sess.get("status") == "stopped" and not sess.get("terminated_at"):
                if sess["pod_id"] in terminated:
                    continue
                try:
                    terminate_pod_session(
                        self.settings,
                        sess["pod_id"],
                        runpod_client=runpod_client,
                    )
                    terminated.append(sess["pod_id"])
                except Exception:
                    continue
        return terminated

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            self.run_once()
