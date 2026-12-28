#!/usr/bin/env bash
set -euo pipefail

export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
export COMFY_MODELS_DIR="${COMFY_MODELS_DIR:-/opt/ComfyUI/models}"

mkdir -p "$HF_HOME" \
  "$COMFY_MODELS_DIR/diffusion_models" \
  "$COMFY_MODELS_DIR/checkpoints" \
  "$COMFY_MODELS_DIR/loras" \
  "$COMFY_MODELS_DIR/text_encoders" \
  "$COMFY_MODELS_DIR/vae" \
  "$COMFY_MODELS_DIR/inpaint" \
  "$COMFY_MODELS_DIR/upscale_models" \
  "$COMFY_MODELS_DIR/controlnet" \
  "$COMFY_MODELS_DIR/ipadapter" \
  "$COMFY_MODELS_DIR/clip_vision"

echo "[start] Launching Pod Helper Agent on :8189..."
uvicorn agent:app --app-dir /opt/studio-agent --host 0.0.0.0 --port 8189 &
AGENT_PID=$!

echo "[start] Launching ComfyUI on :8188..."
python /opt/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --enable-cors-header "*" &
COMFY_PID=$!

if [ -n "${BOOTSTRAP_MANIFEST_B64:-}" ]; then
  (
    echo "[bootstrap] Waiting for Pod Agent /ping..."
    for _ in $(seq 1 60); do
      if curl -sf http://127.0.0.1:8189/ping >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    MANIFEST_JSON=$(printf '%s' "$BOOTSTRAP_MANIFEST_B64" | base64 -d)
    AUTH_ARGS=()
    if [ -n "${POD_AGENT_TOKEN:-}" ]; then
      AUTH_ARGS=(-H "Authorization: Bearer ${POD_AGENT_TOKEN}")
    fi
    echo "[bootstrap] Submitting parallel model sync manifest..."
    curl -sf -X POST "http://127.0.0.1:8189/sync" \
      -H "Content-Type: application/json" \
      "${AUTH_ARGS[@]}" \
      -d "$MANIFEST_JSON" || echo "[bootstrap] WARNING: /sync submission failed"
  ) &
fi

trap 'kill "$AGENT_PID" "$COMFY_PID" 2>/dev/null || true' TERM INT
wait -n "$AGENT_PID" "$COMFY_PID"
