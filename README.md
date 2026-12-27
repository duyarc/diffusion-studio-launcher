# Diffusion Studio Launcher

Standalone local controller (FastAPI + SQLite + single-file HTML/JS UI) and cloud Pod worker (`pod/`) for running **ComfyUI + Krita AI Diffusion** on **RunPod REST API v2** with **zero fixed monthly storage cost** (Phương án B: ephemeral NVMe container disk + **Hugging Face Private Repo 100 GB free** via `hf-xet`).

## Quick Start (Local)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\start-studio.ps1"
```

Then open `http://127.0.0.1:8780`.

Fill in `.env` (copied automatically from `.env.example`):
- `RUNPOD_API_KEY` — from RunPod Settings → API Keys
- `RUNPOD_DEFAULT_IMAGE` — your pre-baked GHCR image (built via `.github/workflows/build-pod-image.yml`)
- `CIVITAI_API_KEY` — shared across `civitai.com` and `civitai.red`
- `HF_TOKEN` & `HF_PRIVATE_REPO` — Hugging Face write token and private repo (`username/my-models`)

## Build the Pre-baked Pod Image (No Local Docker Required)

Push this repository to GitHub (private or public) and run the **Build Pod Image** workflow in GitHub Actions (`.github/workflows/build-pod-image.yml`). It builds `linux/amd64` with:
- ComfyUI (latest) + Krita AI Diffusion required custom nodes (`inpaint-nodes`, `tooling-nodes`, `controlnet_aux`, `IPAdapter_plus`, `ComfyUI-GGUF`)
- Custom `/studio/refresh-models` route to hot-load LoRAs without restarting ComfyUI
- `aria2c`, `hf-xet`, and the Pod Helper Agent (`port 8189`)
