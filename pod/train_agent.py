"""Cloud Pod Training Agent (port 8189) for ostris/ai-toolkit MOSS-Image LoRA training."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

TRAIN_WORKSPACE = Path(os.getenv("TRAIN_WORKSPACE", "/tmp/train_workspace")).resolve()
AITK_DIR = Path(os.getenv("AITK_DIR", "/app/ai-toolkit")).resolve()
FIZGIG_DIR = Path(os.getenv("FIZGIG_DIR", "/opt/Fizgig")).resolve()

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAMPLE_FILE_RE = re.compile(r"__0*(\d+)_(\d+)\.(?:jpg|jpeg|png|webp)$", re.IGNORECASE)
_FIZGIG_SAMPLE_FILE_RE = re.compile(r"_e0*(\d+)_(\d+)_.*\.(?:jpg|jpeg|png|webp)$", re.IGNORECASE)
_CKPT_STEP_RE = re.compile(r"_0*(\d+)\.safetensors$", re.IGNORECASE)
_FIZGIG_STEP_CKPT_RE = re.compile(r"-step0*(\d+)\.safetensors$", re.IGNORECASE)
_FIZGIG_EPOCH_CKPT_RE = re.compile(r"-0*(\d{4,6})\.safetensors$", re.IGNORECASE)
_FIZGIG_EPOCH_LINE_RE = re.compile(
    r"\bepoch\s+(\d+)/(\d+)\b.*?\bavr_loss=([0-9]+\.[0-9]+(?:e-?\d+)?)\b.*?\bstep=(\d+)\b",
    re.IGNORECASE,
)
_STEP_RATIO_RE = re.compile(r"(?:^|[\s\[(|])(\d+)\s*/\s*(\d+)(?:$|[\s\])|,])")
_STEP_KV_RE = re.compile(r"\bstep[:=\s]+(\d+)\b", re.IGNORECASE)
_LOSS_RE = re.compile(r"\b(?:avr_)?loss[:=\s]+([0-9]+\.[0-9]+(?:e-?\d+)?)\b", re.IGNORECASE)

app = FastAPI(title="Diffusion Studio Training Agent", version="0.2.0")


class TrainStartPayload(BaseModel):
    job_id: str = Field(min_length=1, max_length=64)
    run_name: str = Field(min_length=1, max_length=64)
    config_yaml: str = Field(default="")
    total_steps: int = Field(default=1500, ge=1, le=50000)
    auto_publish_hf_prefix: str | None = None
    engine: str = Field(default="aitoolkit")
    fizgig_config: dict[str, Any] | None = None


class TrainPublishPayload(BaseModel):
    run_name: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=200)
    hf_repo_path: str = Field(min_length=1, max_length=300)


def verify_auth(authorization: str | None = Header(default=None)) -> None:
    expected = (os.getenv("POD_AGENT_TOKEN") or "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization[len("Bearer ") :].strip()
    if not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Invalid bearer token")


def _validate_id(val: str, label: str = "id") -> str:
    s = (val or "").strip()
    if not _SAFE_ID_RE.match(s):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return s


def _validate_filename(filename: str) -> str:
    s = (filename or "").strip()
    if not s or "/" in s or "\\" in s or ".." in s or s.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename")
    return s


def _resolve_under(root: Path, *parts: str) -> Path:
    root_res = root.resolve()
    target = root_res.joinpath(*parts).resolve()
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path escapes workspace") from exc
    return target


def scan_checkpoints(
    output_run_dir: Path,
    total_steps: int,
    steps_per_epoch: int = 0,
) -> list[dict[str, Any]]:
    """Scan saved .safetensors checkpoints from ai-toolkit or Fizgig run directories."""
    if not output_run_dir.exists() or not output_run_dir.is_dir():
        return []
    run_name = output_run_dir.name
    by_step: dict[int, dict[str, Any]] = {}
    for entry in sorted(output_run_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() != ".safetensors":
            continue
        size_b = entry.stat().st_size
        if size_b <= 0:
            continue
        m_step = _CKPT_STEP_RE.search(entry.name)
        m_fz_step = _FIZGIG_STEP_CKPT_RE.search(entry.name)
        m_fz_ep = _FIZGIG_EPOCH_CKPT_RE.search(entry.name)
        if m_step:
            step = int(m_step.group(1))
            is_final = step >= total_steps
        elif m_fz_step:
            step = int(m_fz_step.group(1))
            is_final = step >= total_steps
        elif m_fz_ep:
            ep = int(m_fz_ep.group(1))
            step = ep * steps_per_epoch if steps_per_epoch > 0 else ep
            is_final = total_steps > 0 and step >= total_steps
        elif entry.stem == run_name:
            step = int(total_steps)
            is_final = True
        else:
            step = int(total_steps)
            is_final = False
        cand = {
            "filename": entry.name,
            "step": step,
            "size_bytes": size_b,
            "is_final": is_final,
        }
        prev = by_step.get(step)
        if prev is None or (cand["is_final"] and not prev["is_final"]) or entry.stem == run_name:
            by_step[step] = cand
    items = list(by_step.values())
    items.sort(key=lambda x: (x["step"], x["filename"]))
    return items


def scan_samples(output_run_dir: Path, steps_per_epoch: int = 0) -> list[dict[str, Any]]:
    """Scan generated sample images grouped by training step (ai-toolkit 'samples/' or Fizgig 'sample/')."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    seen_files: set[str] = set()
    for folder_name in ("samples", "sample"):
        samples_dir = output_run_dir / folder_name
        if not samples_dir.exists() or not samples_dir.is_dir():
            continue
        for entry in sorted(samples_dir.iterdir()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if entry.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            if entry.name in seen_files:
                continue
            m = _SAMPLE_FILE_RE.search(entry.name)
            mf = _FIZGIG_SAMPLE_FILE_RE.search(entry.name)
            if m:
                step = int(m.group(1))
                prompt_idx = int(m.group(2))
            elif mf:
                ep = int(mf.group(1))
                step = ep * steps_per_epoch if steps_per_epoch > 0 else ep
                prompt_idx = int(mf.group(2))
            else:
                continue
            seen_files.add(entry.name)
            grouped.setdefault(step, []).append(
                {
                    "filename": entry.name,
                    "prompt_idx": prompt_idx,
                }
            )
    result: list[dict[str, Any]] = []
    for step in sorted(grouped.keys()):
        imgs = sorted(grouped[step], key=lambda x: (x["prompt_idx"], x["filename"]))
        result.append({"step": step, "images": imgs})
    return result


class _TrainRunner:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.proc: subprocess.Popen[str] | None = None
        self.job_id: str | None = None
        self.run_name: str | None = None
        self.status: str = "idle"
        self.current_step: int = 0
        self.total_steps: int = 0
        self.loss: float | None = None
        self.error: str | None = None
        self.started_ts: float | None = None
        self.finished_ts: float | None = None
        self.logs: deque[str] = deque(maxlen=300)
        self.last_activity_ts: float = time.monotonic()
        self._cancel_requested: bool = False
        self.auto_publish_hf_prefix: str | None = None
        self.auto_published: dict[str, Any] | None = None
        self.engine: str = "aitoolkit"
        self.steps_per_epoch: int = 0

    def touch(self) -> None:
        with self._lock:
            self.last_activity_ts = time.monotonic()

    def is_running(self) -> bool:
        with self._lock:
            return self.status == "running" and (self.proc is None or self.proc.poll() is None)

    def idle_seconds(self) -> float:
        with self._lock:
            if self.status == "running":
                return 0.0
            return max(0.0, time.monotonic() - self.last_activity_ts)

    def _parse_line(self, line: str) -> None:
        m_fz = _FIZGIG_EPOCH_LINE_RE.search(line)
        if m_fz:
            try:
                self.loss = float(m_fz.group(3))
            except ValueError:
                pass
            val = int(m_fz.group(4))
            if self.total_steps == 0 or val <= self.total_steps:
                self.current_step = max(self.current_step, val)
            return

        m_ratio = _STEP_RATIO_RE.search(line)
        if m_ratio:
            cur = int(m_ratio.group(1))
            tot = int(m_ratio.group(2))
            if self.total_steps and tot == self.total_steps and cur <= tot:
                self.current_step = max(self.current_step, cur)
            elif not self.total_steps and tot >= 50 and cur <= tot:
                self.current_step = max(self.current_step, cur)
        else:
            m_kv = _STEP_KV_RE.search(line)
            if m_kv:
                val = int(m_kv.group(1))
                if self.total_steps == 0 or val <= self.total_steps:
                    self.current_step = max(self.current_step, val)
        m_loss = _LOSS_RE.search(line)
        if m_loss:
            try:
                self.loss = float(m_loss.group(1))
            except ValueError:
                pass

    def _log(self, msg: str) -> None:
        with self._lock:
            self.logs.append(msg)
            self.last_activity_ts = time.monotonic()

    def _download_hf_file(self, spec: dict[str, Any], label: str) -> str:
        from huggingface_hub import hf_hub_download

        repo_id = str(spec["repo_id"]).strip()
        filename = str(spec["filename"]).strip()
        use_token = bool(spec.get("use_token", False))
        tok = (os.getenv("HF_TOKEN") or "").strip() if use_token else None
        self._log(f"[fizgig] Downloading {label}: {repo_id}/{filename} ...")
        path = hf_hub_download(repo_id=repo_id, filename=filename, token=tok or None)
        self._log(f"[fizgig] Ready {label}: {path}")
        return path

    def _run_subproc(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        label: str,
    ) -> int:
        self._log(f"[fizgig] Starting {label} ...")
        with self._lock:
            if self._cancel_requested:
                return -1
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.proc = proc
        if proc.stdout is not None:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                with self._lock:
                    self.logs.append(line)
                    self._parse_line(line)
                    self.last_activity_ts = time.monotonic()
        return proc.wait()

    def _run_fizgig_pipeline(self, payload: TrainStartPayload) -> None:
        auto_prefix = self.auto_publish_hf_prefix
        run_name = payload.run_name
        cfg = payload.fizgig_config or {}
        total_steps = int(cfg.get("total_steps") or payload.total_steps or 1500)
        try:
            if not (FIZGIG_DIR / "src" / "fizgig" / "families" / "train.py").exists():
                raise RuntimeError(f"Fizgig train.py not found under {FIZGIG_DIR}")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            env["PYTHONPATH"] = str(FIZGIG_DIR / "src")
            env.setdefault("HF_HOME", "/tmp/hf_cache")

            # 1. Fetch model files (cached under HF_HOME)
            dit_path = self._download_hf_file(cfg["dit"], "DiT")
            if self._cancel_requested:
                return self._finish_cancelled()
            vae_path = self._download_hf_file(cfg["vae"], "VAE")
            if self._cancel_requested:
                return self._finish_cancelled()
            te_path = self._download_hf_file(cfg["text_encoder"], "Text Encoder")
            if self._cancel_requested:
                return self._finish_cancelled()
            preview_dit_path: str | None = None
            if cfg.get("preview_dit"):
                preview_dit_path = self._download_hf_file(cfg["preview_dit"], "Preview SFT DiT")
                if self._cancel_requested:
                    return self._finish_cancelled()

            # 2. Write dataset TOML & sample prompts file
            dataset_dir = Path(str(cfg.get("dataset_dir") or (TRAIN_WORKSPACE / "datasets" / payload.job_id)))
            cache_dir = TRAIN_WORKSPACE / "datasets" / f"{payload.job_id}_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            res = int(cfg.get("resolution") or 1024)
            toml_path = TRAIN_WORKSPACE / "configs" / f"{payload.job_id}_dataset.toml"
            toml_text = (
                "[general]\n"
                f"resolution = [{res}, {res}]\n"
                'caption_extension = ".txt"\n'
                "batch_size = 1\n"
                "num_repeats = 1\n"
                "enable_bucket = true\n"
                "bucket_no_upscale = true\n\n"
                "[[datasets]]\n"
                f'image_directory = "{dataset_dir.as_posix()}"\n'
                f'cache_directory = "{cache_dir.as_posix()}"\n'
            )
            toml_path.write_text(toml_text, encoding="utf-8")

            prompts = [str(p).strip() for p in (cfg.get("prompts") or []) if str(p).strip()]
            prompts_path = TRAIN_WORKSPACE / "configs" / f"{payload.job_id}_prompts.txt"
            prompts_path.write_text("\n".join(prompts) + "\n", encoding="utf-8")

            run_dir = TRAIN_WORKSPACE / "output" / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            # 3. Cache latents
            rc = self._run_subproc(
                [
                    sys.executable,
                    str(FIZGIG_DIR / "src" / "fizgig" / "families" / "cache.py"),
                    "--family", "moss_image",
                    "--stage", "latents",
                    "--dataset_config", str(toml_path),
                    "--model", vae_path,
                ],
                FIZGIG_DIR,
                env,
                "cache latents",
            )
            if self._cancel_requested:
                return self._finish_cancelled()
            if rc != 0:
                raise RuntimeError(f"Fizgig cache latents exited ({rc})")

            # 4. Cache text embeddings
            rc = self._run_subproc(
                [
                    sys.executable,
                    str(FIZGIG_DIR / "src" / "fizgig" / "families" / "cache.py"),
                    "--family", "moss_image",
                    "--stage", "text",
                    "--dataset_config", str(toml_path),
                    "--model", te_path,
                ],
                FIZGIG_DIR,
                env,
                "cache text",
            )
            if self._cancel_requested:
                return self._finish_cancelled()
            if rc != 0:
                raise RuntimeError(f"Fizgig cache text exited ({rc})")

            # 5. Build Fizgig train.py command
            rank = int(cfg.get("lora_rank") or 32)
            cmd = [
                sys.executable,
                str(FIZGIG_DIR / "src" / "fizgig" / "families" / "train.py"),
                "--family", "moss_image",
                "--dataset_config", str(toml_path),
                "--dit", dit_path,
                "--output_dir", str(run_dir),
                "--output_name", run_name,
                "--network_dim", str(rank),
                "--network_alpha", str(rank),
                "--learning_rate", str(cfg.get("lr", 1.4e-4)),
                "--max_train_epochs", str(int(cfg.get("max_epochs") or 70)),
                "--save_every_n_epochs", str(int(cfg.get("save_every_epochs") or 10)),
                "--seed", "42",
                "--precision", str(cfg.get("precision") or "auto"),
                "--compile_blocks", "auto",
                "--optimizer_type", str(cfg.get("optimizer_type") or "muon"),
                "--vae", vae_path,
                "--text_encoder", te_path,
            ]
            opt_args = str(cfg.get("optimizer_args") or "").strip()
            if opt_args:
                cmd += ["--optimizer_args", opt_args]
            if cfg.get("adaptive_lr"):
                cmd += [
                    "--adaptive_lr",
                    "--adaptive_lr_min", str(cfg.get("adaptive_lr_min", 1e-4)),
                    "--adaptive_lr_max", str(cfg.get("adaptive_lr_max", 2e-4)),
                ]
            ema = float(cfg.get("ema_decay") or 0.0)
            if ema > 0:
                cmd += ["--ema_decay", f"{ema:g}"]
            lownoise = str(cfg.get("lownoise_pct") or "").strip()
            if lownoise:
                cmd += ["--family_option", f"lownoise_pct={lownoise}"]
            if cfg.get("lora_sft"):
                cmd += ["--family_option", "lora_sft=1"]
            if cfg.get("face_boost"):
                cmd += [
                    "--face_weight", "9",
                    "--face_area", "head",
                    "--face_cycle", "3:1",
                    "--face_until", "12:600",
                ]
            if preview_dit_path:
                cmd += ["--preview_checkpoint", preview_dit_path]
            if prompts:
                cmd += [
                    "--sample_prompts", str(prompts_path),
                    "--sample_every_n_epochs", str(int(cfg.get("sample_every_epochs") or 10)),
                    "--sample_at_first",
                    "--sample_width", "896",
                    "--sample_height", "1152",
                    "--sample_steps", "30",
                    "--sample_cfg_scale", "4.0",
                    "--sample_negative", "worst quality, bad anatomy, watermark, jpeg artifact",
                ]

            rc = self._run_subproc(cmd, FIZGIG_DIR, env, "train")
            if self._cancel_requested:
                return self._finish_cancelled()
            if rc != 0:
                tail = self.logs[-1] if self.logs else f"Exit code {rc}"
                raise RuntimeError(f"Fizgig exited ({rc}): {tail[:240]}")

            with self._lock:
                if self.total_steps > 0:
                    self.current_step = self.total_steps
                self.last_activity_ts = time.monotonic()

            if auto_prefix and run_name:
                self._try_auto_publish(run_name, total_steps, auto_prefix)

            with self._lock:
                self.status = "completed"
                self.finished_ts = time.time()
                self.last_activity_ts = time.monotonic()
        except Exception as exc:
            with self._lock:
                if self._cancel_requested:
                    self.status = "cancelled"
                    self.finished_ts = time.time()
                else:
                    self.status = "failed"
                    self.error = str(exc)[:400]
                    self.finished_ts = time.time()
                self.last_activity_ts = time.monotonic()

    def _finish_cancelled(self) -> None:
        with self._lock:
            self.status = "cancelled"
            self.finished_ts = time.time()
            self.last_activity_ts = time.monotonic()

    def start(self, payload: TrainStartPayload) -> dict[str, Any]:
        with self._lock:
            if self.status == "running" and (self.proc is None or self.proc.poll() is None):
                raise HTTPException(status_code=409, detail="A training job is already running")
            cfg_dir = TRAIN_WORKSPACE / "configs"
            out_dir = TRAIN_WORKSPACE / "output"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            use_fizgig = (payload.engine or "").lower() == "fizgig" and bool(payload.fizgig_config)
            if not use_fizgig and len((payload.config_yaml or "").strip()) < 10:
                raise HTTPException(status_code=400, detail="config_yaml required for ai-toolkit engine")

            self.job_id = payload.job_id
            self.run_name = payload.run_name
            self.engine = "fizgig" if use_fizgig else "aitoolkit"
            self.steps_per_epoch = int((payload.fizgig_config or {}).get("steps_per_epoch") or 0) if use_fizgig else 0
            self.status = "running"
            self.current_step = 0
            self.total_steps = int(payload.total_steps)
            self.loss = None
            self.error = None
            self.started_ts = time.time()
            self.finished_ts = None
            self._cancel_requested = False
            self.auto_publish_hf_prefix = (payload.auto_publish_hf_prefix or "").strip() or None
            self.auto_published = None
            self.logs.clear()
            self.last_activity_ts = time.monotonic()
            self.proc = None
            fizgig_thread: threading.Thread | None = None
            proc: subprocess.Popen[str] | None = None

            if use_fizgig:
                fizgig_thread = threading.Thread(
                    target=self._run_fizgig_pipeline,
                    args=(payload,),
                    daemon=True,
                    name="fizgig-watch",
                )
            else:
                cfg_path = cfg_dir / f"{payload.job_id}.yaml"
                cfg_path.write_text(payload.config_yaml, encoding="utf-8")

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["HF_XET_HIGH_PERFORMANCE"] = "1"
                env.setdefault("HF_HOME", "/tmp/hf_cache")

                run_script = AITK_DIR / "run.py"
                if not run_script.exists():
                    self.status = "failed"
                    self.error = f"ai-toolkit run.py not found at {run_script}"
                    self.finished_ts = time.time()
                    raise HTTPException(status_code=500, detail=self.error)

                proc = subprocess.Popen(
                    [sys.executable, str(run_script), str(cfg_path)],
                    cwd=str(AITK_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                self.proc = proc

        if fizgig_thread is not None:
            fizgig_thread.start()
            return self.snapshot()

        t = threading.Thread(target=self._watch_proc, args=(proc,), daemon=True, name="aitk-watch")
        t.start()
        return self.snapshot()

    def _watch_proc(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.rstrip("\r\n")
                    if not line:
                        continue
                    with self._lock:
                        self.logs.append(line)
                        self._parse_line(line)
                        self.last_activity_ts = time.monotonic()
            rc = proc.wait()
            should_auto_publish = False
            auto_prefix: str | None = None
            auto_run_name: str | None = None
            auto_total_steps = 0
            final_status = "completed"
            with self._lock:
                self.last_activity_ts = time.monotonic()
                if self._cancel_requested:
                    final_status = "cancelled"
                    self.status = "cancelled"
                    self.finished_ts = time.time()
                elif rc == 0:
                    if self.total_steps > 0:
                        self.current_step = self.total_steps
                    if self.auto_publish_hf_prefix and self.run_name:
                        should_auto_publish = True
                        auto_prefix = self.auto_publish_hf_prefix
                        auto_run_name = self.run_name
                        auto_total_steps = self.total_steps
                    else:
                        self.status = "completed"
                        self.finished_ts = time.time()
                else:
                    final_status = "failed"
                    self.status = "failed"
                    self.finished_ts = time.time()
                    tail = self.logs[-1] if self.logs else f"Exit code {rc}"
                    self.error = f"ai-toolkit exited ({rc}): {tail[:240]}"
            if should_auto_publish and auto_prefix and auto_run_name:
                self._try_auto_publish(auto_run_name, auto_total_steps, auto_prefix)
                with self._lock:
                    self.status = final_status
                    self.finished_ts = time.time()
                    self.last_activity_ts = time.monotonic()
        except Exception as exc:
            with self._lock:
                self.status = "failed"
                self.error = str(exc)
                self.finished_ts = time.time()

    def _try_auto_publish(self, run_name: str, total_steps: int, hf_prefix: str) -> None:
        try:
            run_dir = TRAIN_WORKSPACE / "output" / run_name
            ckpts = scan_checkpoints(run_dir, total_steps, steps_per_epoch=self.steps_per_epoch)
            if not ckpts:
                with self._lock:
                    self.logs.append("[auto-publish] No checkpoints found to upload.")
                return
            min_step = int(total_steps * 0.25) if total_steps > 0 else 0
            eligible = [ck for ck in ckpts if int(ck.get("step") or 0) >= min_step]
            if not eligible:
                eligible = ckpts[-3:]
            targets = eligible[-8:]
            uploaded: list[dict[str, Any]] = []
            for ck in targets:
                repo_path = f"{hf_prefix.strip().rstrip('/')}_step{ck['step']}.safetensors".lstrip("/")
                with self._lock:
                    self.logs.append(f"[auto-publish] Uploading {ck['filename']} -> {repo_path} ...")
                try:
                    meta = _upload_checkpoint_to_hf(run_name, ck["filename"], repo_path)
                    uploaded.append(
                        {
                            "filename": ck["filename"],
                            "step": int(ck["step"]),
                            **meta,
                        }
                    )
                    with self._lock:
                        self.logs.append(f"[auto-publish] Uploaded successfully -> {repo_path}")
                        self.last_activity_ts = time.monotonic()
                except Exception as exc:
                    with self._lock:
                        self.logs.append(f"[auto-publish] Failed {ck['filename']}: {exc}")
            if uploaded:
                with self._lock:
                    self.auto_published = {**uploaded[-1], "all_uploaded": uploaded}
                    self.last_activity_ts = time.monotonic()

            with self._lock:
                jid = self.job_id or ""
                loss_val = self.loss
                started = self.started_ts
                cur_step = self.current_step
                spe = self.steps_per_epoch
                auto_pub = self.auto_published
                logs_tail = list(self.logs)[-120:]
            if jid:
                run_dir = TRAIN_WORKSPACE / "output" / run_name
                elapsed_s = round(max(0.0, time.time() - started), 1) if started is not None else 0.0
                summary = {
                    "job_id": jid,
                    "run_name": run_name,
                    "status": "completed",
                    "current_step": cur_step,
                    "total_steps": total_steps,
                    "loss": loss_val,
                    "elapsed_s": elapsed_s,
                    "checkpoints": scan_checkpoints(run_dir, total_steps, steps_per_epoch=spe),
                    "samples": scan_samples(run_dir, steps_per_epoch=spe),
                    "auto_published": auto_pub,
                    "logs_tail": logs_tail,
                }
                try:
                    ok = _upload_run_artifacts_to_hf(jid, run_name, summary)
                    if ok:
                        with self._lock:
                            self.logs.append(f"[auto-publish] Synced samples & metadata -> train_runs/{jid}/")
                            self.last_activity_ts = time.monotonic()
                except Exception as exc:
                    with self._lock:
                        self.logs.append(f"[auto-publish] Failed syncing samples/meta: {exc}")
        except Exception as exc:
            with self._lock:
                self.logs.append(f"[auto-publish] Failed: {exc}")

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_requested = True
            proc = self.proc
            if proc is None or proc.poll() is not None:
                if self.status == "running":
                    self.status = "cancelled"
                    self.finished_ts = time.time()
                return {"ok": True, "status": self.status}
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        finally:
            with self._lock:
                self.status = "cancelled"
                self.finished_ts = time.time()
                self.last_activity_ts = time.monotonic()
        return {"ok": True, "status": "cancelled"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            run_name = self.run_name
            total_steps = self.total_steps
            started = self.started_ts
            finished = self.finished_ts
            elapsed_s = 0.0
            if started is not None:
                elapsed_s = round(max(0.0, (finished or time.time()) - started), 1)
            data = {
                "status": self.status,
                "job_id": self.job_id,
                "run_name": run_name,
                "engine": self.engine,
                "current_step": self.current_step,
                "total_steps": total_steps,
                "loss": self.loss,
                "elapsed_s": elapsed_s,
                "error": self.error,
                "auto_published": self.auto_published,
                "logs_tail": list(self.logs)[-120:],
            }
            spe = self.steps_per_epoch
        run_dir = TRAIN_WORKSPACE / "output" / run_name if run_name else None
        data["checkpoints"] = scan_checkpoints(run_dir, total_steps, steps_per_epoch=spe) if run_dir else []
        data["samples"] = scan_samples(run_dir, steps_per_epoch=spe) if run_dir else []
        return data


runner = _TrainRunner()


def _query_gpu_info() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return None


@app.get("/ping")
def ping() -> dict[str, bool]:
    return {"ok": True}


@app.get("/health", dependencies=[Depends(verify_auth)])
def health() -> dict[str, Any]:
    TRAIN_WORKSPACE.mkdir(parents=True, exist_ok=True)
    disk_free_gb = round(shutil.disk_usage(TRAIN_WORKSPACE).free / (1024**3), 2)
    active = 1 if runner.is_running() else 0
    return {
        "ok": True,
        "mode": "train",
        "comfy_ready": True,
        "comfy_queue_running": active,
        "comfy_queue_pending": 0,
        "active_jobs": active,
        "disk_free_gb": disk_free_gb,
        "idle_seconds": round(runner.idle_seconds(), 1),
        "gpu_info": _query_gpu_info(),
        "training_status": runner.status,
    }


@app.get("/jobs", dependencies=[Depends(verify_auth)])
def list_jobs() -> dict[str, Any]:
    return {"jobs": []}


@app.get("/models", dependencies=[Depends(verify_auth)])
def list_models() -> dict[str, Any]:
    return {"models": []}


@app.post("/train/dataset", dependencies=[Depends(verify_auth)])
async def upload_dataset_zip(
    job_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    jid = _validate_id(job_id, "job_id")
    dest_dir = _resolve_under(TRAIN_WORKSPACE / "datasets", jid)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    tmp_zip = dest_dir / "_upload.zip"
    content = await file.read()
    tmp_zip.write_bytes(content)
    files_count = 0
    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                norm = member.filename.replace("\\", "/")
                if norm.startswith("/") or ".." in norm.split("/"):
                    raise HTTPException(status_code=400, detail="Unsafe path inside dataset zip")
                fname = Path(norm).name
                if not fname:
                    continue
                target = _resolve_under(dest_dir, fname)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                files_count += 1
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Invalid zip archive") from exc
    finally:
        tmp_zip.unlink(missing_ok=True)

    runner.touch()
    return {"ok": True, "dataset_dir": str(dest_dir), "files_count": files_count}


@app.post("/train/start", dependencies=[Depends(verify_auth)])
def start_train(payload: TrainStartPayload) -> dict[str, Any]:
    _validate_id(payload.job_id, "job_id")
    _validate_id(payload.run_name, "run_name")
    return runner.start(payload)


@app.post("/train/stop", dependencies=[Depends(verify_auth)])
def stop_train() -> dict[str, Any]:
    return runner.stop()


@app.get("/train/status", dependencies=[Depends(verify_auth)])
def train_status() -> dict[str, Any]:
    return runner.snapshot()


@app.get("/train/sample/{run_name}/{filename}", dependencies=[Depends(verify_auth)])
def get_sample(run_name: str, filename: str) -> FileResponse:
    rn = _validate_id(run_name, "run_name")
    fn = _validate_filename(filename)
    for folder_name in ("samples", "sample"):
        path = _resolve_under(TRAIN_WORKSPACE / "output", rn, folder_name, fn)
        if path.exists() and path.is_file():
            return FileResponse(path)
    raise HTTPException(status_code=404, detail="Sample not found")


def _upload_checkpoint_to_hf(run_name: str, filename: str, repo_path: str) -> dict[str, Any]:
    repo_id = (os.getenv("HF_PRIVATE_REPO") or "").strip()
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not repo_id or not token:
        raise HTTPException(status_code=400, detail="HF_PRIVATE_REPO or HF_TOKEN missing on Pod")

    ckpt_path = _resolve_under(TRAIN_WORKSPACE / "output", run_name, filename)
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {filename}")

    h = hashlib.sha256()
    with ckpt_path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest()
    size_bytes = ckpt_path.stat().st_size

    clean_repo_path = repo_path.lstrip("/")
    if ".." in clean_repo_path.split("/"):
        raise HTTPException(status_code=400, detail="Invalid hf_repo_path")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=clean_repo_path,
        repo_id=repo_id,
        repo_type="model",
    )
    return {
        "mirrored_hf_path": clean_repo_path,
        "sha256": sha256,
        "size_bytes": size_bytes,
    }


def _upload_run_artifacts_to_hf(job_id: str, run_name: str, summary: dict[str, Any]) -> bool:
    repo_id = (os.getenv("HF_PRIVATE_REPO") or "").strip()
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not repo_id or not token:
        return False
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    run_dir = _resolve_under(TRAIN_WORKSPACE / "output", run_name)
    for folder_name in ("samples", "sample"):
        samples_dir = run_dir / folder_name
        if samples_dir.exists() and samples_dir.is_dir():
            has_images = any(
                p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and not p.name.startswith(".")
                for p in samples_dir.iterdir()
            )
            if has_images:
                api.upload_folder(
                    folder_path=str(samples_dir),
                    path_in_repo=f"train_runs/{job_id}/samples",
                    repo_id=repo_id,
                    repo_type="model",
                    allow_patterns=["*.jpg", "*.jpeg", "*.png", "*.webp"],
                    commit_message=f"Upload samples for {run_name} ({job_id})",
                )
                break
    meta_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
    api.upload_file(
        path_or_fileobj=io.BytesIO(meta_bytes),
        path_in_repo=f"train_runs/{job_id}/meta.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload run metadata for {run_name} ({job_id})",
    )
    return True


@app.post("/train/publish", dependencies=[Depends(verify_auth)])
def publish_checkpoint(payload: TrainPublishPayload) -> dict[str, Any]:
    rn = _validate_id(payload.run_name, "run_name")
    fn = _validate_filename(payload.filename)
    meta = _upload_checkpoint_to_hf(rn, fn, payload.hf_repo_path)
    runner.touch()
    return {"ok": True, **meta}
