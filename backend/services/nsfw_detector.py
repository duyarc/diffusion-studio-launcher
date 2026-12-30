"""Local CPU NudeNet v3 ONNX NSFW detector (zero cv2 deps)."""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.db import update_studio_image_nsfw

logger = logging.getLogger(__name__)

# Official NudeNet v3 18-class label order (notAI-tech/NudeNet v3).
NUDENET_LABELS: list[str] = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]

# Explicit-only thresholds to avoid false positives on swimwear/open-shirt portraits.
EXPLICIT_THRESHOLDS: dict[str, float] = {
    "FEMALE_BREAST_EXPOSED": 0.35,
    "FEMALE_GENITALIA_EXPOSED": 0.30,
    "MALE_GENITALIA_EXPOSED": 0.30,
    "ANUS_EXPOSED": 0.30,
    "BUTTOCKS_EXPOSED": 0.45,
}

_MODEL_SPECS = [
    {
        "repo_id": "deepghs/nudenet_onnx",
        "filename": "320n.onnx",
        "local_name": "nudenet_320n.onnx",
    },
    {
        "repo_id": "zhangsongbo365/nudenet_onnx",
        "filename": "320n.onnx",
        "local_name": "nudenet_320n.onnx",
    },
]

_INPUT_SIZE = 320


def _ensure_model_file(models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / "nudenet_320n.onnx"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    from huggingface_hub import hf_hub_download

    last_err: Exception | None = None
    for spec in _MODEL_SPECS:
        try:
            logger.info("Downloading NSFW model %s/%s ...", spec["repo_id"], spec["filename"])
            src = Path(hf_hub_download(repo_id=spec["repo_id"], filename=spec["filename"]))
            tmp = dest.with_suffix(".onnx.tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            logger.warning("Failed to download NSFW model %s: %s", spec["repo_id"], exc)
    raise RuntimeError(f"Could not download NudeNet ONNX model: {last_err}")


def _preprocess_rgb(image_path: Path, target_size: int = _INPUT_SIZE) -> np.ndarray:
    """Pad upright RGB image bottom/right to square, resize to 320x320, normalize [0,1] NCHW."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            im = bg.convert("RGB")
        else:
            im = im.convert("RGB")

        w, h = im.size
        max_side = max(w, h)
        if w != max_side or h != max_side:
            canvas = Image.new("RGB", (max_side, max_side), (0, 0, 0))
            canvas.paste(im, (0, 0))
        else:
            canvas = im
        resized = canvas.resize((target_size, target_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def postprocess_nudenet_output(raw_output: np.ndarray) -> dict[str, Any]:
    """Parse YOLOv8 NudeNet v3 raw output tensor (1, 22, N) -> explicit NSFW verdict."""
    arr = np.asarray(raw_output, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    # Expected layout: (4 + 18, num_boxes) -> transpose to (num_boxes, 4 + 18).
    if arr.shape[0] == 4 + len(NUDENET_LABELS):
        arr = arr.T
    elif arr.shape[1] != 4 + len(NUDENET_LABELS):
        raise RuntimeError(f"Unexpected NudeNet output shape: {raw_output.shape}")

    class_scores = arr[:, 4:]
    max_per_box = np.max(class_scores, axis=1)
    keep_mask = max_per_box >= 0.20
    if not np.any(keep_mask):
        return {"is_nsfw": False, "score": 0.0, "labels": []}

    filtered_scores = class_scores[keep_mask]
    class_ids = np.argmax(filtered_scores, axis=1)
    best_scores = filtered_scores[np.arange(filtered_scores.shape[0]), class_ids]

    max_explicit = 0.0
    triggered: set[str] = set()
    for cid, sc in zip(class_ids.tolist(), best_scores.tolist()):
        label = NUDENET_LABELS[cid]
        thresh = EXPLICIT_THRESHOLDS.get(label)
        if thresh is None:
            continue
        if sc > max_explicit:
            max_explicit = sc
        if sc >= thresh:
            triggered.add(label)

    return {
        "is_nsfw": bool(triggered),
        "score": round(float(max_explicit), 4),
        "labels": sorted(triggered),
    }


class _NsfwDetector:
    """Thread-safe lazy singleton wrapping NudeNet 320n ONNXRuntime session."""

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._lock = threading.Lock()
        self._sess: Any = None
        self._input_name: str = ""

    def _ensure_loaded(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            import onnxruntime as ort

            model_path = _ensure_model_file(self._models_dir)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            self._sess = sess
            self._input_name = sess.get_inputs()[0].name

    def detect_path(self, image_path: Path) -> dict[str, Any]:
        self._ensure_loaded()
        blob = _preprocess_rgb(image_path, _INPUT_SIZE)
        outs = self._sess.run(None, {self._input_name: blob})
        return postprocess_nudenet_output(outs[0])


_DETECTORS_LOCK = threading.Lock()
_DETECTORS: dict[str, _NsfwDetector] = {}


def _get_detector(db_path: Path) -> _NsfwDetector:
    models_dir = (db_path.parent / "models" / "nsfw").resolve()
    key = str(models_dir)
    with _DETECTORS_LOCK:
        det = _DETECTORS.get(key)
        if det is None:
            det = _NsfwDetector(models_dir)
            _DETECTORS[key] = det
        return det


def detect_nsfw_file(db_path: Path, image_path: Path) -> dict[str, Any]:
    """Run local NudeNet v3 ONNX inference on image_path."""
    if not image_path.exists() or not image_path.is_file():
        return {"is_nsfw": False, "score": 0.0, "labels": []}
    return _get_detector(db_path).detect_path(image_path)


def scan_unclassified_studio_images(
    db_path: Path,
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    """Backfill is_nsfw/nsfw_score for studio images with is_nsfw IS NULL and return map."""
    img_dir = db_path.parent / "studio" / "images"
    scores: dict[str, dict[str, Any]] = {}
    for im in images:
        img_id = int(im["id"])
        if im.get("is_nsfw") is not None:
            scores[str(img_id)] = {
                "is_nsfw": bool(im["is_nsfw"]),
                "score": float(im["nsfw_score"] or 0.0),
            }
            continue
        fname = str(im.get("filename") or "")
        fpath = img_dir / fname
        if not fname or not fpath.exists():
            continue
        res = detect_nsfw_file(db_path, fpath)
        update_studio_image_nsfw(db_path, img_id, res["is_nsfw"], res["score"])
        scores[str(img_id)] = {
            "is_nsfw": bool(res["is_nsfw"]),
            "score": float(res["score"]),
        }
    return {"scores": scores}
