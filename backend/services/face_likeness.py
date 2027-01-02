"""Local CPU AdaFace ONNX face-likeness scoring (zero insightface/cv2 deps)."""

from __future__ import annotations

import logging
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.db import (
    _connect,
    get_face_embedding,
    list_train_jobs,
    upsert_face_embedding,
)

logger = logging.getLogger(__name__)

# Active model identifier stored in SQLite face_embeddings cache.
MODEL_ID = "adaface_ir101"

# Standard ArcFace / AdaFace 112x112 5-point destination template.
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)

_DET_SPEC = {
    "repo_id": "immich-app/buffalo_l",
    "filename": "detection/model.onnx",
    "local_name": "det_10g.onnx",
}

_EMBED_SPECS = [
    {
        "model_id": "adaface_ir101",
        "repo_id": "danelcsb/face",
        "filename": "adaface_ir_101.onnx",
        "local_name": "adaface_ir_101.onnx",
    },
]

_GENDERAGE_SPECS = [
    {
        "repo_id": "lithiumice/insightface",
        "filename": "models/buffalo_l/genderage.onnx",
        "local_name": "genderage.onnx",
    },
    {
        "repo_id": "karanjakhar/insightface_weights",
        "filename": "genderage.onnx",
        "local_name": "genderage.onnx",
    },
    {
        "repo_id": "yolkailtd/face-swap-models",
        "filename": "insightface/models/buffalo_l/genderage.onnx",
        "local_name": "genderage.onnx",
    },
]

_DET_INPUT_SIZE = 640
_DET_SCORE_THRESH = 0.45
_DET_NMS_IOU = 0.40
_DET_STRIDES = (8, 16, 32)
_DET_NUM_ANCHORS = 2

# Empirically calibrated during setup (CVLface AdaFace uses BGR normalized to [-1, 1]).
_EMBED_CHANNEL_ORDER = "bgr"


def _ensure_model_file(
    models_dir: Path,
    repo_id: str,
    filename: str,
    local_name: str,
    *,
    min_size_bytes: int = 1_000_000,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / local_name
    if dest.exists() and dest.stat().st_size > min_size_bytes:
        return dest
    from huggingface_hub import hf_hub_download

    logger.info("Downloading face model %s/%s ...", repo_id, filename)
    src = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dest)
    return dest


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(1e-9, areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _estimate_similarity_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama 2D similarity transform mapping src (N,2) -> dst (N,2) as 3x3 homogeneous matrix."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    n = src_f.shape[0]
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    cov = (dst_demean.T @ src_demean) / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    var_src = float(np.sum(src_demean ** 2) / n)
    scale = float(np.sum(s * d) / max(var_src, 1e-12))
    t = dst_mean - scale * (r @ src_mean)

    mat = np.eye(3, dtype=np.float64)
    mat[:2, :2] = scale * r
    mat[:2, 2] = t
    return mat


def _align_face_112(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Warp aligned 112x112 RGB face crop using 5-point landmarks and Pillow affine."""
    fwd = _estimate_similarity_matrix(kps, _ARCFACE_DST)
    inv = np.linalg.inv(fwd)
    coeffs = (
        float(inv[0, 0]),
        float(inv[0, 1]),
        float(inv[0, 2]),
        float(inv[1, 0]),
        float(inv[1, 1]),
        float(inv[1, 2]),
    )
    pil = Image.fromarray(rgb, mode="RGB")
    aligned = pil.transform((112, 112), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)
    return np.asarray(aligned, dtype=np.uint8)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return v
    return v / norm


def _load_rgb_upright(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            im = bg.convert("RGB")
        else:
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _crop_genderage_96(rgb: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Loose-crop a 96x96 RGB face chip matching InsightFace face_align.transform(..., scale=1.5)."""
    bw = max(16.0, float(bbox[2] - bbox[0]))
    bh = max(16.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0] + bbox[2]) * 0.5
    cy = float(bbox[1] + bbox[3]) * 0.5
    side = max(bw, bh) * 1.5
    inv_s = side / 96.0
    coeffs = (inv_s, 0.0, cx - 48.0 * inv_s, 0.0, inv_s, cy - 48.0 * inv_s)
    pil = Image.fromarray(rgb, mode="RGB")
    aligned = pil.transform((96, 96), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)
    return np.asarray(aligned, dtype=np.uint8)


def _parse_gender_text(text: str) -> str | None:
    t = str(text or "").strip().lower()
    if not t:
        return None
    has_female = bool(re.search(r"\b(woman|women|female|girl|lady)\b", t))
    has_male = bool(re.search(r"\b(man|men|male|boy|guy|gentleman)\b", t))
    if has_female and not has_male:
        return "female"
    if has_male and not has_female:
        return "male"
    return None


def _infer_dataset_gender(db_path: Path, dataset_id: str | None) -> str | None:
    if not dataset_id:
        return None
    try:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT subject_class, appearance_profile FROM datasets WHERE id = ?",
                (dataset_id,),
            ).fetchone()
        if not row:
            return None
        return _parse_gender_text(row["subject_class"]) or _parse_gender_text(row["appearance_profile"])
    except Exception:
        return None


class _FaceScorer:
    """Thread-safe lazy singleton wrapping SCRFD-10G + AdaFace ONNXRuntime sessions."""

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._lock = threading.Lock()
        self._det_sess: Any = None
        self._det_input_name: str = ""
        self._emb_sess: Any = None
        self._emb_input_name: str = ""
        self._emb_output_name: str = ""
        self._ga_sess: Any = None
        self._ga_input_name: str = ""
        self._ga_output_name: str = ""
        self._ga_failed: bool = False
        self.model_id: str = MODEL_ID
        self._anchor_cache: dict[tuple[str, int, int], np.ndarray] = {}

    def _ensure_genderage_loaded(self) -> bool:
        if self._ga_sess is not None:
            return True
        if self._ga_failed:
            return False
        with self._lock:
            if self._ga_sess is not None:
                return True
            if self._ga_failed:
                return False
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            last_err: Exception | None = None
            for spec in _GENDERAGE_SPECS:
                try:
                    ga_path = _ensure_model_file(
                        self._models_dir,
                        spec["repo_id"],
                        spec["filename"],
                        spec["local_name"],
                        min_size_bytes=500_000,
                    )
                    ga_sess = ort.InferenceSession(str(ga_path), sess_options=so, providers=providers)
                    self._ga_sess = ga_sess
                    self._ga_input_name = ga_sess.get_inputs()[0].name
                    self._ga_output_name = ga_sess.get_outputs()[0].name
                    return True
                except Exception as exc:
                    last_err = exc
                    logger.warning("Failed to load genderage model %s/%s: %s", spec["repo_id"], spec["filename"], exc)
            self._ga_failed = True
            logger.warning("All genderage.onnx mirrors failed: %s", last_err)
            return False

    def predict_gender_age(self, rgb: np.ndarray, bbox: np.ndarray) -> tuple[float, float] | None:
        """Predict (p_male, estimated_age) from RGB image and xyxy bbox using genderage.onnx."""
        if not self._ensure_genderage_loaded():
            return None
        crop = _crop_genderage_96(rgb, bbox).astype(np.float32)
        inp = np.ascontiguousarray(crop.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        out = self._ga_sess.run([self._ga_output_name], {self._ga_input_name: inp})[0]
        raw = np.asarray(out, dtype=np.float64).reshape(-1)
        if raw.size < 2:
            return None
        logits = raw[:2] - float(np.max(raw[:2]))
        exp_l = np.exp(logits)
        probs = exp_l / max(1e-12, float(np.sum(exp_l)))
        p_male = float(probs[1])
        age = max(0.0, float(raw[2]) * 100.0) if raw.size >= 3 else 0.0
        return p_male, age

    def _ensure_loaded(self) -> None:
        if self._det_sess is not None and self._emb_sess is not None:
            return
        with self._lock:
            if self._det_sess is not None and self._emb_sess is not None:
                return
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]

            det_path = _ensure_model_file(
                self._models_dir,
                _DET_SPEC["repo_id"],
                _DET_SPEC["filename"],
                _DET_SPEC["local_name"],
            )
            det_sess = ort.InferenceSession(str(det_path), sess_options=so, providers=providers)

            emb_sess = None
            emb_model_id = MODEL_ID
            last_err: Exception | None = None
            for spec in _EMBED_SPECS:
                try:
                    emb_path = _ensure_model_file(
                        self._models_dir,
                        spec["repo_id"],
                        spec["filename"],
                        spec["local_name"],
                    )
                    emb_sess = ort.InferenceSession(str(emb_path), sess_options=so, providers=providers)
                    emb_model_id = spec["model_id"]
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("Failed to load AdaFace model %s: %s", spec["model_id"], exc)

            if emb_sess is None:
                raise RuntimeError(f"Could not load any AdaFace ONNX model: {last_err}")

            self._det_sess = det_sess
            self._det_input_name = det_sess.get_inputs()[0].name
            self._emb_sess = emb_sess
            self._emb_input_name = emb_sess.get_inputs()[0].name
            self._emb_output_name = emb_sess.get_outputs()[0].name
            self.model_id = emb_model_id

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (f"{height}x{width}", stride, _DET_NUM_ANCHORS)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        if _DET_NUM_ANCHORS > 1:
            centers = np.stack([centers] * _DET_NUM_ANCHORS, axis=1).reshape((-1, 2))
        self._anchor_cache[key] = centers
        return centers

    def _detect_all_raw(self, rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Return list of (bbox_xyxy, kps_5x2, score) for all NMS-kept faces in rgb."""
        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            return []

        im_ratio = float(h) / float(w)
        if im_ratio > 1.0:
            new_h = _DET_INPUT_SIZE
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = _DET_INPUT_SIZE
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / float(h)

        resized = np.asarray(
            Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        canvas = np.zeros((_DET_INPUT_SIZE, _DET_INPUT_SIZE, 3), dtype=np.float32)
        canvas[:new_h, :new_w, :] = resized
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

        outs = self._det_sess.run(None, {self._det_input_name: blob})
        fmc = len(_DET_STRIDES)
        if len(outs) < 9:
            raise RuntimeError(f"Unexpected SCRFD output count: {len(outs)}")

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for idx, stride in enumerate(_DET_STRIDES):
            scores = np.asarray(outs[idx])
            bbox_preds = np.asarray(outs[idx + fmc])
            kps_preds = np.asarray(outs[idx + fmc * 2])

            if scores.ndim == 3:
                scores = scores[0]
            if bbox_preds.ndim == 3:
                bbox_preds = bbox_preds[0]
            if kps_preds.ndim == 3:
                kps_preds = kps_preds[0]

            scores = scores.reshape(-1)
            bbox_preds = bbox_preds.reshape(-1, 4) * stride
            kps_preds = kps_preds.reshape(-1, 10) * stride

            fh = _DET_INPUT_SIZE // stride
            fw = _DET_INPUT_SIZE // stride
            centers = self._anchor_centers(fh, fw, stride)
            if len(centers) != len(scores):
                continue

            pos_inds = np.where(scores >= _DET_SCORE_THRESH)[0]
            if pos_inds.size == 0:
                continue

            c = centers[pos_inds]
            b = bbox_preds[pos_inds]
            x1 = c[:, 0] - b[:, 0]
            y1 = c[:, 1] - b[:, 1]
            x2 = c[:, 0] + b[:, 2]
            y2 = c[:, 1] + b[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], axis=-1)

            kp = kps_preds[pos_inds].reshape(-1, 5, 2)
            kp = kp + c[:, None, :]

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)
            kps_list.append(kp)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_bboxes = np.concatenate(bboxes_list, axis=0) / det_scale
        all_kps = np.concatenate(kps_list, axis=0) / det_scale

        keep = _nms(all_bboxes, all_scores, _DET_NMS_IOU)
        results: list[tuple[np.ndarray, np.ndarray, float]] = []
        for i in keep:
            results.append(
                (
                    all_bboxes[i].astype(np.float64),
                    all_kps[i].astype(np.float64),
                    float(all_scores[i]),
                )
            )
        return results

    def _detect_once(self, rgb: np.ndarray) -> tuple[np.ndarray | None, float | None]:
        """Return (kps_5x2, score) for the largest face in rgb, or (None, None)."""
        raw = self._detect_all_raw(rgb)
        if not raw:
            return None, None
        _, kps, score = max(
            raw,
            key=lambda item: max(0.0, item[0][2] - item[0][0]) * max(0.0, item[0][3] - item[0][1]),
        )
        return kps, score

    def _embed_crop(self, aligned_rgb: np.ndarray, channel_order: str) -> np.ndarray:
        img = aligned_rgb.astype(np.float32)
        if channel_order == "bgr":
            img = img[:, :, ::-1]
        img = (img / 255.0 - 0.5) / 0.5
        inp = np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        out = self._emb_sess.run([self._emb_output_name], {self._emb_input_name: inp})[0]
        return _l2_normalize(out)

    def embed_rgb(
        self,
        rgb: np.ndarray,
        *,
        channel_order: str | None = None,
    ) -> tuple[np.ndarray | None, float | None]:
        """Detect largest face, align 112x112, return mirror-averaged L2 embedding + det score."""
        self._ensure_loaded()
        order = (channel_order or _EMBED_CHANNEL_ORDER).lower()

        kps, score = self._detect_once(rgb)
        work_rgb = rgb
        if kps is None:
            # Retry once with 25% edge-replicated padding (helps extreme close-ups).
            h, w = rgb.shape[:2]
            py = max(16, int(round(h * 0.25)))
            px = max(16, int(round(w * 0.25)))
            work_rgb = np.pad(rgb, ((py, py), (px, px), (0, 0)), mode="edge")
            kps, score = self._detect_once(work_rgb)
        if kps is None:
            return None, None

        aligned = _align_face_112(work_rgb, kps)
        v1 = self._embed_crop(aligned, order)
        v2 = self._embed_crop(np.ascontiguousarray(aligned[:, ::-1, :]), order)
        return _l2_normalize(v1 + v2), score


_SCORER_LOCK = threading.Lock()
_SCORERS: dict[str, _FaceScorer] = {}


def _get_scorer(db_path: Path) -> _FaceScorer:
    models_dir = (db_path.parent / "models" / "face").resolve()
    key = str(models_dir)
    with _SCORER_LOCK:
        scorer = _SCORERS.get(key)
        if scorer is None:
            scorer = _FaceScorer(models_dir)
            _SCORERS[key] = scorer
        return scorer


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    val = float(np.dot(_l2_normalize(a), _l2_normalize(b)))
    return max(0.0, min(1.0, val))


def detect_faces_in_image(
    db_path: Path,
    image_path: Path,
    *,
    max_faces: int = 6,
) -> dict[str, Any]:
    """Detect faces in image_path, sorted left-to-right."""
    scorer = _get_scorer(db_path)
    scorer._ensure_loaded()
    with Image.open(image_path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = rgb.shape[:2]
    raw = scorer._detect_all_raw(rgb)
    filtered: list[tuple[np.ndarray, np.ndarray, float]] = []
    for bbox, kps, score in raw:
        x1 = max(0.0, min(float(w), float(bbox[0])))
        y1 = max(0.0, min(float(h), float(bbox[1])))
        x2 = max(0.0, min(float(w), float(bbox[2])))
        y2 = max(0.0, min(float(h), float(bbox[3])))
        if min(x2 - x1, y2 - y1) < 24.0:
            continue
        filtered.append((np.array([x1, y1, x2, y2], dtype=np.float64), kps, score))
    filtered.sort(key=lambda item: (item[0][0] + item[0][2]) * 0.5)
    filtered = filtered[: max(1, int(max_faces))]
    faces: list[dict[str, Any]] = []
    for idx, (bbox, _kps, score) in enumerate(filtered):
        x1, y1, x2, y2 = [float(v) for v in bbox]
        faces.append(
            {
                "index": idx,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "norm_bbox": [
                    round(x1 / max(1.0, float(w)), 4),
                    round(y1 / max(1.0, float(h)), 4),
                    round(x2 / max(1.0, float(w)), 4),
                    round(y2 / max(1.0, float(h)), 4),
                ],
                "score": round(float(score), 4),
            }
        )
    return {"width": int(w), "height": int(h), "faces": faces}


def match_faces_to_datasets(
    db_path: Path,
    image_path: Path,
    faces: list[dict[str, Any]],
    dataset_ids: list[str | None],
    *,
    expected_genders: list[str | None] | None = None,
) -> list[int | None]:
    """Assign each dataset slot to a distinct detected face index (gender-constrained + AdaFace tie-break)."""
    n_faces = len(faces)
    n_slots = len(dataset_ids)
    if n_faces == 0 or n_slots == 0:
        return [None] * n_slots

    def _fallback() -> list[int | None]:
        return [i if i < n_faces else None for i in range(n_slots)]

    try:
        scorer = _get_scorer(db_path)
        scorer._ensure_loaded()
        order = _EMBED_CHANNEL_ORDER.lower()
        with Image.open(image_path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        raw = scorer._detect_all_raw(rgb)
        raw_filtered = [
            (np.array([max(0.0, min(w, float(b[0]))), max(0.0, min(h, float(b[1]))), max(0.0, min(w, float(b[2]))), max(0.0, min(h, float(b[3])))], dtype=np.float64), kps)
            for b, kps, _s in raw
            if min(float(b[2] - b[0]), float(b[3] - b[1])) >= 24.0
        ]
        raw_filtered.sort(key=lambda item: (item[0][0] + item[0][2]) * 0.5)
        raw_filtered = raw_filtered[:n_faces]
        if len(raw_filtered) != n_faces:
            return _fallback()

        slot_genders: list[str | None] = []
        for s_idx, ds_id in enumerate(dataset_ids):
            g_val = expected_genders[s_idx] if (expected_genders and s_idx < len(expected_genders)) else None
            if g_val not in ("male", "female"):
                g_val = _infer_dataset_gender(db_path, ds_id)
            slot_genders.append(g_val)

        face_p_males: list[float | None] = []
        for bbox, _kps in raw_filtered:
            try:
                ga = scorer.predict_gender_age(rgb, bbox)
                face_p_males.append(ga[0] if ga is not None else None)
            except Exception:
                face_p_males.append(None)

        has_mixed_gender = ("male" in slot_genders and "female" in slot_genders)
        has_gender_preds = any(p is not None for p in face_p_males)

        face_embs: list[np.ndarray] = []
        for _bbox, kps in raw_filtered:
            aligned = _align_face_112(rgb, kps)
            v1 = scorer._embed_crop(aligned, order)
            v2 = scorer._embed_crop(np.ascontiguousarray(aligned[:, ::-1, :]), order)
            face_embs.append(_l2_normalize(v1 + v2))

        anchors_by_slot: list[list[np.ndarray]] = []
        has_any_anchor = False
        for ds_id in dataset_ids:
            if not ds_id:
                anchors_by_slot.append([])
                continue
            anc, _base, _names = get_dataset_anchors(db_path, ds_id)
            anchors_by_slot.append(anc)
            if anc:
                has_any_anchor = True
        if not has_any_anchor and not (has_mixed_gender and has_gender_preds):
            return _fallback()

        import itertools

        def _pair_score(s_idx: int, f_idx: int) -> float:
            ancs = anchors_by_slot[s_idx]
            id_sim = (sum(_cosine(face_embs[f_idx], a) for a in ancs) / len(ancs)) if ancs else 0.0
            g_score = 0.0
            p_male = face_p_males[f_idx]
            sg = slot_genders[s_idx]
            if p_male is not None and sg in ("male", "female"):
                g_prob = p_male if sg == "male" else (1.0 - p_male)
                g_score = (4.0 * g_prob) if has_mixed_gender else (0.5 * g_prob)
            return g_score + (0.5 * id_sim if has_mixed_gender else id_sim)

        best_assign: list[int | None] | None = None
        best_score = -1e9
        if n_slots <= 4 and n_faces <= 6 and n_slots <= n_faces:
            pool = list(range(n_faces))
            for perm in itertools.permutations(pool, n_slots):
                tot = sum(_pair_score(s_idx, f_idx) for s_idx, f_idx in enumerate(perm))
                if tot > best_score:
                    best_score = tot
                    best_assign = list(perm)
        elif n_faces < n_slots:
            pairs = sorted(
                ((_pair_score(s_idx, f_idx), s_idx, f_idx) for s_idx in range(n_slots) for f_idx in range(n_faces)),
                reverse=True,
            )
            out_assign: list[int | None] = [None] * n_slots
            used_f: set[int] = set()
            for _val, s_idx, f_idx in pairs:
                if out_assign[s_idx] is not None or f_idx in used_f:
                    continue
                out_assign[s_idx] = f_idx
                used_f.add(f_idx)
            best_assign = out_assign
        if best_assign is not None:
            return best_assign
        return _fallback()
    except Exception:
        return _fallback()


def get_or_compute_embedding(
    db_path: Path,
    image_path: Path,
    image_key: str,
) -> tuple[np.ndarray | None, float | None]:
    """Load cached face embedding or compute & store it in SQLite."""
    if not image_path.exists() or not image_path.is_file():
        return None, None
    mtime_ns = image_path.stat().st_mtime_ns
    scorer = _get_scorer(db_path)
    model_id = scorer.model_id

    cached = get_face_embedding(db_path, image_key, model_id, mtime_ns)
    if cached is not None:
        if not cached["has_face"] or not cached["embedding"]:
            return None, cached["face_score"]
        return np.asarray(cached["embedding"], dtype=np.float32), cached["face_score"]

    rgb = _load_rgb_upright(image_path)
    emb, score = scorer.embed_rgb(rgb)
    # Persist using actual loaded model_id (in case of fallback to ir101).
    actual_model_id = scorer.model_id
    upsert_face_embedding(
        db_path,
        image_key=image_key,
        model_id=actual_model_id,
        mtime_ns=mtime_ns,
        embedding=[round(float(x), 6) for x in emb.tolist()] if emb is not None else None,
        has_face=emb is not None,
        face_score=score,
    )
    return emb, score


def get_dataset_anchors(
    db_path: Path,
    dataset_id: str,
    max_anchors: int = 3,
) -> tuple[list[np.ndarray], float | None, list[str]]:
    """Pick up to max_anchors clearest selected closeup photos and compute pairwise baseline."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, shot_type, is_selected, is_anchor, width, height
            FROM dataset_images
            WHERE dataset_id = ?
            ORDER BY
                is_selected DESC,
                CASE shot_type WHEN 'closeup' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,
                is_anchor DESC,
                (COALESCE(width, 0) * COALESCE(height, 0)) DESC,
                id ASC
            """,
            (dataset_id,),
        ).fetchall()

    img_dir = db_path.parent / "datasets" / dataset_id / "images"
    anchors: list[np.ndarray] = []
    filenames: list[str] = []
    for row in rows:
        if len(anchors) >= max_anchors:
            break
        fname = str(row["filename"])
        fpath = img_dir / fname
        if not fpath.exists():
            continue
        emb, _ = get_or_compute_embedding(db_path, fpath, f"ds:{dataset_id}:{fname}")
        if emb is not None:
            anchors.append(emb)
            filenames.append(fname)

    baseline: float | None = None
    if len(anchors) >= 2:
        pairs: list[float] = []
        for i in range(len(anchors)):
            for j in range(i + 1, len(anchors)):
                pairs.append(_cosine(anchors[i], anchors[j]))
        baseline = sum(pairs) / len(pairs)
    return anchors, baseline, filenames


def score_train_job_likeness(
    db_path: Path,
    job: dict[str, Any],
) -> dict[str, Any]:
    """Compute AdaFace likeness per milestone step for a character training job."""
    scorer = _get_scorer(db_path)
    if str(job.get("mode") or "character") == "style":
        return {
            "enabled": False,
            "model": scorer.model_id,
            "dataset_baseline": None,
            "anchor_count": 0,
            "best_step": None,
            "steps": {},
        }

    dataset_id = str(job.get("dataset_id") or "")
    anchors, baseline, _ = get_dataset_anchors(db_path, dataset_id) if dataset_id else ([], None, [])
    if not anchors:
        return {
            "enabled": False,
            "model": scorer.model_id,
            "dataset_baseline": None,
            "anchor_count": 0,
            "best_step": None,
            "steps": {},
        }

    job_id = str(job["id"])
    samples_dir = db_path.parent / "train" / job_id / "samples"
    steps_out: dict[str, Any] = {}
    best_step: int | None = None
    best_score = -1.0

    for grp in job.get("samples") or []:
        step = int(grp.get("step") or 0)
        per_image: list[dict[str, Any]] = []
        valid_scores: list[float] = []
        for im in grp.get("images") or []:
            fname = str(im.get("filename") or "")
            pidx = int(im.get("prompt_idx") or 0)
            if not fname:
                continue
            fpath = samples_dir / fname
            if not fpath.exists():
                continue
            emb, _ = get_or_compute_embedding(db_path, fpath, f"tr:{job_id}:{fname}")
            if emb is not None:
                s = sum(_cosine(emb, a) for a in anchors) / len(anchors)
                valid_scores.append(s)
                per_image.append({"filename": fname, "prompt_idx": pidx, "score": round(s, 4)})
            else:
                per_image.append({"filename": fname, "prompt_idx": pidx, "score": None})

        avg_score = (sum(valid_scores) / len(valid_scores)) if valid_scores else None
        steps_out[str(step)] = {
            "score": round(avg_score, 4) if avg_score is not None else None,
            "per_image": per_image,
        }
        if step > 0 and avg_score is not None and avg_score > best_score:
            best_score = avg_score
            best_step = step

    return {
        "enabled": True,
        "model": scorer.model_id,
        "dataset_baseline": round(baseline, 4) if baseline is not None else None,
        "anchor_count": len(anchors),
        "best_step": best_step,
        "steps": steps_out,
    }


_MULTI_FACE_CACHE: dict[tuple[str, int], list[np.ndarray]] = {}
_MULTI_FACE_LOCK = threading.Lock()


def _get_all_face_embeddings(
    db_path: Path,
    image_path: Path,
    *,
    max_faces: int = 6,
) -> list[np.ndarray]:
    """Detect all faces sorted left-to-right and return cached mirror-averaged AdaFace embeddings."""
    if not image_path.exists() or not image_path.is_file():
        return []
    key = (str(image_path.resolve()), image_path.stat().st_mtime_ns)
    with _MULTI_FACE_LOCK:
        cached = _MULTI_FACE_CACHE.get(key)
        if cached is not None:
            return cached

    scorer = _get_scorer(db_path)
    scorer._ensure_loaded()
    order = _EMBED_CHANNEL_ORDER.lower()
    with Image.open(image_path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = rgb.shape[:2]
    raw = scorer._detect_all_raw(rgb)
    raw_filtered = [
        (
            np.array(
                [
                    max(0.0, min(w, float(b[0]))),
                    max(0.0, min(h, float(b[1]))),
                    max(0.0, min(w, float(b[2]))),
                    max(0.0, min(h, float(b[3]))),
                ],
                dtype=np.float64,
            ),
            kps,
        )
        for b, kps, _s in raw
        if min(float(b[2] - b[0]), float(b[3] - b[1])) >= 24.0
    ]
    raw_filtered.sort(key=lambda item: (item[0][0] + item[0][2]) * 0.5)
    raw_filtered = raw_filtered[: max(1, int(max_faces))]

    embs: list[np.ndarray] = []
    for _bbox, kps in raw_filtered:
        aligned = _align_face_112(rgb, kps)
        v1 = scorer._embed_crop(aligned, order)
        v2 = scorer._embed_crop(np.ascontiguousarray(aligned[:, ::-1, :]), order)
        embs.append(_l2_normalize(v1 + v2))

    with _MULTI_FACE_LOCK:
        if len(_MULTI_FACE_CACHE) >= 256:
            _MULTI_FACE_CACHE.clear()
        _MULTI_FACE_CACHE[key] = embs
    return embs


def _resolve_studio_image_datasets_with_lora(
    studio_img: dict[str, Any],
    train_jobs: list[dict[str, Any]],
) -> list[tuple[str, str, int | None]]:
    """Resolve all unique originating character datasets and matched LoRA ids for a Studio image."""
    loras = studio_img.get("loras") or []
    if not loras:
        return []
    out: list[tuple[str, str, int | None]] = []
    seen: set[str] = set()
    for lora in loras:
        if not isinstance(lora, dict):
            continue
        lora_id = lora.get("id")
        lora_id_int = int(lora_id) if lora_id is not None else None
        lora_fname = str(lora.get("filename") or "").strip().lower()
        lora_name = str(lora.get("name") or "").strip().lower()
        for j in train_jobs:
            if str(j.get("mode") or "character") == "style":
                continue
            ds_id = str(j.get("dataset_id") or "").strip()
            if not ds_id:
                continue
            ds_name = str(j.get("dataset_name") or ds_id)
            run_name = str(j.get("lora_name") or "").strip().lower()
            saved_id = j.get("saved_lora_id")
            matched = False
            if lora_id is not None and saved_id is not None and int(lora_id) == int(saved_id):
                matched = True
            elif run_name and (
                lora_fname.startswith(f"{run_name}_")
                or lora_fname.startswith(f"{run_name}-")
                or lora_fname == f"{run_name}.safetensors"
                or lora_name.startswith(f"{run_name} (")
                or lora_name == run_name
            ):
                matched = True
            if matched:
                if ds_id not in seen:
                    seen.add(ds_id)
                    out.append((ds_id, ds_name, lora_id_int))
                break
    return out


def resolve_studio_image_datasets(
    studio_img: dict[str, Any],
    train_jobs: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Resolve all unique originating character datasets for a generated Studio image via its LoRAs."""
    return [(ds_id, ds_name) for ds_id, ds_name, _lora_id in _resolve_studio_image_datasets_with_lora(studio_img, train_jobs)]


def resolve_studio_image_dataset(
    studio_img: dict[str, Any],
    train_jobs: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """Resolve the originating character dataset for a generated Studio image via its LoRAs."""
    resolved = resolve_studio_image_datasets(studio_img, train_jobs)
    return resolved[0] if resolved else None


def score_studio_images_likeness(
    db_path: Path,
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute AdaFace likeness for Studio images created with one or more character LoRAs."""
    import itertools

    scorer = _get_scorer(db_path)
    train_jobs = list_train_jobs(db_path, limit=100)
    anchor_cache: dict[str, tuple[list[np.ndarray], float | None]] = {}
    img_dir = db_path.parent / "studio" / "images"
    scores_out: dict[str, Any] = {}

    def _get_cached_anchors(ds_id: str) -> tuple[list[np.ndarray], float | None]:
        if ds_id not in anchor_cache:
            embs, base, _ = get_dataset_anchors(db_path, ds_id)
            anchor_cache[ds_id] = (embs, base)
        return anchor_cache[ds_id]

    for im in images:
        resolved_list = _resolve_studio_image_datasets_with_lora(im, train_jobs)
        if not resolved_list:
            continue
        fname = str(im.get("filename") or "")
        fpath = img_dir / fname
        if not fpath.exists():
            continue

        slot_entries: list[tuple[str, str, int | None, list[np.ndarray], float | None]] = []
        for ds_id, ds_name, lora_id in resolved_list:
            anchors, baseline = _get_cached_anchors(ds_id)
            if anchors:
                slot_entries.append((ds_id, ds_name, lora_id, anchors, baseline))
        if not slot_entries:
            continue

        if len(slot_entries) == 1:
            ds_id, ds_name, lora_id, anchors, baseline = slot_entries[0]
            emb, _ = get_or_compute_embedding(db_path, fpath, f"st:{im['id']}:{fname}")
            if emb is None:
                continue
            s = sum(_cosine(emb, a) for a in anchors) / len(anchors)
            scores_out[str(im["id"])] = {
                "score": round(s, 4),
                "baseline": round(baseline, 4) if baseline is not None else None,
                "dataset_name": ds_name,
                "lora_id": lora_id,
            }
            continue

        face_embs = _get_all_face_embeddings(db_path, fpath)
        if not face_embs:
            continue

        n_slots = len(slot_entries)
        n_faces = len(face_embs)
        sim_matrix: list[list[float]] = [
            [
                sum(_cosine(face_embs[f_idx], a) for a in slot_entries[s_idx][3]) / len(slot_entries[s_idx][3])
                for f_idx in range(n_faces)
            ]
            for s_idx in range(n_slots)
        ]

        assign: dict[int, int] = {}
        if n_slots <= n_faces and n_slots <= 4 and n_faces <= 6:
            best_perm: tuple[int, ...] | None = None
            best_tot = -1.0
            for perm in itertools.permutations(range(n_faces), n_slots):
                tot = sum(sim_matrix[s_idx][perm[s_idx]] for s_idx in range(n_slots))
                if tot > best_tot:
                    best_tot = tot
                    best_perm = perm
            if best_perm is not None:
                for s_idx, f_idx in enumerate(best_perm):
                    assign[s_idx] = f_idx
        else:
            pairs = sorted(
                ((sim_matrix[s_idx][f_idx], s_idx, f_idx) for s_idx in range(n_slots) for f_idx in range(n_faces)),
                reverse=True,
            )
            used_s: set[int] = set()
            used_f: set[int] = set()
            for _val, s_idx, f_idx in pairs:
                if s_idx in used_s or f_idx in used_f:
                    continue
                assign[s_idx] = f_idx
                used_s.add(s_idx)
                used_f.add(f_idx)

        characters: list[dict[str, Any]] = []
        for s_idx, (ds_id, ds_name, lora_id, _anchors, baseline) in enumerate(slot_entries):
            if s_idx not in assign:
                continue
            f_idx = assign[s_idx]
            characters.append(
                {
                    "dataset_id": ds_id,
                    "dataset_name": ds_name,
                    "lora_id": lora_id,
                    "score": round(sim_matrix[s_idx][f_idx], 4),
                    "baseline": round(baseline, 4) if baseline is not None else None,
                    "face_index": f_idx,
                }
            )
        if not characters:
            continue

        avg_score = sum(c["score"] for c in characters) / len(characters)
        valid_bases = [c["baseline"] for c in characters if c["baseline"] is not None]
        avg_base = (sum(valid_bases) / len(valid_bases)) if valid_bases else None
        scores_out[str(im["id"])] = {
            "score": round(avg_score, 4),
            "baseline": round(avg_base, 4) if avg_base is not None else None,
            "dataset_name": " + ".join(c["dataset_name"] for c in characters),
            "characters": characters,
        }

    return {
        "model": scorer.model_id,
        "scores": scores_out,
    }
