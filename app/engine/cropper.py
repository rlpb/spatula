from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from paths import ROOT

local_yolo = ROOT / ".ultralytics"
local_yolo.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(local_yolo))

try:
    from ultralytics import YOLO
except Exception as exc:
    YOLO = None
    YOLO_IMPORT_ERROR = exc
else:
    YOLO_IMPORT_ERROR = None


def resolve_yolo_device(requested):
    value = str(requested if requested is not None else "auto").strip().lower()
    if value in {"", "auto", "cuda"}:
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                return 0
            if value in {"", "auto"}:
                return "cpu"
            raise RuntimeError("CUDA was requested for the YOLO crop, but CUDA is not available.")
        except Exception:
            raise
    if value == "cpu":
        return "cpu"
    try:
        idx = int(value)
    except ValueError:
        return requested
    try:
        import torch
        if torch.cuda.is_available() and idx < torch.cuda.device_count():
            return idx
        raise RuntimeError(
            f"CUDA device {idx} was requested for the YOLO crop, but it is not available "
            f"(available={torch.cuda.is_available()}, count={torch.cuda.device_count()})."
        )
    except Exception:
        raise


class SegmentationCropper:
    def __init__(self, model_path: Path, cfg: dict):
        if YOLO is None:
            raise RuntimeError(f"ultralytics is not available: {YOLO_IMPORT_ERROR}")
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Segmentation model missing: {model_path}")
        self.model = YOLO(str(model_path))
        self.cfg = cfg
        self.conf = float(cfg.get("conf", 0.25))
        self.iou = float(cfg.get("iou", 0.5))
        self.imgsz = int(cfg.get("imgsz", 1024))
        self.crop_size = int(cfg.get("crop_size", 256))
        self.margin = float(cfg.get("crop_margin", 0.1))
        self.device = resolve_yolo_device(cfg.get("device", "auto"))
        if isinstance(self.device, int):
            self.model.to(f"cuda:{self.device}")
        self.detect_stride = max(1, int(cfg.get("detect_stride_frames", 1)))
        self.fallback_prev = bool(cfg.get("fallback_to_previous_box", True))
        self.fallback_center = bool(cfg.get("fallback_to_center_crop", True))
        self.last_bbox = None
        self.last_detect_frame = None

    def reset(self):
        self.last_bbox = None
        self.last_detect_frame = None

    def model_device(self) -> str:
        try:
            return str(next(self.model.model.parameters()).device)
        except Exception:
            return "unknown"

    def _center_crop(self, frame):
        h, w = frame.shape[:2]
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = frame[y1:y1 + side, x1:x1 + side]
        return cv2.resize(crop, (self.crop_size, self.crop_size))

    def _square_crop(self, frame, bbox):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1.0 + self.margin)
        sx1 = int(round(cx - side / 2))
        sy1 = int(round(cy - side / 2))
        sx2 = int(round(cx + side / 2))
        sy2 = int(round(cy + side / 2))
        px1 = max(0, sx1)
        py1 = max(0, sy1)
        px2 = min(w, sx2)
        py2 = min(h, sy2)
        crop = frame[py1:py2, px1:px2]
        if crop.size == 0:
            return self._center_crop(frame)
        return cv2.resize(crop, (self.crop_size, self.crop_size))

    def _best_bbox(self, result):
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None, 0.0
        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        idx = int(np.argmax(areas * np.maximum(conf, 0.01)))
        return tuple(int(round(v)) for v in xyxy[idx]), float(conf[idx])

    def _should_detect(self, frame_index):
        if frame_index is None:
            return True
        if self.last_bbox is None or self.last_detect_frame is None:
            return True
        return abs(int(frame_index) - int(self.last_detect_frame)) >= self.detect_stride

    def crop_pancake(self, frame_bgr, frame_index=None, force_detect: bool = False):
        bbox = None
        conf = 0.0
        if force_detect or self._should_detect(frame_index):
            results = self.model.predict(frame_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False, device=self.device)
            bbox, conf = self._best_bbox(results[0]) if results else (None, 0.0)
            if frame_index is not None:
                self.last_detect_frame = int(frame_index)
        elif self.last_bbox is not None:
            return self._square_crop(frame_bgr, self.last_bbox), {"bbox": self.last_bbox, "conf": 0.0, "quality": "locked_bbox", "used_fallback": False}
        used_fallback = False
        quality = "ok"
        if bbox is None and self.fallback_prev and self.last_bbox is not None:
            bbox = self.last_bbox
            used_fallback = True
            quality = "fallback_previous"
        if bbox is not None:
            self.last_bbox = bbox
            return self._square_crop(frame_bgr, bbox), {"bbox": bbox, "conf": conf, "quality": quality, "used_fallback": used_fallback}
        if self.fallback_center:
            return self._center_crop(frame_bgr), {"bbox": None, "conf": 0.0, "quality": "fallback_center", "used_fallback": True}
        return cv2.resize(frame_bgr, (self.crop_size, self.crop_size)), {"bbox": None, "conf": 0.0, "quality": "missing", "used_fallback": True}
