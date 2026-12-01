"""
Build the crop dataset used to train the CNN+TCN cooking model.

Inputs: top/angled videos (1080x1080, 30 fps), annotations.csv with the
frames of the cooking events, and the YOLO-seg model (best.pt) from
1_train_segmentation.py. Produces a crops/ folder (one JPEG per sampled frame,
cropped around the pancake) and sample_index_with_crops.csv with the crop
paths and the training targets.

Usage:
    python 2_build_crop_dataset.py --help
    python 2_build_crop_dataset.py --top-dir dataset/top --angled-dir dataset/angled \
        --annotations annotations.csv --yolo-model output/segmentation/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import (
    assign_splits,
    atomic_write_csv,
    parse_clip_indices,
    pick_device,
)

cv2.setNumThreads(0)

# Base configuration (tuned hyperparameters)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

CONFIG = {
    "segmentation": {
        "conf": 0.25, "iou": 0.50, "imgsz": 768, "crop_size": 256,
        "crop_margin": 0.10, "detect_stride_frames": 90, "jpeg_quality": 92,
        "fallback_to_previous_box": True, "fallback_to_center_crop": True,
        "max_missing_mask_ratio": 0.40,
    },
    "sampling": {
        "num_frames_per_clip": 12, "history_sec": 12.0, "anchor_stride_sec": 2.0,
        "dense_last_seconds": 12.0, "dense_anchor_stride_sec": 1.0,
        "transition_anchor_stride_sec": 0.5, "max_transition_samples_per_video": 12,
        "min_segment_duration_sec": 5.0, "max_samples_per_video_side": 60,
    },
    "targets": {"ready_window_sec": 8.0},
    "splits": {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42},
}

REQUIRED_EVENT_COLUMNS = [
    "cook_start_frame", "flip_action_start_frame",
    "flip_action_end_frame", "pickup_action_start_frame",
]

# Two video naming conventions are accepted: the "cooking" one (top_NN.ext) and
# the "segmentation" one (pancakeNN_view.ext), so this script also works on
# video folders produced by the earlier recording pipeline.
VIDEO_RE_COOK = re.compile(r"^(top|angled)_(\d{1,3})\.(mp4|mov|avi|mkv|webm|m4v)$", re.I)
VIDEO_RE_SEG = re.compile(r"^pancake(\d+)_(top|angled)\.(mp4|mov|avi|mkv)$", re.I)

# Typed converters to read annotations.csv without failing on empty cells
class _Coerce:

    @staticmethod
    def int(v, default=None):
        try:
            if v == "":
                return default
            return int(float(v))
        except Exception:
            return default

    @staticmethod
    def float(v, default=float("nan")):
        try:
            x = float(v)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    @staticmethod
    def quality(v):
        value = str(v or "good").strip().lower()
        return value if value in {"bad", "good", "excellent"} else "good"

# Video I/O
def parse_video_name(name: str) -> tuple[str, int] | None:
    """Return (view, pancake_id) for a recognized video file name, else None."""
    n = Path(name).name
    m = VIDEO_RE_COOK.match(n)
    if m:
        return m.group(1).lower(), int(m.group(2))
    m = VIDEO_RE_SEG.match(n)
    if m:
        return m.group(2).lower(), int(m.group(1))
    return None

def probe_video(path: Path) -> dict:
    """Read fps, frame count and resolution of a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"ok": False, "fps": 0.0, "n_frames": 0, "w": 0, "h": 0}
    out = {
        "ok": True,
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    cap.release()
    return out

def read_frames(path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Read the requested frames; nearby frames are reached with sequential grabs instead of seeks."""
    if not frame_indices:
        return {}
    wanted = sorted(set(int(i) for i in frame_indices))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {}
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: dict[int, np.ndarray] = {}
    last = -10
    for raw_idx in wanted:
        # clamp to avoid out-of-range requests (happens with rounded fps values)
        idx = max(0, min(max(0, n_frames - 1), raw_idx))
        if last >= 0 and 0 <= idx - last <= 30:
            # nearby frames: grab + read is cheaper than a full seek
            for _ in range(idx - last - 1):
                cap.grab()
            ok, frame = cap.read()
        else:
            # distant frames: an explicit seek is the better option
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
        if ok and frame is not None:
            out[raw_idx] = frame
            last = idx
    cap.release()
    return out

def sample_clip_indices(anchor_frame: int, n_frames: int, history_sec: float,
                        fps: float, segment_start: int) -> list[int]:
    """Clip frame indices, spread backwards from the anchor (never future frames)."""
    if fps <= 0:
        fps = 30.0
    if n_frames <= 1:
        return [max(segment_start, anchor_frame)]
    history_frames = int(round(history_sec * fps))
    start = anchor_frame - history_frames + 1
    raw = np.linspace(start, anchor_frame, n_frames)
    return [min(anchor_frame, max(segment_start, int(round(x)))) for x in raw]

def scan_videos(top_dir: Path, angled_dir: Path) -> pd.DataFrame:
    """Build the video manifest: one row per pancake with top/angled paths and properties."""
    videos: dict[int, dict[str, Path]] = {}
    for folder in (top_dir, angled_dir):
        if not folder.exists():
            continue
        for path in folder.glob("*.*"):
            parsed = parse_video_name(path.name)
            if not parsed:
                continue
            view, pid = parsed
            videos.setdefault(pid, {})[view] = path
    rows = []
    for pid in sorted(videos):
        item = videos[pid]
        row = {"pancake_id": pid}
        ok_pair = True
        for view in ("top", "angled"):
            path = item.get(view)
            if path is None:
                ok_pair = False
                row[f"{view}_path"] = ""
                continue
            info = probe_video(path)
            row[f"{view}_path"] = str(path.resolve())
            row[f"{view}_fps"] = info["fps"]
            row[f"{view}_frame_count"] = info["n_frames"]
            row[f"{view}_width"] = info["w"]
            row[f"{view}_height"] = info["h"]
            row[f"{view}_ok"] = int(info["ok"])
            ok_pair = ok_pair and bool(info["ok"])
        row["paired"] = int(("top" in item) and ("angled" in item) and ok_pair)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df

def normalize_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Take the external annotations CSV and collapse the top/angled rows into one row per pancake."""
    aliases = {
        "id": "pancake_id", "pancake": "pancake_id", "view": "camera_view",
        "flip_start_frame": "flip_action_start_frame",
        "flip_end_frame": "flip_action_end_frame",
        "done_frame": "pickup_action_start_frame",
        "pickup_frame": "pickup_action_start_frame",
    }
    df = df.rename(columns={c: aliases.get(str(c).strip(), c) for c in df.columns})
    if "pancake_id" not in df.columns:
        raise ValueError("annotations is missing the pancake_id column")
    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"annotations is missing columns: {missing}")
    for col, default in (("usable", 1), ("quality", "good"), ("notes", ""), ("cooking_state", "")):
        if col not in df.columns:
            df[col] = default

    df["pancake_id"] = pd.to_numeric(df["pancake_id"], errors="coerce")
    df = df.dropna(subset=["pancake_id"]).copy()
    df["pancake_id"] = df["pancake_id"].astype(int)
    for col in REQUIRED_EVENT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    complete = df.dropna(subset=REQUIRED_EVENT_COLUMNS).copy()
    if complete.empty:
        return complete

    rows = []
    for pid, group in complete.groupby("pancake_id", sort=True):
        group = group.copy()
        if "camera_view" in group.columns:
            view = group["camera_view"].astype(str).str.strip().str.lower()
            # prefer the "top" row when both views are present: if the event frames
            # disagree between top and angled, top wins (it is usually more precise)
            priority = view.map({"top": 0, "angled": 1}).fillna(2)
            group = group.assign(_vp=priority).sort_values("_vp", kind="stable")
        first = group.iloc[0]
        row = {"pancake_id": int(pid)}
        for col in REQUIRED_EVENT_COLUMNS:
            row[col] = int(round(float(first[col])))
        row["usable"] = first.get("usable", 1)
        row["quality"] = first.get("quality", "good") or "good"
        row["cooking_state"] = first.get("cooking_state", "")
        row["notes"] = first.get("notes", "")
        rows.append(row)
    return pd.DataFrame(rows)

def _anchors(seg_start, seg_end, event_frame, fps, s) -> list[int]:
    """Anchor frames spaced by `anchor_stride_sec`, denser close to the event."""
    stride = max(1, int(round(float(s["anchor_stride_sec"]) * fps)))
    dense_stride = max(1, int(round(float(s["dense_anchor_stride_sec"]) * fps)))
    dense_from = event_frame - int(round(float(s["dense_last_seconds"]) * fps))
    out = []
    for frame in range(seg_start, seg_end):
        # more samples close to the event (e.g. the flip) to cover the critical phase
        step = dense_stride if frame >= dense_from else stride
        if (frame - seg_start) % step == 0:
            out.append(frame)
    # if there are too many anchors, subsample them uniformly over the segment
    max_samples = s.get("max_samples_per_video_side")
    if max_samples and len(out) > int(max_samples):
        idx = np.linspace(0, len(out) - 1, int(max_samples)).astype(int)
        out = [out[i] for i in idx]
    return sorted(set(out))

def _transition_anchors(seg_start, seg_end, fps, s) -> list[int]:
    """Anchors in the transition phase (inside the flip action), more sparsely spaced."""
    stride = max(1, int(round(float(s.get("transition_anchor_stride_sec", 0.5)) * fps)))
    out = list(range(seg_start, seg_end, stride))
    if seg_end > seg_start:
        out.append(seg_end - 1)
    max_samples = s.get("max_transition_samples_per_video")
    if max_samples and len(out) > int(max_samples):
        idx = np.linspace(0, len(out) - 1, int(max_samples)).astype(int)
        out = [out[i] for i in idx]
    return sorted(set(out))

def build_samples_for_pancake(manifest: dict, ann: dict, cfg: dict, split: str) -> list[dict]:
    """Build the temporal samples (pre_flip, post_flip, transition) for one pancake and both views."""
    s = cfg["sampling"]
    targets = cfg["targets"]
    pid = int(_Coerce.int(ann.get("pancake_id"), _Coerce.int(manifest.get("pancake_id"), 0)) or 0)
    if str(ann.get("usable", "1")).strip().lower() in {"0", "false", "no", "n"}:
        return []
    cook = _Coerce.int(ann.get("cook_start_frame"))
    flip_start = _Coerce.int(ann.get("flip_action_start_frame"))
    flip_end = _Coerce.int(ann.get("flip_action_end_frame"))
    pickup = _Coerce.int(ann.get("pickup_action_start_frame"))
    if None in {cook, flip_start, flip_end, pickup}:
        return []
    if not (cook < flip_start < flip_end < pickup):
        return []

    rows: list[dict] = []
    ready_window = float(targets["ready_window_sec"])
    t_frames = int(s["num_frames_per_clip"])
    hist_sec = float(s["history_sec"])
    min_seg_sec = float(s["min_segment_duration_sec"])
    quality = _Coerce.quality(ann.get("quality"))
    cooking_state = str(ann.get("cooking_state", ""))
    notes = str(ann.get("notes", ""))

    for view in ("top", "angled"):
        path = str(manifest.get(f"{view}_path", ""))
        if not path:
            continue
        fps = _Coerce.float(manifest.get(f"{view}_fps"), 30.0)
        n_frames = int(_Coerce.int(manifest.get(f"{view}_frame_count"), 0) or 0)
        for side_label, side_name, seg_start, seg_end, event_frame in (
            (0, "pre_flip", cook, flip_start, flip_start),
            (1, "post_flip", flip_end, pickup, pickup),
        ):
            if (seg_end - seg_start) / max(1.0, fps) < min_seg_sec:
                continue
            for anchor in _anchors(seg_start, min(seg_end, n_frames), event_frame, fps, s):
                progress = (anchor - seg_start) / max(1, seg_end - seg_start)
                tte = max(0.0, (event_frame - anchor) / max(1.0, fps))
                clip = sample_clip_indices(anchor, t_frames, hist_sec, fps, cook)
                rows.append({
                    "sample_id": f"p{pid:03d}_{view}_{anchor:06d}",
                    "pancake_id": pid, "camera_view": view, "source_video": path,
                    "fps": fps, "frame_count": n_frames,
                    "side_label": side_label, "side": side_name,
                    "segment_start_frame": seg_start, "segment_end_frame": seg_end,
                    "anchor_frame": anchor, "anchor_time_sec": anchor / max(1.0, fps),
                    "clip_frame_indices": clip,
                    "progress": float(max(0.0, min(1.0, progress))),
                    "valid_progress_mask": 1.0,
                    "time_to_flip_sec": tte if side_label == 0 else float("nan"),
                    "time_to_done_sec": tte if side_label == 1 else float("nan"),
                    "time_to_event_sec": tte,
                    "ready_label": int(tte <= ready_window),
                    "quality": quality, "cooking_state": cooking_state,
                    "notes": notes, "split": split,
                })
        trans_end = min(flip_end, n_frames)
        if trans_end > flip_start:
            for anchor in _transition_anchors(flip_start, trans_end, fps, s):
                clip = sample_clip_indices(anchor, t_frames, hist_sec, fps, cook)
                # transition = the phase in which the pancake is being flipped: progress and
                # ready are not meaningful, so they are masked (valid_progress_mask=0) and
                # ignored by the loss
                rows.append({
                    "sample_id": f"p{pid:03d}_{view}_{anchor:06d}_transition",
                    "pancake_id": pid, "camera_view": view, "source_video": path,
                    "fps": fps, "frame_count": n_frames,
                    "side_label": 2, "side": "transition",
                    "segment_start_frame": flip_start, "segment_end_frame": flip_end,
                    "anchor_frame": anchor, "anchor_time_sec": anchor / max(1.0, fps),
                    "clip_frame_indices": clip,
                    "progress": 0.0, "valid_progress_mask": 0.0,
                    "time_to_flip_sec": float("nan"), "time_to_done_sec": float("nan"),
                    "time_to_event_sec": float("nan"), "ready_label": 0,
                    "quality": quality, "cooking_state": cooking_state,
                    "notes": notes, "split": split,
                })
    return rows

# YOLO cropper with bounding-box caching and cascading fallbacks
class SegmentationCropper:
    """Keeps the last valid bounding box and reuses it for `detect_stride_frames`
    frames, so YOLO only runs occasionally (pancakes move very little). When
    detection fails it falls back in order: previous box -> center crop -> full frame."""

    def __init__(self, model_path: Path, cfg: dict, device):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit(2)
        if not Path(model_path).exists():
            sys.exit(2)
        self.model = YOLO(str(model_path))
        self.device = device
        if isinstance(self.device, int):
            self.model.to(f"cuda:{self.device}")
        self.conf = float(cfg["conf"])
        self.iou = float(cfg["iou"])
        self.imgsz = int(cfg["imgsz"])
        self.crop_size = int(cfg["crop_size"])
        self.margin = float(cfg["crop_margin"])
        # detect every N frames of the same video: in between, the cached box is reused
        self.detect_stride = max(1, int(cfg["detect_stride_frames"]))
        self.fallback_prev = bool(cfg["fallback_to_previous_box"])
        self.fallback_center = bool(cfg["fallback_to_center_crop"])
        self.last_bbox = None
        self.last_detect_frame = None

    def reset(self):
        """Call at the start of every video so the cached box does not leak across videos."""
        self.last_bbox = None
        self.last_detect_frame = None

    def _center_crop(self, frame):
        """Last-resort fallback: take the central square and resize it."""
        h, w = frame.shape[:2]
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        return cv2.resize(frame[y1:y1 + side, x1:x1 + side], (self.crop_size, self.crop_size))

    def _square_crop(self, frame, bbox):
        """Square crop centered on the box, with a relative margin so the pancake is not cut off."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1.0 + self.margin)
        sx1, sy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        sx2, sy2 = int(round(cx + side / 2)), int(round(cy + side / 2))
        # if the box is close to the border, just clamp (no black padding is added)
        px1, py1 = max(0, sx1), max(0, sy1)
        px2, py2 = min(w, sx2), min(h, sy2)
        crop = frame[py1:py2, px1:px2]
        if crop.size == 0:
            return self._center_crop(frame)
        return cv2.resize(crop, (self.crop_size, self.crop_size))

    def _best_bbox(self, result):
        """Pick the box with the highest area * conf score, flooring conf at 0.01
        so that large detections are not discarded just because of low confidence."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None, 0.0
        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        idx = int(np.argmax(areas * np.maximum(conf, 0.01)))
        return tuple(int(round(v)) for v in xyxy[idx]), float(conf[idx])

    def _should_detect(self, frame_index):
        """True if YOLO actually has to run on this frame."""
        if frame_index is None or self.last_bbox is None or self.last_detect_frame is None:
            return True
        return abs(int(frame_index) - int(self.last_detect_frame)) >= self.detect_stride

    def crop_pancake(self, frame_bgr, frame_index=None, force_detect=False):
        """Return (crop, info) where info["quality"] records how the crop was obtained."""
        bbox, conf = None, 0.0
        if force_detect or self._should_detect(frame_index):
            # actual detection: YOLO.predict
            results = self.model.predict(frame_bgr, conf=self.conf, iou=self.iou,
                                         imgsz=self.imgsz, verbose=False, device=self.device)
            bbox, conf = self._best_bbox(results[0]) if results else (None, 0.0)
            if frame_index is not None:
                self.last_detect_frame = int(frame_index)
        elif self.last_bbox is not None:
            # reuse the cached box: fast, no GPU work
            return self._square_crop(frame_bgr, self.last_bbox), {"quality": "locked_bbox"}
        quality = "ok"
        if bbox is None and self.fallback_prev and self.last_bbox is not None:
            bbox, quality = self.last_bbox, "fallback_previous"
        if bbox is not None:
            self.last_bbox = bbox
            return self._square_crop(frame_bgr, bbox), {"quality": quality}
        if self.fallback_center:
            return self._center_crop(frame_bgr), {"quality": "fallback_center"}
        return cv2.resize(frame_bgr, (self.crop_size, self.crop_size)), {"quality": "missing"}

# Crop extraction
def _plan_clips_for_video(group: pd.DataFrame, out_sub: Path, force: bool) -> tuple[list, list, set]:
    """Plan the cropping of a single video.

    Returns (clips, to_read, forced):
        clips:   list of (row_index, frame_indices) for every sample of the video
        to_read: frames to read and crop (frames already on disk are skipped)
        forced:  frames on which detection is forced (e.g. segment_start_frame)
    """
    clips = []
    needed = set()
    for ridx, row in group.iterrows():
        clip = [int(x) for x in parse_clip_indices(row["clip_frame_indices"])]
        clips.append((ridx, clip))
        needed.update(clip)
    forced = set(int(x) for x in pd.to_numeric(
        group.get("segment_start_frame", pd.Series([], dtype=float)),
        errors="coerce").dropna().tolist())
    # in force mode everything is re-read, otherwise frames already on disk are skipped
    to_read = sorted(needed if force else
                     [f for f in needed if not (out_sub / f"f{f:06d}.jpg").exists()])
    return clips, to_read, forced

def _write_crops_for_video(path: Path, to_read: list, forced: set,
                           cropper: SegmentationCropper, out_sub: Path,
                           jpeg_quality: int) -> dict:
    """Crop and save the `to_read` frames of a single video; return a dict
    {frame_index: quality_string}. If `to_read` is empty, return {} immediately."""
    qualities: dict = {}
    if not to_read:
        return qualities
    cropper.reset()
    frames = read_frames(path, to_read)
    for f in to_read:
        frame = frames.get(f)
        if frame is None:
            continue
        crop, info = cropper.crop_pancake(frame, frame_index=f, force_detect=f in forced)
        cv2.imwrite(str(out_sub / f"f{f:06d}.jpg"), crop,
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        qualities[f] = info["quality"]
    return qualities

def _assemble_row_outputs(clips: list, out_sub: Path, out_dir: Path,
                          qualities: dict, max_missing: float) -> list:
    """For every sample, collect crop paths, quality flags and the missing ratio.

    Returns a list of tuples (ridx, paths_json, flags_json, miss_ratio, sample_quality).
    Missing frames are replaced by the last good crop (so every clip has the same
    length) but flagged as "missing" when computing sample_quality.
    """
    out = []
    for ridx, clip in clips:
        paths, flags = [], []
        for f in clip:
            p = out_sub / f"f{f:06d}.jpg"
            if p.exists():
                rel = p.relative_to(out_dir).as_posix()
                paths.append(rel)
                flags.append(qualities.get(f, "ok"))
            else:
                paths.append(paths[-1] if paths else "")
                flags.append("missing")
        bad = sum(1 for fl in flags if fl == "missing" or str(fl).startswith("fallback"))
        ratio = bad / max(1, len(flags))
        out.append((
            ridx,
            json.dumps(paths, separators=(",", ":")),
            json.dumps(flags, separators=(",", ":")),
            round(ratio, 4),
            "low" if ratio > max_missing else "ok",
        ))
    return out

def extract_crops(df: pd.DataFrame, cropper: SegmentationCropper, crops_dir: Path,
                  out_dir: Path, cfg: dict, force: bool) -> pd.DataFrame:
    """For every source video: plan, crop, and add 4 extra columns to the DataFrame."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    jpeg_quality = int(cfg["segmentation"]["jpeg_quality"])
    max_missing = float(cfg["segmentation"]["max_missing_mask_ratio"])
    n = len(df)
    crop_paths = [""] * n
    flags_out = [""] * n
    miss_ratio = [0.0] * n
    sample_quality = ["ok"] * n

    for video_path, group in tqdm(list(df.groupby("source_video", sort=False)), desc="videos"):
        path = Path(video_path)
        first = group.iloc[0]
        view = str(first["camera_view"])
        pid = int(first["pancake_id"])
        out_sub = crops_dir / f"p{pid:03d}_{view}"
        out_sub.mkdir(parents=True, exist_ok=True)

        clips, to_read, forced = _plan_clips_for_video(group, out_sub, force)
        qualities = _write_crops_for_video(path, to_read, forced, cropper,
                                           out_sub, jpeg_quality)
        for ridx, paths_str, flags_str, miss, sq in _assemble_row_outputs(
                clips, out_sub, out_dir, qualities, max_missing):
            crop_paths[ridx] = paths_str
            flags_out[ridx] = flags_str
            miss_ratio[ridx] = miss
            sample_quality[ridx] = sq

    df = df.copy()
    df["crop_paths"] = crop_paths
    df["crop_quality_flags"] = flags_out
    df["missing_mask_ratio"] = miss_ratio
    df["sample_quality"] = sample_quality
    return df

def main():
    parser = argparse.ArgumentParser(description="Build the crop dataset for the CNN+TCN cooking model")
    parser.add_argument("--top-dir", default=str(PROJECT_ROOT / "dataset" / "top"))
    parser.add_argument("--angled-dir", default=str(PROJECT_ROOT / "dataset" / "angled"))
    parser.add_argument("--annotations", default=str(PROJECT_ROOT / "annotations.csv"))
    parser.add_argument("--yolo-model", default=str(SCRIPT_DIR / "output" / "segmentation" / "best.pt"))
    parser.add_argument("--out", default=str(SCRIPT_DIR / "output" / "dataset"),
                        help="Output folder (crops/ + sample_index_with_crops.csv)")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | <gpu index>")
    parser.add_argument("--force", action="store_true", help="Regenerate all crops")
    parser.add_argument("--seed", type=int, default=CONFIG["splits"]["seed"])
    args = parser.parse_args()

    out_dir = Path(args.out)
    CONFIG["splits"]["seed"] = int(args.seed)

    # 1) scan videos -> manifest
    manifest = scan_videos(Path(args.top_dir), Path(args.angled_dir))
    if manifest.empty:
        sys.exit(2)
    atomic_write_csv(manifest, out_dir / "video_manifest.csv")

    # 2) annotations + split
    ann_path = Path(args.annotations)
    if not ann_path.exists():
        sys.exit(2)
    annotations = pd.read_csv(ann_path, keep_default_na=False)
    complete = normalize_annotations(annotations)
    if complete.empty:
        sys.exit(2)
    split_map = assign_splits(complete["pancake_id"].astype(int).tolist(), CONFIG)
    manifest_map = {int(r["pancake_id"]): dict(r) for _, r in manifest.iterrows()}

    # 3) temporal samples (pre/post flip + transition)
    rows = []
    for _, ann in complete.iterrows():
        pid = int(ann["pancake_id"])
        if pid not in manifest_map:
            continue
        rows.extend(build_samples_for_pancake(manifest_map[pid], dict(ann), CONFIG, split_map[pid]))
    if not rows:
        sys.exit(2)
    samples = pd.DataFrame(rows)
    samples["clip_frame_indices"] = samples["clip_frame_indices"].apply(
        lambda v: json.dumps(v, separators=(",", ":")))
    atomic_write_csv(samples, out_dir / "sample_index.csv")

    # 4) crop extraction with YOLO
    device = pick_device(args.device)
    cropper = SegmentationCropper(Path(args.yolo_model), CONFIG["segmentation"], device)
    with_crops = extract_crops(samples, cropper, out_dir / "crops", out_dir, CONFIG, args.force)
    atomic_write_csv(with_crops, out_dir / "sample_index_with_crops.csv")

    summary = []
    for split in ("train", "val", "test"):
        sub = with_crops[with_crops["split"] == split]
        summary.append({
            "split": split, "n_samples": len(sub),
            "n_pancake_ids": sub["pancake_id"].nunique(),
            "n_top": int((sub["camera_view"] == "top").sum()),
            "n_angled": int((sub["camera_view"] == "angled").sum()),
            "pct_ready": float(sub["ready_label"].mean()) if len(sub) else 0.0,
            "pct_low_quality": float((sub["sample_quality"] == "low").mean()) if len(sub) else 0.0,
        })
    atomic_write_csv(pd.DataFrame(summary), out_dir / "split_summary.csv")

if __name__ == "__main__":
    main()
