"""
PyTorch datasets and collate functions for CNN+TCN training.

Classes: `_BaseClipDataset` (shared logic), `FeatureClipDataset` (reads from
the feature cache, fast training) and `RawClipDataset` (real crops, honest
evaluation). Sample weights balance quality, targets and camera view.
`paired=True` on FeatureClipDataset builds a top<->angled partner index used by
the consistency loss.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils import parse_clip_indices

from cooking.transforms import to_model_input

CAMERA_VIEW_TO_ID = {"top": 0, "angled": 1}


def camera_view_to_id(value) -> int:
    return int(CAMERA_VIEW_TO_ID.get(str(value or "").strip().lower(), 0))


class _BaseClipDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: dict, train: bool):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.t_frames = int(cfg["sampling"]["num_frames_per_clip"])
        self.input_size = int(cfg["training"]["input_size"])
        self.time_mode = str(cfg["targets"].get("time_regression_mode", "log1p_seconds"))
        self.weights = self._compute_weights(cfg.get("quality", {}))

    def __len__(self):
        return len(self.df)

    def get_sample_weights(self) -> np.ndarray:
        return self.weights

    def _compute_weights(self, q: dict) -> np.ndarray:
        """Per-sample weight: bad/good/excellent quality * ready boost * side/view balancing."""
        n = len(self.df)
        w = np.ones(n, dtype=np.float32)
        if n == 0 or not q.get("use_sample_weighting", True):
            return w
        qw = q.get("quality_weights", {})
        if "quality" in self.df.columns:
            for i, qq in enumerate(self.df["quality"].astype(str).str.lower()):
                w[i] *= float(qw.get(qq, 1.0))
        if q.get("target_balance_weighting", True):
            # no factor can exceed max_factor: prevents a rare sample from
            # dominating the sampling and hurting training
            max_factor = float(q.get("max_target_balance_weight", 6.0))
            if "ready_label" in self.df.columns:
                ready = pd.to_numeric(self.df["ready_label"], errors="coerce").fillna(0.0).to_numpy()
                pos = max(1.0, float((ready > 0.5).sum()))
                neg = float((ready <= 0.5).sum())
                # "auto" means boost = neg/pos, otherwise an explicit value
                raw = q.get("ready_positive_boost", "auto")
                boost = neg / pos if str(raw).lower() == "auto" else float(raw)
                w[ready > 0.5] *= float(np.clip(boost, 1.0, max_factor))
            for enabled, col in ((q.get("side_balance_weighting", True), "side_label"),
                                  (q.get("view_balance_weighting", True), "camera_view")):
                if enabled and col in self.df.columns:
                    # factor = N / (k * class_count): inverse frequency, clamped
                    counts = self.df[col].astype(str).value_counts()
                    k = max(1, len(counts))
                    vals = self.df[col].astype(str)
                    factors = vals.map(lambda v: n / (k * max(1.0, float(counts.get(v, 1))))).astype(float)
                    w *= factors.clip(1.0 / max_factor, max_factor).to_numpy(dtype=np.float32)
        mean = float(w.mean())
        return (w / mean).astype(np.float32) if mean > 1e-6 else w

    def _time(self, sec: float) -> float:
        """Convert seconds to the training target (log1p) or leave them unchanged."""
        if not np.isfinite(sec):
            return float("nan")
        # log1p compresses the long tail (a pancake can be 60 s away from the
        # event, but most samples are within 10 s), making the loss more sensitive
        return float(np.log1p(max(0.0, sec))) if self.time_mode == "log1p_seconds" else float(sec)

    def _targets(self, row) -> dict:
        """Build the target dict for one sample, including all validity masks."""
        def f(v, d=float("nan")):
            try:
                x = float(v)
                return x if np.isfinite(x) else d
            except Exception:
                return d
        ttf, ttd = f(row.get("time_to_flip_sec")), f(row.get("time_to_done_sec"))
        return {
            "side_label": torch.tensor(int(float(row.get("side_label", 0))), dtype=torch.long),
            "camera_view_id": torch.tensor(camera_view_to_id(row.get("camera_view", "top")), dtype=torch.long),
            "progress": torch.tensor(float(row.get("progress", 0.0)), dtype=torch.float32),
            "time_to_flip": torch.tensor(self._time(ttf), dtype=torch.float32),
            "time_to_done": torch.tensor(self._time(ttd), dtype=torch.float32),
            "ready_label": torch.tensor(float(row.get("ready_label", 0.0)), dtype=torch.float32),
            "valid_progress_mask": torch.tensor(float(row.get("valid_progress_mask", 1.0)), dtype=torch.float32),
            # the valid_time_to_*_mask entries are 0 when the target is NaN (e.g.
            # transition samples or the other side): the masked loss ignores them
            "valid_time_to_flip_mask": torch.tensor(1.0 if np.isfinite(ttf) else 0.0, dtype=torch.float32),
            "valid_time_to_done_mask": torch.tensor(1.0 if np.isfinite(ttd) else 0.0, dtype=torch.float32),
        }

    def _meta(self, row) -> dict:
        return {"sample_id": str(row.get("sample_id", "")), "pancake_id": str(row.get("pancake_id", "")),
                "camera_view": str(row.get("camera_view", "")), "anchor_frame": int(float(row.get("anchor_frame", 0))),
                "source_video": str(row.get("source_video", ""))}

class FeatureClipDataset(_BaseClipDataset):
    """Reads precomputed backbone features. Train: random lighting profile +
    feature-space augmentation. Val: always profile 0 (clean)."""

    def __init__(self, df, cfg, train, feats, path_to_row, feat_dim, paired=False):
        super().__init__(df, cfg, train)
        self.feats = feats
        self.path_to_row = path_to_row
        self.feat_dim = feat_dim
        # n_profiles = number of lighting profiles in the cache (1 = clean only)
        self.n_profiles = int(feats.shape[1]) if feats.ndim == 3 else 1
        fa = cfg.get("feature_space_aug", {})
        self.aug_noise = float(fa.get("noise_std", 0.0)) if train else 0.0
        self.aug_time_mask = float(fa.get("time_mask_prob", 0.0)) if train else 0.0
        self.paired = bool(paired)
        self.partner = self._build_partner_index() if paired else None

    def _build_partner_index(self) -> np.ndarray:
        """For every top sample, find the angled sample with the same (pid, side, anchor), and vice versa."""
        n = len(self.df)
        partner = np.full(n, -1, dtype=np.int64)
        if n == 0:
            return partner
        pid = pd.to_numeric(self.df["pancake_id"], errors="coerce").fillna(-1).astype(int).to_numpy()
        side = pd.to_numeric(self.df["side_label"], errors="coerce").fillna(-1).astype(int).to_numpy()
        anchor = pd.to_numeric(self.df["anchor_frame"], errors="coerce").fillna(-1).astype(int).to_numpy()
        views = self.df["camera_view"].astype(str).str.lower().to_numpy()
        # buckets[(pid, side, anchor)][view] = row_idx
        buckets: dict = {}
        for i in range(n):
            buckets.setdefault((pid[i], side[i], anchor[i]), {})[views[i]] = i
        for slot in buckets.values():
            # only buckets that contain both views form a usable pair
            if "top" in slot and "angled" in slot:
                partner[slot["top"]] = slot["angled"]
                partner[slot["angled"]] = slot["top"]
        return partner

    def _load_clip(self, row) -> torch.Tensor:
        paths = parse_clip_indices(row.get("crop_paths", ""))
        if len(paths) < self.t_frames:
            # short clips: repeat the last crop instead of zero-padding, so the model
            # sees a "real" frame at the tail too (the TCN sees it repeated)
            paths = paths + [paths[-1] if paths else ""] * (self.t_frames - len(paths))
        # training picks a random lighting profile (for invariance); validation always uses the clean one
        prof = int(np.random.randint(self.n_profiles)) if (self.train and self.n_profiles > 1) else 0
        feat = np.zeros((self.t_frames, self.feat_dim), dtype=np.float32)
        for i, p in enumerate(paths[:self.t_frames]):
            r = self.path_to_row.get(str(p).replace("\\", "/"))
            if r is not None:
                feat[i] = self.feats[r, prof] if self.n_profiles > 1 else self.feats[r]
        out = torch.from_numpy(feat)
        if self.train:
            if self.aug_noise > 0:
                # Gaussian noise in feature space: cheap regularization
                out = out + torch.randn_like(out) * self.aug_noise
            if self.aug_time_mask > 0:
                # zero out random frames: the model must also predict from
                # partially masked clips (robustness to dropped frames)
                mask = torch.rand(self.t_frames) < self.aug_time_mask
                if bool(mask.any()) and not bool(mask.all()):
                    out[mask] = 0.0
        return out

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip = self._load_clip(row)
        targets = self._targets(row)
        meta = self._meta(row)
        if not self.paired:
            return clip, targets, meta
        # paired mode: also return the partner clip (top<->angled) for the consistency loss
        j = int(self.partner[idx])
        if j >= 0:
            clip_b = self._load_clip(self.df.iloc[j])
            has_partner = 1.0
        else:
            # sample without a partner: duplicate itself and mask it out (the
            # consistency loss is 0 for this element)
            clip_b = clip
            has_partner = 0.0
        return clip, clip_b, targets, torch.tensor(has_partner, dtype=torch.float32), meta

class RawClipDataset(_BaseClipDataset):
    """Loads the real crops and feeds them to the full model (no cache).
    Used for the final evaluation on the test split."""

    def __init__(self, df, cfg, dataset_dir: Path):
        super().__init__(df, cfg, train=False)
        self.dataset_dir = Path(dataset_dir)

    def _load_crop(self, rel: str) -> np.ndarray:
        # empty path or missing file -> black image, so the batch keeps the right shape
        if not rel:
            return np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        img = cv2.imread(str(self.dataset_dir / rel), cv2.IMREAD_COLOR)
        if img is None:
            return np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        return img

    def _load_clip(self, row) -> torch.Tensor:
        paths = parse_clip_indices(row.get("crop_paths", ""))
        if len(paths) < self.t_frames:
            # same logic as FeatureClipDataset: repeat the last crop instead of zero-padding
            paths = paths + [paths[-1] if paths else ""] * (self.t_frames - len(paths))
        frames = [to_model_input(self._load_crop(str(p).replace("\\", "/")), self.input_size)
                  for p in paths[:self.t_frames]]
        # (T, H, W, 3) -> (T, 3, H, W) float32
        arr = np.stack(frames, axis=0)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float()

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return self._load_clip(row), self._targets(row), self._meta(row)

def collate_fn(batch):
    """Standard collate: (videos, targets, meta)."""
    videos = torch.stack([b[0] for b in batch], 0)
    keys = batch[0][1].keys()
    targets = {k: torch.stack([b[1][k] for b in batch], 0) for k in keys}
    return videos, targets, [b[2] for b in batch]

def collate_paired(batch):
    """Collate for top/angled pairs: (va, vb, targets, has_partner, meta)."""
    va = torch.stack([b[0] for b in batch], 0)
    vb = torch.stack([b[1] for b in batch], 0)
    keys = batch[0][2].keys()
    targets = {k: torch.stack([b[2][k] for b in batch], 0) for k in keys}
    has_partner = torch.stack([b[3] for b in batch], 0)
    return va, vb, targets, has_partner, [b[4] for b in batch]
