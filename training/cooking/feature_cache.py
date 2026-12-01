"""
Cache of the backbone (ResNet-18) features, used to speed up training.

Computes the features of every unique crop and stores them in
`<cache_dir>/features.npy` (float16) + `index.json` (path -> row). Later runs
skip the computation (unless `--force-cache` is given); the folder name changes
when the backbone or input size changes, which forces regeneration automatically.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from utils import parse_clip_indices

from cooking.models import CNN_TCN
from cooking.transforms import jitter_lighting, to_model_input

def cache_tag(cfg: dict) -> str:
    """Name of the cache folder: changes when the backbone or input size changes."""
    m = cfg["model"]
    pre = "imagenet" if m.get("pretrained_backbone", True) else "scratch"
    size = int(cfg["training"]["input_size"])
    return f"{m.get('cnn_backbone', 'resnet18')}_{pre}_{size}"

def collect_crop_paths(df: pd.DataFrame) -> list[str]:
    """All unique crop paths, normalized to the '/' separator."""
    seen = set()
    for raw in df["crop_paths"]:
        for p in parse_clip_indices(raw):
            if p:
                seen.add(str(p).replace("\\", "/"))
    return sorted(seen)

def build_feature_cache(df: pd.DataFrame, dataset_dir: Path, cache_dir: Path,
                        cfg: dict, device, force: bool) -> tuple[np.ndarray, dict, int]:
    """Entry point: try to load the existing cache, otherwise recompute it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    feats_path = cache_dir / "features.npy"
    index_path = cache_dir / "index.json"
    paths = collect_crop_paths(df)

    cached = _load_existing_cache(paths, feats_path, index_path, force)
    if cached is not None:
        return cached
    return _compute_feature_cache(paths, cfg, device, dataset_dir,
                                  feats_path, index_path)


def _load_existing_cache(paths, feats_path, index_path, force):
    """Return (feats, path_to_row, dim) if a cache matching `paths` exists, else None."""
    if not (feats_path.exists() and index_path.exists()) or force:
        return None
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    if meta.get("paths") != paths:
        return None
    feats = np.load(feats_path)
    return (feats.astype(np.float32),
            {p.replace("\\", "/"): i for i, p in enumerate(meta["paths"])},
            int(meta["dim"]))


def _compute_feature_cache(paths, cfg, device, dataset_dir,
                           feats_path, index_path) -> tuple:
    """Run every crop (clean + jittered lighting profiles) through the backbone and save the result."""
    profiles = max(1, int(cfg["feature_cache"]["cache_profiles"]))
    size = int(cfg["training"]["input_size"])
    model = CNN_TCN(cfg).to(device).eval()
    dim = int(model.backbone_out_dim)
    feats = np.zeros((len(paths), profiles, dim), dtype=np.float16)
    rng = np.random.default_rng(int(cfg["training"]["seed"]))
    batch_imgs, batch_idx = [], []
    batch_size = 128 if device != "cpu" else 32

    def flush():
        if not batch_imgs:
            return
        arr = np.stack(batch_imgs, 0)
        ten = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)
        with torch.inference_mode():
            out = model.extract_features(ten).float().cpu().numpy().astype(np.float16)
        rows = np.array([r for r, _ in batch_idx])
        profs = np.array([p for _, p in batch_idx])
        feats[rows, profs] = out
        batch_imgs.clear()
        batch_idx.clear()

    for i, rel in enumerate(paths):
        crop = cv2.imread(str(dataset_dir / rel), cv2.IMREAD_COLOR)
        if crop is None:
            continue
        for k in range(profiles):
            variant = crop if k == 0 else jitter_lighting(crop, rng)
            batch_imgs.append(to_model_input(variant, size))
            batch_idx.append((i, k))
            if len(batch_imgs) >= batch_size:
                flush()
    flush()

    out_feats = feats[:, 0, :] if profiles == 1 else feats
    np.save(feats_path, out_feats)
    index_path.write_text(json.dumps({"dim": dim, "paths": paths}), encoding="utf-8")
    return out_feats.astype(np.float32), {p: i for i, p in enumerate(paths)}, dim
