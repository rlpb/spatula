#!/usr/bin/env python3
"""Helpers shared by the three pipeline scripts (device selection, splits, CSV I/O)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Sequence, Union

import pandas as pd

IdLike = Union[str, int]


# Device
def pick_device(requested: str):
    """Return 0 (cuda:0) or 'cpu'. `requested` is one of {auto, cpu, cuda, <int>}."""
    value = str(requested).strip().lower()
    try:
        import torch
        cuda_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        cuda_ok = False
    if value == "cpu":
        chosen = "cpu"
    elif value in ("", "auto", "cuda"):
        chosen = 0 if cuda_ok else "cpu"
    else:
        try:
            idx = int(value)
            chosen = idx if cuda_ok else "cpu"
        except ValueError:
            chosen = 0 if cuda_ok else "cpu"
    return chosen


# Train/val/test split
def assign_splits(ids: Sequence[IdLike], cfg: dict,
                  splits_keys: tuple[str, str, str] = ("train", "val", "test")) -> dict:
    """Assign every ID to exactly one split (no leakage: the same ID always lands in the same split)."""
    cfg_splits = cfg["splits"]
    rng = random.Random(int(cfg_splits["seed"]))
    unique = sorted(set(ids))
    rng.shuffle(unique)
    n = len(unique)
    # round train and val; the remainder (n - n_train - n_val) goes to test, so the total is always n
    n_train = int(round(n * float(cfg_splits[splits_keys[0]])))
    n_val = int(round(n * float(cfg_splits[splits_keys[1]])))
    out: dict = {}
    for i, k in enumerate(unique):
        out[k] = (splits_keys[0] if i < n_train
                  else (splits_keys[1] if i < n_train + n_val else splits_keys[2]))
    return out


# CSV I/O
def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write the CSV to a temporary file and rename it, so a crash never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    # os.replace is atomic on the same filesystem and portable across Windows and Linux
    os.replace(tmp, path) if path.exists() else tmp.rename(path)


# Clip index parsing
def parse_clip_indices(value) -> list:
    """Always return a list, whether the input is a JSON string or a list/ndarray."""
    if isinstance(value, str):
        if not value.strip():
            return []
        return json.loads(value)
    return list(value)
