from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import yaml

from paths import BEST_DIR, CONFIG_PATH, LOG_DIR


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_inference_overrides(cfg: dict, raw_cfg: dict, logger=None) -> dict:
    """Apply inference parameters that can be tuned without retraining.

    The architecture comes from the checkpoint, but `prediction` and `display`
    (state machine thresholds, smoothing, speed) are taken from the current
    config, and the automatic calibration saved in assets/best/calibration.json
    (produced by the calibration step of the training pipeline) is applied on
    top. Thresholds and live behavior can therefore be tuned by editing a file,
    without touching the weights.
    """
    for sec in ("prediction", "display"):
        if isinstance(raw_cfg.get(sec), dict):
            cfg[sec] = raw_cfg[sec]
    calib_path = BEST_DIR / "calibration.json"
    if calib_path.exists():
        try:
            calib = json.loads(calib_path.read_text(encoding="utf-8"))
            cfg.setdefault("prediction", {})
            for k in ("ready_threshold", "ready_threshold_done", "ready_off_threshold"):
                if k in calib:
                    cfg["prediction"][k] = float(calib[k])
            if logger is not None:
                logger.info("Model thresholds applied: ready_threshold(flip)=%.2f done=%.2f", cfg["prediction"].get("ready_threshold", 0.0), cfg["prediction"].get("ready_threshold_done", cfg["prediction"].get("ready_threshold", 0.0)))
        except Exception as exc:
            if logger is not None:
                logger.warning("calibration.json ignored: %s", str(exc).splitlines()[0][:120])
    return cfg


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def atomic_write_csv(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path) if path.exists() else tmp.rename(path)


def setup_logging(name: str) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(LOG_DIR / f"{name}.log", mode="a", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.handlers = [fh, sh]
    logger.info("=== START %s ===", name)
    return logger


def seed_all(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def strip_compile_prefix(sd: dict) -> dict:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
