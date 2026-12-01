"""Self-contained paths for Pancake Live.

Everything lives inside the app folder, so the folder can be moved on its own
without the rest of the project. ROOT = app folder; the model, the YOLO
segmentation weights and the config live in assets/.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # app folder
PROJECT_ROOT = ROOT                          # logo.png lives in the app folder
ASSETS = ROOT / "assets"
CONFIG_PATH = ASSETS / "config.yaml"
BEST_DIR = ASSETS / "best"                   # holds best_cnn_tcn.pt + calibration.json
LOG_DIR = ROOT / "logs"
OUTPUT_DIR = ROOT / "outputs"
RECORDINGS_DIR = OUTPUT_DIR / "recordings"


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return (ROOT / p).resolve()
