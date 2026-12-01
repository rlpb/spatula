"""The app must start on a PC without an NVIDIA GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR / "engine"))

from cropper import resolve_yolo_device  # noqa: E402


def test_auto_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_yolo_device("auto") == "cpu"


def test_auto_uses_the_first_gpu_when_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_yolo_device("auto") == 0


def test_app_asks_the_cropper_for_auto():
    # The checkpoint stores device 0 for the segmentation stage; the app must
    # override it, or a CPU-only machine fails while loading the models.
    source = (APP_DIR / "app.py").read_text(encoding="utf-8")
    assert 'cfg["segmentation"]["device"] = "auto"' in source
