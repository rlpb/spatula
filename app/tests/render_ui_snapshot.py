"""Render a static snapshot of the UI on the first frame of a video.

Usage: python tests/render_ui_snapshot.py VIDEO OUTPUT.png [live|flip|done|menu]
"""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app import MainWindow


def main() -> int:
    source = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    mode = sys.argv[3] if len(sys.argv) > 3 else "live"
    capture = cv2.VideoCapture(str(source))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return 2

    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    height, width, channels = rgb.shape
    image = QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format_RGB888,
    ).copy()

    app = QApplication([])
    window = MainWindow(autostart_threads=False)
    window.canvas.model_ready = True
    window.canvas.set_frame(image)
    window.canvas.set_started(True)
    result = {
        "mode": "live",
        "side": 0,
        "phase": "pre_flip",
        "readiness": 0.67,
        "threshold": 0.80,
        "dwell_frac": 0.35,
        "ready": False,
        "bbox": (367, 437, 692, 716),
        "no_pancake": False,
    }
    if mode == "flip":
        result.update(readiness=0.92, dwell_frac=1.0, ready=True)
    elif mode == "done":
        result.update(
            side=1,
            phase="post_flip",
            readiness=0.94,
            threshold=0.80,
            dwell_frac=1.0,
            ready=True,
        )
    window.canvas.set_result(result)
    window.show()
    # session buttons are visible during a real session
    window.btn_flip.show()
    window.btn_reset.show()
    window._relayout()
    if mode == "menu":
        window.toggle_panel()

    def save_and_close():
        window.grab().save(str(output))
        window.close()
        app.quit()

    QTimer.singleShot(800, save_and_close)
    app.exec()
    return 0 if output.is_file() else 1


if __name__ == "__main__":
    raise SystemExit(main())
