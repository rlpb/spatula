"""Draw the README screenshots with Pancake Live's own window, from real data.

Nothing here captures the screen. The app's main window is created off screen,
fed a real frame of a sample video and the result the model actually produced
at that instant (from ``tools/replay_video.py``), and asked to paint itself
with ``QWidget.grab()``. So the ring, the hold bar, the box around the pancake
and the FLIP / DONE alerts are exactly what the app showed at that second.

    python tools/replay_video.py dataset/samples/top/top_056.mp4 build/replay_top_056.csv
    python tools/replay_video.py dataset/samples/angled/angled_056.mp4 build/replay_angled_056.csv
    python tools/make_screenshots.py build/replay_top_056.csv build/replay_angled_056.csv

Requires the app's dependencies (app/requirements.txt).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "dataset" / "samples"
PID = "056"
SIZE = (1280, 800)


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def row_at(rows: list[dict], t: float) -> dict:
    return min(rows, key=lambda r: abs(float(r["t"]) - t))


def first_prompt(rows: list[dict], side: int) -> float:
    return next(float(r["t"]) for r in rows if r["prompt"] == "1" and int(r["side"]) == side)


def result_from(row: dict) -> dict:
    bbox = tuple(int(v) for v in row["bbox"].split()) if row["bbox"] else None
    return {
        "mode": "live",
        "side": int(row["side"]),
        "phase": row["phase"],
        "readiness": float(row["readiness"]),
        "threshold": float(row["threshold"]),
        "dwell_frac": float(row["hold"]),
        "ready": row["prompt"] == "1",
        "bbox": bbox,
        "no_pancake": False,
    }


def frame_at(view: str, t: float):
    from PySide6.QtGui import QImage

    cap = cv2.VideoCapture(str(SAMPLES / view / f"{view}_{PID}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"no frame at {t} s in the {view} video")
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    h, w, c = rgb.shape
    return QImage(rgb.data, w, h, c * w, QImage.Format_RGB888).copy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the README screenshots from replay CSVs.")
    parser.add_argument("top_csv", type=Path)
    parser.add_argument("angled_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "app"))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from app import MainWindow

    rows = {"top": load_rows(args.top_csv), "angled": load_rows(args.angled_csv)}
    flip_t = first_prompt(rows["top"], 0)
    done_t = first_prompt(rows["top"], 1)
    shots = [
        ("screenshot-cooking.png", "angled", 44.0, False),
        ("screenshot-flip.png", "top", flip_t + 1.0, False),
        ("screenshot-side2.png", "top", 70.0, False),
        ("screenshot-done.png", "top", done_t + 1.0, False),
        ("screenshot-settings.png", "top", 30.0, True),
    ]

    app = QApplication([])
    queue = list(shots)
    state: dict = {}

    def next_shot():
        if state.get("window") is not None:
            name = state["name"]
            state["window"].grab().save(str(args.out_dir / name))
            print(f"docs/{name}: {state['view']} view at {state['t']:.1f} s")
            state["window"].close()
            state["window"] = None
        if not queue:
            app.quit()
            return
        name, view, t, menu = queue.pop(0)
        window = MainWindow(autostart_threads=False)
        window.resize(*SIZE)
        window.canvas.model_ready = True
        window.canvas.set_frame(frame_at(view, t))
        window.canvas.set_started(True)
        window.canvas.set_result(result_from(row_at(rows[view], t)))
        window.show()
        window.btn_flip.show()
        window.btn_reset.show()
        window._relayout()
        if menu:
            # No webcam is opened off screen; list one, as a machine with a webcam would.
            window.panel.set_cameras([0])
            window.toggle_panel()
        state.update(window=window, name=name, view=view, t=t)
        QTimer.singleShot(900, next_shot)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    QTimer.singleShot(0, next_shot)
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
