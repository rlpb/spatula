from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import cv2
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from app import MainWindow


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: smoke_offline_app.py VIDEO")
        return 2
    video = Path(sys.argv[1]).resolve()
    if not video.is_file():
        print(f"video missing: {video}")
        return 2

    app = QApplication([])
    window = MainWindow(autostart_threads=False)
    window.cam.probe_on_start = False
    window.show()
    window.load_offline_video(video)
    window.cam.start()
    window.infer.start()
    started_at = time.monotonic()
    session_started = False
    inference_reached = False
    last_report = 0.0
    result = {"ok": False, "reason": "timeout", "recording": None}

    def finish(ok: bool, reason: str):
        if result["reason"] != "timeout" and not ok:
            return
        window.restart()
        path = window.recorder.output_path
        result.update(ok=ok, reason=reason, recording=path)
        window.close()
        app.quit()

    def poll():
        nonlocal session_started, inference_reached, last_report
        if window.canvas.model_error:
            finish(False, f"model error: {window.canvas.model_error}")
            return
        if window.model_ready and not session_started:
            window.start_session()
            session_started = True
        current = window.canvas._res or {}
        elapsed = time.monotonic() - started_at
        if elapsed - last_report >= 5.0:
            last_report = elapsed
            print(
                "status",
                {
                    "elapsed": round(elapsed, 1),
                    "model_ready": window.model_ready,
                    "session_started": session_started,
                    "source": window.source_info,
                    "result": current,
                },
                flush=True,
            )
        if session_started and current.get("mode") == "live" and "readiness_source" in current:
            if int(current.get("side", -1)) != 0:
                finish(False, f"first inference started on side {current.get('side')}")
                return
            if not inference_reached:
                inference_reached = True
                print("first_inference", current, flush=True)
                QTimer.singleShot(1200, lambda: finish(True, "live inference reached on side 1"))
            return
        if elapsed > 75.0:
            finish(False, "timeout waiting for live inference")

    timer = QTimer()
    timer.timeout.connect(poll)
    timer.start(100)
    app.exec()

    path = result["recording"]
    if not result["ok"]:
        print(result["reason"])
        return 1
    if path is None or not Path(path).is_file():
        print("recording missing")
        return 1
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read()
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if not ok or frame is None or frames <= 0:
        print(f"recording unreadable: {path}")
        return 1
    print(f"OK: {result['reason']}")
    print(f"recording={path}")
    print(f"frames={frames} size={frame.shape[1]}x{frame.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
