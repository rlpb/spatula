from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtGui import QImage

from engine.paths import RECORDINGS_DIR


class InterfaceRecorder(QObject):
    def __init__(self, output_dir: str | Path = RECORDINGS_DIR, fps: int = 15, parent=None):
        super().__init__(parent)
        self.output_dir = Path(output_dir)
        self.fps = max(1, int(fps))
        self.active = False
        self.output_path: Path | None = None
        self.error: str | None = None
        self._widget = None
        self._writer = None
        self._size = None
        self._frames_written = 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self.capture_frame)

    def _open_writer(self, stem: str, width: int, height: int):
        candidates = (
            (self.output_dir / f"{stem}.mp4", "mp4v"),
            (self.output_dir / f"{stem}.avi", "MJPG"),
        )
        for path, codec in candidates:
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*codec),
                float(self.fps),
                (width, height),
            )
            if writer.isOpened():
                return writer, path
            writer.release()
        return None, None

    def start(self, widget, source_kind: str = "webcam") -> Path:
        self.stop()
        width = max(2, int(widget.width()))
        height = max(2, int(widget.height()))
        width -= width % 2
        height -= height % 2
        self.output_dir.mkdir(parents=True, exist_ok=True)
        source = "offline" if source_kind == "offline" else "webcam"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = f"pancake_live_{stamp}_{source}"
        writer, path = self._open_writer(stem, width, height)
        if writer is None or path is None:
            self.error = "No video codec available (MP4V/MJPG)."
            raise RuntimeError(self.error)

        self._widget = widget
        self._writer = writer
        self._size = (width, height)
        self._frames_written = 0
        self.output_path = path
        self.error = None
        self.active = True
        self._timer.start(max(1, int(round(1000 / self.fps))))
        return path

    def capture_frame(self) -> bool:
        if not self.active or self._writer is None or self._widget is None:
            return False
        try:
            image = self._widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
            width, height = image.width(), image.height()
            buffer = image.bits()
            array = np.frombuffer(buffer, dtype=np.uint8, count=image.sizeInBytes())
            array = array.reshape(height, image.bytesPerLine())[:, : width * 4]
            rgba = array.reshape(height, width, 4)
            frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            if (width, height) != self._size:
                frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
            self._writer.write(frame)
            self._frames_written += 1
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = f"Recording failed: {exc}"
            return False

    @staticmethod
    def _is_readable(path: Path) -> bool:
        if not path.exists() or path.stat().st_size <= 0:
            return False
        capture = cv2.VideoCapture(str(path))
        ok, _frame = capture.read()
        capture.release()
        return bool(ok)

    def stop(self) -> Path | None:
        if not self.active:
            return None
        self._timer.stop()
        self.active = False
        if self._writer is not None:
            self._writer.release()
        path = self.output_path
        self._writer = None
        self._widget = None
        self._size = None

        if path is None or self._frames_written <= 0 or not self._is_readable(path):
            self.error = self.error or "Recording is empty or unreadable."
            if path is not None and path.exists():
                path.unlink()
            self.output_path = None
            return None
        return path
