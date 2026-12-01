from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


@dataclass(frozen=True)
class SourceRequest:
    kind: Literal["webcam", "offline"]
    camera_index: int = 0
    path: str | None = None

    @classmethod
    def webcam(cls, index: int = 0) -> "SourceRequest":
        return cls(kind="webcam", camera_index=max(0, int(index)))

    @classmethod
    def offline(cls, path: str | Path) -> "SourceRequest":
        return cls(kind="offline", path=str(Path(path).expanduser().resolve()))


def source_label(source: SourceRequest) -> str:
    if source.kind == "offline" and source.path:
        return f"Video: {Path(source.path).name}"
    return f"Webcam {source.camera_index}"


def offline_delay_ms(fps: float) -> int:
    value = float(fps)
    if not math.isfinite(value) or value <= 0:
        value = 30.0
    return max(1, int(round(1000.0 / value)))


class FrameSourceThread(QThread):
    frame_qimage = Signal(QImage)
    cameras = Signal(list)
    error = Signal(str)
    source_changed = Signal(dict)
    source_ended = Signal()

    def __init__(self, shared, index: int = 0, probe_on_start: bool = True):
        super().__init__()
        self.shared = shared
        self.probe_on_start = bool(probe_on_start)
        self._stop = False
        self._request_lock = threading.Lock()
        self._requested = SourceRequest.webcam(index)
        self._request_version = 0

    @property
    def requested_source(self) -> SourceRequest:
        with self._request_lock:
            return self._requested

    def _set_request(self, request: SourceRequest) -> SourceRequest:
        with self._request_lock:
            self._requested = request
            self._request_version += 1
        return request

    def request_camera(self, idx: int) -> SourceRequest:
        return self._set_request(SourceRequest.webcam(idx))

    def request_video(self, path: str | Path) -> SourceRequest:
        return self._set_request(SourceRequest.offline(path))

    def stop(self):
        self._stop = True

    @staticmethod
    def _open_webcam(index: int):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            return None, 0.0
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap, float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    @staticmethod
    def _open_offline(path: str | None):
        if not path or not Path(path).is_file():
            return None, 0.0
        cap = cv2.VideoCapture(path)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            return None, 0.0
        return cap, float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    @classmethod
    def _open_request(cls, request: SourceRequest):
        if request.kind == "offline":
            return cls._open_offline(request.path)
        return cls._open_webcam(request.camera_index)

    @classmethod
    def probe_cameras(cls, limit: int = 4) -> list[int]:
        available = []
        for index in range(max(1, int(limit))):
            cap, _fps = cls._open_webcam(index)
            ok = False
            if cap is not None:
                ok, _frame = cap.read()
                cap.release()
            if ok:
                available.append(index)
        return available or [0]

    @staticmethod
    def _to_qimage(frame: np.ndarray) -> QImage:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        height, width, channels = rgb.shape
        return QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format_RGB888,
        ).copy()

    def _snapshot_request(self):
        with self._request_lock:
            return self._requested, self._request_version

    def run(self):
        cameras = self.probe_cameras() if self.probe_on_start else [0]
        self.cameras.emit(cameras)
        cap = None
        active = None
        applied_version = -1
        fps = 30.0
        next_frame_at = 0.0
        ended = False

        while not self._stop:
            request, version = self._snapshot_request()
            if version != applied_version:
                new_cap, new_fps = self._open_request(request)
                if new_cap is None:
                    kind = "video" if request.kind == "offline" else "camera"
                    self.error.emit(kind)
                    if active is not None:
                        with self._request_lock:
                            self._requested = active
                            self._request_version += 1
                            applied_version = self._request_version
                    else:
                        applied_version = -1
                    self.msleep(300)
                    continue
                if cap is not None:
                    cap.release()
                cap = new_cap
                active = request
                fps = new_fps
                applied_version = version
                ended = False
                next_frame_at = time.monotonic()
                self.source_changed.emit(
                    {
                        "kind": active.kind,
                        "camera_index": active.camera_index,
                        "path": active.path,
                        "label": source_label(active),
                        "fps": fps,
                    }
                )

            if cap is None or active is None:
                self.msleep(30)
                continue
            if ended:
                self.msleep(100)
                continue

            if active.kind == "offline":
                now = time.monotonic()
                remaining = next_frame_at - now
                if remaining > 0:
                    self.msleep(max(1, int(round(remaining * 1000))))
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                if active.kind == "offline":
                    ended = True
                    cap.release()
                    cap = None
                    self.source_ended.emit()
                else:
                    self.error.emit("camera")
                    self.msleep(100)
                continue

            self.shared.set(frame)
            self.frame_qimage.emit(self._to_qimage(frame))
            if active.kind == "offline":
                next_frame_at += offline_delay_ms(fps) / 1000.0

        if cap is not None:
            cap.release()
