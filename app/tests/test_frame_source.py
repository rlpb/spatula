from __future__ import annotations

import unittest
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from frame_source import (
    FrameSourceThread,
    SourceRequest,
    offline_delay_ms,
    source_label,
)


class SharedStub:
    def __init__(self):
        self.frames = []
        self.lock = threading.Lock()

    def set(self, _frame):
        with self.lock:
            self.frames.append(_frame.copy())


class FakeCapture:
    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((24, 32, 3), dtype=np.uint8)

    def release(self):
        pass


class RetryingFrameSource(FrameSourceThread):
    attempts = 0

    @classmethod
    def _open_request(cls, _request):
        cls.attempts += 1
        if cls.attempts < 3:
            return None, 0.0
        return FakeCapture(), 30.0


class FrameSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_source_is_requested_webcam(self):
        source = FrameSourceThread(SharedStub(), index=2)

        self.assertEqual(source.requested_source, SourceRequest.webcam(2))
        self.assertEqual(source_label(source.requested_source), "Webcam 2")

    def test_request_video_keeps_resolved_path(self):
        source = FrameSourceThread(SharedStub(), index=0)
        path = Path("example video.mp4").resolve()

        request = source.request_video(path)

        self.assertEqual(request, SourceRequest.offline(path))
        self.assertEqual(source.requested_source, request)
        self.assertEqual(source_label(request), "Video: example video.mp4")

    def test_request_camera_replaces_offline_request(self):
        source = FrameSourceThread(SharedStub(), index=0)
        source.request_video("example.mp4")

        request = source.request_camera(1)

        self.assertEqual(request, SourceRequest.webcam(1))
        self.assertEqual(source.requested_source, request)

    def test_offline_delay_uses_source_fps(self):
        self.assertEqual(offline_delay_ms(25.0), 40)
        self.assertEqual(offline_delay_ms(50.0), 20)

    def test_offline_delay_falls_back_to_30_fps(self):
        self.assertEqual(offline_delay_ms(0.0), 33)
        self.assertEqual(offline_delay_ms(float("nan")), 33)

    def test_offline_thread_emits_frames_at_source_pace_and_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.avi"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                20.0,
                (64, 48),
            )
            self.assertTrue(writer.isOpened())
            for value in range(6):
                writer.write(np.full((48, 64, 3), value * 20, dtype=np.uint8))
            writer.release()

            shared = SharedStub()
            source = FrameSourceThread(shared, index=0, probe_on_start=False)
            ended = threading.Event()
            changes = []
            source.source_ended.connect(ended.set)
            source.source_changed.connect(changes.append)
            source.request_video(path)

            started = time.monotonic()
            source.start()
            deadline = started + 3.0
            while not ended.is_set() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            elapsed = time.monotonic() - started
            source.stop()
            source.wait(2000)

            self.assertTrue(ended.is_set())
            self.assertEqual(len(shared.frames), 6)
            self.assertGreaterEqual(elapsed, 0.20)
            self.assertEqual(changes[-1]["kind"], "offline")
            self.assertGreater(float(shared.frames[-1].mean()), 80.0)

    def test_initial_webcam_failure_retries_until_source_opens(self):
        RetryingFrameSource.attempts = 0
        source = RetryingFrameSource(SharedStub(), index=0, probe_on_start=False)
        changes = []
        errors = []
        source.source_changed.connect(changes.append)
        source.error.connect(errors.append)
        source.start()
        deadline = time.monotonic() + 2.0
        while not changes and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        source.stop()
        source.wait(2000)

        self.assertGreaterEqual(RetryingFrameSource.attempts, 3)
        self.assertGreaterEqual(len(errors), 2)
        self.assertEqual(changes[-1]["kind"], "webcam")


if __name__ == "__main__":
    unittest.main()
