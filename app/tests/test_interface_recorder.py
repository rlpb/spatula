from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
from PySide6.QtWidgets import QApplication, QWidget

from interface_recorder import InterfaceRecorder


class InterfaceRecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stop_without_start_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = InterfaceRecorder(Path(tmp), fps=15)

            self.assertIsNone(recorder.stop())
            self.assertFalse(recorder.active)

    def test_records_complete_widget_to_readable_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            widget = QWidget()
            widget.resize(320, 200)
            widget.setStyleSheet("background: rgb(210, 60, 40);")
            widget.show()
            self.app.processEvents()
            recorder = InterfaceRecorder(Path(tmp), fps=15)

            started_path = recorder.start(widget, "offline")
            for _ in range(8):
                self.app.processEvents()
                self.assertTrue(recorder.capture_frame())
            output = recorder.stop()

            self.assertEqual(output, started_path)
            self.assertIsNotNone(output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            self.assertFalse(recorder.active)

            capture = cv2.VideoCapture(str(output))
            ok, frame = capture.read()
            capture.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[1::-1], (320, 200))
            widget.close()


if __name__ == "__main__":
    unittest.main()
