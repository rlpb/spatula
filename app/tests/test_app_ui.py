from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

import app as app_module
from app import C_SUB, InferenceThread, MainWindow, OverlayCanvas, SharedFrame


class RecorderStub:
    def __init__(self):
        self.active = False
        self.started_with = None
        self.stop_count = 0
        self.output_path = None
        self.error = None

    def start(self, widget, source_kind):
        self.active = True
        self.started_with = (widget, source_kind)
        self.output_path = Path("recording.mp4")
        return self.output_path

    def stop(self):
        self.stop_count += 1
        self.active = False
        return self.output_path


class MainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self):
        recorder = RecorderStub()
        window = MainWindow(autostart_threads=False, recorder=recorder)
        window.show()
        self.app.processEvents()
        self.addCleanup(window.close)
        return window, recorder

    def test_panel_exposes_offline_and_webcam_controls(self):
        window, _recorder = self.make_window()

        self.assertTrue(window.btn_menu.text() == "")
        self.assertFalse(window.btn_menu.icon().isNull())
        self.assertTrue(window.btn_full.text() == "")
        self.assertFalse(window.btn_full.icon().isNull())
        self.assertEqual(window.panel.btn_offline.text(), "Load offline video")
        self.assertEqual(window.panel.btn_webcam.text(), "Back to webcam")
        self.assertEqual(window.panel.source_label.text(), "Webcam 0")
        self.assertTrue(window.panel.btn_webcam.isHidden())

    def test_loading_offline_video_resets_session_and_updates_request(self):
        window, _recorder = self.make_window()
        window.canvas.set_started(True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.mp4"
            path.touch()

            window.load_offline_video(path)

        self.assertFalse(window.canvas.started)
        self.assertEqual(window.source_kind, "offline")
        self.assertEqual(window.cam.requested_source.kind, "offline")
        self.assertEqual(window.panel.source_label.text(), "Video: sample.mp4")
        self.assertFalse(window.panel.btn_webcam.isHidden())

    def test_return_to_webcam_uses_selected_camera(self):
        window, _recorder = self.make_window()
        window.cam.request_video("sample.mp4")

        window.use_webcam()

        self.assertEqual(window.source_kind, "webcam")
        self.assertEqual(window.cam.requested_source.kind, "webcam")
        self.assertEqual(window.cam.requested_source.camera_index, 0)
        self.assertEqual(window.panel.source_label.text(), "Webcam 0")
        self.assertTrue(window.panel.btn_webcam.isHidden())

    def test_session_lifecycle_starts_and_stops_recorder(self):
        window, recorder = self.make_window()

        window.start_session()
        result = window.canvas._res
        window.restart()

        self.assertEqual(result["mode"], "live")
        self.assertEqual(result["side"], 0)
        self.assertEqual(result["readiness"], 0.0)
        self.assertEqual(result["dwell_frac"], 0.0)
        self.assertEqual(recorder.started_with, (window, "webcam"))
        self.assertEqual(recorder.stop_count, 1)
        self.assertFalse(recorder.active)

    def test_temporal_history_is_padded_from_first_feature(self):
        self.assertTrue(hasattr(app_module, "append_feature_with_initial_padding"))

        from collections import deque

        history = deque(maxlen=4)
        app_module.append_feature_with_initial_padding(history, "first")

        self.assertEqual(list(history), ["first", "first", "first", "first"])

    def test_runtime_warmup_initializes_cropper_backbone_and_temporal_head(self):
        self.assertTrue(hasattr(app_module, "warm_up_runtime"))

        class CropperStub:
            def __init__(self):
                self.calls = 0
                self.reset_calls = 0

            def crop_pancake(self, frame, force_detect=False):
                self.calls += 1
                self.force_detect = force_detect
                return np.full((32, 32, 3), 110, dtype=np.uint8), {}

            def reset(self):
                self.reset_calls += 1

        class ModelStub:
            def __init__(self):
                self.forward_shape = None

            def extract_features(self, tensor):
                self.input_shape = tuple(tensor.shape)
                return torch.ones((1, 8))

            def forward_features(self, sequence, camera_view_id=None):
                self.forward_shape = tuple(sequence.shape)
                return {}

        cropper = CropperStub()
        model = ModelStub()
        cfg = {
            "sampling": {"num_frames_per_clip": 4},
            "training": {"input_size": 32},
            "segmentation": {"imgsz": 64},
        }

        app_module.warm_up_runtime(model, cropper, cfg, "cpu")

        self.assertEqual(cropper.calls, 1)
        self.assertTrue(cropper.force_detect)
        self.assertEqual(cropper.reset_calls, 1)
        self.assertEqual(model.input_shape, (1, 3, 32, 32))
        self.assertEqual(model.forward_shape, (1, 4, 8))

    def test_start_run_discards_stale_manual_side_command(self):
        inference = InferenceThread(SharedFrame())
        inference.force_side(1)

        inference.start_run()

        self.assertIsNone(inference._req_force)

    def test_manual_flip_key_is_ignored_before_session_start(self):
        window, _recorder = self.make_window()
        event = QKeyEvent(QEvent.KeyPress, Qt.Key_F, Qt.NoModifier)

        window.keyPressEvent(event)

        self.assertIsNone(window.infer._req_force)

    def test_hud_is_on_right_and_secondary_text_is_high_contrast(self):
        canvas = OverlayCanvas()
        canvas.resize(1000, 700)
        self.assertTrue(hasattr(canvas, "hud_geometry"))

        panel, cx, _cy, radius = canvas.hud_geometry()

        self.assertGreater(cx, canvas.width() * 0.68)
        self.assertGreaterEqual(panel.left(), 0)
        self.assertLessEqual(panel.right(), canvas.width())
        self.assertLessEqual(cx + radius, canvas.width())
        self.assertGreaterEqual(min(C_SUB.red(), C_SUB.green(), C_SUB.blue()), 245)

    def test_pending_ring_uses_warm_honey_color(self):
        color = app_module.C_PENDING

        self.assertGreaterEqual(color.red(), 230)
        self.assertGreaterEqual(color.green(), 150)
        self.assertLessEqual(color.blue(), 90)

    def test_alert_panel_is_light_and_done_always_fits(self):
        self.assertTrue(hasattr(app_module, "C_ALERT_PANEL"))
        panel_color = app_module.C_ALERT_PANEL
        self.assertGreater(min(panel_color.red(), panel_color.green(), panel_color.blue()), 185)
        self.assertTrue(hasattr(app_module, "fit_text_font"))

        font = app_module.fit_text_font(
            "DONE",
            max_width=560,
            max_height=150,
            max_size=150,
            weight=app_module.QFont.Black,
            spacing=3.0,
        )
        metrics = QFontMetricsF(font)

        self.assertLessEqual(metrics.horizontalAdvance("DONE"), 560)
        self.assertLessEqual(metrics.height(), 150)

    def test_alert_border_does_not_repaint_the_light_panel(self):
        canvas = OverlayCanvas()
        canvas.resize(1000, 600)
        image = QImage(1000, 600, QImage.Format_ARGB32)
        image.fill(QColor(0, 0, 0, 0))
        painter = QPainter(image)
        painter.setBrush(app_module.C_ORANGE)
        canvas._draw_alert(painter, side=1)
        painter.end()

        actual = image.pixelColor(180, 190)
        expected = app_module.C_ALERT_PANEL
        self.assertLessEqual(abs(actual.red() - expected.red()), 3)
        self.assertLessEqual(abs(actual.green() - expected.green()), 3)
        self.assertLessEqual(abs(actual.blue() - expected.blue()), 3)


if __name__ == "__main__":
    unittest.main()
