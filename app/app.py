"""
Pancake Live - desktop app (PySide6) for assisted pancake cooking.

Uses the bundled final model: a YOLO segmentation model crops the pan and a
CNN_TCN model reads the cooking state, exactly as in the offline evaluation
pipeline, but on a live webcam (or an offline video) with a hand-drawn Qt
interface (percentage ring, HOLD bar, FLIP/DONE alerts).

Architecture:
  - FrameSourceThread -> reads the webcam or video at full rate for a smooth preview.
  - InferenceThread   -> loads the model and runs inference at ~2 Hz on the latest frame.
  - OverlayCanvas     -> paints the frame, the HUD and the alerts.
  - MainWindow        -> controls (menu with 4 sliders, fullscreen, camera choice) and wiring.

All decision logic (threshold + hold time -> FLIP/DONE) is reused from
`ReadinessDecision` and `CookingStateMachine`; it is the final model, not a
reimplementation.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

APP_NAME = "Pancake Live"
APP_VERSION = "1.0.1"
ABOUT_TEXT = f"SPATULA \u00b7 {APP_NAME} {APP_VERSION} \u00b7 Apache License 2.0"

# --- local engine: the folder is self-contained (engine/ + assets/) ---------
APP_DIR = Path(__file__).resolve().parent              # app folder
sys.path.insert(0, str(APP_DIR / "engine"))

from config_io import apply_inference_overrides, load_config, setup_logging, strip_compile_prefix  # noqa: E402
from cropper import SegmentationCropper  # noqa: E402
from live_decision import ReadinessDecision  # noqa: E402
from metrics import inverse_time  # noqa: E402
from models.cnn_tcn import CNN_TCN  # noqa: E402
from paths import BEST_DIR, PROJECT_ROOT, resolve_path  # noqa: E402
from state_machine import CookingStateMachine  # noqa: E402
from torch_runtime import configure_cuda, maybe_channels_last  # noqa: E402
from transforms import IMAGENET_MEAN, IMAGENET_STD, illum_normalize  # noqa: E402
from frame_source import FrameSourceThread, SourceRequest, source_label  # noqa: E402
from font_loader import BUNDLED_FONT_FAMILY, load_bundled_fonts  # noqa: E402
from interface_recorder import InterfaceRecorder  # noqa: E402

from PySide6 import QtCore  # noqa: E402
from PySide6.QtCore import (QEasingCurve, QElapsedTimer, QPoint, QPropertyAnimation,  # noqa: E402
                            QRectF, QSize, Qt, QThread, QTimer, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QIcon, QImage, QLinearGradient, QPainter,  # noqa: E402
                           QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,  # noqa: E402
                               QMainWindow, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)


# ============================================================================
# Palette / visual constants
# ============================================================================
C_BG = QColor(12, 13, 17)
C_TEXT = QColor(255, 255, 255)
C_SUB = QColor(250, 251, 253)
C_COOL = QColor(45, 156, 186)       # HUD panel
C_PENDING = QColor(246, 174, 45)    # ring: warm honey, distinct from green and orange
C_LIME = QColor(120, 220, 120)      # readiness above threshold, hold in progress
C_GREEN = QColor(43, 214, 106)      # FLIP ready
C_ORANGE = QColor(255, 106, 43)     # DONE ready
C_TRACK = QColor(255, 255, 255, 78)
C_ALERT_PANEL = QColor(255, 240, 199)
C_ALERT_INK = QColor(24, 48, 58)
FONT_FAMILY = BUNDLED_FONT_FAMILY
ICON_DIR = APP_DIR / "assets" / "icons"


def qfont(size: int, weight: int = QFont.Normal, spacing: float = 0.0) -> QFont:
    f = QFont(FONT_FAMILY, size)
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return f


def fit_text_font(text, max_width, max_height, max_size, weight=QFont.Bold, spacing=0.0):
    size = max(8, int(max_size))
    while size > 8:
        font = qfont(size, weight, spacing)
        metrics = QFontMetricsF(font)
        if metrics.horizontalAdvance(text) <= max_width and metrics.height() <= max_height:
            return font
        size -= 2
    return qfont(8, weight, spacing)


# ============================================================================
# Inference helpers (consistent with the training pipeline)
# ============================================================================
def normalize(frame, size):
    """Same normalization as training and the feature cache: gray-world + ImageNet."""
    frame = illum_normalize(frame)
    rgb = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def make_state_machine(cfg: dict) -> CookingStateMachine:
    pred = cfg["prediction"]
    return CookingStateMachine(
        pred.get("side_switch_window", 4),
        pred.get("side_switch_threshold", 0.58),
        pred.get("smoothing_window", 8),
        pred.get("ready_window", 4),
        pred.get("ready_threshold", 0.60),
        cfg.get("targets", {}).get("ready_window_sec", 8.0),
        pred.get("transition_threshold", 0.45),
        pred.get("post_after_transition_threshold", 0.42),
        pred.get("progress_alpha", 0.35),
        pred.get("max_progress_rise_per_step", 0.08),
        pred.get("max_progress_drop_per_step", 0.03),
        pred.get("ready_off_threshold", 0.35),
        pred.get("ready_min_progress", 0.70),
        ready_threshold_done=pred.get("ready_threshold_done", pred.get("ready_threshold", 0.60)),
        step_sec=float(pred.get("output_stride_sec", 0.5)),
        typical_side2_sec=float(pred.get("typical_side2_sec", 45.0)),
        side_recover_threshold=float(pred.get("side_recover_threshold", 0.75)),
        side_recover_window_sec=float(pred.get("side_recover_window_sec", 18.0)),
        side2_intercept=float(pred.get("side2_intercept", 13.7)),
        side2_slope=float(pred.get("side2_slope", 0.54)),
        side2_from_side1=bool(pred.get("side2_from_side1", True)),
    )


def append_feature_with_initial_padding(feature_buffer, feature):
    """Make a valid sequence available immediately, then append real data."""
    if not feature_buffer:
        target_size = feature_buffer.maxlen or 1
        for _ in range(target_size):
            feature_buffer.append(feature)
        return
    feature_buffer.append(feature)


def warm_up_runtime(model, cropper, cfg, device):
    input_size = int(cfg["training"]["input_size"])
    frames = int(cfg["sampling"]["num_frames_per_clip"])
    detector_size = int(cfg.get("segmentation", {}).get("imgsz", 768))
    dummy_frame = np.full((detector_size, detector_size, 3), 110, dtype=np.uint8)
    crop, _info = cropper.crop_pancake(dummy_frame, force_detect=True)
    tensor = (
        torch.from_numpy(normalize(crop, input_size))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(device)
    )
    with torch.inference_mode():
        feature = model.extract_features(tensor)
        sequence = feature.unsqueeze(1).repeat(1, frames, 1)
        model.forward_features(sequence, camera_view_id=None)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    cropper.reset()


# ============================================================================
# Frame shared between the two threads
# ============================================================================
class SharedFrame:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None

    def set(self, frame_bgr):
        with self._lock:
            self._frame = frame_bgr

    def get(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()


# ============================================================================
# InferenceThread: loads the final model and produces the live decisions
# ============================================================================
class InferenceThread(QThread):
    result = Signal(dict)
    status = Signal(str)   # 'loading' | 'ready' | 'error:<msg>'

    def __init__(self, shared: SharedFrame):
        super().__init__()
        self.shared = shared
        self._stop = False
        self._running = False
        self._req_reset = False
        self._req_force = None
        # parameters driven by the 4 sliders (sensible defaults)
        self.flip_pct = 80      # FLIP threshold (%)
        self.done_pct = 80      # DONE threshold (%)
        self.dwell_flip = 3.0   # FLIP hold time (s)
        self.dwell_done = 3.0   # DONE hold time (s)

    # --- commands from the GUI thread -------------------------------------
    def start_run(self):
        self._req_force = None
        self._req_reset = True
        self._running = True

    def stop_run(self):
        self._running = False

    def request_reset(self):
        self._req_reset = True

    def force_side(self, side: int):
        self._req_force = int(side)

    def stop(self):
        self._stop = True

    # --- model loading (same steps as the offline pipeline) ----------------
    def _load(self, logger):
        if not (BEST_DIR / "best_cnn_tcn.pt").exists():
            raise FileNotFoundError("Model weights missing: assets/best/best_cnn_tcn.pt not found.")
        raw_cfg = load_config()
        # Device as a string ("cuda:0"/"cpu"), as expected by the torch_runtime
        # helpers. Falls back to CPU automatically when no NVIDIA GPU is present.
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            configure_cuda(raw_cfg, device, logger)
        except Exception:
            pass
        ckpt = torch.load(BEST_DIR / "best_cnn_tcn.pt", map_location=device)
        cfg = ckpt.get("config") or raw_cfg
        for key in ("device", "channels_last", "cudnn_benchmark", "allow_tf32"):
            if key in raw_cfg.get("training", {}):
                cfg.setdefault("training", {})[key] = raw_cfg["training"][key]
        apply_inference_overrides(cfg, raw_cfg, logger)
        # The folder is self-contained: the YOLO model always lives in assets/seg.
        cfg.setdefault("segmentation", {})["model_path"] = "assets/seg/best.pt"
        # The crop runs where the cooking model runs. The checkpoint was saved on a
        # GPU machine with device 0, which would stop the app on a PC without an
        # NVIDIA card; "auto" picks CUDA when present and the CPU otherwise.
        cfg["segmentation"]["device"] = "auto"
        model = CNN_TCN(cfg).to(device)
        model = maybe_channels_last(model, cfg, device, logger)
        model.load_state_dict(strip_compile_prefix(ckpt["model"]))
        model.eval()
        cropper = SegmentationCropper(resolve_path(cfg["segmentation"]["model_path"]), cfg["segmentation"])
        warm_up_runtime(model, cropper, cfg, device)
        logger.info("Runtime warm-up complete.")
        return cfg, device, model, cropper

    def run(self):
        logger = setup_logging("pancake_live")
        self.status.emit("loading")
        try:
            cfg, device, model, cropper = self._load(logger)
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"error:{exc}")
            return
        self.status.emit("ready")

        t_frames = int(cfg["sampling"]["num_frames_per_clip"])
        input_size = int(cfg["training"]["input_size"])
        history_sec = float(cfg["sampling"]["history_sec"])
        feat_interval = max(0.05, history_sec / max(1, t_frames))   # ~1 s
        stride = float(cfg["prediction"]["output_stride_sec"])       # ~0.5 s
        time_mode = cfg["targets"].get("time_regression_mode", "log1p_seconds")
        no_pancake_thr = int(cfg.get("display", {}).get("no_pancake_frames_threshold", 1))

        state = make_state_machine(cfg)
        decider = ReadinessDecision(step_sec=stride)
        feat_clip = deque(maxlen=t_frames)
        last_feat = last_pred = 0.0
        last_bbox = None
        no_pancake = 0

        while not self._stop:
            if self._req_reset:
                state.reset()
                decider = ReadinessDecision(step_sec=stride)
                feat_clip.clear()
                cropper.reset()
                last_feat = last_pred = 0.0
                last_bbox = None
                no_pancake = 0
                self._req_reset = False
            if self._req_force is not None:
                state.force_side(self._req_force)
                self._req_force = None

            if not self._running:
                self.msleep(30)
                continue

            frame = self.shared.get()
            if frame is None:
                self.msleep(20)
                continue
            now = time.monotonic()

            # 1) history cadence: one feature every ~1 s (fills the T-frame clip)
            if now - last_feat >= feat_interval:
                crop, sinfo = cropper.crop_pancake(frame, frame_index=None)
                ten = torch.from_numpy(normalize(crop, input_size)).permute(2, 0, 1).unsqueeze(0).float().to(device)
                with torch.inference_mode():
                    feature = model.extract_features(ten).squeeze(0)
                    append_feature_with_initial_padding(feat_clip, feature)
                last_feat = now
                if sinfo.get("bbox"):
                    last_bbox = sinfo["bbox"]
                no_pancake = no_pancake + 1 if sinfo.get("used_fallback") else 0

            # 2) immediate prediction: the first feature initializes the history.
            if len(feat_clip) == t_frames and now - last_pred >= stride:
                feat_seq = torch.stack(list(feat_clip), 0).unsqueeze(0)
                with torch.inference_mode():
                    out = model.forward_features(feat_seq, camera_view_id=None)
                side_prob = torch.softmax(out["side_logits"], 1)[0].cpu().numpy()
                ttf = float(inverse_time(np.array([out["time_to_flip"].cpu().item()]), time_mode)[0])
                ttd = float(inverse_time(np.array([out["time_to_done"].cpu().item()]), time_mode)[0])
                ready_prob = float(torch.sigmoid(out["ready_logit"]).cpu().item())
                st = state.update(side_prob, float(out["progress"].cpu().item()), ttf, ttd, ready_prob)
                side = int(st.get("side", 0))
                dwell = self.dwell_flip if side == 0 else self.dwell_done
                pancake_present = no_pancake < no_pancake_thr
                dec = decider.update(
                    st,
                    self.flip_pct / 100.0,
                    self.done_pct / 100.0,
                    max(0.1, float(dwell)),
                    pancake_present=pancake_present,
                )
                if side == 0 and dec["ready"]:
                    state.arm_flip()
                last_pred = now
                self.result.emit({
                    "mode": "live",
                    "side": side,
                    "phase": str(st.get("phase")),
                    "readiness": float(dec["readiness"]),
                    "threshold": float(dec["threshold"]),
                    "dwell_frac": float(dec["dwell_frac"]),
                    "ready": bool(dec["ready"]),
                    "readiness_source": str(dec["source"]),
                    "bbox": last_bbox,
                    "no_pancake": not pancake_present,
                })
            self.msleep(6)


# ============================================================================
# Canvas: paints the preview, the HUD and the alerts
# ============================================================================
class OverlayCanvas(QWidget):
    tapped = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self._frame = None          # current QImage
        self._res = None            # latest result dict
        self.started = False        # has the session been started?
        self.model_ready = False
        self.model_error = None
        self._logo = None
        logo_path = PROJECT_ROOT / "logo.png"
        if logo_path.exists():
            self._logo = QPixmap(str(logo_path))
        self._clock = QElapsedTimer()
        self._clock.start()
        # animation timer (alert/preview pulses), independent of incoming frames
        self._anim = QTimer(self)
        self._anim.timeout.connect(self.update)
        self._anim.start(33)

    # --- API used by MainWindow --------------------------------------------
    def set_frame(self, img: QImage):
        self._frame = img
        self.update()

    def set_result(self, res: dict):
        self._res = res
        self.update()

    def set_started(self, v: bool):
        self.started = v
        if not v:
            self._res = None
        self.update()

    def mousePressEvent(self, ev):
        self.tapped.emit()

    # --- drawing helpers --------------------------------------------------
    def _draw_cover(self, p: QPainter):
        """Draw the frame filling the widget (cover) and return the transform."""
        W, H = self.width(), self.height()
        if self._frame is None or self._frame.isNull():
            p.fillRect(self.rect(), C_BG)
            return None
        iw, ih = self._frame.width(), self._frame.height()
        scale = max(W / iw, H / ih)
        dw, dh = iw * scale, ih * scale
        ox, oy = (W - dw) / 2, (H - dh) / 2
        p.drawImage(QRectF(ox, oy, dw, dh), self._frame)
        return (scale, ox, oy)

    def _draw_gradients(self, p: QPainter):
        W, H = self.width(), self.height()
        top = QLinearGradient(0, 0, 0, 150)
        top.setColorAt(0, QColor(0, 0, 0, 150))
        top.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(QRectF(0, 0, W, 150), QBrush(top))
        bot = QLinearGradient(0, H - 220, 0, H)
        bot.setColorAt(0, QColor(0, 0, 0, 0))
        bot.setColorAt(1, QColor(0, 0, 0, 170))
        p.fillRect(QRectF(0, H - 220, W, 220), QBrush(bot))

    def _draw_logo(self, p: QPainter):
        if self._logo is None or self._logo.isNull():
            return
        h = 34
        w = int(self._logo.width() * h / self._logo.height())
        p.setOpacity(0.82)
        # Bottom centre: the corners belong to the RESTART and I FLIPPED IT buttons.
        p.drawPixmap(int((self.width() - w) / 2), self.height() - h - 18, w, h,
                     self._logo.scaled(w * 2, h * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        p.setOpacity(1.0)

    def _draw_chip(self, p: QPainter, text: str, color: QColor):
        p.setFont(qfont(15, QFont.DemiBold, 1.0))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text)
        pad = 18
        w = tw + pad * 2
        h = 40
        x = (self.width() - w) / 2
        y = 22
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, w, h), h / 2, h / 2)
        p.fillPath(path, QColor(14, 16, 22, 210))
        p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 200), 1.4))
        p.drawPath(path)
        # color dot
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QRectF(x + 14, y + h / 2 - 5, 10, 10))
        p.setPen(C_TEXT)
        p.drawText(QRectF(x + 22, y, w - 22, h), Qt.AlignCenter, text)

    def _draw_ring(self, p: QPainter, cx, cy, R, frac, threshold, color, big_label, small_label):
        thick = max(12, R * 0.16)
        rect = QRectF(cx - R, cy - R, 2 * R, 2 * R)
        # track
        p.setPen(QPen(C_TRACK, thick, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 0, 360 * 16)
        # progress (from the top, clockwise)
        p.setPen(QPen(color, thick, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 90 * 16, -int(max(0.0, min(1.0, frac)) * 360 * 16))
        # threshold marker
        ang = math.radians(90 - threshold * 360)
        p.setPen(QPen(QColor(255, 255, 255, 220), 3, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QtCore.QPointF(cx + (R - thick * 0.7) * math.cos(ang),
                                  cy - (R - thick * 0.7) * math.sin(ang)),
                   QtCore.QPointF(cx + (R + thick * 0.7) * math.cos(ang),
                                  cy - (R + thick * 0.7) * math.sin(ang)))
        # percentage in the center
        p.setPen(C_TEXT)
        p.setFont(qfont(int(R * 0.62), QFont.Bold))
        p.drawText(QRectF(cx - R, cy - R * 0.78, 2 * R, R * 1.2), Qt.AlignCenter, f"{int(round(frac * 100))}")
        p.setFont(qfont(int(R * 0.16), QFont.DemiBold, 2.0))
        p.setPen(C_SUB)
        p.drawText(QRectF(cx - R, cy + R * 0.30, 2 * R, R * 0.5), Qt.AlignCenter, small_label)

    def hud_geometry(self):
        W, H = self.width(), self.height()
        radius = max(72.0, min(W, H) * 0.135)
        panel_w = max(260.0, min(340.0, W * 0.30))
        panel_h = min(H - 150.0, radius * 2.0 + 138.0)
        panel_x = W - panel_w - 24.0
        panel_y = max(88.0, (H - panel_h) / 2.0)
        panel = QRectF(panel_x, panel_y, panel_w, panel_h)
        return panel, panel.center().x(), panel_y + radius + 32.0, radius

    def _draw_hud_panel(self, p: QPainter, panel: QRectF):
        path = QPainterPath()
        path.addRoundedRect(panel, 26, 26)
        p.fillPath(path, QColor(35, 139, 165, 232))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(C_COOL.red(), C_COOL.green(), C_COOL.blue(), 155), 1.5))
        p.drawPath(path)

    def _draw_hold(self, p: QPainter, cx, cy, w, frac):
        h = 14
        x = cx - w / 2
        y = cy
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, w, h), h / 2, h / 2)
        p.fillPath(path, QColor(255, 255, 255, 40))
        if frac > 0:
            fp = QPainterPath()
            fp.addRoundedRect(QRectF(x, y, max(h, w * frac), h), h / 2, h / 2)
            p.fillPath(fp, C_GREEN if frac >= 1.0 else C_LIME)
        p.setFont(qfont(13, QFont.DemiBold, 1.5))
        p.setPen(C_SUB)
        p.drawText(QRectF(x, y - 26, w, 20), Qt.AlignCenter, "HOLD")

    def _draw_bbox(self, p: QPainter, tf, bbox):
        if tf is None or not bbox:
            return
        scale, ox, oy = tf
        x1, y1, x2, y2 = bbox
        r = QRectF(ox + x1 * scale, oy + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale)
        p.setPen(QPen(QColor(255, 255, 255, 120), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 12, 12)

    def _pulse(self, speed=1.1):
        return 0.5 + 0.5 * math.sin(self._clock.elapsed() / 1000.0 * 2 * math.pi * speed)

    def _draw_center_text(self, p: QPainter, big, small, alpha=1.0):
        W, H = self.width(), self.height()
        p.setOpacity(alpha)
        p.setPen(C_TEXT)
        p.setFont(qfont(34, QFont.Bold))
        p.drawText(QRectF(0, H * 0.40, W, 80), Qt.AlignCenter, big)
        if small:
            p.setPen(C_SUB)
            p.setFont(qfont(17, QFont.Normal))
            p.drawText(QRectF(0, H * 0.40 + 78, W, 40), Qt.AlignCenter, small)
        p.setOpacity(1.0)

    def _draw_alert(self, p: QPainter, side):
        W, H = self.width(), self.height()
        is_flip = side == 0
        color = C_GREEN if is_flip else C_ORANGE
        word = "FLIP" if is_flip else "DONE"
        sub = "Flip the pancake NOW!" if is_flip else "Pancake ready, take it off!"
        pulse = self._pulse(1.3)
        p.fillRect(self.rect(), QColor(255, 240, 199, int(42 + 20 * pulse)))
        p.fillRect(self.rect(), QColor(0, 0, 0, 28))
        # central panel
        bw, bh = W * 0.74, H * 0.42
        bx, by = (W - bw) / 2, (H - bh) / 2
        path = QPainterPath()
        path.addRoundedRect(QRectF(bx, by, bw, bh), 28, 28)
        p.fillPath(path, C_ALERT_PANEL)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color, 3 + 3 * pulse))
        p.drawPath(path)
        p.setPen(color)
        word_rect = QRectF(bx + bw * 0.07, by + bh * 0.08, bw * 0.86, bh * 0.58)
        p.setFont(fit_text_font(
            word,
            word_rect.width(),
            word_rect.height(),
            int(min(W, H) * (0.20 + 0.012 * pulse)),
            QFont.Black,
            3.0,
        ))
        p.drawText(word_rect, Qt.AlignCenter, word)
        p.setPen(C_ALERT_INK)
        p.setFont(qfont(int(min(W, H) * 0.035), QFont.DemiBold, 1.2))
        p.drawText(QRectF(bx, by + bh * 0.66, bw, bh * 0.24), Qt.AlignCenter, sub)

    def _draw_hint(self, p: QPainter, text):
        p.setFont(qfont(15, QFont.DemiBold))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text)
        w = tw + 36
        x = (self.width() - w) / 2
        y = 74
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, w, 34), 17, 17)
        p.fillPath(path, QColor(20, 14, 14, 200))
        p.setPen(QColor(255, 170, 80))
        p.drawText(QRectF(x, y, w, 34), Qt.AlignCenter, text)

    # --- main paint -------------------------------------------------------
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        tf = self._draw_cover(p)
        self._draw_gradients(p)
        self._draw_logo(p)

        # ----- start screen -----
        if not self.started:
            p.fillRect(self.rect(), QColor(0, 0, 0, 70))
            if self.model_error:
                self._draw_center_text(p, "Model not available",
                                       self.model_error if len(self.model_error) < 80
                                       else "Check the model files in assets/.")
            elif not self.model_ready:
                a = 0.55 + 0.45 * self._pulse(0.9)
                self._draw_center_text(p, "Loading the model...", "Please wait a few seconds", a)
            else:
                a = 0.55 + 0.45 * self._pulse(0.8)
                self._draw_center_text(p, "Point at the pan and tap to start",
                                       "Frame the pan from above and tap the screen", a)
            return

        res = self._res

        if res is None:
            res = {
                "mode": "live",
                "side": 0,
                "phase": "pre_flip",
                "readiness": 0.0,
                "threshold": 0.8,
                "dwell_frac": 0.0,
                "ready": False,
                "bbox": None,
                "no_pancake": False,
            }

        # ----- live -----
        side = int(res.get("side", 0))
        phase = res.get("phase")
        readiness = float(res.get("readiness", 0.0))
        threshold = float(res.get("threshold", 0.8))
        dwell_frac = float(res.get("dwell_frac", 0.0))
        ready = bool(res.get("ready", False))

        self._draw_bbox(p, tf, res.get("bbox"))

        # side/state chip at the top
        if phase == "transition":
            self._draw_chip(p, "FLIPPING...", C_PENDING)
        elif side == 0:
            self._draw_chip(p, "SIDE 1 - TO FLIP", C_PENDING)
        else:
            self._draw_chip(p, "SIDE 2 - TO TAKE OFF", C_ORANGE)

        if res.get("no_pancake"):
            self._draw_hint(p, "Point the camera at the pan")

        # readiness ring + HOLD bar
        if ready:
            ring_color = C_GREEN if side == 0 else C_ORANGE
        elif readiness >= threshold:
            ring_color = C_LIME
        else:
            ring_color = C_PENDING
        small = "TO FLIP" if side == 0 else "TO TAKE OFF"
        panel, cx, cy, R = self.hud_geometry()
        self._draw_hud_panel(p, panel)
        self._draw_ring(p, cx, cy, R, readiness, threshold, ring_color, "", small)
        self._draw_hold(p, cx, cy + R + 42, panel.width() - 52, dwell_frac)

        # alert overlay
        if ready:
            self._draw_alert(p, side)


# ============================================================================
# Settings panel (4 sliders) + camera and source controls
# ============================================================================
class SettingsPanel(QFrame):
    def __init__(self, parent, on_change, on_camera, on_offline, on_webcam):
        super().__init__(parent)
        self.setObjectName("panel")
        self.on_change = on_change
        self.on_camera = on_camera
        self.on_offline = on_offline
        self.on_webcam = on_webcam
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(8)

        title = QLabel("Settings")
        title.setObjectName("ptitle")
        lay.addWidget(title)
        lay.addSpacing(4)

        self.s_flip, self.l_flip = self._slider(lay, "FLIP threshold", 30, 100, 80, "%")
        self.s_done, self.l_done = self._slider(lay, "DONE threshold", 30, 100, 80, "%")
        self.s_dflip, self.l_dflip = self._slider(lay, "FLIP hold time", 1, 60, 30, "s", scale=0.1)
        self.s_ddone, self.l_ddone = self._slider(lay, "DONE hold time", 1, 60, 30, "s", scale=0.1)

        lay.addSpacing(10)
        cam_label = QLabel("Camera")
        cam_label.setObjectName("plabel")
        lay.addWidget(cam_label)
        self.cam = QComboBox()
        self.cam.currentIndexChanged.connect(self._cam_changed)
        lay.addWidget(self.cam)

        lay.addSpacing(8)
        source_title = QLabel("Source")
        source_title.setObjectName("plabel")
        lay.addWidget(source_title)
        self.source_label = QLabel("Webcam 0")
        self.source_label.setObjectName("source")
        self.source_label.setWordWrap(True)
        lay.addWidget(self.source_label)

        self.btn_offline = QPushButton("Load offline video")
        self.btn_offline.setObjectName("panelButton")
        self.btn_offline.clicked.connect(self.on_offline)
        lay.addWidget(self.btn_offline)

        self.btn_webcam = QPushButton("Back to webcam")
        self.btn_webcam.setObjectName("panelButton")
        self.btn_webcam.clicked.connect(self.on_webcam)
        self.btn_webcam.hide()
        lay.addWidget(self.btn_webcam)

        self.recording_label = QLabel("Recording: idle")
        self.recording_label.setObjectName("recording")
        self.recording_label.setWordWrap(True)
        lay.addWidget(self.recording_label)
        lay.addStretch(1)

        hint = QLabel("The alert fires once readiness stays above the threshold for the hold time.")
        hint.setObjectName("phint")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self.about_label = QLabel(ABOUT_TEXT)
        self.about_label.setObjectName("about")
        self.about_label.setWordWrap(True)
        lay.addWidget(self.about_label)

    def _slider(self, lay, name, lo, hi, val, unit, scale=1.0):
        row = QLabel(name)
        row.setObjectName("plabel")
        valdisp = QLabel()
        valdisp.setObjectName("pval")
        head = QHBoxLayout()
        head.addWidget(row)
        head.addStretch(1)
        head.addWidget(valdisp)
        lay.addLayout(head)
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        lay.addWidget(s)

        def fmt(v):
            return f"{v * scale:.1f} {unit}" if scale != 1.0 else f"{v} {unit}"

        valdisp.setText(fmt(val))
        s.valueChanged.connect(lambda v: (valdisp.setText(fmt(v)), self.on_change()))
        return s, valdisp

    def _cam_changed(self, _i):
        idx = self.cam.currentData()
        if idx is not None:
            self.on_camera(int(idx))

    def set_cameras(self, avail):
        self.cam.blockSignals(True)
        self.cam.clear()
        for i in avail:
            self.cam.addItem(f"Camera {i}", i)
        self.cam.blockSignals(False)

    def selected_camera(self) -> int:
        value = self.cam.currentData()
        return int(value) if value is not None else 0

    def set_source(self, label: str, kind: str):
        self.source_label.setText(label)
        self.btn_webcam.setVisible(kind == "offline")

    def set_recording(self, text: str, active: bool = False):
        prefix = "Recording: REC" if active else "Recording"
        self.recording_label.setText(f"{prefix} - {text}")

    def values(self):
        return (self.s_flip.value(), self.s_done.value(),
                self.s_dflip.value() * 0.1, self.s_ddone.value() * 0.1)


# ============================================================================
# Main window
# ============================================================================
STYLE = """
QWidget { color: #fff; font-family: 'Poppins'; }
QPushButton#icon {
    background: rgba(18,20,26,0.72); color:#fff;
    border:1px solid rgba(255,255,255,0.14); border-radius:16px; font-size:20px;
}
QPushButton#icon:hover { background: rgba(42,46,56,0.9); }
QPushButton#pill {
    background: rgba(18,20,26,0.72); color:#e8eaee;
    border:1px solid rgba(255,255,255,0.14); border-radius:18px;
    padding:8px 18px; font-size:14px; font-weight:600;
}
QPushButton#pill:hover { background: rgba(42,46,56,0.9); }
QFrame#panel {
    background: rgba(14,16,22,0.94);
    border:1px solid rgba(255,255,255,0.10); border-radius:22px;
}
QLabel#ptitle { font-size:20px; font-weight:700; }
QLabel#plabel { font-size:14px; color:#c9cdd6; }
QLabel#pval   { font-size:14px; color:#ffb020; font-weight:700; }
QLabel#phint  { font-size:12px; color:#8b909b; }
QLabel#source { font-size:13px; color:#ffffff; font-weight:600; }
QLabel#recording { font-size:12px; color:#9da3ae; }
QLabel#about  { font-size:10px; color:#5f6470; }
QPushButton#panelButton {
    background:rgba(255,255,255,0.07); color:#f3f4f6;
    border:1px solid rgba(255,255,255,0.14); border-radius:10px;
    padding:8px 10px; text-align:left; font-size:13px; font-weight:600;
}
QPushButton#panelButton:hover { background:rgba(255,176,32,0.18); border-color:#ffb020; }
QComboBox {
    background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.14);
    border-radius:10px; padding:6px 10px; font-size:14px;
}
QComboBox QAbstractItemView { background:#16181e; selection-background-color:#ffb020; }
QSlider::groove:horizontal { height:6px; border-radius:3px; background: rgba(255,255,255,0.16); }
QSlider::sub-page:horizontal { background:#ffb020; border-radius:3px; }
QSlider::add-page:horizontal { background: rgba(255,255,255,0.10); border-radius:3px; }
QSlider::handle:horizontal {
    width:20px; height:20px; margin:-7px 0; border-radius:10px;
    background:#fff; border:2px solid #ffb020;
}
"""


class MainWindow(QMainWindow):
    def __init__(self, autostart_threads=True, recorder=None):
        super().__init__()
        load_bundled_fonts()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(QSize(900, 600))
        self.resize(1180, 740)
        self.setStyleSheet(STYLE)

        self.shared = SharedFrame()
        self.canvas = OverlayCanvas()
        self.setCentralWidget(self.canvas)
        self.canvas.tapped.connect(self.on_tap)

        # --- overlaid controls (children of the canvas) ---
        self.btn_menu = self._icon_btn("menu.svg", self.toggle_panel)
        self.btn_full = self._icon_btn("fullscreen.svg", self.toggle_fullscreen)
        self.btn_flip = self._pill_btn("I FLIPPED IT", lambda: self.infer.force_side(1))
        self.btn_reset = self._pill_btn("RESTART", self.restart)

        self.panel = SettingsPanel(
            self.canvas,
            self.apply_params,
            self.set_camera,
            self.choose_offline_video,
            self.use_webcam,
        )
        self.panel.hide()
        self._panel_open = False
        self._panel_anim = QPropertyAnimation(self.panel, b"pos", self)
        self._panel_anim.setDuration(240)
        self._panel_anim.setEasingCurve(QEasingCurve.OutCubic)

        self.pending_start = False
        self.model_ready = False
        self.source_kind = "webcam"
        self.source_info = {
            "kind": "webcam",
            "camera_index": 0,
            "path": None,
            "label": "Webcam 0",
        }
        self.recorder = recorder or InterfaceRecorder(parent=self)

        # --- threads ---
        self.cam = FrameSourceThread(self.shared, index=0)
        self.cam.frame_qimage.connect(self.canvas.set_frame)
        self.cam.cameras.connect(self.panel.set_cameras)
        self.cam.source_changed.connect(self.on_source_changed)
        self.cam.source_ended.connect(self.on_source_ended)
        self.cam.error.connect(self.on_source_error)
        self.infer = InferenceThread(self.shared)
        self.infer.result.connect(self.canvas.set_result)
        self.infer.status.connect(self.on_status)

        self._relayout()
        if autostart_threads:
            self.cam.start()
            self.infer.start()

    # --- button construction ----------------------------------------------
    def _icon_btn(self, icon_name, slot):
        path = ICON_DIR / icon_name
        if not path.is_file():
            raise FileNotFoundError(f"Bundled icon missing: {path.name}")
        b = QPushButton("", self.canvas)
        b.setObjectName("icon")
        b.setIcon(QIcon(str(path)))
        b.setIconSize(QSize(24, 24))
        b.setFixedSize(48, 48)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _pill_btn(self, text, slot):
        b = QPushButton(text, self.canvas)
        b.setObjectName("pill")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(slot)
        b.hide()
        return b

    # --- overlay layout ---------------------------------------------------
    def _relayout(self):
        W = self.canvas.width()
        H = self.canvas.height()
        self.btn_menu.move(18, 18)
        self.btn_full.move(W - 18 - 48, 18)
        # panel: as tall as the window minus the margins
        pw, ph = 320, H - 92
        self.panel.resize(pw, ph)
        shown_x, hidden_x = 18, -pw - 8
        y = 78
        self.panel.move(shown_x if self._panel_open else hidden_x, y)
        self._panel_shown_pos = QPoint(shown_x, y)
        self._panel_hidden_pos = QPoint(hidden_x, y)
        # pill buttons at the bottom
        self.btn_reset.move(20, H - 20 - self.btn_reset.sizeHint().height())
        self.btn_flip.move(W - 20 - self.btn_flip.sizeHint().width(),
                           H - 20 - self.btn_flip.sizeHint().height())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._relayout()

    # --- actions ----------------------------------------------------------
    def on_status(self, s: str):
        if s == "loading":
            self.canvas.model_ready = False
        elif s == "ready":
            self.model_ready = True
            self.canvas.model_ready = True
            if self.pending_start:
                self.pending_start = False
                self.start_session()
        elif s.startswith("error:"):
            self.canvas.model_error = s[6:]
        self.canvas.update()

    def on_tap(self):
        if self.canvas.started:
            return
        if not self.model_ready:
            self.pending_start = True       # starts as soon as the model is ready
            return
        self.start_session()

    def start_session(self):
        self.infer.request_reset()
        self.canvas.set_started(True)
        self.canvas.set_result({
            "mode": "live",
            "side": 0,
            "phase": "pre_flip",
            "readiness": 0.0,
            "threshold": self.panel.s_flip.value() / 100.0,
            "dwell_frac": 0.0,
            "ready": False,
            "bbox": None,
            "no_pancake": False,
        })
        self.apply_params()
        self.infer.start_run()
        try:
            path = self.recorder.start(self, self.source_kind)
            self.panel.set_recording(path.name, active=True)
        except Exception as exc:  # noqa: BLE001
            self.panel.set_recording(f"error: {exc}")
        self.btn_flip.show()
        self.btn_reset.show()
        self._relayout()

    def restart(self):
        output = self.recorder.stop()
        if output is not None:
            self.panel.set_recording(f"saved to {output.parent.name}/{output.name}")
        elif getattr(self.recorder, "error", None):
            self.panel.set_recording(f"error: {self.recorder.error}")
        else:
            self.panel.set_recording("idle")
        self.infer.request_reset()
        self.canvas.set_started(False)
        self.infer.stop_run()
        self.btn_flip.hide()
        self.btn_reset.hide()

    def apply_params(self):
        flip, done, dflip, ddone = self.panel.values()
        self.infer.flip_pct = flip
        self.infer.done_pct = done
        self.infer.dwell_flip = dflip
        self.infer.dwell_done = ddone

    def set_camera(self, idx):
        self.restart()
        request = self.cam.request_camera(idx)
        self.source_kind = "webcam"
        self.source_info = {
            "kind": "webcam",
            "camera_index": request.camera_index,
            "path": None,
            "label": source_label(request),
        }
        self.panel.set_source(self.source_info["label"], "webcam")

    def choose_offline_video(self):
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Load offline video",
            str(APP_DIR),
            "Video (*.mp4 *.mov *.avi *.mkv *.webm *.m4v);;All files (*.*)",
        )
        if path:
            self.load_offline_video(path)

    def load_offline_video(self, path):
        request = SourceRequest.offline(path)
        self.restart()
        self.cam.request_video(request.path)
        self.source_kind = "offline"
        self.source_info = {
            "kind": "offline",
            "camera_index": 0,
            "path": request.path,
            "label": source_label(request),
        }
        self.panel.set_source(self.source_info["label"], "offline")

    def use_webcam(self):
        self.set_camera(self.panel.selected_camera())

    def on_source_changed(self, info: dict):
        self.source_kind = str(info.get("kind", "webcam"))
        self.source_info = dict(info)
        self.panel.set_source(
            str(info.get("label", "Webcam 0")),
            self.source_kind,
        )
        self.infer.request_reset()

    def on_source_ended(self):
        self.restart()
        self.panel.set_recording("video ended")

    def on_source_error(self, kind: str):
        if kind == "video":
            request = self.cam.requested_source
            self.source_kind = request.kind
            self.panel.set_source(source_label(request), request.kind)
            QMessageBox.warning(
                self,
                "Cannot open video",
                "The selected video cannot be opened. The previous source stays active.",
            )
        else:
            self.panel.set_source("Webcam not available - retrying...", "webcam")

    def toggle_panel(self):
        self._panel_open = not self._panel_open
        self.panel.show()
        self.panel.raise_()
        self._panel_anim.stop()
        self._panel_anim.setStartValue(self.panel.pos())
        self._panel_anim.setEndValue(self._panel_shown_pos if self._panel_open else self._panel_hidden_pos)
        self._panel_anim.start()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.btn_full.setIcon(QIcon(str(ICON_DIR / "fullscreen.svg")))
        else:
            self.showFullScreen()
            self.btn_full.setIcon(QIcon(str(ICON_DIR / "windowed.svg")))

    # --- keyboard ---------------------------------------------------------
    def keyPressEvent(self, ev):
        k = ev.key()
        if k == Qt.Key_F11:
            self.toggle_fullscreen()
        elif k == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()
            self.btn_full.setIcon(QIcon(str(ICON_DIR / "fullscreen.svg")))
        elif k in (Qt.Key_Space,) and not self.canvas.started:
            self.on_tap()
        elif k == Qt.Key_F and self.canvas.started:
            self.infer.force_side(1)
        elif k == Qt.Key_R:
            self.restart()
        elif k in (Qt.Key_Q,) and (ev.modifiers() & Qt.ControlModifier):
            self.close()
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev):
        self.recorder.stop()
        self.infer.stop()
        self.cam.stop()
        self.infer.wait(1500)
        self.cam.wait(1500)
        super().closeEvent(ev)


def main():
    selftest = "--selftest" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    win = MainWindow(autostart_threads=not selftest)
    win.show()
    if selftest:
        QTimer.singleShot(400, app.quit)   # checks UI construction without camera or model
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
