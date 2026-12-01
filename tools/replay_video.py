"""Run Pancake Live's exact decision pipeline on a video, offline and frame-exact.

The app reads a webcam in real time on two threads. This script replays the
same loop on video time instead of wall-clock time: one crop feature every
``history_sec / num_frames`` seconds of video, one prediction every
``output_stride_sec`` seconds, the same YOLO cropper, model, state machine and
dwell-based decision, with the app's default FLIP and DONE thresholds. It
imports those pieces from ``app/`` rather than reimplementing them, so what it
writes is what the app would have shown at each instant.

Output: a CSV with one row per prediction step: time, phase, side, the
readiness shown in the ring, the raw readiness probability, progress, the two
time-to-event estimates, the phase probabilities, the hold fraction, whether
the prompt was on, and the last pancake box found by the cropper.

    python tools/replay_video.py dataset/samples/top/top_056.mp4 out.csv

Requires the app's dependencies (app/requirements.txt).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--app-dir", type=Path, default=ROOT / "app", help="Pancake Live folder")
    args = parser.parse_args()

    app_dir = args.app_dir.resolve()
    sys.path.insert(0, str(app_dir))
    sys.path.insert(0, str(app_dir / "engine"))
    import app as live  # noqa: E402  (the app module itself, so nothing is copied)
    from live_decision import ReadinessDecision  # noqa: E402
    from metrics import inverse_time  # noqa: E402

    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("replay")
    cfg, device, model, cropper = live.InferenceThread._load(None, logger)
    # The app's slider defaults: 80 % threshold and a 3 s hold for both prompts.
    flip_thr, done_thr, hold_flip, hold_done = 0.80, 0.80, 3.0, 3.0

    t_frames = int(cfg["sampling"]["num_frames_per_clip"])
    input_size = int(cfg["training"]["input_size"])
    feat_interval = max(0.05, float(cfg["sampling"]["history_sec"]) / max(1, t_frames))
    stride = float(cfg["prediction"]["output_stride_sec"])
    time_mode = cfg["targets"].get("time_regression_mode", "log1p_seconds")
    no_pancake_thr = int(cfg.get("display", {}).get("no_pancake_frames_threshold", 1))

    state = live.make_state_machine(cfg)
    decider = ReadinessDecision(step_sec=stride)
    feat_clip: deque = deque(maxlen=t_frames)
    cropper.reset()

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    next_feat = next_pred = 0.0
    no_pancake = 0
    bbox = None
    rows = []
    index = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        now = index / fps
        if now + 1e-9 >= next_feat:
            crop, info = cropper.crop_pancake(frame, frame_index=None)
            tensor = torch.from_numpy(live.normalize(crop, input_size)).permute(2, 0, 1).unsqueeze(0).float().to(device)
            with torch.inference_mode():
                live.append_feature_with_initial_padding(feat_clip, model.extract_features(tensor).squeeze(0))
            no_pancake = no_pancake + 1 if info.get("used_fallback") else 0
            if info.get("bbox"):
                bbox = [int(v) for v in info["bbox"]]
            next_feat += feat_interval
        if len(feat_clip) == t_frames and now + 1e-9 >= next_pred:
            seq = torch.stack(list(feat_clip), 0).unsqueeze(0)
            with torch.inference_mode():
                out = model.forward_features(seq, camera_view_id=None)
            side_prob = torch.softmax(out["side_logits"], 1)[0].cpu().numpy()
            ttf = float(inverse_time(np.array([out["time_to_flip"].cpu().item()]), time_mode)[0])
            ttd = float(inverse_time(np.array([out["time_to_done"].cpu().item()]), time_mode)[0])
            ready_prob = float(torch.sigmoid(out["ready_logit"]).cpu().item())
            progress = float(out["progress"].cpu().item())
            st = state.update(side_prob, progress, ttf, ttd, ready_prob)
            side = int(st.get("side", 0))
            dec = decider.update(
                st,
                flip_thr,
                done_thr,
                hold_flip if side == 0 else hold_done,
                pancake_present=no_pancake < no_pancake_thr,
            )
            if side == 0 and dec["ready"]:
                state.arm_flip()
            rows.append(
                {
                    "t": round(now, 2),
                    "phase": st.get("phase"),
                    "side": side,
                    "readiness": round(float(dec["readiness"]), 4),
                    "threshold": round(float(dec["threshold"]), 4),
                    "hold": round(float(dec["dwell_frac"]), 4),
                    "prompt": int(bool(dec["ready"])),
                    "ready_prob": round(ready_prob, 4),
                    "progress": round(progress, 4),
                    "time_to_flip": round(ttf, 2),
                    "time_to_done": round(ttd, 2),
                    "phase_probs": " ".join(f"{p:.4f}" for p in side_prob),
                    "bbox": " ".join(map(str, bbox)) if bbox else "",
                }
            )
            next_pred += stride
    cap.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    first = {s: next((r["t"] for r in rows if r["prompt"] and r["side"] == s), None) for s in (0, 1)}
    print(f"{len(rows)} steps on {device}; FLIP first shown at {first[0]} s, DONE first shown at {first[1]} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
