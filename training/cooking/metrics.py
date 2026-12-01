"""
Evaluation metrics for the CNN+TCN model.

MetricAccumulator accumulates predictions vs targets over several batches and
produces side_accuracy, progress_mae, time_to_event_mae_sec and ready_f1.
quality_score combines the metrics into a single score used to select the best epoch.
"""
from __future__ import annotations

import numpy as np

def inverse_time(x: np.ndarray, mode: str) -> np.ndarray:
    """Convert log1p_seconds (the mode used in training) back to seconds; otherwise return unchanged."""
    return np.expm1(np.clip(x, 0.0, None)) if mode == "log1p_seconds" else x

class MetricAccumulator:
    """Accumulate predictions/targets over batches, then compute the metrics in `compute()`."""

    def __init__(self, time_mode="log1p_seconds", ready_thr=0.5):
        self.time_mode = time_mode
        self.ready_thr = ready_thr
        self.side_t, self.side_p = [], []
        self.prog_t, self.prog_p = [], []
        self.tte_t, self.tte_p = [], []
        self.ready_t, self.ready_p = [], []

    def update(self, out: dict, tgt: dict):
        s_t = tgt["side_label"].detach().cpu().numpy()
        s_p = out["side_logits"].argmax(1).detach().cpu().numpy()
        self.side_t.extend(s_t.tolist())
        self.side_p.extend(s_p.tolist())
        prog_mask = tgt.get("valid_progress_mask")
        prog_mask_np = prog_mask.detach().cpu().numpy() if prog_mask is not None else np.ones_like(s_t, dtype=float)
        prog_p_np = out["progress"].detach().cpu().numpy()
        prog_t_np = tgt["progress"].detach().cpu().numpy()
        # progress is evaluated only on samples with valid_progress_mask=1 (excludes transition)
        for tv, pv, mv in zip(prog_t_np, prog_p_np, prog_mask_np):
            if mv > 0.5:
                self.prog_t.append(float(tv))
                self.prog_p.append(float(pv))
        # times are converted back to seconds before computing the MAE
        ttf_t = inverse_time(tgt["time_to_flip"].detach().cpu().numpy(), self.time_mode)
        ttd_t = inverse_time(tgt["time_to_done"].detach().cpu().numpy(), self.time_mode)
        ttf_p = inverse_time(out["time_to_flip"].detach().cpu().numpy(), self.time_mode)
        ttd_p = inverse_time(out["time_to_done"].detach().cpu().numpy(), self.time_mode)
        # time_to_event: pick the applicable head based on the true side,
        # so the regression is evaluated separately from the phase error
        time_mask = (s_t == 0) | (s_t == 1)
        self.tte_t.extend(np.where(s_t[time_mask] == 0, ttf_t[time_mask], ttd_t[time_mask]).tolist())
        self.tte_p.extend(np.where(s_t[time_mask] == 0, ttf_p[time_mask], ttd_p[time_mask]).tolist())
        # clip the logit to avoid exp overflow/underflow on large values
        logit = np.clip(out["ready_logit"].detach().float().cpu().numpy(), -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logit))
        self.ready_t.extend(tgt["ready_label"].detach().cpu().numpy().astype(int).tolist())
        self.ready_p.extend((prob >= self.ready_thr).astype(int).tolist())

    def compute(self) -> dict:
        out = {}
        if self.side_t:
            out["side_accuracy"] = float((np.array(self.side_t) == np.array(self.side_p)).mean())
        if self.prog_t:
            out["progress_mae"] = float(np.mean(np.abs(np.array(self.prog_t) - np.array(self.prog_p))))
        if self.tte_t:
            out["time_to_event_mae_sec"] = float(np.mean(np.abs(np.array(self.tte_t) - np.array(self.tte_p))))
        if self.ready_t:
            rt, rp = np.array(self.ready_t), np.array(self.ready_p)
            # standard F1 from tp/fp/fn
            tp = int(((rt == 1) & (rp == 1)).sum())
            fp = int(((rt == 0) & (rp == 1)).sum())
            fn = int(((rt == 1) & (rp == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            out["ready_f1"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return out

def quality_score(metrics: dict) -> float:
    """Weighted score used to pick the best epoch: ready has the largest weight (0.40) because it is the main task."""
    side = float(metrics.get("side_accuracy", 0.0))
    # 1 - MAE mapped to [0, 1] (clamped at 0 so that MAE > 1 does not go negative)
    prog = max(0.0, 1.0 - float(metrics.get("progress_mae", 1.0)))
    # time-to-event normalized over 60 s: an MAE of 60 s -> 0, an MAE of 0 s -> 1
    tte = max(0.0, 1.0 - float(metrics.get("time_to_event_mae_sec", 60.0)) / 60.0)
    ready = float(metrics.get("ready_f1", 0.0))
    return 0.15 * side + 0.40 * ready + 0.30 * prog + 0.15 * tte
