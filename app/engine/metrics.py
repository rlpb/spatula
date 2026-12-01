from __future__ import annotations

import numpy as np


def inverse_time(x: np.ndarray, mode: str) -> np.ndarray:
    return np.expm1(np.clip(x, 0.0, None)) if mode == "log1p_seconds" else x


class MetricAccumulator:
    def __init__(self, time_mode: str = "log1p_seconds", ready_thr: float = 0.5):
        self.time_mode = time_mode
        self.ready_thr = ready_thr
        self.reset()

    def reset(self):
        self.side_t = []
        self.side_p = []
        self.prog_t = []
        self.prog_p = []
        self.tte_t = []
        self.tte_p = []
        self.ready_t = []
        self.ready_p = []

    def update(self, out: dict, tgt: dict):
        s_t = tgt["side_label"].detach().cpu().numpy()
        s_p = out["side_logits"].argmax(1).detach().cpu().numpy()
        self.side_t.extend(s_t.tolist())
        self.side_p.extend(s_p.tolist())
        prog_mask = tgt.get("valid_progress_mask")
        prog_mask_np = prog_mask.detach().cpu().numpy() if prog_mask is not None else np.ones_like(s_t, dtype=float)
        prog_p_np = out["progress"].detach().cpu().numpy()
        prog_t_np = tgt["progress"].detach().cpu().numpy()
        for tv, pv, mv in zip(prog_t_np, prog_p_np, prog_mask_np):
            if mv > 0.5:
                self.prog_t.append(float(tv))
                self.prog_p.append(float(pv))
        ttf_t = inverse_time(tgt["time_to_flip"].detach().cpu().numpy(), self.time_mode)
        ttd_t = inverse_time(tgt["time_to_done"].detach().cpu().numpy(), self.time_mode)
        ttf_p = inverse_time(out["time_to_flip"].detach().cpu().numpy(), self.time_mode)
        ttd_p = inverse_time(out["time_to_done"].detach().cpu().numpy(), self.time_mode)
        time_mask = ((s_t == 0) | (s_t == 1))
        self.tte_t.extend(np.where(s_t[time_mask] == 0, ttf_t[time_mask], ttd_t[time_mask]).tolist())
        self.tte_p.extend(np.where(s_t[time_mask] == 0, ttf_p[time_mask], ttd_p[time_mask]).tolist())
        # .float(): under autocast the logit is float16, where exp(30)
        # overflows (max ~65504). In float32 the +-30 clip is safe.
        logit = np.clip(out["ready_logit"].detach().float().cpu().numpy(), -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logit))
        self.ready_t.extend(tgt["ready_label"].detach().cpu().numpy().astype(int).tolist())
        self.ready_p.extend((prob >= self.ready_thr).astype(int).tolist())

    def compute(self) -> dict:
        out = {}
        if self.side_t:
            st = np.array(self.side_t)
            sp = np.array(self.side_p)
            out["side_accuracy"] = float((st == sp).mean())
        if self.prog_t:
            out["progress_mae"] = float(np.mean(np.abs(np.array(self.prog_t) - np.array(self.prog_p))))
        if self.tte_t:
            out["time_to_event_mae_sec"] = float(np.mean(np.abs(np.array(self.tte_t) - np.array(self.tte_p))))
        if self.ready_t:
            rt = np.array(self.ready_t)
            rp = np.array(self.ready_p)
            tp = int(((rt == 1) & (rp == 1)).sum())
            fp = int(((rt == 0) & (rp == 1)).sum())
            fn = int(((rt == 1) & (rp == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            out["ready_f1"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return out
