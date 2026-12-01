from __future__ import annotations

from collections import deque

import numpy as np


class CookingStateMachine:
    def __init__(
        self,
        side_switch_window=4,
        side_switch_threshold=0.58,
        smoothing_window=8,
        ready_window=4,
        ready_threshold=0.60,
        ready_time_sec=8.0,
        transition_threshold=0.45,
        post_after_transition_threshold=0.42,
        progress_alpha=0.35,
        max_progress_rise_per_step=0.08,
        max_progress_drop_per_step=0.03,
        ready_off_threshold=0.35,
        ready_min_progress=0.70,
        ready_threshold_done=None,
        step_sec=0.5,
        typical_side2_sec=45.0,
        side_recover_threshold=0.75,
        side_recover_window_sec=18.0,
        side2_intercept=13.7,
        side2_slope=0.54,
        side2_from_side1=True,
    ):
        # Update cadence (= output_stride_sec) and typical side 2 duration:
        # used by the time-based fallback for the DONE decision (the side that
        # cooks face down is hidden from the camera).
        self.step_sec = float(step_sec)
        self.typical_side2_sec = float(typical_side2_sec)
        # Side 2 duration is estimated from the OBSERVED side 1 duration
        # (correlation ~0.70 in the data): side2 ~ intercept + slope * side1_duration.
        # Much better than a fixed value (MAE 13 s vs 18.6 s). Computed at flip time.
        self.side2_intercept = float(side2_intercept)
        self.side2_slope = float(side2_slope)
        self.side2_from_side1 = bool(side2_from_side1)
        # Recovery from a wrong switch: if right after moving to side 2 the
        # model clearly says PRE (side 1), it was a false flip -> go back to
        # side 1. Only within a short window, so that real flips (which stay on
        # side 2 even if a few later frames look like pre) do not oscillate.
        self.side_recover_threshold = float(side_recover_threshold)
        self.side_recover_window_sec = float(side_recover_window_sec)
        self.side_switch_window = int(side_switch_window)
        self.side_switch_threshold = float(side_switch_threshold)
        self.smoothing_window = int(smoothing_window)
        self.ready_window = int(ready_window)
        # Ready thresholds PER SIDE: the flip (side 0) is predictable (visible
        # surface), DONE (side 1) is harder (the cooking side is hidden
        # underneath) and needs a lower threshold. Set by the calibration step.
        self.ready_threshold = float(ready_threshold)
        self.ready_threshold_done = float(ready_threshold_done) if ready_threshold_done is not None else float(ready_threshold)
        self.ready_time_sec = float(ready_time_sec)
        self.transition_threshold = float(transition_threshold)
        self.post_after_transition_threshold = float(post_after_transition_threshold)
        self.progress_alpha = float(progress_alpha)
        self.max_progress_rise = float(max_progress_rise_per_step)
        self.max_progress_drop = float(max_progress_drop_per_step)
        self.ready_off_threshold = float(ready_off_threshold)
        self.ready_min_progress = float(ready_min_progress)
        self.reset()

    def reset(self):
        self.side = 0
        self.flip_armed = False
        self.in_transition = False
        self.seen_transition = False
        self.post_buf = deque(maxlen=self.side_switch_window)
        self.pre_buf = deque(maxlen=self.side_switch_window)
        self.transition_buf = deque(maxlen=self.side_switch_window)
        self.prog_buf = deque(maxlen=self.smoothing_window)
        self.tte_buf = deque(maxlen=self.smoothing_window)
        self.ready_buf = deque(maxlen=self.ready_window)
        self.progress_state = 0.0
        self.ready_latched = False
        self.steps_post = 0  # updates since the last flip (for the time-based countdown)
        self.steps_pre = 0   # updates on side 1 (to measure the side 1 duration)

    def force_side(self, side: int):
        """Manually override the side (live safety net when the model is wrong
        in a kitchen it has never seen)."""
        self.side = 1 if int(side) >= 1 else 0
        self.flip_armed = False
        self.seen_transition = self.side == 1
        self._reset_side_state()

    def arm_flip(self):
        """Enable automatic flip detection after the FLIP alert."""
        if self.side == 0:
            self.flip_armed = True

    def _smooth_progress(self, raw_progress: float, freeze: bool) -> float:
        if freeze:
            return self.progress_state
        self.prog_buf.append(float(np.clip(raw_progress, 0.0, 1.0)))
        raw = float(np.mean(self.prog_buf))
        if self.progress_state <= 0.0:
            self.progress_state = raw
            return self.progress_state
        blended = self.progress_alpha * raw + (1.0 - self.progress_alpha) * self.progress_state
        lo = self.progress_state - self.max_progress_drop
        hi = self.progress_state + self.max_progress_rise
        self.progress_state = float(np.clip(blended, lo, hi))
        self.progress_state = float(np.clip(self.progress_state, 0.0, 1.0))
        return self.progress_state

    def _reset_side_state(self):
        self.in_transition = False
        self.post_buf.clear()
        self.pre_buf.clear()
        self.transition_buf.clear()
        self.prog_buf.clear()
        self.tte_buf.clear()
        self.ready_buf.clear()
        self.progress_state = 0.0
        self.ready_latched = False
        self.steps_post = 0

    def _maybe_switch_side(self, post_prob: float, transition_prob: float, pre_prob: float):
        """The side 1 -> side 2 switch is driven by the FLIP EVENT (transition
        class), not by the 'post' class: with this model the post-flip state is
        often still read as pre (weak post class), while the transition class
        peaks sharply and reliably during the flip. Therefore there is no
        switch on 'post' alone and no recovery: side 2 starts once a sustained
        transition (flip) has been seen AND has ended.
        """
        if self.side != 0:
            return
        if not self.flip_armed:
            self.in_transition = False
            self.seen_transition = False
            self.post_buf.clear()
            self.pre_buf.clear()
            self.transition_buf.clear()
            return

        self.transition_buf.append(float(transition_prob))
        self.post_buf.append(float(post_prob))
        self.pre_buf.append(float(pre_prob))
        transition_mean = float(np.mean(self.transition_buf)) if self.transition_buf else transition_prob
        post_mean = float(np.mean(self.post_buf)) if self.post_buf else post_prob
        pre_mean = float(np.mean(self.pre_buf)) if self.pre_buf else pre_prob
        was_in_transition = self.in_transition
        self.in_transition = transition_mean >= self.transition_threshold
        if self.in_transition:
            self.seen_transition = True
        # flip completed: was in transition, no longer is -> moved to side 2
        confirmed_post = (
            post_mean >= self.post_after_transition_threshold
            and post_mean > pre_mean
        )
        if self.seen_transition and was_in_transition and not self.in_transition and confirmed_post:
            # estimate the side 2 duration from the OBSERVED side 1 duration
            if self.side2_from_side1:
                side1_dur = self.steps_pre * self.step_sec
                self.typical_side2_sec = float(np.clip(self.side2_intercept + self.side2_slope * side1_dur, 10.0, 180.0))
            self.side = 1
            self.flip_armed = False
            self._reset_side_state()
            self.seen_transition = True  # a flip has happened
        elif self.seen_transition and was_in_transition and not self.in_transition:
            # Incomplete event: the new side was not confirmed.
            self.seen_transition = False
            self.transition_buf.clear()

    def _ready(self, ready_prob: float, tte: float, progress: float) -> bool:
        if self.in_transition:
            return False
        # Per-side threshold. There is no AND gate on progress >= 0.70: on side 1
        # (DONE) the progress read from the video is unreliable (hidden side)
        # and would always block the trigger. The calibrated per-side threshold
        # plus the windowed latch already provide stability.
        thr = self.ready_threshold if self.side == 0 else self.ready_threshold_done
        self.ready_buf.append(1 if float(ready_prob) >= thr else 0)
        enough = len(self.ready_buf) == self.ready_window and sum(self.ready_buf) >= max(1, self.ready_window // 2 + 1)
        if enough:
            self.ready_latched = True
        if self.ready_latched and float(ready_prob) < 0.6 * thr:  # hysteresis relative to the side threshold
            self.ready_latched = False
        return self.ready_latched

    def update(self, phase_probs, progress: float, time_to_flip: float, time_to_done: float, ready_prob: float) -> dict:
        probs = np.asarray(phase_probs, dtype=np.float32).reshape(-1)
        if probs.size < 3:
            probs = np.pad(probs, (0, 3 - probs.size), constant_values=0.0)
        pre_prob, post_prob, transition_prob = [float(x) for x in probs[:3]]
        self._maybe_switch_side(post_prob, transition_prob, pre_prob)
        freeze = self.in_transition
        prog = self._smooth_progress(progress, freeze=freeze)
        raw_tte = float(time_to_done if self.side == 1 else time_to_flip)
        if np.isfinite(raw_tte) and not freeze:
            self.tte_buf.append(raw_tte)
        tte = float(np.mean(self.tte_buf)) if self.tte_buf else raw_tte
        ready = self._ready(ready_prob, tte, prog)
        if self.side == 0 and not freeze:
            self.steps_pre += 1   # measures the side 1 duration (to estimate side 2)
        if self.side == 1 and not freeze:
            self.steps_post += 1
        if self.side == 1:
            # Side 2 cooks hidden from view: the visual countdown is unreliable.
            # A time-based estimate (typical side 2 duration) is used as a
            # fallback; the visual signal, if it fires, still triggers DONE earlier.
            time_since_flip = self.steps_post * self.step_sec
            tte = max(0.0, self.typical_side2_sec - time_since_flip)
            ready = ready or (time_since_flip >= self.typical_side2_sec)
        if self.in_transition:
            action = "FLIPPING"
        elif self.side == 0:
            action = "FLIP NOW" if ready else "FLIP IN"
        else:
            action = "DONE NOW" if ready else "DONE IN"
        return {
            "side": self.side,
            "phase": "transition" if self.in_transition else ("post_flip" if self.side == 1 else "pre_flip"),
            "progress": prog,
            "tte": tte,
            "ready_prob": float(ready_prob),
            "ready": ready,
            "action": action,
            "pre_prob": pre_prob,
            "post_prob": post_prob,
            "transition_prob": transition_prob,
            "time_since_flip": self.steps_post * self.step_sec,
            "side2_estimate_sec": self.typical_side2_sec,
            "flip_armed": self.flip_armed,
        }
