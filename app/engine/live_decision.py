from __future__ import annotations


class ReadinessDecision:
    """Turn the CookingStateMachine state into a per-side 'readiness %' and
    apply the THRESHOLD + DWELL (hold time) trigger.

    - Side 1 (pre-flip): R = progress = cooking percentage towards the flip
      (a visible, reliable signal).
    - Side 2 (post-flip): the model remains the main signal. The elapsed time
      relative to the estimated side duration only contributes gradually when
      the model lags far behind.

    Trigger: R must stay >= threshold for `dwell_sec` seconds -> FLIP/DONE NOW
    (latched, so the alert does not flicker). The state resets when the side
    changes.
    """

    GREEN = (80, 200, 60)
    AMBER = (40, 200, 255)
    BLUE = (235, 180, 60)

    def __init__(self, step_sec: float):
        self.step_sec = float(step_sec)
        self._dwell = 0.0
        self._side = 0
        self._latched = False

    def update(
        self,
        state: dict,
        flip_thr: float,
        done_thr: float,
        dwell_sec: float,
        pancake_present: bool = True,
    ) -> dict:
        side = int(state.get("side", 0))
        if side != self._side:  # side changed -> reset the trigger
            self._dwell = 0.0
            self._latched = False
            self._side = side

        if side == 0:
            readiness = float(state.get("progress", 0.0))
            threshold = float(flip_thr)
            source = "model"
        else:
            est = max(1.0, float(state.get("side2_estimate_sec", 45.0)))
            model_readiness = max(
                float(state.get("progress", 0.0)),
                float(state.get("ready_prob", 0.0)),
            )
            timer_readiness = min(
                1.0,
                max(0.0, float(state.get("time_since_flip", 0.0)) / est),
            )
            gap = timer_readiness - model_readiness
            if gap > 0.10:
                fallback_weight = min(1.0, max(0.0, (gap - 0.10) / 0.60))
                readiness = model_readiness + gap * fallback_weight
                source = "model+fallback"
            else:
                readiness = model_readiness
                source = "model"
            threshold = float(done_thr)

        readiness = min(1.0, max(0.0, readiness))
        in_transition = str(state.get("phase")) == "transition"
        if not pancake_present:
            self._dwell = 0.0
            source = "no_pancake"
        elif in_transition:
            self._dwell = 0.0
        elif readiness >= threshold:
            self._dwell = min(dwell_sec, self._dwell + self.step_sec)
        else:
            self._dwell = 0.0
        if pancake_present and not in_transition and (dwell_sec <= 0 or self._dwell >= dwell_sec):
            self._latched = True
        ready = self._latched and pancake_present and not in_transition
        dwell_frac = 1.0 if dwell_sec <= 0 else self._dwell / dwell_sec

        if in_transition:
            action, color = "FLIPPING", self.BLUE
        elif side == 0:
            action, color = ("FLIP NOW", self.GREEN) if ready else (f"FLIP {readiness * 100:.0f}%", self.AMBER)
        else:
            action, color = ("DONE NOW", self.GREEN) if ready else (f"DONE {readiness * 100:.0f}%", self.AMBER)

        return {
            "readiness": readiness,
            "threshold": threshold,
            "ready": ready,
            "dwell_frac": dwell_frac,
            "action": action,
            "color": color,
            "source": source,
        }
