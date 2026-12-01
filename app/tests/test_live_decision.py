from __future__ import annotations

import unittest

from engine.live_decision import ReadinessDecision


def state(**overrides):
    value = {
        "side": 0,
        "phase": "pre_flip",
        "progress": 0.25,
        "ready_prob": 0.10,
        "time_since_flip": 0.0,
        "side2_estimate_sec": 40.0,
    }
    value.update(overrides)
    return value


class ReadinessDecisionTests(unittest.TestCase):
    def test_side_one_uses_model_progress(self):
        decision = ReadinessDecision(step_sec=0.5)

        result = decision.update(
            state(progress=0.73),
            flip_thr=0.80,
            done_thr=0.80,
            dwell_sec=1.0,
            pancake_present=True,
        )

        self.assertAlmostEqual(result["readiness"], 0.73)
        self.assertEqual(result["source"], "model")

    def test_side_two_uses_model_progress_and_ready_probability(self):
        decision = ReadinessDecision(step_sec=0.5)

        result = decision.update(
            state(
                side=1,
                phase="post_flip",
                progress=0.42,
                ready_prob=0.68,
                time_since_flip=8.0,
                side2_estimate_sec=40.0,
            ),
            flip_thr=0.80,
            done_thr=0.80,
            dwell_sec=1.0,
            pancake_present=True,
        )

        self.assertAlmostEqual(result["readiness"], 0.68)
        self.assertEqual(result["source"], "model")

    def test_side_two_timer_is_only_a_gradual_fallback(self):
        decision = ReadinessDecision(step_sec=0.5)

        result = decision.update(
            state(
                side=1,
                phase="post_flip",
                progress=0.25,
                ready_prob=0.30,
                time_since_flip=36.0,
                side2_estimate_sec=40.0,
            ),
            flip_thr=0.80,
            done_thr=0.80,
            dwell_sec=1.0,
            pancake_present=True,
        )

        self.assertGreater(result["readiness"], 0.30)
        self.assertLess(result["readiness"], 0.90)
        self.assertEqual(result["source"], "model+fallback")

    def test_side_two_fallback_can_eventually_reach_remove_threshold(self):
        decision = ReadinessDecision(step_sec=0.5)

        result = decision.update(
            state(
                side=1,
                phase="post_flip",
                progress=0.20,
                ready_prob=0.18,
                time_since_flip=45.0,
                side2_estimate_sec=40.0,
            ),
            flip_thr=0.80,
            done_thr=0.80,
            dwell_sec=1.0,
            pancake_present=True,
        )

        self.assertGreaterEqual(result["readiness"], 0.80)
        self.assertEqual(result["source"], "model+fallback")

    def test_dwell_resets_as_soon_as_readiness_drops(self):
        decision = ReadinessDecision(step_sec=0.5)
        high = state(progress=0.90)

        first = decision.update(high, 0.80, 0.80, 1.0, pancake_present=True)
        low = decision.update(state(progress=0.40), 0.80, 0.80, 1.0, pancake_present=True)
        third = decision.update(high, 0.80, 0.80, 1.0, pancake_present=True)

        self.assertAlmostEqual(first["dwell_frac"], 0.5)
        self.assertEqual(low["dwell_frac"], 0.0)
        self.assertAlmostEqual(third["dwell_frac"], 0.5)
        self.assertFalse(third["ready"])

    def test_missing_pancake_pauses_decision_and_clears_dwell(self):
        decision = ReadinessDecision(step_sec=0.5)
        high = state(progress=0.95)
        decision.update(high, 0.80, 0.80, 1.0, pancake_present=True)

        missing = decision.update(
            high,
            0.80,
            0.80,
            1.0,
            pancake_present=False,
        )

        self.assertEqual(missing["dwell_frac"], 0.0)
        self.assertFalse(missing["ready"])
        self.assertEqual(missing["source"], "no_pancake")

    def test_transition_hides_previous_flip_alert(self):
        decision = ReadinessDecision(step_sec=0.5)
        high = state(progress=0.95)
        decision.update(high, 0.80, 0.80, 1.0, pancake_present=True)
        ready = decision.update(high, 0.80, 0.80, 1.0, pancake_present=True)
        self.assertTrue(ready["ready"])

        turning = decision.update(
            state(phase="transition", progress=0.95),
            0.80,
            0.80,
            1.0,
            pancake_present=True,
        )

        self.assertFalse(turning["ready"])
        self.assertEqual(turning["action"], "FLIPPING")


if __name__ == "__main__":
    unittest.main()
