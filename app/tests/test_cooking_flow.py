from __future__ import annotations

import unittest

from engine.state_machine import CookingStateMachine


class CookingFlowTests(unittest.TestCase):
    def test_completed_flip_transition_moves_to_second_side(self):
        state = CookingStateMachine(
            side_switch_window=2,
            transition_threshold=0.5,
            smoothing_window=1,
            ready_window=1,
        )
        state.arm_flip()

        state.update([0.1, 0.1, 0.8], 0.4, 10.0, 20.0, 0.1)
        result = state.update([0.1, 0.8, 0.0], 0.4, 10.0, 20.0, 0.1)

        self.assertEqual(result["side"], 1)
        self.assertEqual(result["phase"], "post_flip")

    def test_transition_predictions_cannot_start_side_two_before_flip_is_armed(self):
        state = CookingStateMachine(
            side_switch_window=2,
            transition_threshold=0.5,
            smoothing_window=1,
            ready_window=1,
        )

        state.update([0.1, 0.1, 0.9], 0.2, 10.0, 20.0, 0.1)
        state.update([0.1, 0.1, 0.9], 0.2, 10.0, 20.0, 0.1)
        result = state.update([0.9, 0.1, 0.0], 0.2, 10.0, 20.0, 0.1)

        self.assertEqual(result["side"], 0)
        self.assertEqual(result["phase"], "pre_flip")

    def test_armed_transition_without_post_flip_confirmation_stays_on_side_one(self):
        state = CookingStateMachine(
            side_switch_window=2,
            transition_threshold=0.5,
            post_after_transition_threshold=0.42,
            smoothing_window=1,
            ready_window=1,
        )
        state.arm_flip()

        state.update([0.1, 0.1, 0.9], 0.2, 10.0, 20.0, 0.1)
        result = state.update([0.9, 0.05, 0.0], 0.2, 10.0, 20.0, 0.1)

        self.assertEqual(result["side"], 0)
        self.assertEqual(result["phase"], "pre_flip")

    def test_post_flip_class_alone_never_starts_side_two(self):
        state = CookingStateMachine(
            side_switch_window=2,
            smoothing_window=1,
            ready_window=1,
        )

        result = None
        for _ in range(8):
            result = state.update([0.05, 0.90, 0.05], 0.2, 10.0, 20.0, 0.1)

        self.assertEqual(result["side"], 0)
        self.assertEqual(result["phase"], "pre_flip")

    def test_manual_flip_moves_to_second_side(self):
        state = CookingStateMachine()

        state.force_side(1)
        result = state.update([0.1, 0.8, 0.0], 0.2, 10.0, 20.0, 0.1)

        self.assertEqual(result["side"], 1)
        self.assertEqual(result["phase"], "post_flip")


if __name__ == "__main__":
    unittest.main()
