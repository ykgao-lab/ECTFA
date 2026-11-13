import unittest

import numpy as np

from ectfa.alarms import (
    AlarmConfig,
    alarm_episodes,
    apply_adaptation_shift,
    causal_ema,
    cluster_events,
    enrollment_threshold,
    evaluate_alarms,
    interval_duration,
    strict_background_intervals,
)


class AlarmMechanismTests(unittest.TestCase):
    def test_adaptation_shift_preserves_order_and_uses_logit_offset(self):
        values = np.array([0.2, 0.5, 0.8])
        corrected = apply_adaptation_shift(values)
        expected = np.log(values / (1 - values)) - np.log(2.0)
        np.testing.assert_allclose(corrected, expected)
        self.assertTrue(np.all(np.diff(corrected) > 0))

    def test_ema_resets_at_recordings_gaps_and_exclusions(self):
        times = np.array([0.0, 10.0, 90.0, 110.0, 120.0])
        ids = np.array(["a", "a", "a", "a", "b"])
        values = np.array([1.0, 0.0, 0.0, 1.0, 0.5])
        smoothed = causal_ema(times, values, ids, tau_seconds=100.0, max_gap_seconds=30.0, exclusions=[(100, 105)])
        self.assertEqual(smoothed[0], 1.0)
        self.assertAlmostEqual(smoothed[2], 0.0)
        self.assertEqual(smoothed[3], 1.0)
        self.assertEqual(smoothed[4], 0.5)

    def test_lockout_merges_all_exceedances_in_active_warning(self):
        starts = alarm_episodes([0, 10, 100, 1801], [1, 1, 1, 1], 0.5, warning_seconds=1800)
        np.testing.assert_allclose(starts, [0, 1801])
        retrigger = alarm_episodes([0, 10, 100, 1900, 3801], [1, 1, 1, 1, 1], 0.5, warning_seconds=1800, retriggerable=True)
        np.testing.assert_allclose(retrigger, [0, 1900, 3801])

    def test_four_hour_background_exclusion(self):
        background = strict_background_intervals([(0, 50000)], [20000], [21000])
        self.assertEqual(background, [(0, 5600), (35400, 50000)])
        self.assertAlmostEqual(interval_duration(background), 20200.0)

    def test_event_cluster_and_positive_alarm_replay(self):
        clusters = cluster_events([100.0, 200.0, 5000.0], [110.0, 210.0, 5010.0], gap_seconds=3600)
        self.assertEqual(len(clusters), 2)
        config = AlarmConfig(sph_seconds=60, sop_seconds=300, minimum_prediction_coverage=0)
        result = evaluate_alarms(
            timestamps=[0, 100, 1000, 4930], smoothed_scores=[1, 0, 0, 1], threshold=0.5,
            observed=[(0, 6000)], onsets=[100, 5000], offsets=[110, 5010], config=config,
        )
        self.assertEqual(result["episodes"], 2)
        self.assertGreaterEqual(result["event_sensitivity"], 0.5)

    def test_enrollment_uses_both_classes(self):
        result = enrollment_threshold(
            timestamps=[10, 20, 30, 40], smoothed_scores=[0.1, 0.2, 0.8, 0.9], labels=[0, 0, 1, 1],
            observed=[(0, 100000)], background=[(0, 100000)], warning_seconds=10,
        )
        self.assertEqual(result["status"], "eligible")
        self.assertGreater(result["support_sensitivity"], 0)


if __name__ == "__main__":
    unittest.main()
