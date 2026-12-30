import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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
from ectfa.evaluate import _parser
from ectfa.preprocessing import WINDOW_SAMPLES, _band_features, build_patient_plan

HAS_TORCH = importlib.util.find_spec("torch") is not None


class CoreTests(unittest.TestCase):
    def test_alarm_mechanisms_and_default_coverage(self):
        self.assertAlmostEqual(AlarmConfig().minimum_prediction_coverage, 0.90)
        args = _parser().parse_args([
            "replay", "--scores", "s.csv", "--annotations", "a.csv",
            "--thresholds", "t.csv", "--output", "o.csv",
        ])
        self.assertAlmostEqual(args.minimum_prediction_coverage, 0.90)

        values = np.array([0.2, 0.5, 0.8])
        np.testing.assert_allclose(
            apply_adaptation_shift(values), np.log(values / (1 - values)) - np.log(2.0)
        )
        smoothed = causal_ema(
            [0.0, 10.0, 90.0, 110.0, 120.0],
            [1.0, 0.0, 0.0, 1.0, 0.5],
            ["a", "a", "a", "a", "b"],
            tau_seconds=100.0, max_gap_seconds=30.0, exclusions=[(100, 105)],
        )
        self.assertEqual(smoothed[0], 1.0)
        self.assertAlmostEqual(smoothed[2], 0.0)
        self.assertEqual(smoothed[4], 0.5)

        starts = alarm_episodes([0, 10, 100, 1801], [1, 1, 1, 1], 0.5, warning_seconds=1800)
        np.testing.assert_allclose(starts, [0, 1801])
        self.assertEqual(len(cluster_events([100.0, 200.0, 5000.0], [110.0, 210.0, 5010.0])), 2)
        bg = strict_background_intervals([(0, 50000)], [20000], [21000])
        self.assertAlmostEqual(interval_duration(bg), 20200.0)

        strict_res = evaluate_alarms(
            [500.0], [1.0], 0.5, [(0.0, 1530.0)], [1860.0], [1900.0],
            config=AlarmConfig(sph_seconds=60.0, sop_seconds=1800.0, minimum_prediction_coverage=0.90),
        )
        self.assertEqual(strict_res["event_count"], 0)

        th = enrollment_threshold(
            [10, 20, 30, 40], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1],
            [(0, 100000)], [(0, 100000)], warning_seconds=10,
        )
        self.assertEqual(th["status"], "eligible")

    def test_clinical_preprocessing_and_plan(self):
        rng = np.random.default_rng(7)
        features = _band_features(rng.standard_normal((2, 25, 5376), dtype=np.float32))
        self.assertEqual(features.shape, (2, 25, 20, 44))
        self.assertTrue(np.isfinite(features).all())

        w = WINDOW_SAMPLES
        runs = pd.DataFrame([
            {"label": 0, "start_sample": 0, "end_sample": 3 * w},
            {"label": 1, "start_sample": 4 * w, "end_sample": 6 * w},
            {"label": 1, "start_sample": 10 * w, "end_sample": 12 * w},
            {"label": 1, "start_sample": 16 * w, "end_sample": 18 * w},
        ])
        plan = build_patient_plan("S01", runs)
        self.assertFalse(plan["eligible"])
        self.assertEqual(plan["preictal_runs"], 3)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_models_splits_and_clinical_source_pool(self):
        import torch
        from ectfa.data import strict_split
        from ectfa.models import TCNBaseline, TFSNet, TemporalFrequencyTransformer
        from runners.train_clinical import _load_patients, _patient_source

        self.assertEqual(sum(p.numel() for p in TFSNet().parameters()), 7066)
        self.assertEqual(sum(p.numel() for p in TCNBaseline().parameters()), 19794)
        self.assertEqual(sum(p.numel() for p in TemporalFrequencyTransformer().parameters()), 162226)
        x = torch.zeros(2, 18, 20, 44)
        self.assertEqual(tuple(TFSNet()(x).shape), (2, 2))

        rows = [
            {"subject_norm": "01", "label": 1, "seizure_id": 1, "timestamp": pd.Timestamp("2020-01-01 00:10:00"), "time_to_onset_sec": 60},
            {"subject_norm": "01", "label": 1, "seizure_id": 2, "timestamp": pd.Timestamp("2020-01-01 01:10:00"), "time_to_onset_sec": 60},
            {"subject_norm": "01", "label": 0, "seizure_id": 0, "timestamp": pd.Timestamp("2020-01-01 00:00:00"), "time_to_onset_sec": np.nan},
            {"subject_norm": "01", "label": 0, "seizure_id": 0, "timestamp": pd.Timestamp("2020-01-01 02:00:00"), "time_to_onset_sec": np.nan},
        ]
        split = strict_split(pd.DataFrame(rows), "01")
        self.assertIsNotNone(split)
        self.assertTrue(set(split["first_pre"]).isdisjoint(set(split["future_pre"])))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pid, eligible, pos_idx in (("P01", True, [[0, 1], [2, 3]]), ("P02", True, [[0, 1], [2, 3]]), ("P03", False, [[0, 1], []])):
                pdir = root / pid
                pdir.mkdir()
                np.save(pdir / "features.npy", np.zeros((6, 25, 20, 44), dtype=np.float32))
                (pdir / "complete.json").write_text(json.dumps({"complete": True}), encoding="utf-8")
                (pdir / "plan.json").write_text(json.dumps({
                    "patient_id": pid, "eligible": eligible,
                    "positive_indices": pos_idx, "source_negative_indices": [[4, 5], [4, 5]],
                }), encoding="utf-8")
            loaded = _load_patients(root)
            self.assertEqual(len(loaded), 3)
            _, sy = _patient_source(loaded, "P01", cap=32, seed=42)
            self.assertEqual(len(sy), 12)


if __name__ == "__main__":
    unittest.main()
