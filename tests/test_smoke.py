import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT))

from ectfa.data import strict_split  # noqa: E402
from ectfa.models import (  # noqa: E402
    TCNBaseline,
    TFSNet,
    TemporalFrequencyTransformer,
)
from ectfa.preprocessing import _band_features  # noqa: E402


class ReleaseSmokeTests(unittest.TestCase):
    def test_parameter_counts_and_forward_shapes(self):
        self.assertEqual(sum(p.numel() for p in TFSNet().parameters()), 7066)
        self.assertEqual(sum(p.numel() for p in TemporalFrequencyTransformer().parameters()), 162226)
        self.assertEqual(sum(p.numel() for p in TCNBaseline().parameters()), 19794)
        x = torch.zeros(2, 18, 20, 44)
        self.assertEqual(tuple(TFSNet()(x).shape), (2, 2))
        self.assertEqual(tuple(TemporalFrequencyTransformer()(x).shape), (2, 2))
        self.assertEqual(tuple(TCNBaseline()(x).shape), (2, 2))

    def test_causal_split_has_distinct_support_and_future_rows(self):
        rows = []
        for seizure_id, start in [(1, "2020-01-01 00:10:00"), (2, "2020-01-01 01:10:00")]:
            for offset in (0, 1):
                rows.append({
                    "subject_norm": "01",
                    "label": 1,
                    "seizure_id": seizure_id,
                    "timestamp": pd.Timestamp(start) + pd.Timedelta(seconds=offset),
                    "time_to_onset_sec": 60,
                })
        rows.extend([
            {"subject_norm": "01", "label": 0, "seizure_id": 0,
             "timestamp": pd.Timestamp("2020-01-01 00:00:00"), "time_to_onset_sec": np.nan},
            {"subject_norm": "01", "label": 0, "seizure_id": 0,
             "timestamp": pd.Timestamp("2020-01-01 00:20:00"), "time_to_onset_sec": np.nan},
            {"subject_norm": "01", "label": 0, "seizure_id": 0,
             "timestamp": pd.Timestamp("2020-01-01 02:00:00"), "time_to_onset_sec": np.nan},
        ])
        split = strict_split(pd.DataFrame(rows), "01")
        self.assertIsNotNone(split)
        self.assertGreater(len(split["first_pre"]), 0)
        self.assertGreater(len(split["support_neg"]), 0)
        self.assertGreater(len(split["future_pre"]), 0)
        self.assertGreater(len(split["future_neg"]), 0)
        self.assertTrue(set(split["first_pre"]).isdisjoint(set(split["future_pre"])))

    def test_clinical_feature_shape(self):
        rng = np.random.default_rng(7)
        values = rng.standard_normal((1, 25, 5376), dtype=np.float32)
        features = _band_features(values)
        self.assertEqual(features.shape, (1, 25, 20, 44))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
