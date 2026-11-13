"""Public alarm-analysis utilities for ECTFA."""

from .alarms import (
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
from .data import (
    FeatureStore, balanced_event, batch_tensor, fit_normalization,
    fit_source_normalization, source_rows, source_subjects, strict_split,
)
from .models import CPURandomDropout, TCNBaseline, TFSNet, TemporalFrequencyTransformer
from .statistics import bootstrap
from .training import predict, set_seed, train_ectfa, train_model

__all__ = [
    "AlarmConfig",
    "alarm_episodes",
    "apply_adaptation_shift",
    "causal_ema",
    "cluster_events",
    "enrollment_threshold",
    "evaluate_alarms",
    "interval_duration",
    "strict_background_intervals",
    "FeatureStore", "balanced_event", "batch_tensor", "fit_normalization",
    "fit_source_normalization", "source_rows", "source_subjects", "strict_split",
    "CPURandomDropout", "TCNBaseline", "TFSNet", "TemporalFrequencyTransformer",
    "bootstrap", "predict", "set_seed", "train_ectfa", "train_model",
]
