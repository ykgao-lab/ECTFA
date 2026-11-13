"""Preprocessing utilities for the clinical scalp-EEG interface.

The public clinical runner accepts an authorized raw-data directory and an
annotation table.  It keeps the recording-time roles explicit: the first
preictal event and strictly preceding interictal windows form enrollment
support, while later events and post-enrollment interictal windows form the
forward test stream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import resample_poly


RAW_RATE = 500
FEATURE_RATE = 256
CHANNELS = 25
WINDOW_SECONDS = 21
WINDOW_SAMPLES = RAW_RATE * WINDOW_SECONDS
CONTEXT_SAMPLES = RAW_RATE * 10
FRAME_SAMPLES = 2 * FEATURE_RATE
FRAME_STEP = FEATURE_RATE
FRAME_COUNT = 20
FEATURE_COUNT = 44
NOTCH_FREQUENCIES = (60.0, 120.0)
LINE_EXCLUSION = (57.0, 63.0)
BANDS = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 50.0),
         (50.0, 70.0), (70.0, 90.0), (90.0, 110.0), (110.0, 128.0))


def _evenly_spaced(values: np.ndarray, cap: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    if cap <= 0:
        raise ValueError("window cap must be positive")
    if len(values) <= cap:
        return values
    return values[np.linspace(0, len(values) - 1, cap, dtype=np.int64)]


def _candidate_windows(runs: pd.DataFrame, label: int, *, lower: int = 0,
                       upper: int | None = None) -> np.ndarray:
    candidates: list[np.ndarray] = []
    for row in runs.itertuples(index=False):
        if int(row.label) != label:
            continue
        start = max(int(row.start_sample), lower)
        end = int(row.end_sample) if upper is None else min(int(row.end_sample), upper)
        if end - start >= WINDOW_SAMPLES:
            candidates.append(np.arange(start, end - WINDOW_SAMPLES + 1,
                                         WINDOW_SAMPLES, dtype=np.int64))
    return np.concatenate(candidates) if candidates else np.empty(0, dtype=np.int64)


def build_patient_plan(patient_id: str, runs: pd.DataFrame, negative_cap: int = 120) -> dict:
    """Build the chronological feature-index plan for one patient."""
    required = {"label", "start_sample", "end_sample"}
    missing = required.difference(runs.columns)
    if missing:
        raise ValueError(f"annotation table missing columns: {sorted(missing)}")

    preictal = runs[runs["label"].eq(1)].sort_values("start_sample")
    starts = preictal["start_sample"].to_numpy(np.int64)
    ends = preictal["end_sample"].to_numpy(np.int64)
    positive = [
        np.arange(start, end - WINDOW_SAMPLES + 1, WINDOW_SAMPLES, dtype=np.int64)
        for start, end in zip(starts, ends)
    ]
    all_negative = _candidate_windows(runs, 0)
    source_negative = [_evenly_spaced(part, negative_cap)
                       for part in np.array_split(all_negative, max(len(positive), 1))]
    support_negative = _evenly_spaced(
        _candidate_windows(runs, 0, upper=int(starts[0])) if len(starts) else np.empty(0, np.int64),
        negative_cap,
    )
    enrollment_cutoff = int(ends[0] + 60 * RAW_RATE) if len(ends) else 0
    future_negative_all = _candidate_windows(runs, 0, lower=enrollment_cutoff)
    future_negative = [
        _evenly_spaced(part, negative_cap)
        for part in np.array_split(future_negative_all, max(len(positive) - 1, 1))
    ]

    reasons: list[str] = []
    if len(positive) < 3:
        reasons.append("fewer_than_three_preictal_runs")
    if any(len(values) == 0 for values in positive):
        reasons.append("preictal_run_shorter_than_window")
    if not len(support_negative):
        reasons.append("no_strict_prior_interictal_window")
    if any(len(values) == 0 for values in future_negative):
        reasons.append("no_future_interictal_comparison_windows")

    selected = np.unique(np.concatenate(
        positive + source_negative + [support_negative] + future_negative
    ) if positive else np.empty(0, dtype=np.int64))

    def indices(values: np.ndarray) -> list[int]:
        return np.searchsorted(selected, values).astype(int).tolist()

    return {
        "patient_id": str(patient_id),
        "eligible": not reasons,
        "exclusion_reasons": reasons,
        "preictal_runs": len(positive),
        "future_events": max(0, len(positive) - 1),
        "support_cutoff_sample": enrollment_cutoff,
        "first_preictal_start_sample": int(starts[0]) if len(starts) else None,
        "positive_indices": [indices(values) for values in positive],
        "source_negative_indices": [indices(values) for values in source_negative],
        "support_negative_indices": indices(support_negative),
        "future_negative_indices": [indices(values) for values in future_negative],
        "selected_start_samples": selected.tolist(),
    }


def _band_features(values: np.ndarray) -> np.ndarray:
    """Extract 8+8+28 spectral features from ``[N,C,5376]`` windows."""
    frames = np.stack(
        [values[..., start:start + FRAME_SAMPLES]
         for start in range(0, values.shape[-1] - FRAME_SAMPLES + 1, FRAME_STEP)],
        axis=2,
    ).astype(np.float32, copy=False)
    if frames.shape[2] != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} frames, got {frames.shape[2]}")
    frames = frames - frames.mean(axis=-1, keepdims=True, dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    frequencies = np.fft.rfftfreq(FRAME_SAMPLES, 1 / FEATURE_RATE)
    valid = ~((frequencies >= LINE_EXCLUSION[0]) & (frequencies <= LINE_EXCLUSION[1]))
    powers = np.stack([
        spectrum[..., (frequencies >= low) & (frequencies < high) & valid].sum(-1)
        for low, high in BANDS
    ], axis=-1) + 1e-8
    absolute = np.log(powers)
    relative = np.log(powers / (powers.sum(-1, keepdims=True) + 1e-8) + 1e-8)
    ratios = np.stack([
        absolute[..., first] - absolute[..., second]
        for first in range(8) for second in range(first + 1, 8)
    ], axis=-1)
    return np.concatenate([absolute, relative, ratios], axis=-1).astype(np.float32)


def _filter_and_resample(values: np.ndarray) -> np.ndarray:
    """Apply the harmonized 500-Hz to 256-Hz preprocessing operator."""
    if values.ndim != 2 or values.shape[1] < CHANNELS:
        raise ValueError(f"raw EEG must have shape [samples, >=25], got {values.shape}")
    signal = np.asarray(values[:, :CHANNELS], dtype=np.float64).T * 1e-6
    signal = resample_poly(signal, 64, 125, axis=-1)
    try:
        import mne
    except ImportError as error:
        raise RuntimeError(
            "clinical preprocessing requires mne; install requirements.txt first"
        ) from error
    for frequency in NOTCH_FREQUENCIES:
        signal = mne.filter.notch_filter(signal, FEATURE_RATE, [frequency], verbose="ERROR")
    return signal


def _process_window(raw: np.ndarray, start: int) -> np.ndarray:
    lower = max(0, start - CONTEXT_SAMPLES)
    upper = min(len(raw), start + WINDOW_SAMPLES + CONTEXT_SAMPLES)
    filtered = _filter_and_resample(raw[lower:upper])
    offset = int(round((start - lower) * FEATURE_RATE / RAW_RATE))
    window = filtered[:, offset:offset + WINDOW_SECONDS * FEATURE_RATE]
    if window.shape != (CHANNELS, WINDOW_SECONDS * FEATURE_RATE):
        raise ValueError(f"incomplete window at sample {start}: {window.shape}")
    return _band_features(window[None])[0]


def extract_features(raw: np.ndarray, starts: Iterable[int]) -> np.ndarray:
    """Extract features for selected raw-sample starts.

    Boundary windows are processed individually so that no samples outside the
    supplied recording are synthesized. Interior windows use the same causal
    operator and are intentionally kept in chronological order.
    """
    starts = np.asarray(list(starts), dtype=np.int64)
    if starts.size == 0:
        return np.empty((0, CHANNELS, FRAME_COUNT, FEATURE_COUNT), dtype=np.float32)
    output = np.empty((len(starts), CHANNELS, FRAME_COUNT, FEATURE_COUNT), dtype=np.float32)
    for index, start in enumerate(starts):
        output[index] = _process_window(raw, int(start))
    return output


def load_annotations(path: Path) -> pd.DataFrame:
    """Load and validate the public annotation schema."""
    annotations = pd.read_csv(path)
    required = {"patient_id", "label", "start_sample", "end_sample"}
    missing = required.difference(annotations.columns)
    if missing:
        raise ValueError(f"annotation table missing columns: {sorted(missing)}")
    annotations = annotations.copy()
    annotations["patient_id"] = annotations["patient_id"].astype(str)
    annotations["label"] = annotations["label"].astype(int)
    if not annotations["label"].isin([0, 1]).all():
        raise ValueError("annotation labels must be 0 or 1")
    for column in ("start_sample", "end_sample"):
        annotations[column] = annotations[column].astype(np.int64)
    if (annotations["end_sample"] <= annotations["start_sample"]).any():
        raise ValueError("annotation end_sample must be greater than start_sample")
    return annotations.sort_values(["patient_id", "start_sample"]).reset_index(drop=True)


def prepare_patient(raw_root: Path, patient_id: str, runs: pd.DataFrame,
                    features_dir: Path, max_windows: int | None = None) -> dict:
    """Prepare one patient and return a serializable preparation summary."""
    patient_dir = features_dir / str(patient_id)
    patient_dir.mkdir(parents=True, exist_ok=True)
    plan = build_patient_plan(patient_id, runs)
    starts = np.asarray(plan["selected_start_samples"], dtype=np.int64)
    if max_windows is not None:
        starts = starts[:max_windows]
    feature_path = patient_dir / ("features.npy" if max_windows is None else "features_pilot.npy")
    completion_path = patient_dir / ("complete.json" if max_windows is None else "pilot.json")
    if completion_path.exists() and feature_path.exists():
        return pd.read_json(completion_path, typ="series").to_dict()
    raw_path = raw_root / str(patient_id) / "X.npy"
    if not raw_path.exists():
        raise FileNotFoundError(f"missing raw EEG array: {raw_path}")
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    features = extract_features(raw, starts)
    np.save(feature_path, features)
    plan_path = patient_dir / "plan.json"
    plan_path.write_text(pd.Series(plan).to_json(indent=2) + "\n", encoding="utf-8")
    result = {
        "patient_id": str(patient_id), "eligible": bool(plan["eligible"]),
        "exclusion_reasons": plan["exclusion_reasons"], "windows": int(len(starts)),
        "feature_shape": list(features.shape), "dtype": str(features.dtype),
        "finite": bool(np.isfinite(features).all()), "complete": max_windows is None,
    }
    completion_path.write_text(pd.Series(result).to_json(indent=2) + "\n", encoding="utf-8")
    return result
