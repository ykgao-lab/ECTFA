#!/usr/bin/env python3
"""Reproduce the fixed-threshold CHB-MIT alarm sensitivity analysis.

The alarm endpoint is a secondary six-patient analysis in the TIM paper. The
source model and event-1 adaptation are identical to ``run_chb_confirmatory``;
only the causal thresholding layer is added. A threshold of 0.5, a trailing
three-window majority filter, three-window persistence, and a five-window
refractory period are fixed before future-event labels are read.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_chb_confirmatory import (
    FeatureStore,
    TFSNet,
    balanced_event,
    fit_normalization,
    predict,
    set_seed,
    source_rows,
    strict_split,
    train_model,
)


DEFAULT_TARGETS = ["02", "13", "18", "20", "21", "22"]
DEFAULT_SEEDS = [20260834, 20260835, 20260836, 20260837, 20260838]
THRESHOLD = 0.5
MAJORITY_WINDOW = 3
MIN_POSITIVE_WINDOWS = 3
REFRACTORY_WINDOWS = 5


def majority_vote(values: np.ndarray, width: int = MAJORITY_WINDOW) -> np.ndarray:
    """Causal trailing majority vote (no future window is consulted)."""
    values = np.asarray(values, dtype=bool)
    cumulative = np.concatenate(([0], np.cumsum(values.astype(np.int64))))
    output = np.zeros(len(values), dtype=bool)
    required = width // 2 + 1
    for index in range(len(values)):
        start = max(0, index - width + 1)
        output[index] = cumulative[index + 1] - cumulative[start] >= required
    return output


def sustained(values: np.ndarray, minimum: int = MIN_POSITIVE_WINDOWS) -> np.ndarray:
    values = np.asarray(values, dtype=bool)
    output = np.zeros(len(values), dtype=bool)
    run = 0
    for index, value in enumerate(values):
        run = run + 1 if value else 0
        output[index] = run >= minimum
    return output


def rising_edge(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=bool)
    return values & ~np.concatenate(([False], values[:-1]))


def refractory(values: np.ndarray, windows: int = REFRACTORY_WINDOWS) -> np.ndarray:
    values = np.asarray(values, dtype=bool)
    output = np.zeros(len(values), dtype=bool)
    next_allowed = 0
    for index, value in enumerate(values):
        if value and index >= next_allowed:
            output[index] = True
            next_allowed = index + windows + 1
    return output


def trigger(scores: np.ndarray) -> np.ndarray:
    binary = np.asarray(scores, dtype=float) >= THRESHOLD
    return refractory(rising_edge(sustained(majority_vote(binary))))


def bootstrap(values: np.ndarray, seed: int, draws: int = 50000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def alarm_metrics(test: pd.DataFrame, scores: np.ndarray, target: str, seed: int, method: str) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Apply alarms separately within recordings and summarize future events."""
    frame = test.copy().reset_index(drop=True)
    frame["risk"] = np.asarray(scores, dtype=float)
    frame["alarm"] = False
    record_column = "record_id" if "record_id" in frame.columns else "recording_id"
    for _, group in frame.groupby(record_column, sort=False):
        positions = group.index.to_numpy(np.int64)
        frame.loc[positions, "alarm"] = trigger(group.risk.to_numpy(float))

    event_rows: list[dict[str, object]] = []
    lead_times: list[float] = []
    for event_id, group in frame[frame.label.eq(1)].groupby("seizure_id", sort=True):
        alarm_positions = group.index[group.alarm].to_numpy(np.int64)
        detected = len(alarm_positions) > 0
        lead = float("nan")
        if detected and "time_to_onset_sec" in group:
            onset = pd.to_datetime(group.start_time, errors="coerce") + pd.to_timedelta(group.time_to_onset_sec, unit="s")
            alarm_time = pd.to_datetime(frame.loc[int(alarm_positions[0]), "start_time"], errors="coerce")
            if not pd.isna(onset.median()) and not pd.isna(alarm_time):
                lead = float((onset.median() - alarm_time).total_seconds())
                lead_times.append(lead)
        event_rows.append({
            "target_subject": target, "seed": seed, "method": method,
            "future_event": str(event_id), "test_windows": int(len(group)),
            "positive_windows": int(len(group)), "event_detected": bool(detected),
            "window_sensitivity": float((group.risk.to_numpy(float) >= THRESHOLD).mean()),
            "lead_time_sec": lead,
        })

    negative = frame[frame.label.eq(0)]
    if {"start_time", "end_time"}.issubset(negative.columns):
        duration = (pd.to_datetime(negative.end_time, errors="coerce") - pd.to_datetime(negative.start_time, errors="coerce")).dt.total_seconds()
        monitored_hours = float(duration.clip(lower=0).sum() / 3600.0)
    else:
        monitored_hours = float("nan")
    negative_bursts = int(negative.alarm.sum())
    event_detected = [row["event_detected"] for row in event_rows]
    summary = {
        "target_subject": target, "seed": seed, "method": method,
        "future_events": len(event_rows),
        "event_sensitivity": float(np.mean(event_detected)) if event_detected else float("nan"),
        "window_sensitivity": float((frame.loc[frame.label.eq(1), "risk"].to_numpy(float) >= THRESHOLD).mean()),
        "median_lead_time_sec": float(np.median(lead_times)) if lead_times else float("nan"),
        "mean_lead_time_sec": float(np.mean(lead_times)) if lead_times else float("nan"),
        "negative_alarm_bursts": negative_bursts,
        "negative_monitored_hours": monitored_hours,
        "false_alarm_rate_per_hour_proxy": float(negative_bursts / monitored_hours) if monitored_hours > 0 else float("nan"),
        "threshold": THRESHOLD, "majority_window": MAJORITY_WINDOW,
        "min_positive_windows": MIN_POSITIVE_WINDOWS, "refractory_windows": REFRACTORY_WINDOWS,
        "recording_relative_far_proxy": True, "far_per_hour_admissible": False,
        "test_used_for_selection": False,
    }
    frame["recording_relative_far_proxy"] = True
    frame["test_used_for_selection"] = False
    return pd.DataFrame(event_rows), summary, frame


def run(args: argparse.Namespace) -> None:
    store = FeatureStore(Path(args.feature_root))
    targets = [str(value).zfill(2) for value in args.targets]
    seeds = [int(value) for value in args.seeds]
    splits = {target: strict_split(store.meta, target) for target in targets}
    eligible = [(target, split) for target, split in splits.items() if split is not None]
    if not eligible:
        raise SystemExit("no eligible target patient")
    all_subjects = sorted(store.meta.subject_norm.dropna().unique().tolist())
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    event_frames: list[pd.DataFrame] = []
    patient_rows: list[dict[str, object]] = []
    window_frames: list[pd.DataFrame] = []
    labels = store.meta.label.to_numpy(np.int64)
    for seed in seeds:
        for target_index, (target, split) in enumerate(eligible):
            train_rows = source_rows(store.meta, [subject for subject in all_subjects if subject != target], np.random.default_rng(seed + target_index * 100), args.source_event_cap)
            mean, spread = fit_normalization(store, train_rows)
            set_seed(seed + target_index)
            source_model = train_model(TFSNet(), store, train_rows, labels[train_rows], mean, spread, epochs=args.source_epochs, batch_size=args.batch_size, seed=seed + target_index, lr=8e-4, device=device)
            adapt_rows, adapt_y = balanced_event(split["first_pre"], split["support_neg"], np.random.default_rng(seed + 17 + target_index), cap=256)
            adapted_model = train_model(copy.deepcopy(source_model), store, adapt_rows, adapt_y, mean, spread, epochs=args.adaptation_epochs, batch_size=args.batch_size, seed=seed + 53 + target_index, lr=3e-4, device=device)
            test_rows = np.concatenate([split["future_pre"], split["future_neg"]])
            test = store.meta.iloc[test_rows].copy()
            test["label"] = labels[test_rows]
            sort_columns = [column for column in ("record_id", "start_time", "feature_store_index") if column in test.columns]
            if sort_columns:
                test = test.sort_values(sort_columns)
            ordered_rows = test.index.to_numpy(np.int64)
            test = test.reset_index(drop=True)
            for method, model in (("tfsnet_source_only", source_model), ("tfsnet_full_adapt", adapted_model)):
                scores = predict(model, store, ordered_rows, mean, spread, device, args.batch_size)
                event_frame, patient, scored_test = alarm_metrics(test, scores, target, seed, method)
                event_frames.append(event_frame)
                patient_rows.append(patient)
                window = scored_test[[column for column in ("sample_id", "record_id", "seizure_id", "start_time", "end_time", "time_to_onset_sec", "label", "risk", "alarm") if column in scored_test.columns]].copy()
                window.insert(0, "target_subject", target)
                window.insert(1, "seed", seed)
                window.insert(2, "method", method)
                window_frames.append(window)
            print(f"seed={seed} target={target} done", flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    event = pd.concat(event_frames, ignore_index=True)
    patient_seed = pd.DataFrame(patient_rows)
    event.to_csv(out / "event_metrics.csv", index=False)
    patient_seed.to_csv(out / "patient_seed.csv", index=False)
    patient_summary = patient_seed.groupby(["target_subject", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("future_events", "first"),
        event_sensitivity=("event_sensitivity", "mean"),
        window_sensitivity=("window_sensitivity", "mean"),
        median_lead_time_sec=("median_lead_time_sec", "mean"),
        mean_lead_time_sec=("mean_lead_time_sec", "mean"),
        negative_alarm_bursts=("negative_alarm_bursts", "mean"),
        negative_monitored_hours=("negative_monitored_hours", "mean"),
        false_alarm_rate_per_hour_proxy=("false_alarm_rate_per_hour_proxy", "mean"),
    )
    patient_summary.to_csv(out / "patient_summary.csv", index=False)
    if window_frames:
        pd.concat(window_frames, ignore_index=True).to_csv(out / "window_predictions.csv", index=False)
    cohort_rows: list[dict[str, object]] = []
    for method, group in patient_summary.groupby("method", sort=True):
        row = {"method": method, "patients": int(group.target_subject.nunique()), "seeds": int(group.seeds.min()), "future_events": int(group.future_events.sum())}
        for metric, offset in (("event_sensitivity", 1), ("window_sensitivity", 2), ("median_lead_time_sec", 3), ("mean_lead_time_sec", 4), ("false_alarm_rate_per_hour_proxy", 5)):
            value, low, high = bootstrap(group[metric].to_numpy(float), 20261000 + offset)
            row.update({f"{metric}_mean": value, f"{metric}_ci95_low": low, f"{metric}_ci95_high": high})
        cohort_rows.append(row)
    cohort = pd.DataFrame(cohort_rows)
    cohort.to_csv(out / "cohort_bootstrap.csv", index=False)
    pivot = patient_summary.pivot(index="target_subject", columns="method", values=["event_sensitivity", "window_sensitivity", "false_alarm_rate_per_hour_proxy"])
    deltas = []
    for metric in ("event_sensitivity", "window_sensitivity", "false_alarm_rate_per_hour_proxy"):
        delta = pivot[(metric, "tfsnet_full_adapt")] - pivot[(metric, "tfsnet_source_only")]
        value, low, high = bootstrap(delta.to_numpy(float), 20261100 + len(deltas))
        deltas.append({"contrast": f"adapt_minus_source_{metric}", "mean_delta": value, "ci95_low": low, "ci95_high": high, "positive_patients": int((delta > 0).sum())})
    pd.DataFrame(deltas).to_csv(out / "paired_bootstrap.csv", index=False)
    (out / "run.json").write_text(json.dumps({
        "feature_root": str(Path(args.feature_root)), "targets": targets,
        "eligible_targets": [target for target, _ in eligible], "seeds": seeds,
        "source_event_cap": args.source_event_cap, "source_epochs": args.source_epochs,
        "adaptation_epochs": args.adaptation_epochs, "threshold": THRESHOLD,
        "majority_window": MAJORITY_WINDOW, "min_positive_windows": MIN_POSITIVE_WINDOWS,
        "refractory_windows": REFRACTORY_WINDOWS,
        "protocol": "source patients train; target event 1 adaptation; events 2+ future alarm test",
        "recording_relative_far_proxy": True, "far_per_hour_admissible": False,
        "test_used_for_selection": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(cohort.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--output-dir", default="chb_alarm_results")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--source-event-cap", type=int, default=128)
    parser.add_argument("--source-epochs", type=int, default=8)
    parser.add_argument("--adaptation-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
