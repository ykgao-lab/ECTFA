#!/usr/bin/env python3
"""Run the external self-collected EEG sensitivity analysis.

Each patient directory must contain ``Pre_concat.npy`` with shape
``[events*windows, channels, samples]`` and ``Inter.npy`` with shape
``[events, windows, channels, samples]``.  The released interface is
event-aligned rather than a continuous monitoring stream, so this script
reports discrimination only and does not infer a clinical FAR/h.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from run_chb_confirmatory import TFSNet, predict, train_model


@dataclass
class Patient:
    patient_id: str
    pre: tuple[np.ndarray, ...]
    inter: np.ndarray


def time_frequency_features(windows: np.ndarray, sampling_rate: float = 250.0) -> np.ndarray:
    """Convert raw EEG windows to the 8+8+28 time-frequency representation."""
    values = np.asarray(windows, dtype=np.float32)
    if values.ndim != 3 or values.shape[-1] < 500:
        raise ValueError(f"expected [N,C,L] with L>=500, got {values.shape}")
    values = values - np.nanmean(values, axis=-1, keepdims=True)
    values = values / np.maximum(np.nanstd(values, axis=-1, keepdims=True), 1e-5)
    values = np.nan_to_num(values)
    frame, stride = int(2 * sampling_rate), int(sampling_rate)
    starts = np.arange(1 + (values.shape[-1] - frame) // stride) * stride
    epochs = np.stack([values[..., s:s + frame] for s in starts], axis=2)
    spectrum = np.abs(np.fft.rfft(epochs, axis=-1)) ** 2 / frame
    freqs = np.fft.rfftfreq(frame, d=1 / sampling_rate)
    bands = [(4., 8.), (8., 13.), (13., 30.), (30., 50.), (50., 70.), (70., 90.), (90., 110.), (110., min(125., sampling_rate / 2 - 1e-3))]
    absolute = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        absolute.append(np.log1p(spectrum[..., mask].mean(-1) if mask.any() else 0.0))
    absolute = np.stack(absolute, axis=-1)
    linear = np.exp(np.clip(absolute, -30, 30)) - 1
    total = linear.sum(-1, keepdims=True) + 1e-6
    relative = np.log((linear + 1e-6) / total)
    ratios = [np.log((linear[..., i] + 1e-6) / (linear[..., j] + 1e-6)) for i in range(8) for j in range(i + 1, 8)]
    return np.nan_to_num(np.concatenate([absolute, relative, np.stack(ratios, axis=-1)], axis=-1), posinf=20, neginf=-20).astype(np.float32)


def load_patient(directory: Path, cache_dir: Path | None) -> Patient:
    patient_id = directory.name
    cache = None if cache_dir is None else cache_dir / f"{patient_id}_time_frequency.npz"
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        counts = z["counts"].astype(int)
        pre_flat = z["pre"]
        inter = z["inter"]
        return Patient(patient_id, tuple(np.split(pre_flat, np.cumsum(counts)[:-1])), inter)
    pre_raw = np.load(directory / "Pre_concat.npy", mmap_mode="r")
    inter_raw = np.load(directory / "Inter.npy", mmap_mode="r")
    if pre_raw.ndim != 3 or inter_raw.ndim != 4 or pre_raw.shape[1] != inter_raw.shape[2] or pre_raw.shape[2] != inter_raw.shape[3]:
        raise ValueError(f"incompatible arrays in {directory}: Pre_concat={pre_raw.shape}, Inter={inter_raw.shape}")
    events, windows = inter_raw.shape[:2]
    if events < 3 or len(pre_raw) % events:
        raise ValueError(f"event arrays are not evenly divisible in {directory}")
    pre_parts = []
    per_event = len(pre_raw) // events
    for event in range(events):
        pre_parts.append(time_frequency_features(np.asarray(pre_raw[event * per_event:(event + 1) * per_event])))
    inter_parts = [time_frequency_features(np.asarray(inter_raw[event])) for event in range(events)]
    inter = np.stack(inter_parts, axis=0)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, pre=np.concatenate(pre_parts, axis=0).astype(np.float16), counts=np.asarray([len(x) for x in pre_parts], np.int32), inter=inter.astype(np.float16))
    return Patient(patient_id, tuple(pre_parts), inter)


def discover(roots: list[Path]) -> list[Path]:
    paths = []
    for root in roots:
        if not root.exists():
            continue
        for directory in sorted(root.iterdir()):
            if directory.is_dir() and (directory / "Pre_concat.npy").exists() and (directory / "Inter.npy").exists():
                paths.append(directory)
    return sorted({str(path): path for path in paths}.values(), key=lambda p: p.name)


def sample_pair(pre: np.ndarray, neg: np.ndarray, cap: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    p = pre if len(pre) <= cap else pre[rng.choice(len(pre), cap, replace=False)]
    n = neg if len(neg) <= cap else neg[rng.choice(len(neg), cap, replace=False)]
    return np.concatenate([p, n]), np.concatenate([np.ones(len(p), np.int64), np.zeros(len(n), np.int64)])


def source_arrays(patients: list[Patient], target: str, cap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for pi, patient in enumerate(patients):
        if patient.patient_id == target:
            continue
        for event in range(len(patient.pre)):
            x, y = sample_pair(patient.pre[event], patient.inter[event], cap, np.random.default_rng(seed + pi * 97 + event))
            xs.append(x); ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def normalize(train: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0).astype(np.float32)
    spread = np.maximum(train.std(axis=0), 1e-3).astype(np.float32)
    return ((train - mean) / spread).clip(-8, 8).astype(np.float32), ((values - mean) / spread).clip(-8, 8).astype(np.float32), mean, spread


def bootstrap(values: np.ndarray, seed: int, draws: int = 50000) -> tuple[float, float, float]:
    """Patient-level percentile bootstrap used for the cohort summary."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def run(args: argparse.Namespace) -> None:
    paths = discover([Path(root) for root in args.roots])
    if args.targets:
        wanted = set(args.targets)
        paths = [path for path in paths if path.name in wanted]
    if args.max_patients:
        paths = paths[:args.max_patients]
    cache_dir = None if args.cache_dir is None else Path(args.cache_dir)
    patients = [load_patient(path, cache_dir) for path in paths]
    if len(patients) < 3:
        raise SystemExit("fewer than three usable patients were found")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    seeds = [int(seed) for seed in args.seeds]
    rows = []
    split_rows = [
        {
            "patient_id": patient.patient_id,
            "events_total": len(patient.pre),
            "adaptation_event": 0,
            "future_events": max(0, len(patient.pre) - 1),
            "adaptation_preictal_windows": len(patient.pre[0]) if patient.pre else 0,
            "adaptation_interictal_windows": int(len(patient.inter[0])) if len(patient.inter) else 0,
            "future_preictal_windows": int(sum(len(event) for event in patient.pre[1:])),
            "future_interictal_windows": int(sum(len(patient.inter[event]) for event in range(1, len(patient.inter)))),
        }
        for patient in patients
    ]
    for seed in seeds:
        for target_index, target in enumerate(patients):
            if len(target.pre) < 3:
                continue
            source_seed = seed + target_index * 17
            source_x, source_y = source_arrays(patients, target.patient_id, args.source_cap, source_seed)
            adapt_x, adapt_y = sample_pair(
                target.pre[0], target.inter[0], args.source_cap,
                np.random.default_rng(seed + 1000 + target_index),
            )
            source_x, _unused, mean, spread = normalize(source_x, source_x[:1])
            source_store = _ArrayStore(source_x)
            source_model = train_model(
                TFSNet(), source_store, np.arange(len(source_x)), source_y,
                np.zeros_like(mean), np.ones_like(spread), epochs=args.source_epochs,
                batch_size=args.batch_size, seed=seed + target_index, lr=8e-4, device=device,
            )
            adaptation_x = ((adapt_x - mean) / spread).clip(-8, 8).astype(np.float32)
            adapted = train_model(
                copy.deepcopy(source_model), _ArrayStore(adaptation_x),
                np.arange(len(adapt_y)), adapt_y, np.zeros_like(mean),
                np.ones_like(spread), epochs=args.adaptation_epochs, batch_size=args.batch_size,
                seed=seed + 500 + target_index, lr=3e-4, device=device,
            )
            for event in range(1, len(target.pre)):
                pre = target.pre[event]
                neg = target.inter[event]
                rng = np.random.default_rng(seed + 3000 + target_index * 31 + event)
                if len(pre) > args.test_cap:
                    pre = pre[rng.choice(len(pre), args.test_cap, replace=False)]
                if len(neg) > args.test_cap:
                    neg = neg[rng.choice(len(neg), args.test_cap, replace=False)]
                test = np.concatenate([pre, neg])
                labels = np.concatenate([
                    np.ones(len(pre), np.int64), np.zeros(len(neg), np.int64)
                ])
                test_z = ((test - mean) / spread).clip(-8, 8).astype(np.float32)
                test_store = _ArrayStore(test_z)
                for method, model in [("source_only", source_model), ("first_event_adaptation", adapted)]:
                    score = predict(
                        model, test_store, np.arange(len(test_z)), np.zeros_like(mean),
                        np.ones_like(spread), device, args.batch_size,
                    )
                    rows.append({
                        "patient_id": target.patient_id, "seed": seed, "test_event": event,
                        "method": method, "test_windows": len(labels),
                        "positive_windows": int(labels.sum()),
                        "auroc": float(roc_auc_score(labels, score)),
                        "auprc": float(average_precision_score(labels, score)),
                        "continuous_alarm_clock": False,
                        "far_per_hour_admissible": False,
                        "test_used_for_selection": False,
                    })
            print(f"seed={seed} target={target.patient_id} done", flush=True)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(split_rows).to_csv(out / "split_audit.csv", index=False)
    frame = pd.DataFrame(rows); frame.to_csv(out / "event_metrics.csv", index=False)
    if frame.empty:
        raise SystemExit("no eligible target patient produced a future event")
    patient_seed = frame.groupby(["patient_id", "seed", "method"], as_index=False).agg(
        test_events=("test_event", "nunique"), test_windows=("test_windows", "sum"),
        positive_windows=("positive_windows", "sum"), auroc=("auroc", "mean"), auprc=("auprc", "mean"),
    )
    patient_seed.to_csv(out / "patient_seed.csv", index=False)
    patient = patient_seed.groupby(["patient_id", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("test_events", "first"),
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
    )
    patient.to_csv(out / "patient_summary.csv", index=False)
    cohort_rows = []
    for method, group in patient.groupby("method", sort=True):
        values = group["auroc"].to_numpy(float)
        pr_values = group["auprc"].to_numpy(float)
        auc, lo, hi = bootstrap(values, 20261000 + len(cohort_rows))
        pr, pr_lo, pr_hi = bootstrap(pr_values, 20262000 + len(cohort_rows))
        cohort_rows.append({
            "method": method, "patients": int(group.patient_id.nunique()),
            "future_events": int(group.future_events.sum()), "macro_auroc": auc,
            "auroc_ci95_low": lo, "auroc_ci95_high": hi, "macro_auprc": pr,
            "auprc_ci95_low": pr_lo, "auprc_ci95_high": pr_hi,
        })
    cohort = pd.DataFrame(cohort_rows)
    cohort.to_csv(out / "cohort_summary.csv", index=False)
    paired_rows = []
    pivot = patient.pivot(index="patient_id", columns="method", values=["auroc", "auprc"])
    for metric in ("auroc", "auprc"):
        delta = pivot[(metric, "first_event_adaptation")] - pivot[(metric, "source_only")]
        value, low, high = bootstrap(delta.to_numpy(float), 20263000 + len(paired_rows))
        paired_rows.append({
            "contrast": f"first_event_adaptation_minus_source_only_{metric}",
            "patients": int(delta.size), "mean_delta": value,
            "ci95_low": low, "ci95_high": high,
            "positive_patients": int((delta > 0).sum()),
            "median_delta": float(delta.median()),
        })
    pd.DataFrame(paired_rows).to_csv(out / "paired_bootstrap.csv", index=False)
    metadata = {
        "patients": [p.patient_id for p in patients], "seeds": seeds,
        "source_cap": args.source_cap, "test_cap": args.test_cap,
        "source_epochs": args.source_epochs, "adaptation_epochs": args.adaptation_epochs,
        "protocol": "all non-target patients train; target event 1 adaptation; events 2+ future test",
        "continuous_alarm_clock": False, "far_per_hour_admissible": False,
        "test_used_for_selection": False, "device": str(device),
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(cohort.to_string(index=False))


class _ArrayStore:
    """Small adapter so the shared trainer can operate on in-memory arrays."""

    def __init__(self, values: np.ndarray):
        self.values = values

    def get(self, rows: np.ndarray) -> np.ndarray:
        return self.values[np.asarray(rows, dtype=np.int64)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", nargs="+", required=True, help="directories containing patient subdirectories")
    p.add_argument("--output-dir", default="self_collected_results")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--max-patients", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[20260826, 20260827, 20260828])
    p.add_argument("--source-cap", type=int, default=32)
    p.add_argument("--test-cap", type=int, default=120)
    p.add_argument("--source-epochs", type=int, default=2)
    p.add_argument("--adaptation-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto")
    run(p.parse_args())


if __name__ == "__main__":
    main()
