from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from ectfa.models import TFSNet
from ectfa.training import set_seed


LOGGER = logging.getLogger("ectfa.train_clinical")
DEFAULT_SEEDS = [20260826, 20260827, 20260828]


def _sample_event(features: np.ndarray, positive: list[int] | np.ndarray,
                  negative: list[int] | np.ndarray, cap: int, seed: int):
    rng = np.random.default_rng(seed)
    positive = np.asarray(positive, dtype=np.int64)
    negative = np.asarray(negative, dtype=np.int64)
    if len(positive) > cap:
        positive = rng.choice(positive, cap, replace=False)
    if len(negative) > cap:
        negative = rng.choice(negative, cap, replace=False)
    rows = np.concatenate([positive, negative])
    labels = np.concatenate([
        np.ones(len(positive), dtype=np.int64),
        np.zeros(len(negative), dtype=np.int64),
    ])
    order = rng.permutation(len(rows))
    return np.asarray(features[rows[order]], dtype=np.float32), labels[order], rows[order]


def _normalize(values: np.ndarray, mean: np.ndarray, spread: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(values, dtype=np.float32) - mean) / spread,
                   -8.0, 8.0).astype(np.float32)


def _train_arrays(model: torch.nn.Module, values: np.ndarray, labels: np.ndarray,
                  *, epochs: int, seed: int, device: torch.device,
                  learning_rate: float, batch_size: int) -> torch.nn.Module:
    set_seed(seed)
    model = model.to(device)
    values_tensor = torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)
    labels_array = np.asarray(labels, dtype=np.int64)
    labels_tensor = torch.from_numpy(labels_array).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(int(epochs)):
        model.train()
        for start in range(0, len(values_array := rng.permutation(len(labels_array))), batch_size):
            indices = values_array[start:start + batch_size]
            loss = F.cross_entropy(
                model(values_tensor[indices]), labels_tensor[indices], label_smoothing=0.02
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def _predict(model: torch.nn.Module, values: np.ndarray, device: torch.device,
             batch_size: int = 512) -> np.ndarray:
    model.eval()
    values_tensor = torch.from_numpy(np.asarray(values, dtype=np.float32)).to(device)
    scores = [
        torch.softmax(model(values_tensor[start:start + batch_size]), dim=1)[:, 1].cpu().numpy()
        for start in range(0, len(values_tensor), batch_size)
    ]
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def _load_patients(features_dir: Path) -> list[tuple[dict, np.ndarray]]:
    patients = []
    for patient_dir in sorted(path for path in features_dir.iterdir() if path.is_dir()):
        plan_path = patient_dir / "plan.json"
        feature_path = patient_dir / "features.npy"
        complete_path = patient_dir / "complete.json"
        if not (plan_path.exists() and feature_path.exists() and complete_path.exists()):
            continue
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if not complete.get("complete", False):
            continue
        features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        expected = (25, 20, 44)
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"unexpected feature shape for {patient_dir.name}: {features.shape}")
        patients.append((plan, features))
    if len(patients) < 3:
        raise ValueError("at least three complete patients are required")
    return patients


def _patient_source(patients, target_id: str, cap: int, seed: int):
    source_values, source_labels = [], []
    for patient_index, (plan, features) in enumerate(patients):
        if str(plan["patient_id"]) == str(target_id):
            continue
        for event_index, (positive, negative) in enumerate(zip(
                plan["positive_indices"], plan["source_negative_indices"])):
            if len(positive) == 0 or len(negative) == 0:
                continue
            values, labels, _ = _sample_event(
                features, positive, negative, cap,
                seed + patient_index * 97 + event_index,
            )
            source_values.append(values)
            source_labels.append(labels)
    if not source_values:
        raise ValueError(f"no source data remain for target {target_id}")
    return np.concatenate(source_values), np.concatenate(source_labels)


def _aggregate(frame: pd.DataFrame, output_dir: Path) -> None:
    frame.to_csv(output_dir / "event_metrics.csv", index=False)
    patient_seed = frame.groupby(["patient_id", "seed", "method"], as_index=False).agg(
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
        test_events=("test_event", "nunique"),
    )
    patient_seed.to_csv(output_dir / "patient_seed.csv", index=False)
    patient = patient_seed.groupby(["patient_id", "method"], as_index=False).agg(
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
        seeds=("seed", "nunique"), test_events=("test_events", "first"),
    )
    patient.to_csv(output_dir / "patient_summary.csv", index=False)
    cohort = patient.groupby("method", as_index=False).agg(
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
        patients=("patient_id", "nunique"), test_events=("test_events", "sum"),
    )
    cohort.to_csv(output_dir / "cohort_summary.csv", index=False)
    if {"source_only", "first_event_adaptation"}.issubset(set(patient["method"])):
        pivot = patient.pivot(index="patient_id", columns="method", values=["auroc", "auprc"])
        paired = []
        for metric in ("auroc", "auprc"):
            delta = pivot[(metric, "first_event_adaptation")] - pivot[(metric, "source_only")]
            paired.append({
                "metric": metric, "mean_delta": float(delta.mean()),
                "median_delta": float(delta.median()),
                "positive_patients": int((delta > 0).sum()),
            })
        pd.DataFrame(paired).to_csv(output_dir / "paired_changes.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological leave-one-patient-out clinical evaluation.")
    parser.add_argument("--features-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-cap", required=True, type=int, choices=(32, 64))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--source-epochs", type=int, default=None)
    parser.add_argument("--adaptation-epochs", type=int, default=None)
    parser.add_argument("--test-cap", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.test_cap <= 0 or args.batch_size <= 0:
        parser.error("--test-cap and --batch-size must be positive")
    default_epochs = 2 if args.source_cap == 32 else 3
    source_epochs = args.source_epochs if args.source_epochs is not None else default_epochs
    adaptation_epochs = args.adaptation_epochs if args.adaptation_epochs is not None else default_epochs
    if source_epochs <= 0 or adaptation_epochs <= 0:
        parser.error("epoch counts must be positive")
    all_patients = _load_patients(args.features_dir)
    eligible_patients = [
        (plan, values) for plan, values in all_patients
        if plan.get("eligible", False)
    ]
    if args.targets:
        targets = set(args.targets)
        patients = [(plan, values) for plan, values in eligible_patients
                    if str(plan["patient_id"]) in targets]
    else:
        patients = eligible_patients
    if not patients:
        raise SystemExit("no eligible target patients selected")
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_ids = [str(plan["patient_id"]) for plan, _ in patients]
    source_only_patients = [
        str(plan["patient_id"]) for plan, _ in all_patients
        if not plan.get("eligible", False)
    ]
    (args.output_dir / "run.json").write_text(json.dumps({
        "target_patients": target_ids, "seeds": [int(s) for s in args.seeds],
        "all_complete_patients": [str(plan["patient_id"]) for plan, _ in all_patients],
        "eligible_target_patients": [str(plan["patient_id"]) for plan, _ in eligible_patients],
        "source_only_patients": source_only_patients,
        "source_cap": args.source_cap, "test_cap": args.test_cap, "batch_size": args.batch_size,
        "source_epochs": source_epochs, "adaptation_epochs": adaptation_epochs,
        "feature_shape": [25, 20, 44], "device": str(device),
        "protocol": "leave-one-patient-out; first event enrollment; later events chronological test",
    }, indent=2) + "\n", encoding="utf-8")

    rows = []
    for seed in args.seeds:
        for target_index, (target, target_features) in enumerate(patients):
            target_id = str(target["patient_id"])
            LOGGER.info("training seed=%s target=%s", seed, target_id)
            source_x, source_y = _patient_source(all_patients, target_id, args.source_cap,
                                                 int(seed) + target_index * 17)
            mean = source_x.mean(axis=0).astype(np.float32)
            spread = np.maximum(source_x.std(axis=0), 1e-3).astype(np.float32)
            source_z = _normalize(source_x, mean, spread)
            source_model = _train_arrays(
                TFSNet(), source_z, source_y, epochs=source_epochs,
                seed=int(seed) + target_index, device=device,
                learning_rate=8e-4, batch_size=args.batch_size,
            )
            support_x, support_y, _ = _sample_event(
                target_features, target["positive_indices"][0],
                target["support_negative_indices"], args.source_cap,
                int(seed) + 1000 + target_index,
            )
            adapted_model = _train_arrays(
                copy.deepcopy(source_model), _normalize(support_x, mean, spread), support_y,
                epochs=adaptation_epochs, seed=int(seed) + 500 + target_index,
                device=device, learning_rate=3e-4, batch_size=args.batch_size,
            )
            for event_index in range(1, int(target["preictal_runs"])):
                positive = target["positive_indices"][event_index]
                negative = target["future_negative_indices"][event_index - 1]
                limit = min(args.test_cap, len(positive), len(negative))
                test_x, test_y, _ = _sample_event(
                    target_features, positive, negative, limit,
                    int(seed) + 3000 + target_index * 31 + event_index,
                )
                test_z = _normalize(test_x, mean, spread)
                for method, model in (("source_only", source_model),
                                      ("first_event_adaptation", adapted_model)):
                    score = _predict(model, test_z, device)
                    rows.append({
                        "patient_id": target_id, "seed": int(seed),
                        "test_event": event_index, "method": method,
                        "auroc": float(roc_auc_score(test_y, score)),
                        "auprc": float(average_precision_score(test_y, score)),
                        "test_windows": int(len(test_y)),
                        "positive_windows": int(test_y.sum()),
                        "source_cap": args.source_cap,
                    })
            del source_model, adapted_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("no future event produced a test result")
    _aggregate(frame, args.output_dir)
    print(pd.read_csv(args.output_dir / "cohort_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()

