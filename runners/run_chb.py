from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ectfa.data import (FeatureStore, balanced_event, batch_tensor, fit_normalization,
                        fit_source_normalization, source_rows, source_subjects, strict_split)
from ectfa.models import CPURandomDropout, TCNBaseline, TFSNet, TemporalFrequencyTransformer
from ectfa.training import bootstrap, set_seed, train_ectfa, train_model

DEFAULT_TARGETS = ["02", "05", "09", "10", "13", "18", "20", "21", "22"]
DEFAULT_SEEDS = [20260829, 20260830, 20260831, 20260832, 20260833]
TARGET_INDEX = {target: index for index, target in enumerate(DEFAULT_TARGETS)}
ECTFA_INDEX = {"02": 0, "13": 1, "18": 2, "20": 3, "21": 4, "22": 5, "05": 0, "09": 1, "10": 2}
LOGGER = logging.getLogger("ectfa.chb")


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _score(model: torch.nn.Module, values: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    values = values.to(device)
    return np.concatenate([
        torch.softmax(model(values[start:start + batch_size]), dim=1)[:, 1].cpu().numpy()
        for start in range(0, len(values), batch_size)
    ])


def run(args: argparse.Namespace) -> None:
    store = FeatureStore(Path(args.feature_root))
    targets = [str(value).zfill(2) for value in args.targets]
    seeds = [int(value) for value in args.seeds]
    splits = {target: strict_split(store.meta, target) for target in targets}
    eligible = [(target, split) for target, split in splits.items() if split is not None]
    if not eligible:
        raise ValueError("no target has a valid first-event support and future-test split")
    all_subjects = sorted(store.meta["subject_norm"].dropna().unique().tolist())
    device = _device(args.device)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "target_subject": target,
            "eligible": split is not None,
            "future_events": None if split is None else split["future_events"],
            "first_preictal_rows": None if split is None else len(split["first_pre"]),
            "support_interictal_rows": None if split is None else len(split["support_neg"]),
            "future_preictal_rows": None if split is None else len(split["future_pre"]),
            "future_interictal_rows": None if split is None else len(split["future_neg"]),
        }
        for target, split in splits.items()
    ]).to_csv(output / "split_audit.csv", index=False)

    labels = store.meta["label"].to_numpy(np.int64)
    records: list[dict[str, object]] = []
    target_audit: list[dict[str, object]] = []
    for seed in seeds:
        for target, split in eligible:
            target_index = ECTFA_INDEX.get(target, targets.index(target))
            baseline_index = TARGET_INDEX.get(target, targets.index(target))
            source = source_subjects(all_subjects, target)
            train_rows = source_rows(store.meta, source, np.random.default_rng(seed + target_index * 100), args.source_event_cap)
            train_y = labels[train_rows]
            mean, spread = fit_source_normalization(store, train_rows)
            adapt_rows, adapt_y = balanced_event(
                split["first_pre"], split["support_neg"],
                np.random.default_rng(seed + 17 + target_index), cap=args.support_class_cap,
            )
            test_rows = np.concatenate([split["future_pre"], split["future_neg"]])
            test_y = np.concatenate([
                np.ones(len(split["future_pre"]), dtype=np.int64),
                np.zeros(len(split["future_neg"]), dtype=np.int64),
            ])
            train_x = batch_tensor(store, train_rows, mean, spread)
            adapt_x = batch_tensor(store, adapt_rows, mean, spread)
            test_x = batch_tensor(store, test_rows, mean, spread)
            target_audit.append({
                "target_subject": target,
                "seed": seed,
                "target_identity": target if target not in {"01", "21"} else "01",
                "source_subject_count": len(source),
                "source_identity_excluded": all(
                    (subject if subject not in {"01", "21"} else "01") != (target if target not in {"01", "21"} else "01")
                    for subject in source
                ),
                "source_rows": len(train_rows),
                "support_rows": len(adapt_rows),
                "test_rows": len(test_rows),
            })

            def record(method: str, model: torch.nn.Module) -> None:
                scores = _score(model, test_x, device, args.batch_size)
                records.append({
                    "target_subject": target, "seed": seed, "method": method,
                    "future_events": split["future_events"], "source_rows": len(train_rows),
                    "adaptation_rows": len(adapt_rows), "test_rows": len(test_rows),
                    "test_preictal": int(test_y.sum()), "test_interictal": int((1 - test_y).sum()),
                    "auroc": float(roc_auc_score(test_y, scores)),
                    "auprc": float(average_precision_score(test_y, scores)),
                    })

            if args.model in {"ectfa", "all"}:
                set_seed(seed + target_index)
                source_model = TFSNet()
                source_model.head[3] = CPURandomDropout(0.15)
                source_model = train_ectfa(
                    source_model, store, train_rows, train_y, mean, spread,
                    epochs=args.source_epochs, batch_size=args.batch_size,
                    seed=seed + target_index, lr=8e-4, device=device, cached_x=train_x,
                )
                record("ectfa_source_only", source_model)
                set_seed(seed + 53 + target_index)
                adapted_model = train_ectfa(
                    copy.deepcopy(source_model), store, adapt_rows, adapt_y, mean, spread,
                    epochs=args.adaptation_epochs, batch_size=args.batch_size,
                    seed=seed + 53 + target_index, lr=3e-4, device=device, cached_x=adapt_x,
                )
                record("ectfa_first_event", adapted_model)
                if args.controls:
                    controls = (
                        ("ectfa_permuted_labels", np.random.default_rng(seed + 1007 + target_index).permutation(adapt_y), seed + 53 + target_index),
                        ("ectfa_inverted_labels", 1 - adapt_y, seed + 53 + target_index),
                    )
                    for name, control_labels, control_seed in controls:
                        set_seed(control_seed)
                        control = train_ectfa(
                            copy.deepcopy(source_model), store, adapt_rows, control_labels,
                            mean, spread, epochs=args.adaptation_epochs, batch_size=args.batch_size,
                            seed=control_seed, lr=3e-4, device=device, cached_x=adapt_x,
                        )
                        record(name, control)

            if args.model in {"tcn", "all"}:
                train_rows = source_rows(store.meta, source, np.random.default_rng(seed + baseline_index * 100), args.source_event_cap)
                train_y = labels[train_rows]
                adapt_rows, adapt_y = balanced_event(
                    split["first_pre"], split["support_neg"],
                    np.random.default_rng(seed + 17 + baseline_index), cap=args.support_class_cap,
                )
                mean, spread = fit_normalization(store, train_rows)
                train_x = batch_tensor(store, train_rows, mean, spread)
                adapt_x = batch_tensor(store, adapt_rows, mean, spread)
                test_x = batch_tensor(store, test_rows, mean, spread)
                set_seed(seed + 53 + baseline_index - 1 if baseline_index else seed)
                source_model = train_model(
                    TCNBaseline(), store, train_rows, train_y, mean, spread,
                    epochs=args.source_epochs, batch_size=args.tcn_batch_size,
                    seed=seed + baseline_index, lr=args.tcn_source_lr, device=device, cached_x=train_x,
                )
                record("tcn_source_only", source_model)
                adapted_model = train_model(
                    copy.deepcopy(source_model), store, adapt_rows, adapt_y, mean, spread,
                    epochs=args.adaptation_epochs, batch_size=args.tcn_batch_size,
                    seed=seed + 53 + baseline_index, lr=args.tcn_adaptation_lr,
                    device=device, cached_x=adapt_x,
                )
                record("tcn_first_event", adapted_model)

            if args.model in {"transformer", "all"}:
                train_rows = source_rows(store.meta, source, np.random.default_rng(seed + baseline_index * 100), args.source_event_cap)
                train_y = labels[train_rows]
                adapt_rows, adapt_y = balanced_event(
                    split["first_pre"], split["support_neg"],
                    np.random.default_rng(seed + 17 + baseline_index), cap=args.support_class_cap,
                )
                mean, spread = fit_normalization(store, train_rows)
                train_x = batch_tensor(store, train_rows, mean, spread)
                adapt_x = batch_tensor(store, adapt_rows, mean, spread)
                test_x = batch_tensor(store, test_rows, mean, spread)
                set_seed(seed + 53 + baseline_index - 1 if baseline_index else seed)
                source_model = train_model(
                    TemporalFrequencyTransformer(), store, train_rows, train_y, mean, spread,
                    epochs=args.source_epochs, batch_size=args.transformer_batch_size,
                    seed=seed + baseline_index, lr=2e-4, device=device, cached_x=train_x,
                )
                record("transformer_source_only", source_model)
                adapted_model = train_model(
                    copy.deepcopy(source_model), store, adapt_rows, adapt_y, mean, spread,
                    epochs=args.adaptation_epochs, batch_size=args.transformer_batch_size,
                    seed=seed + 53 + baseline_index, lr=1e-4, device=device, cached_x=adapt_x,
                )
                record("transformer_first_event", adapted_model)
            LOGGER.info("completed seed %s target %s", seed, target)

    frame = pd.DataFrame(records)
    frame.to_csv(output / "patient_seed.csv", index=False)
    pd.DataFrame(target_audit).to_csv(output / "identity_split_audit.csv", index=False)
    patient = frame.groupby(["target_subject", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("future_events", "first"),
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
    )
    patient.to_csv(output / "patient_summary.csv", index=False)
    cohort_rows = []
    for method, group in patient.groupby("method", sort=True):
        auc, low, high = bootstrap(group.auroc.to_numpy(float), 20261000 + len(cohort_rows))
        pr, pr_low, pr_high = bootstrap(group.auprc.to_numpy(float), 20262000 + len(cohort_rows))
        cohort_rows.append({
            "method": method, "patients": int(group.target_subject.nunique()),
            "future_events": int(group.future_events.sum()), "macro_auroc": auc,
            "auroc_ci95_low": low, "auroc_ci95_high": high, "macro_auprc": pr,
            "auprc_ci95_low": pr_low, "auprc_ci95_high": pr_high,
        })
    pd.DataFrame(cohort_rows).to_csv(output / "cohort_bootstrap.csv", index=False)
    pivot = patient.pivot(index="target_subject", columns="method", values=["auroc", "auprc"])
    pairs = []
    available = set(patient["method"])
    for left, right in (("ectfa_first_event", "ectfa_source_only"),
                        ("ectfa_first_event", "ectfa_permuted_labels"),
                        ("ectfa_first_event", "ectfa_inverted_labels")):
        if not {left, right}.issubset(available):
            continue
        for metric, offset in (("auroc", 1), ("auprc", 2)):
            delta = pivot[(metric, left)] - pivot[(metric, right)]
            value, low, high = bootstrap(delta.to_numpy(float), 20263000 + len(pairs) + offset)
            pairs.append({
                "contrast": f"{left}_minus_{right}", "metric": metric,
                "mean_delta": value, "ci95_low": low, "ci95_high": high,
                "positive_patients": int((delta > 0).sum()), "median_delta": float(delta.median()),
            })
    pd.DataFrame(pairs).to_csv(output / "paired_bootstrap.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "targets": targets, "eligible_targets": [target for target, _ in eligible],
        "seeds": seeds, "model": args.model, "source_epochs": args.source_epochs,
        "adaptation_epochs": args.adaptation_epochs, "source_event_cap": args.source_event_cap,
        "support_class_cap": args.support_class_cap,
        "ectfa_batch_size": args.batch_size,
        "tcn_batch_size": args.tcn_batch_size,
        "transformer_batch_size": args.transformer_batch_size,
        "identity_aliases": {"01": "01", "21": "01"},
        "source_rule": "exclude all sessions sharing target identity",
        "device": str(device),
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological CHB-MIT patient-level comparisons.")
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--output-dir", default="results/chb")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--model", choices=["ectfa", "tcn", "transformer", "all"], default="ectfa")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--source-epochs", type=int, default=8)
    parser.add_argument("--adaptation-epochs", type=int, default=6)
    parser.add_argument("--source-event-cap", type=int, default=128)
    parser.add_argument("--support-class-cap", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tcn-batch-size", type=int, default=512)
    parser.add_argument("--tcn-source-lr", type=float, default=2e-4)
    parser.add_argument("--tcn-adaptation-lr", type=float, default=1e-4)
    parser.add_argument("--transformer-batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

