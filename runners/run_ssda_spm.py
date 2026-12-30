from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from ectfa.data import FeatureStore, balanced_event, batch_tensor, fit_normalization, source_rows, source_subjects, strict_split
from ectfa.models import TFSNet
from ectfa.training import bootstrap, set_seed, train_model

DEFAULT_TARGETS = ["02", "05", "09", "10", "13", "18", "20", "21", "22"]
DEFAULT_SEEDS = [20260829, 20260830, 20260831, 20260832, 20260833]
TARGET_INDEX = {target: index for index, target in enumerate(DEFAULT_TARGETS)}
LOGGER = logging.getLogger("ectfa.ssda")


class SSDAFeatureNet(TFSNet):

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.temporal(x)
        temporal = torch.cat([z.mean(2), z.std(2, unbiased=False)], dim=-1)
        pooled = self.channel(temporal.mean(1))
        return torch.cat([pooled, z[:, :, -1].mean(1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def _coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.shape[0] < 2 or target.shape[0] < 2:
        return source.new_zeros(())
    source = source - source.mean(0, keepdim=True)
    target = target - target.mean(0, keepdim=True)
    cs = source.T @ source / max(source.shape[0] - 1, 1)
    ct = target.T @ target / max(target.shape[0] - 1, 1)
    return (cs - ct).pow(2).mean()


def _symmetric_kl(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_log = F.log_softmax(left, dim=1)
    right_log = F.log_softmax(right, dim=1)
    left_prob = left_log.exp()
    right_prob = right_log.exp()
    return 0.5 * (
        F.kl_div(left_log, right_prob, reduction="batchmean")
        + F.kl_div(right_log, left_prob, reduction="batchmean")
    )


def adapt_ssda(model: SSDAFeatureNet, source_x: torch.Tensor, source_y: np.ndarray,
               target_x: torch.Tensor, target_y: np.ndarray, *, epochs: int,
               batch_size: int, seed: int, lr: float, device: torch.device,
               align_weight: float, consistency_weight: float,
               coral_weight: float, entropy_weight: float, noise_std: float) -> SSDAFeatureNet:
    set_seed(seed)
    model = model.to(device)
    source_y = np.asarray(source_y, dtype=np.int64)
    target_y = np.asarray(target_y, dtype=np.int64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    source_x, target_x = source_x.to(device), target_x.to(device)
    source_labels = torch.from_numpy(source_y).to(device)
    target_labels = torch.from_numpy(target_y).to(device)
    source_rng = np.random.default_rng(seed + 101)
    target_rng = np.random.default_rng(seed + 202)
    steps = max(1, int(np.ceil(len(source_y) / batch_size)), int(np.ceil(len(target_y) / batch_size)))
    for _ in range(int(epochs)):
        model.train()
        source_order = source_rng.permutation(len(source_y))
        target_order = target_rng.permutation(len(target_y))
        for step in range(steps):
            source_index = source_order[(np.arange(min(batch_size, len(source_y))) + step * batch_size) % len(source_y)]
            target_index = target_order[(np.arange(min(batch_size, len(target_y))) + step * batch_size) % len(target_y)]
            source_batch, source_label = source_x[source_index], source_labels[source_index]
            target_batch, target_label = target_x[target_index], target_labels[target_index]
            source_features = model.encode(source_batch)
            target_features = model.encode(target_batch)
            source_logits = model.head(source_features)
            target_logits = model.head(target_features)
            weak = model(target_batch)
            strong = model(target_batch + noise_std * torch.randn_like(target_batch))
            supervised = F.cross_entropy(source_logits, source_label, label_smoothing=0.02)
            supervised = supervised + F.cross_entropy(target_logits, target_label, label_smoothing=0.02)
            alignment = (source_features.mean(0) - target_features.mean(0)).pow(2).mean()
            consistency = _symmetric_kl(weak, strong)
            entropy = -(F.softmax(weak, 1) * F.log_softmax(weak, 1)).sum(1).mean()
            loss = supervised + align_weight * alignment + consistency_weight * consistency
            loss = loss + coral_weight * _coral_loss(source_features, target_features) + entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _score(model: nn.Module, values: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(values.to(device)), 1)[:, 1].cpu().numpy()


def run(args: argparse.Namespace) -> None:
    store = FeatureStore(Path(args.feature_root))
    targets = [str(value).zfill(2) for value in args.targets]
    seeds = [int(value) for value in args.seeds]
    splits = {target: strict_split(store.meta, target) for target in targets}
    eligible = [(target, split) for target, split in splits.items() if split is not None]
    if not eligible:
        raise ValueError("no target has a valid first-event support and future-test split")
    all_subjects = sorted(store.meta["subject_norm"].dropna().unique().tolist())
    labels = store.meta["label"].to_numpy(np.int64)
    device = _device(args.device)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        for target, split in eligible:
            target_index = TARGET_INDEX.get(target, targets.index(target))
            source = source_subjects(all_subjects, target)
            train_rows = source_rows(store.meta, source, np.random.default_rng(seed + target_index * 100), args.source_event_cap)
            train_y = labels[train_rows]
            mean, spread = fit_normalization(store, train_rows)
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
            set_seed(seed + target_index)
            source_model = train_model(
                SSDAFeatureNet(), store, train_rows, train_y, mean, spread,
                epochs=args.source_epochs, batch_size=args.batch_size,
                seed=seed + target_index, lr=args.source_lr, device=device, cached_x=train_x,
            )
            adapted = adapt_ssda(
                copy.deepcopy(source_model), train_x, train_y, adapt_x, adapt_y,
                epochs=args.adaptation_epochs, batch_size=args.batch_size,
                seed=seed + 53 + target_index, lr=args.adaptation_lr, device=device,
                align_weight=args.align_weight, consistency_weight=args.consistency_weight,
                coral_weight=args.coral_weight, entropy_weight=args.entropy_weight,
                noise_std=args.noise_std,
            )
            for method, scores in (
                ("ssda_spm_source_only", _score(source_model, test_x, device)),
                ("ssda_spm_causal", _score(adapted, test_x, device)),
            ):
                records.append({
                    "target_subject": target, "seed": seed, "method": method,
                    "future_events": split["future_events"], "source_rows": len(train_rows),
                    "adaptation_rows": len(adapt_rows), "test_rows": len(test_rows),
                    "test_preictal": int(test_y.sum()), "test_interictal": int((1 - test_y).sum()),
                    "auroc": float(roc_auc_score(test_y, scores)),
                    "auprc": float(average_precision_score(test_y, scores)),
                })
            LOGGER.info("completed seed %s target %s", seed, target)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "patient_seed.csv", index=False)
    patient = frame.groupby(["target_subject", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("future_events", "first"),
        auroc=("auroc", "mean"), auprc=("auprc", "mean"),
    )
    patient.to_csv(output / "patient_summary.csv", index=False)
    cohort_rows = []
    for method, group in patient.groupby("method", sort=True):
        auc, low, high = bootstrap(group.auroc.to_numpy(float), 20261100 + len(cohort_rows))
        pr, pr_low, pr_high = bootstrap(group.auprc.to_numpy(float), 20262100 + len(cohort_rows))
        cohort_rows.append({
            "method": method, "patients": int(group.target_subject.nunique()),
            "future_events": int(group.future_events.sum()), "macro_auroc": auc,
            "auroc_ci95_low": low, "auroc_ci95_high": high, "macro_auprc": pr,
            "auprc_ci95_low": pr_low, "auprc_ci95_high": pr_high,
        })
    pd.DataFrame(cohort_rows).to_csv(output / "cohort_bootstrap.csv", index=False)
    pivot = patient.pivot(index="target_subject", columns="method", values=["auroc", "auprc"])
    paired = []
    for metric, offset in (("auroc", 1), ("auprc", 2)):
        delta = pivot[(metric, "ssda_spm_causal")] - pivot[(metric, "ssda_spm_source_only")]
        value, low, high = bootstrap(delta.to_numpy(float), 20263100 + offset)
        paired.append({
            "contrast": "ssda_spm_causal_minus_source_only", "metric": metric,
            "mean_delta": value, "ci95_low": low, "ci95_high": high,
            "positive_patients": int((delta > 0).sum()), "median_delta": float(delta.median()),
        })
    pd.DataFrame(paired).to_csv(output / "paired_bootstrap.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "targets": targets, "eligible_targets": [target for target, _ in eligible],
        "seeds": seeds, "source_epochs": args.source_epochs,
        "adaptation_epochs": args.adaptation_epochs, "source_event_cap": args.source_event_cap,
        "support_class_cap": args.support_class_cap,
        "batch_size": args.batch_size,
        "source_lr": args.source_lr,
        "adaptation_lr": args.adaptation_lr,
        "align_weight": args.align_weight,
        "consistency_weight": args.consistency_weight,
        "coral_weight": args.coral_weight,
        "entropy_weight": args.entropy_weight,
        "noise_std": args.noise_std,
        "identity_aliases": {"01": "01", "21": "01"},
        "source_rule": "exclude all sessions sharing target identity",
        "device": str(device),
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SSDA-SPM comparator on the CHB-MIT feature store.")
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--output-dir", default="results/ssda_spm")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--source-epochs", type=int, default=8)
    parser.add_argument("--adaptation-epochs", type=int, default=6)
    parser.add_argument("--source-event-cap", type=int, default=128)
    parser.add_argument("--support-class-cap", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--source-lr", type=float, default=8e-4)
    parser.add_argument("--adaptation-lr", type=float, default=3e-4)
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--consistency-weight", type=float, default=0.10)
    parser.add_argument("--coral-weight", type=float, default=0.01)
    parser.add_argument("--entropy-weight", type=float, default=0.005)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--device", default="auto")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

