#!/usr/bin/env python3
"""Causal, matched SSDA-SPM comparator for the TIM study.

The published SSDA-SPM method uses feature alignment and consistency
regularization with labelled and unlabelled target data.  This implementation
keeps the same objective but restricts all target rows to the first-event
support interval, so later events remain a strictly forward test set.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from run_chb_confirmatory import (
    DEFAULT_SEEDS, DEFAULT_TARGETS, FeatureStore, TFSNet, balanced_event,
    batch_tensor, bootstrap, fit_normalization, set_seed, source_rows,
    strict_split, train_model,
)


class SSDAFeatureNet(TFSNet):
    """TFSNet with an explicit feature output for FA/CR losses."""

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.temporal(x)
        temporal = torch.cat([z.mean(2), z.std(2, unbiased=False)], dim=-1)
        pooled = self.channel(temporal.mean(1))
        return torch.cat([pooled, z[:, :, -1].mean(1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def _coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Second-order feature alignment used alongside mean alignment."""
    if source.shape[0] < 2 or target.shape[0] < 2:
        return source.new_zeros(())
    source = source - source.mean(0, keepdim=True)
    target = target - target.mean(0, keepdim=True)
    cs = source.T @ source / max(source.shape[0] - 1, 1)
    ct = target.T @ target / max(target.shape[0] - 1, 1)
    return (cs - ct).pow(2).mean()


def _sym_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p = F.log_softmax(p_logits, dim=1)
    q = F.log_softmax(q_logits, dim=1)
    p_prob = p.exp()
    q_prob = q.exp()
    return 0.5 * (F.kl_div(p, q_prob, reduction="batchmean") + F.kl_div(q, p_prob, reduction="batchmean"))


def adapt_ssda(
    model: SSDAFeatureNet,
    source_x: torch.Tensor,
    source_y: np.ndarray,
    target_x: torch.Tensor,
    target_y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    device: torch.device,
    align_weight: float,
    consistency_weight: float,
    coral_weight: float,
    entropy_weight: float,
    noise_std: float,
) -> SSDAFeatureNet:
    """Perform target update with supervised support, FA and CR objectives."""
    set_seed(seed)
    model = model.to(device)
    source_y = np.asarray(source_y, dtype=np.int64)
    target_y = np.asarray(target_y, dtype=np.int64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sx = source_x.to(device)
    tx = target_x.to(device)
    sy = torch.from_numpy(source_y).to(device)
    ty = torch.from_numpy(target_y).to(device)
    source_rng = np.random.default_rng(seed + 101)
    target_rng = np.random.default_rng(seed + 202)
    source_steps = max(1, int(np.ceil(len(source_y) / batch_size)))
    target_steps = max(1, int(np.ceil(len(target_y) / batch_size)))
    steps = max(source_steps, target_steps)
    for _ in range(int(epochs)):
        model.train()
        source_order = source_rng.permutation(len(source_y))
        target_order = target_rng.permutation(len(target_y))
        for step in range(steps):
            # Modular indexing gives deterministic wrap-around batches even
            # when source and target support sizes are not multiples of B.
            ns = min(batch_size, len(source_y))
            nt = min(batch_size, len(target_y))
            si = source_order[(np.arange(ns) + step * batch_size) % len(source_y)]
            ti = target_order[(np.arange(nt) + step * batch_size) % len(target_y)]
            xs, ys = sx[si], sy[si]
            xt, yt = tx[ti], ty[ti]
            source_features = model.encode(xs)
            target_features = model.encode(xt)
            source_logits = model.head(source_features)
            target_logits = model.head(target_features)
            # The labelled target support is used only as supervision for the
            # first event; its same rows also supply the allowed unlabeled view.
            weak_logits = model(xt)
            strong_logits = model(xt + noise_std * torch.randn_like(xt))
            supervised = F.cross_entropy(source_logits, ys, label_smoothing=0.02)
            supervised = supervised + F.cross_entropy(target_logits, yt, label_smoothing=0.02)
            feature_alignment = (source_features.mean(0) - target_features.mean(0)).pow(2).mean()
            consistency = _sym_kl(weak_logits, strong_logits)
            entropy = -(F.softmax(weak_logits, 1) * F.log_softmax(weak_logits, 1)).sum(1).mean()
            loss = (
                supervised
                + align_weight * feature_alignment
                + consistency_weight * consistency
                + coral_weight * _coral_loss(source_features, target_features)
                + entropy_weight * entropy
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


def run(args: argparse.Namespace) -> None:
    root = Path(args.feature_root)
    store = FeatureStore(root)
    targets = [str(t).zfill(2) for t in args.targets]
    seeds = [int(s) for s in args.seeds]
    split_map = {target: strict_split(store.meta, target) for target in targets}
    eligible = [(target, split) for target, split in split_map.items() if split is not None]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"target_subject": t, "eligible": s is not None,
          "future_events": None if s is None else s["future_events"],
          "first_preictal_rows": None if s is None else len(s["first_pre"]),
          "support_interictal_rows": None if s is None else len(s["support_neg"]),
          "future_preictal_rows": None if s is None else len(s["future_pre"]),
          "future_interictal_rows": None if s is None else len(s["future_neg"])}
         for t, s in split_map.items()]
    ).to_csv(out / "split_audit.csv", index=False)
    all_subjects = sorted(store.meta["subject_norm"].dropna().unique().tolist())
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    records: list[dict[str, object]] = []
    labels_all = store.meta["label"].to_numpy(np.int64)
    for seed in seeds:
        for target_index, (target, split) in enumerate(eligible):
            source = [subject for subject in all_subjects if subject != target]
            train_rows = source_rows(store.meta, source, np.random.default_rng(seed + target_index * 100), args.source_event_cap)
            train_y = labels_all[train_rows]
            mean, spread = fit_normalization(store, train_rows)
            adapt_rows, adapt_y = balanced_event(split["first_pre"], split["support_neg"], np.random.default_rng(seed + 17 + target_index))
            test_rows = np.concatenate([split["future_pre"], split["future_neg"]])
            test_y = np.concatenate([np.ones(len(split["future_pre"]), np.int64), np.zeros(len(split["future_neg"]), np.int64)])
            train_x = batch_tensor(store, train_rows, mean, spread)
            adapt_x = batch_tensor(store, adapt_rows, mean, spread)
            test_x = batch_tensor(store, test_rows, mean, spread)
            source_model = train_model(
                SSDAFeatureNet(), store, train_rows, train_y, mean, spread,
                epochs=args.source_epochs, batch_size=args.batch_size,
                seed=seed + target_index, lr=args.source_lr, device=device, cached_x=train_x,
            )
            # Source-only score is retained as a paired reference.
            with torch.no_grad():
                source_score = torch.softmax(source_model(test_x.to(device)), 1)[:, 1].cpu().numpy()
            adapted = adapt_ssda(
                copy.deepcopy(source_model), train_x, train_y, adapt_x, adapt_y,
                epochs=args.adaptation_epochs, batch_size=args.batch_size,
                seed=seed + 53 + target_index, lr=args.adaptation_lr, device=device,
                align_weight=args.align_weight, consistency_weight=args.consistency_weight,
                coral_weight=args.coral_weight, entropy_weight=args.entropy_weight,
                noise_std=args.noise_std,
            )
            with torch.no_grad():
                adapted_score = torch.softmax(adapted(test_x.to(device)), 1)[:, 1].cpu().numpy()
            for method, score in (("ssda_spm_source_only", source_score), ("ssda_spm_causal", adapted_score)):
                records.append({"target_subject": target, "seed": seed, "method": method,
                                "future_events": split["future_events"], "source_rows": len(train_rows),
                                "adaptation_rows": len(adapt_rows), "test_rows": len(test_rows),
                                "test_preictal": int(test_y.sum()), "test_interictal": int((1 - test_y).sum()),
                                "auroc": float(roc_auc_score(test_y, score)),
                                "auprc": float(average_precision_score(test_y, score)),
                                "test_used_for_selection": False})
            print(f"seed={seed} target={target} done", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "patient_seed.csv", index=False)
    patient = frame.groupby(["target_subject", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("future_events", "first"), auroc=("auroc", "mean"), auprc=("auprc", "mean")
    )
    patient.to_csv(out / "patient_summary.csv", index=False)
    cohort_rows = []
    for method, group in patient.groupby("method", sort=True):
        auc, lo, hi = bootstrap(group.auroc.to_numpy(float), 20261100 + len(cohort_rows))
        pr, pr_lo, pr_hi = bootstrap(group.auprc.to_numpy(float), 20262100 + len(cohort_rows))
        cohort_rows.append({"method": method, "patients": int(group.target_subject.nunique()), "future_events": int(group.future_events.sum()),
                            "macro_auroc": auc, "auroc_ci95_low": lo, "auroc_ci95_high": hi,
                            "macro_auprc": pr, "auprc_ci95_low": pr_lo, "auprc_ci95_high": pr_hi})
    pd.DataFrame(cohort_rows).to_csv(out / "cohort_bootstrap.csv", index=False)
    pivot = patient.pivot(index="target_subject", columns="method", values=["auroc", "auprc"])
    paired = []
    for metric, offset in (("auroc", 1), ("auprc", 2)):
        delta = pivot[(metric, "ssda_spm_causal")] - pivot[(metric, "ssda_spm_source_only")]
        value, low, high = bootstrap(delta.to_numpy(float), 20263100 + offset)
        paired.append({"contrast": "ssda_spm_causal_minus_source_only", "metric": metric,
                       "mean_delta": value, "ci95_low": low, "ci95_high": high,
                       "positive_patients": int((delta > 0).sum()), "median_delta": float(delta.median())})
    pd.DataFrame(paired).to_csv(out / "paired_bootstrap.csv", index=False)
    metadata = {"feature_root": str(root), "targets": targets, "eligible_targets": [t for t, _ in eligible], "seeds": seeds,
                "model": "causal SSDA-SPM-style FA+CR on TFSNet", "source_epochs": args.source_epochs,
                "adaptation_epochs": args.adaptation_epochs, "source_lr": args.source_lr, "adaptation_lr": args.adaptation_lr,
                "loss_weights": {"feature_alignment": args.align_weight, "consistency": args.consistency_weight,
                                 "coral": args.coral_weight, "entropy": args.entropy_weight, "noise_std": args.noise_std},
                "target_unlabeled_rows": "first-event support rows only; no future-test rows",
                "target_protocol": "first event support adaptation; events 2+ and post-event interictal future test",
                "future_test_used_for_selection": False, "device": str(device)}
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(cohort_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--output-dir", default="ssda_spm_causal_results")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--source-epochs", type=int, default=8)
    parser.add_argument("--adaptation-epochs", type=int, default=6)
    parser.add_argument("--source-event-cap", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--source-lr", type=float, default=8e-4)
    parser.add_argument("--adaptation-lr", type=float, default=3e-4)
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--consistency-weight", type=float, default=0.10)
    parser.add_argument("--coral-weight", type=float, default=0.01)
    parser.add_argument("--entropy-weight", type=float, default=0.005)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--device", default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
