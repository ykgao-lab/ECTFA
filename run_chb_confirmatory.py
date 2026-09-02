#!/usr/bin/env python3
"""Reproduce the CHB-MIT forward experiment reported in the TIM manuscript.

The input is a feature-store directory containing two metadata CSV files and
two ``.npy`` tensors with shape ``[N, 18, 20, 44]``.  No data are distributed
with this repository.  The target patient's first usable event is adaptation
support; later events and post-event interictal windows are future tests.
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


DEFAULT_TARGETS = ["02", "05", "09", "10", "13", "18", "20", "21", "22"]
DEFAULT_SEEDS = [20260829, 20260830, 20260831, 20260832, 20260833]


class FeatureStore:
    """Metadata plus lazy memory-mapped preictal/interictal tensors."""

    def __init__(self, root: Path):
        pre_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_preictal_metadata.csv")
        int_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_interictal_metadata.csv")
        self.pre = np.load(root / "segments/phase11_b5_bandpower_sequence_preictal.npy", mmap_mode="r")
        self.inter = np.load(root / "segments/phase11_b5_bandpower_sequence_interictal.npy", mmap_mode="r")
        if self.pre.ndim != 4 or tuple(self.pre.shape[1:]) != (18, 20, 44):
            raise ValueError(f"unexpected preictal tensor shape: {self.pre.shape}")
        if self.inter.ndim != 4 or tuple(self.inter.shape[1:]) != (18, 20, 44):
            raise ValueError(f"unexpected interictal tensor shape: {self.inter.shape}")
        pre_meta["label"] = 1
        int_meta["label"] = 0
        pre_meta["array_index"] = np.arange(len(pre_meta), dtype=np.int64)
        int_meta["array_index"] = np.arange(len(int_meta), dtype=np.int64)
        self.meta = pd.concat([pre_meta, int_meta], ignore_index=True)
        self.meta["subject_norm"] = self.meta["subject_id"].astype(str).str.extract(r"(\d+)")[0].str.zfill(2)
        self.meta["timestamp"] = pd.to_datetime(self.meta["start_time"], errors="coerce")

    def get(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        labels = self.meta.iloc[rows]["label"].to_numpy(np.int8)
        indices = self.meta.iloc[rows]["array_index"].to_numpy(np.int64)
        out = np.empty((len(rows), 18, 20, 44), dtype=np.float32)
        positive = labels == 1
        if positive.any():
            out[positive] = np.asarray(self.pre[indices[positive]], dtype=np.float32)
        if (~positive).any():
            out[~positive] = np.asarray(self.inter[indices[~positive]], dtype=np.float32)
        return out


class TFSNet(nn.Module):
    """The 7,066-parameter channel-shared temporal-frequency encoder."""

    def __init__(self, features: int = 44, hidden: int = 32):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.channel = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU())
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(hidden, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.temporal(x)
        temporal = torch.cat([z.mean(2), z.std(2, unbiased=False)], dim=-1)
        pooled = self.channel(temporal.mean(1))
        return self.head(torch.cat([pooled, z[:, :, -1].mean(1)], dim=-1))


class TemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, width)
        self.norm2 = nn.GroupNorm(8, width)
        self.drop = nn.Dropout(0.10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(F.gelu(self.norm1(self.conv1(x))))
        y = self.drop(F.gelu(self.norm2(self.conv2(y))))
        return F.gelu(x + y)


class TCNBaseline(nn.Module):
    """Protocol-matched three-block dilated TCN comparator (width 16)."""

    def __init__(self, width: int = 16):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(18 * 44), nn.Linear(18 * 44, width), nn.GELU())
        self.tcn = nn.Sequential(TemporalBlock(width, 1), TemporalBlock(width, 2), TemporalBlock(width, 4))
        self.head = nn.Sequential(
            nn.LayerNorm(width * 2), nn.Linear(width * 2, width), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(width, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (18, 20, 44):
            raise ValueError(f"expected [B,18,20,44], got {tuple(x.shape)}")
        b = x.shape[0]
        tokens = x.permute(0, 2, 1, 3).reshape(b, 20, 18 * 44)
        z = self.projection(tokens).transpose(1, 2)
        z = self.tcn(z)
        return self.head(torch.cat([z.mean(2), z[:, :, -1]], dim=1))


class TemporalFrequencyTransformer(nn.Module):
    """Modern transformer comparator for global channel/time interactions.

    Every short-time frame is a token containing all channel-frequency values.
    This follows the design motivation of recent EEGformer and B2-ViT seizure
    models while retaining exactly the same input and forward protocol.
    """

    def __init__(self, channels: int = 18, features: int = 44, width: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.channels = channels
        self.features = features
        self.frame_projection = nn.Sequential(
            nn.LayerNorm(channels * features), nn.Linear(channels * features, width), nn.GELU()
        )
        self.position = nn.Parameter(torch.zeros(1, 20, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=0.10, activation="gelu", batch_first=True, norm_first=True,
        )
        # Pre-norm is stable for the short six-epoch adaptation; disable the
        # nested-tensor fast path because fixed-length tokens do not benefit
        # from it and PyTorch otherwise emits a warning for norm_first layers.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(width, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.channels, 20, self.features):
            raise ValueError(f"expected [B,{self.channels},20,{self.features}], got {tuple(x.shape)}")
        batch = x.shape[0]
        tokens = x.permute(0, 2, 1, 3).reshape(batch, 20, self.channels * self.features)
        z = self.encoder(self.frame_projection(tokens) + self.position)
        return self.head(torch.cat([z.mean(dim=1), z[:, -1]], dim=1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def strict_split(meta: pd.DataFrame, target: str) -> dict[str, object] | None:
    """Create the causal event-1 support/future-test split."""
    target = str(target).zfill(2)
    group = meta[meta["subject_norm"].eq(target)].copy()
    positive = group[group["label"].eq(1)].copy()
    if positive.empty:
        return None
    event_table = (
        positive.groupby("seizure_id", as_index=False)
        .agg(event_start=("timestamp", "min"), event_rows=("label", "size"))
        .dropna(subset=["event_start"])
        .sort_values(["event_start", "seizure_id"])
    )
    if len(event_table) < 2:
        return None
    first_id = event_table.iloc[0]["seizure_id"]
    first_rows = positive[positive["seizure_id"].eq(first_id)]
    first_start = first_rows["timestamp"].min()
    onset = first_rows["timestamp"] + pd.to_timedelta(first_rows["time_to_onset_sec"], unit="s")
    first_onset = onset.dropna().median()
    if pd.isna(first_start) or pd.isna(first_onset):
        return None
    future_ids = set(event_table.iloc[1:]["seizure_id"].tolist())
    negative = group[group["label"].eq(0)]
    support_neg = negative.index[negative["timestamp"] < first_start].to_numpy(np.int64)
    future_neg = negative.index[negative["timestamp"] > first_onset].to_numpy(np.int64)
    future_pre = positive.index[positive["seizure_id"].isin(future_ids)].to_numpy(np.int64)
    first_pre = first_rows.index.to_numpy(np.int64)
    if min(len(first_pre), len(support_neg), len(future_pre), len(future_neg)) == 0:
        return None
    return {
        "first_event": first_id,
        "first_pre": first_pre,
        "support_neg": support_neg,
        "future_pre": future_pre,
        "future_neg": future_neg,
        "future_events": len(future_ids),
    }


def source_rows(meta: pd.DataFrame, source_subjects: list[str], rng: np.random.Generator, cap: int = 128) -> np.ndarray:
    selected: list[np.ndarray] = []
    for subject in source_subjects:
        group = meta[meta["subject_norm"].eq(subject)]
        positive_parts: list[np.ndarray] = []
        for _, event in group[group["label"].eq(1)].groupby("seizure_id", sort=True):
            rows = event.index.to_numpy(np.int64)
            if len(rows) > cap:
                rows = rng.choice(rows, cap, replace=False)
            positive_parts.append(rows)
        if not positive_parts:
            continue
        positive = np.concatenate(positive_parts)
        negative = group.index[group["label"].eq(0)].to_numpy(np.int64)
        keep = min(len(negative), 2 * len(positive))
        if len(negative) > keep:
            negative = rng.choice(negative, keep, replace=False)
        selected.append(np.concatenate([positive, negative]))
    if not selected:
        raise ValueError("no source patient contains both classes")
    rows = np.concatenate(selected)
    rng.shuffle(rows)
    return rows


def balanced_event(pre: np.ndarray, neg: np.ndarray, rng: np.random.Generator, cap: int = 256) -> tuple[np.ndarray, np.ndarray]:
    count = min(len(pre), len(neg), cap)
    p = pre if len(pre) <= count else rng.choice(pre, count, replace=False)
    n = neg if len(neg) <= count else rng.choice(neg, count, replace=False)
    rows = np.concatenate([p, n])
    labels = np.concatenate([np.ones(len(p), np.int64), np.zeros(len(n), np.int64)])
    order = rng.permutation(len(rows))
    return rows[order], labels[order]


def fit_normalization(store: FeatureStore, rows: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((18, 20, 44), dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for start in range(0, len(rows), chunk):
        part = store.get(rows[start:start + chunk])
        total += part.sum(axis=0, dtype=np.float64)
        square += np.square(part).sum(axis=0, dtype=np.float64)
        count += len(part)
    mean = (total / count).astype(np.float32)
    variance = np.maximum(square / count - np.square(mean.astype(np.float64)), 1e-6)
    return mean, np.sqrt(variance).astype(np.float32)


def batch_tensor(store: FeatureStore, rows: np.ndarray, mean: np.ndarray, spread: np.ndarray) -> torch.Tensor:
    values = store.get(rows)
    return torch.from_numpy(np.clip((values - mean) / spread, -8.0, 8.0).astype(np.float32))


def train_model(model: nn.Module, store: FeatureStore, rows: np.ndarray, labels: np.ndarray, mean: np.ndarray, spread: np.ndarray, *, epochs: int, batch_size: int, seed: int, lr: float, device: torch.device, cached_x: torch.Tensor | None = None) -> nn.Module:
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    labels = labels.astype(np.int64)
    rng = np.random.default_rng(seed)
    # Cache the selected rows once per target split.  The feature store is
    # memory-mapped for low baseline memory use, but repeatedly materializing
    # the same rows inside every mini-batch makes multi-seed comparisons
    # unnecessarily I/O bound.
    x_all = (cached_x if cached_x is not None else batch_tensor(store, rows, mean, spread)).to(device)
    for epoch in range(int(epochs)):
        order = rng.permutation(len(rows))
        model.train()
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            x = x_all[idx]
            y = torch.from_numpy(labels[idx]).to(device)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, store: FeatureStore, rows: np.ndarray, mean: np.ndarray, spread: np.ndarray, device: torch.device, batch_size: int, cached_x: torch.Tensor | None = None) -> np.ndarray:
    scores: list[np.ndarray] = []
    model.eval()
    x_all = (cached_x if cached_x is not None else batch_tensor(store, rows, mean, spread)).to(device)
    for start in range(0, len(rows), batch_size):
        x = x_all[start:start + batch_size]
        scores.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=float)


def bootstrap(values: np.ndarray, seed: int, draws: int = 50000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def run(args: argparse.Namespace) -> None:
    root = Path(args.feature_root)
    store = FeatureStore(root)
    targets = [str(t).zfill(2) for t in args.targets]
    seeds = [int(s) for s in args.seeds]
    splits = {target: strict_split(store.meta, target) for target in targets}
    eligible = [(target, split) for target, split in splits.items() if split is not None]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"target_subject": t, "eligible": s is not None, "future_events": None if s is None else s["future_events"],
          "first_preictal_rows": None if s is None else len(s["first_pre"]),
          "support_interictal_rows": None if s is None else len(s["support_neg"]),
          "future_preictal_rows": None if s is None else len(s["future_pre"]),
          "future_interictal_rows": None if s is None else len(s["future_neg"])} for t, s in splits.items()]
    ).to_csv(out / "split_audit.csv", index=False)
    all_subjects = sorted(store.meta["subject_norm"].dropna().unique().tolist())
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for target_index, (target, split) in enumerate(eligible):
            source = [subject for subject in all_subjects if subject != target]
            train_rows = source_rows(store.meta, source, np.random.default_rng(seed + target_index * 100), args.source_event_cap)
            train_y = store.meta["label"].to_numpy(np.int64)[train_rows]
            mean, spread = fit_normalization(store, train_rows)
            adapt_rows, adapt_y = balanced_event(split["first_pre"], split["support_neg"], np.random.default_rng(seed + 17 + target_index))
            test_rows = np.concatenate([split["future_pre"], split["future_neg"]])
            test_y = np.concatenate([np.ones(len(split["future_pre"]), np.int64), np.zeros(len(split["future_neg"]), np.int64)])
            # Materialize the three fixed partitions once.  All model
            # comparators then consume identical normalized tensors.
            train_x = batch_tensor(store, train_rows, mean, spread)
            adapt_x = batch_tensor(store, adapt_rows, mean, spread)
            test_x = batch_tensor(store, test_rows, mean, spread)

            def record(method: str, model: nn.Module) -> None:
                score = predict(model, store, test_rows, mean, spread, device, args.batch_size, cached_x=test_x)
                rows.append({"target_subject": target, "seed": seed, "method": method,
                             "future_events": split["future_events"], "source_rows": len(train_rows),
                             "adaptation_rows": len(adapt_rows), "test_rows": len(test_rows),
                             "test_preictal": int(test_y.sum()), "test_interictal": int((1 - test_y).sum()),
                             "auroc": float(roc_auc_score(test_y, score)), "auprc": float(average_precision_score(test_y, score)),
                             "test_used_for_selection": False})

            if args.model in {"ectfa", "all"}:
                source_model = train_model(TFSNet(), store, train_rows, train_y, mean, spread, epochs=args.source_epochs,
                                            batch_size=args.batch_size, seed=seed + target_index, lr=8e-4, device=device, cached_x=train_x)
                record("ectfa_source_only", source_model)
                true_model = train_model(copy.deepcopy(source_model), store, adapt_rows, adapt_y, mean, spread,
                                         epochs=args.adaptation_epochs, batch_size=args.batch_size, seed=seed + 53 + target_index, lr=3e-4, device=device, cached_x=adapt_x)
                record("ectfa_first_event", true_model)
                if args.controls:
                    permuted = train_model(copy.deepcopy(source_model), store, adapt_rows,
                                           np.random.default_rng(seed + 1007 + target_index).permutation(adapt_y), mean, spread,
                                           epochs=args.adaptation_epochs, batch_size=args.batch_size, seed=seed + 153 + target_index, lr=3e-4, device=device, cached_x=adapt_x)
                    inverted = train_model(copy.deepcopy(source_model), store, adapt_rows, 1 - adapt_y, mean, spread,
                                           epochs=args.adaptation_epochs, batch_size=args.batch_size, seed=seed + 253 + target_index, lr=3e-4, device=device, cached_x=adapt_x)
                    record("ectfa_permuted_labels", permuted)
                    record("ectfa_inverted_labels", inverted)

            if args.model in {"tcn", "all"}:
                tcn_source = train_model(TCNBaseline(), store, train_rows, train_y, mean, spread, epochs=args.source_epochs,
                                         batch_size=args.tcn_batch_size, seed=seed + target_index, lr=args.tcn_source_lr, device=device, cached_x=train_x)
                record("tcn_source_only", tcn_source)
                tcn_adapt = train_model(copy.deepcopy(tcn_source), store, adapt_rows, adapt_y, mean, spread,
                                        epochs=args.adaptation_epochs, batch_size=args.tcn_batch_size, seed=seed + 53 + target_index, lr=args.tcn_adaptation_lr, device=device, cached_x=adapt_x)
                record("tcn_first_event", tcn_adapt)
            if args.model in {"transformer", "all"}:
                transformer_source = train_model(
                    TemporalFrequencyTransformer(), store, train_rows, train_y, mean, spread,
                    epochs=args.source_epochs, batch_size=args.transformer_batch_size,
                    seed=seed + target_index, lr=2e-4, device=device, cached_x=train_x,
                )
                record("transformer_source_only", transformer_source)
                transformer_adapt = train_model(
                    copy.deepcopy(transformer_source), store, adapt_rows, adapt_y, mean, spread,
                    epochs=args.adaptation_epochs, batch_size=args.transformer_batch_size,
                    seed=seed + 53 + target_index, lr=1e-4, device=device, cached_x=adapt_x,
                )
                record("transformer_first_event", transformer_adapt)
            print(f"seed={seed} target={target} done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "patient_seed.csv", index=False)
    patient = frame.groupby(["target_subject", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), future_events=("future_events", "first"), auroc=("auroc", "mean"), auprc=("auprc", "mean")
    )
    patient.to_csv(out / "patient_summary.csv", index=False)
    cohort_rows = []
    for method, group in patient.groupby("method", sort=True):
        auc, lo, hi = bootstrap(group.auroc.to_numpy(float), 20261000 + len(cohort_rows))
        pr, pr_lo, pr_hi = bootstrap(group.auprc.to_numpy(float), 20262000 + len(cohort_rows))
        cohort_rows.append({"method": method, "patients": int(group.target_subject.nunique()), "future_events": int(group.future_events.sum()),
                            "macro_auroc": auc, "auroc_ci95_low": lo, "auroc_ci95_high": hi,
                            "macro_auprc": pr, "auprc_ci95_low": pr_lo, "auprc_ci95_high": pr_hi})
    pd.DataFrame(cohort_rows).to_csv(out / "cohort_bootstrap.csv", index=False)
    # Form paired patient contrasts before bootstrap resampling. This is the
    # inferential quantity reported for adaptation and label-direction tests.
    paired_rows: list[dict[str, object]] = []
    pivot = patient.pivot(index="target_subject", columns="method", values=["auroc", "auprc"])
    available = set(patient.method.astype(str))
    contrasts = []
    if {"ectfa_first_event", "ectfa_source_only"}.issubset(available):
        contrasts.append(("ectfa_first_event", "ectfa_source_only"))
    if {"ectfa_first_event", "ectfa_permuted_labels"}.issubset(available):
        contrasts.append(("ectfa_first_event", "ectfa_permuted_labels"))
    if {"ectfa_first_event", "ectfa_inverted_labels"}.issubset(available):
        contrasts.append(("ectfa_first_event", "ectfa_inverted_labels"))
    for left, right in contrasts:
        for metric, offset in (("auroc", 1), ("auprc", 2)):
            delta = pivot[(metric, left)] - pivot[(metric, right)]
            value, low, high = bootstrap(delta.to_numpy(float), 20263000 + len(paired_rows) + offset)
            paired_rows.append({
                "contrast": f"{left}_minus_{right}", "metric": metric,
                "mean_delta": value, "ci95_low": low, "ci95_high": high,
                "positive_patients": int((delta > 0).sum()),
                "median_delta": float(delta.median()),
            })
    pd.DataFrame(paired_rows).to_csv(out / "paired_bootstrap.csv", index=False)
    metadata = {"feature_root": str(root), "targets": targets, "eligible_targets": [t for t, _ in eligible], "seeds": seeds,
                "model": args.model, "source_epochs": args.source_epochs, "adaptation_epochs": args.adaptation_epochs,
                "batch_sizes": {"ectfa": args.batch_size, "transformer": args.transformer_batch_size, "tcn": args.tcn_batch_size},
                "learning_rates": {"ectfa": [8e-4, 3e-4], "transformer": [2e-4, 1e-4], "tcn": [args.tcn_source_lr, args.tcn_adaptation_lr]},
                "parameter_counts": {"ectfa": sum(p.numel() for p in TFSNet().parameters()),
                                     "transformer": sum(p.numel() for p in TemporalFrequencyTransformer().parameters()),
                                     "tcn": sum(p.numel() for p in TCNBaseline().parameters())},
                "source_interictal_rule": "at most 2x source positive rows per patient",
                "target_protocol": "first event preictal plus strictly prior interictal support; events 2+ plus post-event interictal future test",
                "future_test_used_for_selection": False, "device": str(device)}
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(cohort_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", required=True, help="CHB-MIT feature-store directory")
    parser.add_argument("--output-dir", default="chb_confirmatory_results")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--model", choices=["ectfa", "tcn", "transformer", "all"], default="ectfa")
    parser.add_argument("--controls", action="store_true", help="also fit permuted/inverted event-1 controls")
    parser.add_argument("--source-epochs", type=int, default=8)
    parser.add_argument("--adaptation-epochs", type=int, default=6)
    parser.add_argument("--source-event-cap", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tcn-batch-size", type=int, default=512)
    parser.add_argument("--tcn-source-lr", type=float, default=2e-4)
    parser.add_argument("--tcn-adaptation-lr", type=float, default=1e-4)
    parser.add_argument("--transformer-batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
