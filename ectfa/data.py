"""Feature-store loading and chronological patient-level data splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


IDENTITY_ALIASES = {"01": "01", "21": "01"}


class FeatureStore:
    """Metadata and memory-mapped preictal/interictal feature tensors."""

    def __init__(self, root: Path):
        root = Path(root)
        pre_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_preictal_metadata.csv")
        int_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_interictal_metadata.csv")
        self.pre = np.load(root / "segments/phase11_b5_bandpower_sequence_preictal.npy", mmap_mode="r")
        self.inter = np.load(root / "segments/phase11_b5_bandpower_sequence_interictal.npy", mmap_mode="r")
        for name, values in (("preictal", self.pre), ("interictal", self.inter)):
            if values.ndim != 4 or tuple(values.shape[1:]) != (18, 20, 44):
                raise ValueError(f"unexpected {name} tensor shape: {values.shape}")
        pre_meta["label"] = 1
        int_meta["label"] = 0
        pre_meta["array_index"] = np.arange(len(pre_meta), dtype=np.int64)
        int_meta["array_index"] = np.arange(len(int_meta), dtype=np.int64)
        self.meta = pd.concat([pre_meta, int_meta], ignore_index=True)
        self.meta["subject_norm"] = self.meta["subject_id"].astype(str).str.extract(r"(\d+)")[0].str.zfill(2)
        self.meta["timestamp"] = pd.to_datetime(self.meta["start_time"], errors="coerce")
        if len(pre_meta) != len(self.pre) or len(int_meta) != len(self.inter):
            raise ValueError("metadata and tensor row counts do not match")

    def get(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        subset = self.meta.iloc[rows]
        labels = subset["label"].to_numpy(np.int8)
        indices = subset["array_index"].to_numpy(np.int64)
        output = np.empty((len(rows), 18, 20, 44), dtype=np.float32)
        positive = labels == 1
        if positive.any():
            output[positive] = np.asarray(self.pre[indices[positive]], dtype=np.float32)
        if (~positive).any():
            output[~positive] = np.asarray(self.inter[indices[~positive]], dtype=np.float32)
        return output


def subject_identity(subject: str, aliases: dict[str, str] | None = None) -> str:
    mapping = IDENTITY_ALIASES if aliases is None else aliases
    return mapping.get(str(subject).zfill(2), str(subject).zfill(2))


def source_subjects(subjects: list[str], target: str, aliases: dict[str, str] | None = None) -> list[str]:
    """Return source subjects after excluding all sessions of target identity."""
    identity = subject_identity(target, aliases)
    return [subject for subject in subjects if subject_identity(subject, aliases) != identity]


def strict_split(meta: pd.DataFrame, target: str) -> dict[str, object] | None:
    """Create the causal first-event support and later-event test split."""
    target = str(target).zfill(2)
    group = meta[meta["subject_norm"].eq(target)].copy()
    positive = group[group["label"].eq(1)]
    if positive.empty:
        return None
    event_table = positive.groupby("seizure_id", as_index=False).agg(
        event_start=("timestamp", "min"), event_rows=("label", "size")
    ).dropna(subset=["event_start"]).sort_values(["event_start", "seizure_id"])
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
    return {"first_event": first_id, "first_pre": first_pre, "support_neg": support_neg,
            "future_pre": future_pre, "future_neg": future_neg, "future_events": len(future_ids)}


def source_rows(meta: pd.DataFrame, subjects: list[str], rng: np.random.Generator, cap: int = 128) -> np.ndarray:
    selected: list[np.ndarray] = []
    for subject in subjects:
        group = meta[meta["subject_norm"].eq(subject)]
        positive_parts = []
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
    positive = pre if len(pre) <= count else rng.choice(pre, count, replace=False)
    negative = neg if len(neg) <= count else rng.choice(neg, count, replace=False)
    rows = np.concatenate([positive, negative])
    labels = np.concatenate([np.ones(len(positive), np.int64), np.zeros(len(negative), np.int64)])
    order = rng.permutation(len(rows))
    return rows[order], labels[order]


def fit_normalization(store: FeatureStore, rows: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((18, 20, 44), dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for start in range(0, len(rows), chunk):
        values = store.get(rows[start:start + chunk])
        total += values.sum(axis=0, dtype=np.float64)
        square += np.square(values).sum(axis=0, dtype=np.float64)
        count += len(values)
    if count == 0:
        raise ValueError("cannot fit normalization on an empty row set")
    mean = (total / count).astype(np.float32)
    variance = np.maximum(square / count - np.square(mean.astype(np.float64)), 1e-6)
    return mean, np.sqrt(variance).astype(np.float32)


def fit_source_normalization(store: FeatureStore, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the source-only direct mean/std reduction of the ECTFA experiment."""
    sample = store.get(rows)
    return sample.mean(0).astype(np.float32), sample.std(0).clip(min=1e-3).astype(np.float32)


def batch_tensor(store: FeatureStore, rows: np.ndarray, mean: np.ndarray, spread: np.ndarray) -> torch.Tensor:
    values = store.get(rows)
    return torch.from_numpy(np.clip((values - mean) / spread, -8.0, 8.0).astype(np.float32))
