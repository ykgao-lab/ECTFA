"""Deterministic training and inference helpers."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import FeatureStore, batch_tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: nn.Module, store: FeatureStore, rows: np.ndarray, labels: np.ndarray,
    mean: np.ndarray, spread: np.ndarray, *, epochs: int, batch_size: int,
    seed: int, lr: float, device: torch.device, cached_x: torch.Tensor | None = None,
) -> nn.Module:
    """Fit a model using the fixed source/adaptation optimization protocol."""
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    x_all = (cached_x if cached_x is not None else batch_tensor(store, rows, mean, spread)).to(device)
    for _ in range(int(epochs)):
        order = rng.permutation(len(rows))
        model.train()
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            loss = F.cross_entropy(
                model(x_all[indices]), torch.from_numpy(labels[indices]).to(device), label_smoothing=0.02
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


def train_ectfa(
    model: nn.Module, store: FeatureStore, rows: np.ndarray, labels: np.ndarray,
    mean: np.ndarray, spread: np.ndarray, *, epochs: int, batch_size: int,
    seed: int, lr: float, device: torch.device, cached_x: torch.Tensor | None = None,
) -> nn.Module:
    """Fit ECTFA after the caller seeds model construction or adaptation."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_all = (cached_x if cached_x is not None else batch_tensor(store, rows, mean, spread)).to(device)
    y_all = torch.from_numpy(np.asarray(labels, dtype=np.int64)).to(device)
    rng = np.random.default_rng(seed)
    for _ in range(int(epochs)):
        order = rng.permutation(len(rows))
        model.train()
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            loss = F.cross_entropy(model(x_all[indices]), y_all[indices], label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(
    model: nn.Module, store: FeatureStore, rows: np.ndarray, mean: np.ndarray,
    spread: np.ndarray, device: torch.device, batch_size: int,
    cached_x: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    x_all = (cached_x if cached_x is not None else batch_tensor(store, rows, mean, spread)).to(device)
    scores = [torch.softmax(model(x_all[start:start + batch_size]), dim=1)[:, 1].cpu().numpy()
              for start in range(0, len(rows), batch_size)]
    return np.concatenate(scores) if scores else np.empty(0, dtype=float)
