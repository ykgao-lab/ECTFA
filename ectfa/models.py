"""Neural architectures used by the CHB-MIT comparison."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CPURandomDropout(nn.Module):
    """Apply a CPU-generated dropout mask on the tensor's calculation device."""

    def __init__(self, p: float = 0.15):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        mask = F.dropout(torch.ones(x.shape, dtype=x.dtype, device="cpu"), self.p, training=True)
        return x * mask.to(x.device)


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
    """Residual dilated temporal block used by the TCN comparator."""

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
    """Protocol-matched three-block dilated TCN comparator."""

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
        batch = x.shape[0]
        tokens = x.permute(0, 2, 1, 3).reshape(batch, 20, 18 * 44)
        z = self.projection(tokens).transpose(1, 2)
        z = self.tcn(z)
        return self.head(torch.cat([z.mean(2), z[:, :, -1]], dim=1))


class TemporalFrequencyTransformer(nn.Module):
    """Transformer comparator for global channel and time interactions."""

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
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(width, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = (self.channels, 20, self.features)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"expected [B,{self.channels},20,{self.features}], got {tuple(x.shape)}")
        batch = x.shape[0]
        tokens = x.permute(0, 2, 1, 3).reshape(batch, 20, self.channels * self.features)
        z = self.encoder(self.frame_projection(tokens) + self.position)
        return self.head(torch.cat([z.mean(dim=1), z[:, -1]], dim=1))
