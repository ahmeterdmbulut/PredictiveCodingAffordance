"""Affordance decoder and linear category read-out on the five PCoder features (pc1..pc5).

Both are light probes trained by us on clean crops at t = 0 (plain VGG16 features, which equal
PVGG16 t = 0 reps) and then read out unchanged from PVGG16 reps at every t.
Decisions: CLAUDE.md "Decoder decisions"; numbers: configs/decoder.json.

  reps f_i [B, C_i, 224/s_i, 224/s_i]  (C = 64, 128, 256, 512, 512; s = 1, 2, 4, 8, 16)
  -> FeatureStandardizer (fixed per-channel affine from clean train, t = 0)
  -> AffordanceDecoder: 1x1 conv C_i -> 64, bilinear up to 224, sum + bias, ReLU, 1x1 -> K logits
  -> CategoryReadout:   valid-weighted mean pool per scale, concat [B, 1472], Linear -> n_cat
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features import FEATURE_CHANNELS, FEATURE_STRIDES, Reps


def downsample_valid(valid: torch.Tensor, strides: tuple[int, ...] = FEATURE_STRIDES) -> list[torch.Tensor]:
    """valid [B, S, S] bool -> per scale [B, 1, S/s, S/s] float: fraction of valid pixels in each cell."""
    v = valid[:, None].float()
    return [v if s == 1 else F.avg_pool2d(v, s) for s in strides]


def masked_mean(f: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """f [B, C, H, W], w [B, 1, H, W] >= 0 -> [B, C] weighted mean over positions."""
    return (f * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp_min(1e-8)


class FeatureStandardizer(nn.Module):
    """Fixed per-channel (x - mean) / std for each scale; buffers mean_i, std_i [C_i]."""

    def __init__(self, channels: tuple[int, ...] = FEATURE_CHANNELS) -> None:
        super().__init__()
        for i, c in enumerate(channels):
            self.register_buffer(f"mean{i}", torch.zeros(c))
            self.register_buffer(f"std{i}", torch.ones(c))
        self.n = len(channels)

    def forward(self, reps: Reps) -> Reps:
        return tuple((f - getattr(self, f"mean{i}")[:, None, None]) / getattr(self, f"std{i}")[:, None, None]
                     for i, f in enumerate(reps))


class StandardizerFit:
    """Accumulates valid-weighted per-channel mean / std (float64) over batches of reps."""

    def __init__(self, channels: tuple[int, ...] = FEATURE_CHANNELS, std_min: float = 1e-3) -> None:
        self.channels, self.std_min = channels, std_min
        self.sw = [0.0] * len(channels)
        self.sx = [torch.zeros(c, dtype=torch.float64) for c in channels]
        self.sxx = [torch.zeros(c, dtype=torch.float64) for c in channels]

    @torch.no_grad()
    def update(self, reps: Reps, valid: torch.Tensor) -> None:
        """reps: 5 x [B, C_i, H_i, W_i]; valid [B, S, S]. Cells are weighted by their valid fraction."""
        for i, (f, w) in enumerate(zip(reps, downsample_valid(valid))):
            fw = (f * w).double()
            self.sw[i] += float(w.double().sum())
            self.sx[i] += fw.sum(dim=(0, 2, 3)).cpu()
            self.sxx[i] += (fw * f.double()).sum(dim=(0, 2, 3)).cpu()

    def finalize(self) -> FeatureStandardizer:
        std = FeatureStandardizer(self.channels)
        for i in range(len(self.channels)):
            mean = self.sx[i] / self.sw[i]
            var = (self.sxx[i] / self.sw[i] - mean ** 2).clamp_min(0.0)
            getattr(std, f"mean{i}").copy_(mean.float())
            getattr(std, f"std{i}").copy_(var.sqrt().clamp_min(self.std_min).float())
        return std


class AffordanceDecoder(nn.Module):
    """Hypercolumn MLP: per-pixel one-hidden-layer MLP on the upsampled multi-scale features."""

    def __init__(self, num_classes: int, hidden: int = 64, channels: tuple[int, ...] = FEATURE_CHANNELS) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, hidden, kernel_size=1, bias=False) for c in channels)
        self.bias = nn.Parameter(torch.zeros(hidden))                     # one shared bias
        self.head = nn.Conv2d(hidden, num_classes, kernel_size=1)

    def forward(self, reps: Reps) -> torch.Tensor:
        """reps: standardized 5 x [B, C_i, H_i, W_i] -> logits [B, K, H_1, W_1] (224 x 224)."""
        size = reps[0].shape[-2:]
        u = self.lateral[0](reps[0])                                      # [B, 64, 224, 224]
        for conv, f in zip(self.lateral[1:], reps[1:]):
            z = conv(f)                                                   # [B, 64, H_i, W_i], native res
            u = u + F.interpolate(z, size=size, mode="bilinear", align_corners=False)
        return self.head(F.relu(u + self.bias[:, None, None]))           # [B, K, 224, 224]


class CategoryReadout(nn.Module):
    """Linear read-out on valid-weighted mean-pooled standardized features of all five scales."""

    def __init__(self, num_categories: int, channels: tuple[int, ...] = FEATURE_CHANNELS) -> None:
        super().__init__()
        self.linear = nn.Linear(sum(channels), num_categories)

    def forward(self, reps: Reps, weights: list[torch.Tensor]) -> torch.Tensor:
        """reps: standardized 5 x [B, C_i, H_i, W_i]; weights: downsample_valid(valid) -> [B, n_cat]."""
        pooled = torch.cat([masked_mean(f, w) for f, w in zip(reps, weights)], dim=1)  # [B, 1472]
        return self.linear(pooled)


def affordance_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                    bce_weight: float = 1.0, dice_weight: float = 1.0,
                    dice_smooth: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """BCE (mean over valid pixels and K) + per-class soft Dice over the batch (valid pixels only).

    logits, target: [B, K, S, S]; valid [B, S, S] bool. Invalid pixels get zero loss and gradient.
    """
    K = logits.shape[1]
    v = valid[:, None].float()                                            # [B, 1, S, S]
    n_valid = v.sum().clamp_min(1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * v).sum() / (K * n_valid)
    p = torch.sigmoid(logits) * v
    y = target * v
    inter = (p * y).sum(dim=(0, 2, 3))                                    # [K]
    denom = p.sum(dim=(0, 2, 3)) + y.sum(dim=(0, 2, 3))
    dice = (1 - (2 * inter + dice_smooth) / (denom + dice_smooth)).mean()
    loss = bce_weight * bce + dice_weight * dice
    return loss, {"bce": float(bce.detach()), "dice": float(dice.detach())}


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
