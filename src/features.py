"""Multi-scale features from a plain (frozen) torchvision VGG16, for decoder training at t = 0.

PVGG16 hooks VGG16 features[3, 8, 15, 22, 29] (relu1_2 .. relu5_3; predify2021
pvgg16_shared.py L19/27/35/43/51) and at t = 0 sets rep = ff (predify modules/base.py
L239-243), so its t = 0 reps equal these activations (tests/test_features.py checks it).
Running only features[0..29] is ~1/8 of a PVGG16 t = 0 pass, which also computes every
PCoder's prediction and error gradient.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16

FEATURE_LAYERS = (3, 8, 15, 22, 29)   # indices into vgg16().features
FEATURE_STRIDES = (1, 2, 4, 8, 16)    # 224 / H of pc1..pc5
FEATURE_CHANNELS = (64, 128, 256, 512, 512)

Reps = tuple[torch.Tensor, ...]       # 5 tensors [B, C_i, 224/s_i, 224/s_i]


class VGG16Features(nn.Module):
    """Frozen VGG16 IMAGENET1K_V1 features[0..29] in eval mode; forward returns the 5 reps."""

    def __init__(self) -> None:
        super().__init__()
        layers = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[: FEATURE_LAYERS[-1] + 1]
        for m in layers.modules():   # same as PVGG16 (predify networks/base.py L257-259)
            if hasattr(m, "inplace"):
                m.inplace = False
        self.layers = layers
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "VGG16Features":
        return super().train(False)  # always eval (no dropout / BN here anyway)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Reps:
        """x: [B, 3, 224, 224] normalized -> (relu1_2, relu2_2, relu3_3, relu4_3, relu5_3)."""
        out = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in FEATURE_LAYERS:
                out.append(x)
        return tuple(out)
