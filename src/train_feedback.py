"""Fine-tune the PVGG16 feedback deconvolutions on a target dataset (CLAUDE.md control 7, "target_fb").

Predify's reconstruction objective (external/predify/examples/PVGG16/train_feedback_weights.py L118-142,
external/predify/predify/utils/training.py L23-43): after ONE forward pass (t = 0, rep_n = feedforward
activation), pcoder1's prediction is compared with the input image and pcoderN's prediction with
pcoder(N-1)'s rep, MSE each, summed over the five PCoders. Only the pmodules are trained; VGG16 stays
frozen. At t = 0 the PCoder reps equal plain VGG16 features (tests/test_features.py), so the reps come
from src.features.VGG16Features. Optimizer as upstream for PVGG16: SGD, lr 1e-3, weight decay 5e-4,
no scheduler (external/predify/examples/PVGG16/train_config.toml L29-36; train_feedback_weights.py L89-96).
Plain MSE over the whole map as upstream (padding included).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features import VGG16Features
from src.load_predify import N_PCODERS


def pmodules_of(net: nn.Module) -> nn.ModuleList:
    """pcoder1..5 pmodules of a built PVGG16 (shared with the net, not copies)."""
    return nn.ModuleList(getattr(net, f"pcoder{n}").pmodule for n in range(1, N_PCODERS + 1))


def reconstruction_losses(pmodules: nn.ModuleList, feats: VGG16Features, x: torch.Tensor) -> torch.Tensor:
    """Per-PCoder MSE [5]: pmodule_1(rep_1) vs x, pmodule_n(rep_n) vs rep_(n-1). x [B, 3, 224, 224]."""
    with torch.no_grad():
        reps = feats(x)                                                  # 5 x [B, C_n, H_n, W_n]
    targets = (x, *reps[:-1])
    return torch.stack([F.mse_loss(pm(r), tg) for pm, r, tg in zip(pmodules, reps, targets)])
