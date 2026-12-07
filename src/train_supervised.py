"""Train PVGG16's feedback deconvolutions with the task loss (CLAUDE.md control 6, "supervised").

Same network, same update rule (Eq. 2, PCoderN, fixed hp, official sqrt(C)) as the main model; only the
objective of the pmodules changes: instead of Predify's reconstruction loss, the loss of the frozen
seed-0 heads on the t = T reps (affordance BCE + Dice 1:1, + category CE 1:1 when the split has one).

Gradient path: upstream's training mode (build_graph = True) keeps the graph across timesteps
(predify/modules/base.py L255-269), so the task loss reaches pmodule_(n+1) through the feedback term
lambda * prd_(n+1) of rep_n. The error gradient grd is computed without create_graph (base.py L264), so it
is a constant for the weights: pcoder1's pmodule (which predicts the image and feeds no feedback term)
gets no gradient and keeps its ImageNet weights.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.decoder import affordance_loss, downsample_valid
from src.evaluate import Heads
from src.features import Reps
from src.load_predify import N_PCODERS


@contextmanager
def graph_mode(net: nn.Module) -> Iterator[None]:
    """Temporarily set upstream's build_graph flag (read by every hook at call time)."""
    old = net.build_graph
    net.build_graph = True
    try:
        yield
    finally:
        net.build_graph = old


def reps_at(net: nn.Module, x: torch.Tensor, T: int) -> Reps:
    """Run t = 0..T and return pcoder1..5.rep at t = T (5 x [B, C_n, H_n, W_n]).

    With net.build_graph True the reps carry the graph back to the pmodules; with False they are
    detached by upstream and this equals the last step of src.load_predify.iterate_timesteps."""
    net(x)
    for _ in range(T):
        net(None)
    return tuple(getattr(net, f"pcoder{n}").rep for n in range(1, N_PCODERS + 1))


def head_of_seed(heads: Heads, seed: int) -> tuple[nn.Module, nn.Module | None]:
    """(decoder, category head or None) of one trained seed, frozen."""
    i = heads.seeds.index(seed)
    dec = heads.decoders[i].requires_grad_(False).eval()
    cat = heads.categories[i].requires_grad_(False).eval() if heads.categories else None
    heads.std.requires_grad_(False).eval()
    return dec, cat


def task_loss(heads: Heads, decoder: nn.Module, cat_head: nn.Module | None, reps: Reps, target: torch.Tensor,
              valid: torch.Tensor, category: torch.Tensor, loss_cfg: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Affordance loss (+ category CE, 1:1) of the frozen heads on reps.

    target [B, K, S, S], valid [B, S, S] bool, category [B] long (ignored without a category head)."""
    z = heads.std(reps)
    aff, parts = affordance_loss(decoder(z), target, valid, **loss_cfg)
    total, out = aff, {"aff": float(aff.detach()), **parts}
    if cat_head is not None:
        ce = F.cross_entropy(cat_head(z, downsample_valid(valid)), category)
        total = total + ce
        out["cat"] = float(ce.detach())
    out["total"] = float(total.detach())
    return total, out
