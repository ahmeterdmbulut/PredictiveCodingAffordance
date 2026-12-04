"""PC variants of the main experiment (CLAUDE.md "Main experiment decisions", controls 1-4).

Applied in place to a PVGG16 built by src.load_predify.build_pvgg16 (fixed + PCoderN):
- main:     unchanged.
- alpha0:   erm1..5 = 0 (no error-correction term).
- lambda0:  fbm1..5 = 0; beta stays 0.8, so the memory term 1 - beta - lambda becomes 0.2
            (upstream update rule, external/predify/predify/modules/base.py L119, PCoderN L245).
- shuffled: the elements of every pmodule weight and bias tensor are permuted within that tensor
            (same values, no spatial / channel structure), seeded.
- random:   every pmodule ConvTranspose2d gets PyTorch's default init, seeded (drawn on the CPU,
            so the weights do not depend on the device).
The hooks read net.ffmN / fbmN / ermN and net.pcoderN.pmodule at call time
(external/predify2021/predify2021/model_factory/pvgg16_shared.py L16-18), so in-place changes act.
The official sqrt(C) is kept. t = 0 does not use the feedback (rep = ff), so t = 0 is unchanged.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from src.load_predify import N_PCODERS

VARIANTS = ("main", "alpha0", "lambda0", "shuffled", "random")


def _pmodule_convs(net: nn.Module) -> list[nn.ConvTranspose2d]:
    """The feedback deconvolutions of pcoder1..5, in order."""
    convs = []
    for n in range(1, N_PCODERS + 1):
        convs += [m for m in getattr(net, f"pcoder{n}").pmodule.modules() if isinstance(m, nn.ConvTranspose2d)]
    assert len(convs) == N_PCODERS
    return convs


@torch.no_grad()
def apply_variant(net: nn.Module, name: str, seed: int = 0) -> dict:
    """Change `net` in place into variant `name`; returns a small record for the run config."""
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; known: {VARIANTS}")
    if name == "alpha0":
        for n in range(1, N_PCODERS + 1):
            getattr(net, f"erm{n}").fill_(0.0)
    elif name == "lambda0":
        for n in range(1, N_PCODERS + 1):
            getattr(net, f"fbm{n}").fill_(0.0)
    elif name == "shuffled":
        g = torch.Generator().manual_seed(seed)
        for conv in _pmodule_convs(net):
            for p in (conv.weight, conv.bias):
                perm = torch.randperm(p.numel(), generator=g).to(p.device)
                p.copy_(p.flatten()[perm].view_as(p))
    elif name == "random":
        with torch.random.fork_rng(devices=[]):                     # leaves the global RNG untouched
            torch.manual_seed(seed)
            for conv in _pmodule_convs(net):
                fresh = copy.deepcopy(conv).cpu()
                fresh.reset_parameters()                            # PyTorch default ConvTranspose2d init
                conv.weight.copy_(fresh.weight)
                conv.bias.copy_(fresh.bias)
    hp = {k: [float(getattr(net, f"{k}{n}")) for n in range(1, N_PCODERS + 1)] for k in ("ffm", "fbm", "erm")}
    return {"variant": name, "seed": seed if name in ("shuffled", "random") else None, "hp_values": hp}
