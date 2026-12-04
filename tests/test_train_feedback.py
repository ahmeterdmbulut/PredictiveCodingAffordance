"""Tests for src/train_feedback.py (CPU). Run with: python -m pytest tests/test_train_feedback.py -v"""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.features import VGG16Features
from src.load_predify import N_PCODERS, build_pvgg16, iterate_timesteps
from src.train_feedback import pmodules_of, reconstruction_losses

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights" / "predify" / "weights_pvgg16_imagenet"
pytestmark = pytest.mark.skipif(not (WEIGHTS_DIR / "pvgg16_imagenet_pretrained_pc1_pmodule.pth").exists()
                                or not (ROOT / "external" / "predify2021").exists(), reason="needs weights/ and external/")


def test_loss_equals_upstream_prediction_errors_at_t0() -> None:
    # Upstream's objective uses pcoderN.prd after one forward pass (t = 0): pcoder1.prd vs the input,
    # pcoderN.prd vs pcoder(N-1).rep. Our loss recomputes it from plain VGG16 features.
    net = build_pvgg16(weights_dir=WEIGHTS_DIR, external_dir=ROOT / "external", pcoder_type="PCoderN",
                       hp_set="fixed", device=torch.device("cpu"))
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    for _ in iterate_timesteps(net, x, 0):
        pass
    pcs = [getattr(net, f"pcoder{n}") for n in range(1, N_PCODERS + 1)]
    upstream = torch.stack([F.mse_loss(pcs[0].prd, x)] + [F.mse_loss(pcs[n].prd, pcs[n - 1].rep) for n in range(1, N_PCODERS)])
    ours = reconstruction_losses(pmodules_of(net), VGG16Features(), x)
    assert torch.allclose(ours, upstream, rtol=1e-4, atol=1e-7)


def test_only_pmodules_get_gradients() -> None:
    net = build_pvgg16(weights_dir=WEIGHTS_DIR, external_dir=ROOT / "external", pcoder_type="PCoderN",
                       hp_set="fixed", device=torch.device("cpu"))
    pms = pmodules_of(net)
    pms.requires_grad_(True)
    feats = VGG16Features()
    reconstruction_losses(pms, feats, torch.randn(1, 3, 224, 224)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in pms.parameters())
    assert all(p.grad is None for p in feats.parameters())
