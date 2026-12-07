"""Tests for src/train_supervised.py (CPU). Run with: python -m pytest tests/test_train_supervised.py -v"""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.decoder import AffordanceDecoder, CategoryReadout, FeatureStandardizer, affordance_loss, downsample_valid
from src.evaluate import Heads
from src.load_predify import build_pvgg16, iterate_timesteps
from src.train_feedback import pmodules_of
from src.train_supervised import graph_mode, head_of_seed, reps_at, task_loss

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights" / "predify" / "weights_pvgg16_imagenet"
needs_weights = pytest.mark.skipif(not (WEIGHTS_DIR / "pvgg16_imagenet_pretrained_pc1_pmodule.pth").exists()
                                   or not (ROOT / "external" / "predify2021").exists(), reason="needs weights/ and external/")
LOSS_CFG = {"bce_weight": 1.0, "dice_weight": 1.0, "dice_smooth": 1.0}


def small_heads(k: int = 3, n_cat: int | None = 4) -> Heads:
    torch.manual_seed(0)
    return Heads([0], FeatureStandardizer(), [AffordanceDecoder(k, 8)], [CategoryReadout(n_cat)] if n_cat else None)


def batch(b: int = 1, k: int = 3) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, 3, 224, 224, generator=g)
    target = (torch.rand(b, k, 224, 224, generator=g) > 0.7).float()
    valid = torch.ones(b, 224, 224, dtype=torch.bool)
    valid[:, :20] = False
    return x, target, valid, torch.zeros(b, dtype=torch.long)


def net_cpu():
    net = build_pvgg16(weights_dir=WEIGHTS_DIR, external_dir=ROOT / "external", pcoder_type="PCoderN",
                       hp_set="fixed", device=torch.device("cpu"))
    pmodules_of(net).requires_grad_(True)
    return net


def test_task_loss_is_affordance_plus_ce() -> None:
    heads = small_heads()
    dec, cat = head_of_seed(heads, 0)
    reps = tuple(torch.randn(1, c, 224 // s, 224 // s) for c, s in zip((64, 128, 256, 512, 512), (1, 2, 4, 8, 16)))
    _, target, valid, category = batch()
    total, parts = task_loss(heads, dec, cat, reps, target, valid, category, LOSS_CFG)
    z = heads.std(reps)
    aff = affordance_loss(dec(z), target, valid, **LOSS_CFG)[0]
    ce = F.cross_entropy(cat(z, downsample_valid(valid)), category)
    assert torch.allclose(total, aff + ce)
    heads_nc = small_heads(n_cat=None)                                     # UMD novel: affordance only
    dec_nc, cat_nc = head_of_seed(heads_nc, 0)
    assert cat_nc is None
    total_nc, parts_nc = task_loss(heads_nc, dec_nc, None, reps, target, valid, category, LOSS_CFG)
    assert "cat" not in parts_nc and torch.allclose(total_nc, affordance_loss(dec_nc(heads_nc.std(reps)), target, valid, **LOSS_CFG)[0])


@needs_weights
def test_reps_at_equals_iterate_timesteps_without_graph() -> None:
    net = net_cpu()
    x = batch()[0]
    with torch.no_grad():
        ours = reps_at(net, x, 2)
    ref = list(iterate_timesteps(net, x, 2))[-1][2]
    assert all(torch.equal(a, b) for a, b in zip(ours, ref))


@needs_weights
def test_gradient_reaches_feedback_pmodules_only() -> None:
    # T = 2: the task loss reaches pmodule2..5 through the feedback term; pmodule1 only enters through the
    # error gradient (no create_graph upstream) -> no gradient. Backbone and heads stay frozen.
    net = net_cpu()
    heads = small_heads()
    dec, cat = head_of_seed(heads, 0)
    x, target, valid, category = batch()
    with graph_mode(net):
        loss, _ = task_loss(heads, dec, cat, reps_at(net, x, 2), target, valid, category, LOSS_CFG)
        loss.backward()
    assert net.build_graph is False
    pms = pmodules_of(net)
    assert all(p.grad is None for p in pms[0].parameters())
    for pm in pms[1:]:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in pm.parameters())
    assert all(p.grad is None for p in net.backbone.parameters())
    assert all(p.grad is None for m in (dec, cat) for p in m.parameters())


@needs_weights
def test_t0_has_no_path_to_feedback() -> None:
    # t = 0 reps are the feedforward activations: the loss does not depend on any pmodule.
    net = net_cpu()
    heads = small_heads()
    dec, cat = head_of_seed(heads, 0)
    x, target, valid, category = batch()
    with graph_mode(net):
        loss, _ = task_loss(heads, dec, cat, reps_at(net, x, 0), target, valid, category, LOSS_CFG)
        loss.backward()
    assert all(p.grad is None for p in pmodules_of(net).parameters())
