"""Tests for src/variants.py (CPU only). Run with: python -m pytest tests/test_variants.py -v"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.load_predify import N_PCODERS, build_pvgg16, iterate_timesteps
from src.variants import _pmodule_convs, apply_variant

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = ROOT / "external"
WEIGHTS_DIR = ROOT / "weights" / "predify" / "weights_pvgg16_imagenet"

pytestmark = pytest.mark.skipif(
    not (WEIGHTS_DIR / "pvgg16_imagenet_pretrained_pc1_pmodule.pth").exists()
    or not (EXTERNAL_DIR / "predify2021").exists(),
    reason="Needs weights/ and external/ (see README 'Upstream versions').",
)


def _net(variant: str = "main", seed: int = 0) -> torch.nn.Module:
    net = build_pvgg16(weights_dir=WEIGHTS_DIR, external_dir=EXTERNAL_DIR, pcoder_type="PCoderN",
                       hp_set="fixed", device=torch.device("cpu"))
    apply_variant(net, variant, seed)
    return net


def _weights(net: torch.nn.Module) -> list[torch.Tensor]:
    return [p.clone() for c in _pmodule_convs(net) for p in (c.weight, c.bias)]


def test_alpha0_and_lambda0_change_only_their_buffers() -> None:
    rec = apply_variant(_net(), "alpha0")["hp_values"]
    assert rec == {"ffm": [pytest.approx(0.8)] * 5, "fbm": [pytest.approx(0.1)] * 5, "erm": [0.0] * 5}
    rec = apply_variant(_net(), "lambda0")["hp_values"]
    assert rec["fbm"] == [0.0] * 5 and rec["ffm"] == [pytest.approx(0.8)] * 5 and rec["erm"] == [pytest.approx(0.01)] * 5


def test_shuffled_keeps_values_changes_order_and_is_seeded() -> None:
    main, a, b = _weights(_net()), _weights(_net("shuffled", 0)), _weights(_net("shuffled", 0))
    assert len(main) == 2 * N_PCODERS
    for w0, w1, w2 in zip(main, a, b):
        assert torch.equal(torch.sort(w0.flatten()).values, torch.sort(w1.flatten()).values)
        assert torch.equal(w1, w2)
    assert not all(torch.equal(w0, w1) for w0, w1 in zip(main, a))


def test_random_is_default_init_and_seeded() -> None:
    main, a, b = _weights(_net()), _weights(_net("random", 0)), _weights(_net("random", 0))
    for w0, w1, w2 in zip(main, a, b):
        assert torch.equal(w1, w2) and not torch.equal(w0, w1)
    for conv in _pmodule_convs(_net("random", 0)):                  # default init: |w| <= 1 / sqrt(fan_in)
        fan_in = conv.weight.shape[1] * conv.weight[0, 0].numel()   # ConvTranspose2d weight: [in, out, kh, kw]
        assert conv.weight.abs().max() <= 1 / fan_in ** 0.5 + 1e-6


@pytest.mark.parametrize("variant", ["alpha0", "lambda0", "shuffled", "random"])
def test_t0_identical_to_main_and_t1_differs(variant: str) -> None:
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    reps = {}
    for name in ("main", variant):
        reps[name] = [tuple(r.clone() for r in rr) for _, _, rr in iterate_timesteps(_net(name), x, 1)]
    for r_main, r_var in zip(reps["main"][0], reps[variant][0]):    # t = 0
        assert torch.equal(r_main, r_var)
    assert any(not torch.allclose(a, b) for a, b in zip(reps["main"][1], reps[variant][1]))   # t = 1
