"""Plain VGG16 features == PVGG16 t = 0 reps at all five PCoders. Run: python -m pytest tests/test_features.py -v -s"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.features import FEATURE_CHANNELS, FEATURE_STRIDES, VGG16Features
from src.load_predify import REP_SHAPES, build_pvgg16, iterate_timesteps

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = ROOT / "external"
WEIGHTS_DIR = ROOT / "weights" / "predify" / "weights_pvgg16_imagenet"
ATOL = 1e-5

DEVICES = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
]
needs_weights = pytest.mark.skipif(
    not (WEIGHTS_DIR / "pvgg16_imagenet_pretrained_pc1_pmodule.pth").exists()
    or not (EXTERNAL_DIR / "predify2021").exists(),
    reason="Needs weights/ and external/ (see README 'Upstream versions').",
)


def test_constants_match_rep_shapes() -> None:
    for (c, h, w), ch, s in zip(REP_SHAPES, FEATURE_CHANNELS, FEATURE_STRIDES):
        assert (c, h, w) == (ch, 224 // s, 224 // s)


@needs_weights
@pytest.mark.parametrize("device", DEVICES)
def test_plain_features_equal_pvgg16_t0(device: str) -> None:
    torch.backends.cudnn.benchmark = False
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 3, 224, 224, generator=gen).to(device)       # [3, 3, 224, 224]
    x[:, :, :, :40] = 0.0                                              # a padding-like strip
    torch.manual_seed(0)
    net = build_pvgg16(weights_dir=WEIGHTS_DIR, external_dir=EXTERNAL_DIR, pcoder_type="PCoderN",
                       hp_set="fixed", device=torch.device(device))
    _, _, pc_reps = next(iterate_timesteps(net, x, T=0))
    plain = VGG16Features().to(device)(x)
    assert len(plain) == len(pc_reps) == 5
    for i, (a, b) in enumerate(zip(plain, pc_reps), start=1):
        assert tuple(a.shape) == (3, *REP_SHAPES[i - 1])
        diff = (a - b).abs().max().item()
        print(f"\n[pc{i}] {device}: max|plain - pvgg16 t=0| = {diff:.3e}")
        assert torch.allclose(a, b, atol=ATOL, rtol=0)
    del net
