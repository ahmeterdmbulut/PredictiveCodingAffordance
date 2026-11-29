"""CPU smoke tests for src/train_decoder.py with a tiny synthetic dataset and fake features."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.decoder import FeatureStandardizer
from src.features import FEATURE_CHANNELS, FEATURE_STRIDES
from src.train_decoder import hflip_batch, train_one_seed

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "decoder.json").read_text())


class TinyDataset(Dataset):
    """8 crops: affordance 0 where image channel 0 > 0, affordance 1 elsewhere (inside valid)."""

    def __init__(self, n: int = 8) -> None:
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 224, 224, generator=g)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> dict:
        x = self.images[i]
        valid = torch.ones(224, 224, dtype=torch.bool)
        valid[:, 200:] = False
        pos = (x[0] > 0) & valid
        target = torch.stack([pos, ~pos & valid]).float()
        return {"image": x, "target": target, "valid": valid, "category": i % 2, "uid": i,
                "id": f"tiny/{i}", "group": "lab"}


def fake_features(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Channel-repeated average-pooled image at each scale (enough for the target above)."""
    return tuple(F.avg_pool2d(x, s).repeat(1, c // 3 + 1, 1, 1)[:, :c] if s > 1 else x.repeat(1, c // 3 + 1, 1, 1)[:, :c]
                 for c, s in zip(FEATURE_CHANNELS, FEATURE_STRIDES))


def _cfg() -> dict:
    return CFG | {"batch_size": 4, "max_epochs": 3, "patience": 5, "num_workers": 0}


def test_training_reduces_loss_and_is_seeded() -> None:
    ds = TinyDataset()
    std = FeatureStandardizer()
    a = train_one_seed(_cfg(), 0, fake_features, std, ds, ds, 2, 2, torch.device("cpu"), log=lambda m: None)
    assert a.history[-1]["train_loss"] < a.history[0]["train_loss"]
    assert a.decoder_state is not None and a.category_state is not None
    b = train_one_seed(_cfg(), 0, fake_features, std, ds, ds, 2, 2, torch.device("cpu"), log=lambda m: None)
    for k in a.decoder_state:
        assert torch.equal(a.decoder_state[k], b.decoder_state[k]), k


def test_hflip_same_for_all_three() -> None:
    img = torch.arange(2 * 3 * 2 * 4, dtype=torch.float).view(2, 3, 2, 4)
    tgt = img[:, :2].clone()
    valid = torch.zeros(2, 2, 4, dtype=torch.bool)
    valid[:, :, :1] = True
    gen = torch.Generator().manual_seed(0)
    i2, t2, v2, flip = hflip_batch(img, tgt, valid, gen, p=0.5)
    for b in range(2):
        f = (lambda z: z.flip(-1)) if flip[b] else (lambda z: z)
        assert torch.equal(i2[b], f(img[b])) and torch.equal(t2[b], f(tgt[b])) and torch.equal(v2[b], f(valid[b]))
    i3, _, _, flip3 = hflip_batch(img, tgt, valid, torch.Generator().manual_seed(0), p=0.5)
    assert torch.equal(flip, flip3) and torch.equal(i2, i3)
    _, _, _, all_flip = hflip_batch(img, tgt, valid, gen, p=1.0)
    assert all_flip.all()
