"""Hand-checkable tests for the object-mask oracle (src/baselines.py)."""
from __future__ import annotations

import pytest
import torch

from src.baselines import object_mask_counts, silhouette
from src.datasets import load_paths
from src.metrics import miou_from_counts, pixel_counts


def _hand_case() -> tuple[torch.Tensor, torch.Tensor]:
    """1 crop, K = 3, 3 x 4. Column 3 is padding (invalid).
    part A (class 0) = 4 px, part B (class 1) = 2 px, class 2 absent -> silhouette 6 px.
    A label on the padding column must not count.
    """
    target = torch.zeros(1, 3, 3, 4)
    target[0, 0, 0:2, 0:2] = 1          # 4 px
    target[0, 1, 2, 0:2] = 1            # 2 px
    target[0, 0, 0, 3] = 1              # on padding -> ignored
    valid = torch.ones(1, 3, 4, dtype=torch.bool)
    valid[0, :, 3] = False
    return target, valid


def test_object_mask_hand_case() -> None:
    target, valid = _hand_case()
    assert silhouette(target, valid).sum().item() == 6
    counts = object_mask_counts(target, valid)
    assert counts[0].tolist() == [[4, 2, 0], [2, 4, 0], [0, 0, 0]]
    # IoU A = 4/6, IoU B = 2/6, class 2 left out -> mIoU = 1/2
    assert miou_from_counts(counts.numpy()) == pytest.approx((4 / 6 + 2 / 6) / 2)


def test_object_mask_equals_pixel_counts_of_silhouette_prediction() -> None:
    target, valid = _hand_case()
    present = (target * valid[:, None]).sum(dim=(2, 3)) > 0                 # [1, 3]
    logits = torch.where(silhouette(target, valid)[:, None] & present[..., None, None], 1.0, -1.0)
    assert torch.equal(object_mask_counts(target, valid), pixel_counts(logits, target, valid))


def _iit_available() -> bool:
    try:
        p = load_paths()
        return (p["iit_aff"] / "rgb").exists() and (p["cache"] / "iit_aff_masks").exists()
    except Exception:
        return False


@pytest.mark.skipif(not _iit_available(), reason="needs IIT-AFF data and PNG cache")
def test_valid_is_content_rectangle_on_real_crops() -> None:
    """Ambiguity 5: valid is False only on padding for IIT-AFF, so valid == a single rectangle."""
    from src.datasets import build_dataset
    ds = build_dataset("iit_aff", "val")
    for i in range(0, len(ds), max(1, len(ds) // 60)):
        v = ds[i]["valid"]
        rows, cols = v.any(dim=1).nonzero()[:, 0], v.any(dim=0).nonzero()[:, 0]
        rect = torch.zeros_like(v)
        rect[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
        assert torch.equal(v, rect), ds.ids[i]
