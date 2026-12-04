"""Hand-checkable tests for src/pc_dynamics.py (CPU). Run with: python -m pytest tests/test_pc_dynamics.py -v"""
import numpy as np
import torch

from src.pc_dynamics import rel_distance, select_crops


def test_rel_distance_hand_values() -> None:
    b = torch.tensor([[3.0, 4.0], [1.0, 0.0]])                  # norms 5 and 1
    a = torch.tensor([[3.0, 4.0], [1.0, 2.0]])                  # differences 0 and 2
    assert torch.allclose(rel_distance(a, b), torch.tensor([0.0, 2.0]))
    assert torch.allclose(rel_distance(b[:, None, :, None], b[:, None, :, None]), torch.zeros(2))  # any shape


def test_select_crops_uses_labels_only_and_is_seeded() -> None:
    gt = np.array([[5, 0], [5, 5], [0, 5], [5, 5], [5, 5], [7, 1]])
    groups = np.array(["imagenet", "imagenet", "lab", "lab", "imagenet", "lab"])
    ids = np.array([f"iit/s{i}/box0" for i in range(6)])
    rows = select_crops(gt, ids, groups, {"imagenet": 2, "lab": 2}, seed=0)
    assert rows[:2] == [1, 4] and sorted(rows[2:]) == [3, 5]   # only crops with >= 2 affordances
    assert rows == select_crops(gt, ids, groups, {"imagenet": 2, "lab": 2}, seed=0)


def test_select_crops_one_frame_per_tool() -> None:
    gt = np.ones((6, 2), int)
    ids = np.array(["umd/a/1", "umd/a/2", "umd/b/1", "umd/b/2", "umd/c/1", "umd/c/2"])
    rows = select_crops(gt, ids, np.array(["umd"] * 6), {"umd": 2}, seed=0, one_per_tool=True)
    tools = [ids[r].rsplit("/", 1)[0] for r in rows]
    assert len(rows) == 2 and len(set(tools)) == 2
