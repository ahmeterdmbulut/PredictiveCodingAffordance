"""Train the affordance decoder and the category read-out for one seed (clean crops, t = 0).

Features come from a callable `features(x) -> reps` (plain VGG16 in practice, src/features.py,
equal to PVGG16 t = 0 reps). Both heads share the backbone pass but no parameters, and each
keeps its own best val epoch (decoder: val mIoU, category: val top-1). Training stops when
neither head improved for `patience` epochs or after `max_epochs`.
Seed controls: head initialisation, shuffle order and horizontal flips.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.decoder import (
    AffordanceDecoder, CategoryReadout, FeatureStandardizer, StandardizerFit, affordance_loss,
    downsample_valid,
)
from src.features import Reps
from src.metrics import miou_from_counts, pixel_counts

FeatureFn = Callable[[torch.Tensor], Reps]


def make_loader(ds: Dataset, batch_size: int, num_workers: int, shuffle: bool = False,
                seed: int | None = None) -> DataLoader:
    """DataLoader with an explicit seeded generator for the shuffle order (workers draw no randomness)."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen, num_workers=num_workers,
                      persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available())


def hflip_batch(image: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, gen: torch.Generator,
                p: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flip each crop left-right with probability p (same flip for image [B,3,S,S], target [B,K,S,S],
    valid [B,S,S]). gen is a CPU generator; returns the three tensors and the flip flags [B] bool."""
    flip = torch.rand(image.shape[0], generator=gen) < p                  # [B] on CPU
    if not flip.any():
        return image, target, valid, flip
    f = flip.to(image.device)
    image = torch.where(f[:, None, None, None], image.flip(-1), image)
    target = torch.where(f[:, None, None, None], target.flip(-1), target)
    valid = torch.where(f[:, None, None], valid.flip(-1), valid)
    return image, target, valid, flip


def fit_standardizer(features: FeatureFn, ds: Dataset, n_crops: int, seed: int, batch_size: int,
                     device: torch.device, num_workers: int, std_min: float) -> tuple[FeatureStandardizer, list[int]]:
    """Per-channel mean / std from n_crops seeded train crops (clean, t = 0, valid-weighted)."""
    n = min(n_crops, len(ds))
    idx = sorted(np.random.default_rng(seed).choice(len(ds), size=n, replace=False).tolist())
    fit = StandardizerFit(std_min=std_min)
    for batch in make_loader(Subset(ds, idx), batch_size, num_workers):
        fit.update(features(batch["image"].to(device)), batch["valid"].to(device))
    return fit.finalize().to(device), idx


@torch.no_grad()
def evaluate_heads(features: FeatureFn, std: FeatureStandardizer, decoder: nn.Module,
                   cat_head: nn.Module | None, loader: DataLoader, device: torch.device,
                   threshold_logit: float, loss_cfg: dict) -> dict:
    """Clean t = 0 pass over a loader -> counts [N, K, 3], cat_logits [N, n_cat] (or None), mean aff loss."""
    decoder.eval()
    if cat_head is not None:
        cat_head.eval()
    counts, cat_logits, labels, losses = [], [], [], []
    for batch in loader:
        x, target = batch["image"].to(device), batch["target"].to(device)
        valid = batch["valid"].to(device)
        z = std(features(x))
        logits = decoder(z)                                               # [B, K, 224, 224]
        losses.append(affordance_loss(logits, target, valid, **loss_cfg)[0].item() * len(x))
        counts.append(pixel_counts(logits, target, valid, threshold_logit).cpu())
        if cat_head is not None:
            cat_logits.append(cat_head(z, downsample_valid(valid)).cpu())
        labels.append(batch["category"])
    n = sum(len(c) for c in counts)
    out = {"counts": torch.cat(counts).numpy(), "loss": sum(losses) / n,
           "category": torch.cat(labels).numpy(), "cat_logits": None}
    if cat_head is not None:
        out["cat_logits"] = torch.cat(cat_logits).numpy()
    return out


@dataclass
class SeedResult:
    history: list[dict] = field(default_factory=list)
    decoder_state: dict | None = None
    category_state: dict | None = None
    best_decoder_epoch: int = -1
    best_category_epoch: int = -1
    best_val_miou: float = -math.inf
    best_val_top1: float = -math.inf
    best_val_counts: np.ndarray | None = None
    best_val_cat_logits: np.ndarray | None = None
    first_epoch_loss_start: float = math.nan     # mean loss of the first 10 % of epoch-1 batches
    first_epoch_loss_end: float = math.nan       # ... and of the last 10 %
    stopped: str = ""


def _param_groups(modules: list[nn.Module], weight_decay: float) -> list[dict]:
    """Weight decay on conv / linear weights only (not on biases)."""
    decay, no_decay = [], []
    for m in modules:
        for name, p in m.named_parameters():
            (no_decay if name.endswith("bias") or p.ndim == 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def train_one_seed(cfg: dict, seed: int, features: FeatureFn, std: FeatureStandardizer,
                   train_ds: Dataset, val_ds: Dataset, num_affordances: int, num_categories: int | None,
                   device: torch.device, log: Callable[[str], None] = print,
                   max_batches: int | None = None) -> SeedResult:
    """Train both heads for one seed; returns history and the best states (CPU copies)."""
    torch.manual_seed(seed)
    decoder = AffordanceDecoder(num_affordances, cfg["hidden_dim"]).to(device)
    cat_head = CategoryReadout(num_categories).to(device) if num_categories else None
    heads = [decoder] + ([cat_head] if cat_head is not None else [])
    opt_cfg = cfg["optimizer"]
    opt = torch.optim.AdamW(_param_groups(heads, opt_cfg["weight_decay"]), lr=opt_cfg["lr"])
    loss_cfg, thr = cfg["loss"], cfg["threshold_logit"]
    train_loader = make_loader(train_ds, cfg["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
    val_loader = make_loader(val_ds, cfg["batch_size"], cfg["num_workers"])
    res, since_dec, since_cat = SeedResult(), 0, 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        for m in heads:
            m.train()
        flip_gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        sums = {"loss": 0.0, "bce": 0.0, "dice": 0.0, "cat": 0.0, "n": 0}
        batch_losses, t0 = [], time.perf_counter()
        for b, batch in enumerate(train_loader):
            if max_batches is not None and b >= max_batches:
                break
            x, target, valid, _ = hflip_batch(batch["image"].to(device), batch["target"].to(device),
                                              batch["valid"].to(device), flip_gen, cfg["flip_p"])
            z = std(features(x))
            loss, parts = affordance_loss(decoder(z), target, valid, **loss_cfg)
            total = loss
            if cat_head is not None:
                cat_loss = nn.functional.cross_entropy(cat_head(z, downsample_valid(valid)),
                                                       batch["category"].to(device))
                total = total + cat_loss
                sums["cat"] += cat_loss.item() * len(x)
            if not torch.isfinite(total):
                res.stopped = f"non-finite loss at epoch {epoch}, batch {b}"
                log(res.stopped)
                return res
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            batch_losses.append(loss.item())
            sums["loss"] += loss.item() * len(x)
            sums["bce"] += parts["bce"] * len(x)
            sums["dice"] += parts["dice"] * len(x)
            sums["n"] += len(x)
        train_s = time.perf_counter() - t0
        if epoch == 1:
            k = max(1, len(batch_losses) // 10)
            res.first_epoch_loss_start = float(np.mean(batch_losses[:k]))
            res.first_epoch_loss_end = float(np.mean(batch_losses[-k:]))

        t1 = time.perf_counter()
        val = evaluate_heads(features, std, decoder, cat_head, val_loader, device, thr, loss_cfg)
        val_s = time.perf_counter() - t1
        val_miou = miou_from_counts(val["counts"])
        val_top1 = (float((val["cat_logits"].argmax(1) == val["category"]).mean())
                    if val["cat_logits"] is not None else None)
        n = max(sums["n"], 1)
        row = {"epoch": epoch, "train_loss": sums["loss"] / n, "train_bce": sums["bce"] / n,
               "train_dice": sums["dice"] / n, "train_cat_loss": sums["cat"] / n if cat_head else None,
               "val_loss": val["loss"], "val_miou": val_miou, "val_top1": val_top1,
               "train_s": train_s, "val_s": val_s, "train_n": sums["n"]}
        res.history.append(row)
        log(f"seed {seed} epoch {epoch:2d}: train loss {row['train_loss']:.4f} (bce {row['train_bce']:.4f}, "
            f"dice {row['train_dice']:.4f}) | val loss {val['loss']:.4f} mIoU {val_miou:.4f}"
            + (f" top-1 {val_top1:.4f}" if val_top1 is not None else "")
            + f" | {train_s:.0f} s + {val_s:.0f} s")

        since_dec += 1
        if val_miou > res.best_val_miou:
            res.best_val_miou, res.best_decoder_epoch, since_dec = val_miou, epoch, 0
            res.decoder_state = copy.deepcopy({k: v.cpu() for k, v in decoder.state_dict().items()})
            res.best_val_counts = val["counts"]
        if cat_head is not None:
            since_cat += 1
            if val_top1 > res.best_val_top1:
                res.best_val_top1, res.best_category_epoch, since_cat = val_top1, epoch, 0
                res.category_state = copy.deepcopy({k: v.cpu() for k, v in cat_head.state_dict().items()})
                res.best_val_cat_logits = val["cat_logits"]
        cat_done = cat_head is None or since_cat >= cfg["patience"]
        if since_dec >= cfg["patience"] and cat_done:
            res.stopped = f"patience {cfg['patience']} reached at epoch {epoch}"
            break
    if not res.stopped:
        res.stopped = f"max_epochs {cfg['max_epochs']} reached"
    log(f"seed {seed}: {res.stopped}; best decoder epoch {res.best_decoder_epoch} (val mIoU "
        f"{res.best_val_miou:.4f}), best category epoch {res.best_category_epoch} (val top-1 {res.best_val_top1:.4f})")
    return res
