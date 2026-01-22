"""Mask-oracle utility map."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def compute_oracle_map(
    model: torch.nn.Module,
    tokens: Iterable[torch.Tensor],
    labels: Iterable[torch.Tensor],
    mask_id: int,
    device: torch.device,
    position_subsample: float = 1.0,
    max_batches: int | None = None,
) -> np.ndarray:
    """Estimate oracle utility by masking positions and measuring loss delta."""
    model.eval()
    losses: list[np.ndarray] = []
    for idx, (x, y) in enumerate(zip(tokens, labels)):
        if max_batches is not None and idx >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        base_logits = model(x)
        base_loss = F.cross_entropy(base_logits, y, reduction="none")
        L = x.shape[1]
        pos_idx = np.arange(L)
        if position_subsample < 1.0:
            keep = np.random.choice(pos_idx, size=max(1, int(L * position_subsample)), replace=False)
            pos_idx = np.sort(keep)
        deltas = np.zeros(L, dtype=np.float32)
        for p in pos_idx:
            x_mask = x.clone()
            x_mask[:, p] = mask_id
            logits = model(x_mask)
            loss = F.cross_entropy(logits, y, reduction="none")
            delta = (loss - base_loss).mean().item()
            deltas[p] = delta
        losses.append(deltas)
    if not losses:
        return np.zeros((1,), dtype=np.float32)
    return np.mean(np.stack(losses, axis=0), axis=0)

