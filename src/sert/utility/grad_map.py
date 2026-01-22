"""Gradient-based utility map."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def compute_grad_map(
    model: torch.nn.Module,
    tokens: Iterable[torch.Tensor],
    labels: Iterable[torch.Tensor],
    device: torch.device,
    max_batches: int | None = None,
) -> np.ndarray:
    """Compute position-wise gradient norm map."""
    model.eval()
    grads: list[np.ndarray] = []
    for idx, (x, y) in enumerate(zip(tokens, labels)):
        if max_batches is not None and idx >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        emb = model.token_emb(x)
        emb.retain_grad()
        cls = model.cls_token.expand(x.shape[0], -1, -1)
        xx = torch.cat([cls, emb], dim=1) + model.pos_emb[:, : x.shape[1] + 1, :]
        out = model.encoder(xx)
        logits = model.head(out[:, 0])
        loss = F.cross_entropy(logits, y)
        model.zero_grad(set_to_none=True)
        loss.backward()
        g = emb.grad.detach().norm(dim=-1)
        grads.append(g.mean(dim=0).cpu().numpy())
    if not grads:
        return np.zeros((1,), dtype=np.float32)
    return np.mean(np.stack(grads, axis=0), axis=0)

