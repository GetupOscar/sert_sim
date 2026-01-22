"""Calibration of group-wise thresholds (Algorithm 3)."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .gating import apply_gating


def _eval_loss(
    model_task: torch.nn.Module,
    model_completion: torch.nn.Module,
    tokens_hard: np.ndarray,
    tokens_true: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    conf: np.ndarray,
    tau: np.ndarray,
    mask_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> float:
    """Evaluate task loss for a given tau."""
    model_task.eval()
    model_completion.eval()
    idx = np.arange(tokens_hard.shape[0])
    losses = []
    for i in range(0, len(idx), batch_size):
        sl = idx[i : i + batch_size]
        t_hard = tokens_hard[sl]
        t_masked = apply_gating(t_hard, conf[sl], group_ids, tau, mask_id)
        t_masked_t = torch.from_numpy(t_masked).to(device)
        filled = model_completion.fill(t_masked_t)
        logits = model_task(filled)
        y = torch.from_numpy(labels[sl]).to(device)
        loss = F.cross_entropy(logits, y).item()
        losses.append(loss)
    return float(np.mean(losses))


def calibrate_tau(
    model_task: torch.nn.Module,
    model_completion: torch.nn.Module,
    tokens_hard: np.ndarray,
    tokens_true: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    conf: np.ndarray,
    mask_id: int,
    tau_init: float,
    steps: int,
    device: torch.device,
) -> np.ndarray:
    """Coordinate descent search for tau_g."""
    G = int(group_ids.max()) + 1
    tau = np.full(G, tau_init, dtype=np.float32)
    candidates = np.linspace(0.5, 0.99, steps)
    for g in range(G):
        best = tau[g]
        best_loss = np.inf
        for t in candidates:
            tau[g] = t
            loss = _eval_loss(
                model_task,
                model_completion,
                tokens_hard,
                tokens_true,
                labels,
                group_ids,
                conf,
                tau,
                mask_id,
                device,
            )
            if loss < best_loss:
                best_loss = loss
                best = t
        tau[g] = best
    return tau

