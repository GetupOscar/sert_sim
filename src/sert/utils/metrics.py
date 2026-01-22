"""Metrics for SeRT simulation."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def top1_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 accuracy."""
    preds = torch.argmax(logits, dim=1)
    return (preds == labels).float().mean().item()


def ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute cross-entropy loss."""
    return F.cross_entropy(logits, labels).item()


def tokens_to_bits(tokens: np.ndarray, m: int) -> np.ndarray:
    """Convert token ids to bit array with shape [N, L, m]."""
    flat = tokens.astype(np.int64)
    bits = ((flat[..., None] >> np.arange(m)) & 1).astype(np.int64)
    return bits


def token_error_rate(pred: np.ndarray, target: np.ndarray) -> float:
    """Token error rate."""
    return float(np.mean(pred != target))


def substitution_error_rate(hard: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """SER: mismatches on accepted (non-masked) positions."""
    if mask is None:
        mask = np.zeros_like(hard, dtype=bool)
    accepted = ~mask
    denom = np.maximum(accepted.sum(), 1)
    return float(((hard != target) & accepted).sum() / denom)


def token_bit_error_rate(pred: np.ndarray, target: np.ndarray, m: int) -> float:
    """Token-to-bit effective error rate."""
    bits_pred = tokens_to_bits(pred, m)
    bits_tgt = tokens_to_bits(target, m)
    return float(np.mean(bits_pred != bits_tgt))


def compute_all_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tokens_pred: np.ndarray,
    tokens_true: np.ndarray,
    tokens_hard: np.ndarray,
    mask: np.ndarray,
    m: int,
) -> Dict[str, float]:
    """Aggregate task and token metrics."""
    return {
        "acc": top1_accuracy(logits, labels),
        "loss": ce_loss(logits, labels),
        "TER": token_error_rate(tokens_pred, tokens_true),
        "SER": substitution_error_rate(tokens_hard, tokens_true, mask),
        "TBER": token_bit_error_rate(tokens_pred, tokens_true, m),
    }

