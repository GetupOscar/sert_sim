"""Gating utilities."""
from __future__ import annotations

import numpy as np


def apply_gating(tokens: np.ndarray, conf: np.ndarray, group_ids: np.ndarray, tau: np.ndarray, mask_id: int) -> np.ndarray:
    """Mask tokens with low confidence based on group thresholds."""
    out = tokens.copy()
    for g in range(len(tau)):
        mask = (group_ids == g) & (conf < tau[g])
        out[mask] = mask_id
    return out

