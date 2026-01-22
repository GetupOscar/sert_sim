"""Grouping utilities for UEP."""
from __future__ import annotations

from typing import Dict

import numpy as np


def make_groups(w: np.ndarray, num_groups: int) -> Dict[str, np.ndarray]:
    """Group positions by utility quantiles."""
    L = w.shape[0]
    quantiles = np.quantile(w, q=np.linspace(0, 1, num_groups + 1))
    group_ids = np.zeros(L, dtype=np.int64)
    for g in range(num_groups):
        low = quantiles[g]
        high = quantiles[g + 1] + 1e-12
        mask = (w >= low) & (w <= high)
        group_ids[mask] = g
    return {"group_ids": group_ids, "weights": w}


def group_lengths(group_ids: np.ndarray, num_groups: int) -> np.ndarray:
    """Return length per group."""
    return np.array([(group_ids == g).sum() for g in range(num_groups)], dtype=np.int64)

