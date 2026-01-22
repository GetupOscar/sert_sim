"""UEP scheduling (Algorithm 1)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def cost_per_token(m: int, rate: float) -> float:
    """Symbols per token with 16QAM (4 bits/symbol)."""
    return m / (4.0 * rate)


def schedule_uep(
    W_g: np.ndarray,
    L_g: np.ndarray,
    rates: List[float],
    N_budget: int,
    m: int,
    eps_g: np.ndarray,
) -> Dict[int, float]:
    """Choose rate per group to minimize weighted error under budget.

    eps_g: shape [G, R] estimated error per group per rate.
    """
    G = len(W_g)
    R = len(rates)
    # DP over groups and cost
    max_cost = int(N_budget)
    dp = np.full((G + 1, max_cost + 1), np.inf, dtype=np.float32)
    choice = np.full((G + 1, max_cost + 1), -1, dtype=np.int64)
    dp[0, :] = 0.0

    for g in range(G):
        for c in range(max_cost + 1):
            if not np.isfinite(dp[g, c]):
                continue
            for r_idx, r in enumerate(rates):
                cost = int(np.ceil(L_g[g] * cost_per_token(m, r)))
                if c + cost > max_cost:
                    continue
                val = dp[g, c] + W_g[g] * eps_g[g, r_idx]
                if val < dp[g + 1, c + cost]:
                    dp[g + 1, c + cost] = val
                    choice[g + 1, c + cost] = r_idx

    # backtrack with best cost
    c_best = int(np.argmin(dp[G, :]))
    r_idx = []
    c = c_best
    for g in range(G, 0, -1):
        r = choice[g, c]
        if r < 0:
            r = 0
        r_idx.append(r)
        cost = int(np.ceil(L_g[g - 1] * cost_per_token(m, rates[r])))
        c -= cost
    r_idx = list(reversed(r_idx))
    return {g: rates[r_idx[g]] for g in range(G)}

