"""Token posterior from bit LLRs."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def llr_to_logprob(llr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return log P(b=0) and log P(b=1) from LLR."""
    # LLR = log P(b=0)/P(b=1)
    logp0 = -np.logaddexp(0.0, -llr)
    logp1 = -np.logaddexp(0.0, llr)
    return logp0, logp1


def token_posterior(bit_llr: np.ndarray, K: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute token posterior, hard decisions, and confidence.

    Args:
        bit_llr: [L, m] or [B, L, m] LLRs for token bits.
        K: codebook size.
    """
    llr = np.asarray(bit_llr)
    if llr.ndim == 2:
        llr = llr[None, ...]
    B, L, m = llr.shape
    logp0, logp1 = llr_to_logprob(llr)

    # precompute bit patterns for tokens
    tokens = np.arange(K, dtype=np.int64)
    bits = ((tokens[:, None] >> np.arange(m)) & 1).astype(np.int64)

    logp = np.zeros((B, L, K), dtype=np.float32)
    for k in range(K):
        b = bits[k]
        logp[:, :, k] = (logp1 * b + logp0 * (1 - b)).sum(axis=-1)
    # normalize log prob
    logp = logp - np.logaddexp.reduce(logp, axis=-1, keepdims=True)
    p = np.exp(logp)
    hard = np.argmax(p, axis=-1)
    conf = np.max(p, axis=-1)
    return p, hard, conf

