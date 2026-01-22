"""Simple rate-compatible LDPC with min-sum BP decoding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class LDPCConfig:
    k: int
    parity: int
    density: float
    bp_iters: int


class LDPCCode:
    """LDPC code with H = [A | I] and puncturing for higher rates."""

    def __init__(self, cfg: LDPCConfig, seed: int = 0) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        A = (rng.random((cfg.parity, cfg.k)) < cfg.density).astype(np.int64)
        # ensure each column has at least one 1
        for c in range(cfg.k):
            if A[:, c].sum() == 0:
                A[rng.integers(0, cfg.parity), c] = 1
        I = np.eye(cfg.parity, dtype=np.int64)
        self.H = np.concatenate([A, I], axis=1)
        self.n = self.H.shape[1]
        self.k = cfg.k
        self.parity = cfg.parity
        self._build_graph()

    def _build_graph(self) -> None:
        H = self.H
        self.checks = [np.where(H[i] == 1)[0] for i in range(H.shape[0])]
        self.vars = [np.where(H[:, j] == 1)[0] for j in range(H.shape[1])]

    def encode(self, u: np.ndarray) -> np.ndarray:
        """Encode info bits into codeword."""
        u = u.astype(np.int64)
        p = (self.H[:, : self.k] @ u) % 2
        c = np.concatenate([u, p], axis=0)
        return c

    def puncture(self, c: np.ndarray, rate: float) -> Tuple[np.ndarray, np.ndarray]:
        """Puncture parity bits to achieve target rate."""
        n_send = int(round(self.k / rate))
        n_send = min(n_send, self.n)
        parity_send = max(0, n_send - self.k)
        mask = np.zeros(self.n, dtype=bool)
        mask[: self.k + parity_send] = True
        return c[mask], mask

    def depuncture_llr(self, llr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Reconstruct full-length LLR with punctured bits set to 0."""
        full = np.zeros(self.n, dtype=np.float32)
        full[mask] = llr
        return full

    def decode(self, llr_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Min-sum BP decode, return hard bits and posterior LLR."""
        m, n = self.H.shape
        # messages from check to var
        msg_cv = np.zeros((m, n), dtype=np.float32)
        msg_vc = np.zeros((m, n), dtype=np.float32)
        llr = llr_full.astype(np.float32)
        for _ in range(self.cfg.bp_iters):
            # variable to check
            for j in range(n):
                idx = self.vars[j]
                total = llr[j] + msg_cv[idx, j].sum()
                for i in idx:
                    msg_vc[i, j] = total - msg_cv[i, j]
            # check to variable (min-sum)
            for i in range(m):
                idx = self.checks[i]
                if idx.size == 0:
                    continue
                signs = np.sign(msg_vc[i, idx])
                signs[signs == 0] = 1
                prod_sign = np.prod(signs)
                abs_vals = np.abs(msg_vc[i, idx])
                min1_idx = np.argmin(abs_vals)
                min1 = abs_vals[min1_idx]
                min2 = np.min(np.delete(abs_vals, min1_idx)) if abs_vals.size > 1 else min1
                for local_idx, j in enumerate(idx):
                    s = prod_sign * np.sign(msg_vc[i, j])
                    msg_cv[i, j] = s * (min2 if local_idx == min1_idx else min1)
        post = llr.copy()
        for j in range(n):
            idx = self.vars[j]
            post[j] += msg_cv[idx, j].sum()
        hard = (post < 0).astype(np.int64)
        return hard, post
