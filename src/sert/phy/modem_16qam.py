"""16QAM modulation/demodulation with LLR."""
from __future__ import annotations

from typing import Tuple

import numpy as np

# Gray coding for 2-bit to level mapping
LEVELS = np.array([-3, -1, 1, 3], dtype=np.float32) / np.sqrt(10.0)
BITMAP = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0],
    ],
    dtype=np.int64,
)


def bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    """Map bits [N,4] to complex symbols."""
    b = bits.reshape(-1, 4)
    # map two bits to index 0..3 (Gray order)
    def bits_to_idx(b2: np.ndarray) -> np.ndarray:
        for idx, val in enumerate(BITMAP):
            if np.all(val == b2):
                return idx
        raise RuntimeError("Invalid bits")

    idx_i = np.array([bits_to_idx(bb[:2]) for bb in b], dtype=np.int64)
    idx_q = np.array([bits_to_idx(bb[2:]) for bb in b], dtype=np.int64)
    i = LEVELS[idx_i]
    q = LEVELS[idx_q]
    return i + 1j * q


def symbols_to_llr(y: np.ndarray, h: np.ndarray, noise_var: float) -> np.ndarray:
    """Max-log LLR for 16QAM, output [N,4]."""
    y = y.reshape(-1)
    h = h.reshape(-1)
    # precompute all 16 symbols and bits
    sym = []
    bits = []
    for i in range(4):
        for q in range(4):
            sym.append(LEVELS[i] + 1j * LEVELS[q])
            bits.append(np.concatenate([BITMAP[i], BITMAP[q]]))
    sym = np.array(sym, dtype=np.complex64)
    bits = np.array(bits, dtype=np.int64)

    llrs = np.zeros((y.shape[0], 4), dtype=np.float32)
    for n in range(y.shape[0]):
        d = np.abs(y[n] - h[n] * sym) ** 2
        for b in range(4):
            d0 = np.min(d[bits[:, b] == 0])
            d1 = np.min(d[bits[:, b] == 1])
            llrs[n, b] = (d1 - d0) / noise_var
    return llrs

