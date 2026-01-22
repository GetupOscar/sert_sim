"""Sanity checks for SeRT simulation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.phy.ldpc import LDPCCode, LDPCConfig
from sert.phy.modem_16qam import bits_to_symbols, symbols_to_llr
from sert.phy.channel import awgn
from sert.phy.posterior import token_posterior


def main() -> None:
    np.random.seed(0)
    # LDPC sanity
    cfg = LDPCConfig(k=128, parity=256, density=0.05, bp_iters=5)
    ldpc = LDPCCode(cfg, seed=0)
    bits = np.random.randint(0, 2, size=cfg.k)
    c = ldpc.encode(bits)
    c_send, mask = ldpc.puncture(c, 0.5)
    if len(c_send) % 4 != 0:
        pad = 4 - (len(c_send) % 4)
        c_send = np.concatenate([c_send, np.zeros(pad, dtype=np.int64)])
    symbols = bits_to_symbols(c_send.reshape(-1, 4))
    y, h, noise_var = awgn(symbols, snr_db=10)
    llr_coded = symbols_to_llr(y, h, noise_var).reshape(-1)[: mask.sum()]
    llr_full = ldpc.depuncture_llr(llr_coded, mask)
    hard, post = ldpc.decode(llr_full)
    ber = np.mean(hard[: cfg.k] != bits)
    print(f"LDPC BER (sanity): {ber:.4f}")

    # Token posterior sanity
    llr = np.random.randn(16, 10).astype(np.float32)
    p, hard_t, conf = token_posterior(llr, K=1024)
    print(f"Posterior sum check: {np.mean(np.sum(p, axis=-1)):.4f}")


if __name__ == "__main__":
    main()
