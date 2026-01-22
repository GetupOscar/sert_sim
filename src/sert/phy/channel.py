"""Channel models: AWGN, Rayleigh, Rician."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def snr_to_noise_var(snr_db: float) -> float:
    """Convert SNR in dB to noise variance per complex dimension."""
    snr = 10 ** (snr_db / 10.0)
    return 1.0 / snr


def awgn(y: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply AWGN channel (h=1)."""
    noise_var = snr_to_noise_var(snr_db)
    noise = (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) * np.sqrt(noise_var / 2)
    return y + noise, np.ones_like(y), noise_var


def rayleigh(y: np.ndarray, snr_db: float, block: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """Rayleigh block fading channel."""
    noise_var = snr_to_noise_var(snr_db)
    if block:
        h = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
        h = np.full_like(y, h)
    else:
        h = (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) / np.sqrt(2)
    noise = (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) * np.sqrt(noise_var / 2)
    return h * y + noise, h, noise_var


def rician(y: np.ndarray, snr_db: float, K_factor: float = 3.0, block: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """Rician block fading channel."""
    noise_var = snr_to_noise_var(snr_db)
    s = np.sqrt(K_factor / (K_factor + 1.0))
    sigma = np.sqrt(1.0 / (K_factor + 1.0))
    if block:
        h = s + sigma * ((np.random.randn() + 1j * np.random.randn()) / np.sqrt(2))
        h = np.full_like(y, h)
    else:
        h = s + sigma * ((np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) / np.sqrt(2))
    noise = (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) * np.sqrt(noise_var / 2)
    return h * y + noise, h, noise_var

