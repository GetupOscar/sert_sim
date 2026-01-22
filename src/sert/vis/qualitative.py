"""Qualitative visualization utilities."""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_qualitative(
    img: np.ndarray,
    utility: np.ndarray,
    confidence: np.ndarray,
    mask: np.ndarray,
    top5: List[str],
    out_path: str | Path,
) -> None:
    """Plot utility map, confidence map, gating mask, and top-5 predictions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(img)
    axes[0].set_title("Image")
    axes[1].imshow(utility, cmap="viridis")
    axes[1].set_title("Utility")
    axes[2].imshow(confidence, cmap="magma")
    axes[2].set_title("Confidence")
    axes[3].imshow(mask, cmap="gray")
    axes[3].set_title("Mask")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Top-5: " + ", ".join(top5))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

