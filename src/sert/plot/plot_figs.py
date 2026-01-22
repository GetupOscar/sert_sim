"""Plot paper figures from results.csv."""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..vis.qualitative import plot_qualitative


def _save(fig, out_path: Path, fmts: List[str], dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in fmts:
        fig.savefig(out_path.with_suffix("." + fmt), dpi=dpi)


def plot_figs(run_dir: str | Path, dpi: int = 150, fmts: List[str] | None = None) -> None:
    run_dir = Path(run_dir)
    fmts = fmts or ["pdf", "png"]
    df = pd.read_csv(run_dir / "results.csv")
    figs_dir = run_dir / "figs"

    # Fig3: Acc vs SNR (AWGN/Rayleigh/Rician)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    channels = ["awgn", "rayleigh", "rician"]
    for ax, ch in zip(axes, channels):
        sub = df[df["channel"] == ch]
        for method in ["sert_uni", "sert_full_grad", "sert_full_mask_oracle", "jpeg_digital"]:
            m = sub[sub["method"] == method]
            if m.empty:
                continue
            m = m.groupby("snr_db")["acc"].mean().reset_index()
            ax.plot(m["snr_db"], m["acc"], marker="o", label=method)
        ax.set_title(ch)
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Acc")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig3", fmts, dpi)
    plt.close(fig)

    # Fig4: TER/SER/TBER vs SNR
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=False)
    metrics = ["TER", "SER", "TBER"]
    for ax, met in zip(axes, metrics):
        sub = df[df["channel"] == "awgn"]
        for method in ["sert_uni", "sert_full_grad", "sert_full_mask_oracle", "jpeg_digital"]:
            m = sub[sub["method"] == method]
            if m.empty:
                continue
            m = m.groupby("snr_db")[met].mean().reset_index()
            ax.plot(m["snr_db"], m[met], marker="o", label=method)
        ax.set_title(met)
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Rate")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig4", fmts, dpi)
    plt.close(fig)

    # Fig5: Acc vs budget N
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    snr_vals = sorted(df["snr_db"].unique())
    snr_mid = snr_vals[len(snr_vals) // 2] if snr_vals else 0
    sub = df[(df["channel"] == "awgn") & (df["snr_db"] == snr_mid)]
    for method in ["sert_uni", "sert_full_grad", "jpeg_digital"]:
        m = sub[sub["method"] == method]
        if m.empty:
            continue
        m = m.groupby("N")["acc"].mean().reset_index()
        ax.plot(m["N"], m["acc"], marker="o", label=method)
    ax.set_xlabel("Budget N")
    ax.set_ylabel("Acc")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig5", fmts, dpi)
    plt.close(fig)

    # Fig6: Acc vs TER scatter
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    for method in ["sert_uni", "sert_full_grad", "sert_full_mask_oracle", "jpeg_digital"]:
        m = df[df["method"] == method]
        if m.empty:
            continue
        ax.scatter(m["TER"], m["acc"], label=method, s=15)
    ax.set_xlabel("TER")
    ax.set_ylabel("Acc")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig6", fmts, dpi)
    plt.close(fig)

    # Fig8: SER vs SNR
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    sub = df[df["channel"] == "awgn"]
    for method in ["sert_uni", "sert_full_grad", "sert_full_mask_oracle"]:
        m = sub[sub["method"] == method]
        if m.empty:
            continue
        m = m.groupby("snr_db")["SER"].mean().reset_index()
        ax.plot(m["snr_db"], m["SER"], marker="o", label=method)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("SER")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig8", fmts, dpi)
    plt.close(fig)

    # Fig9: Acc vs TBER scatter
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    for method in ["sert_uni", "sert_full_grad", "jpeg_digital"]:
        m = df[df["method"] == method]
        if m.empty:
            continue
        ax.scatter(m["TBER"], m["acc"], label=method, s=15)
    ax.set_xlabel("TBER")
    ax.set_ylabel("Acc")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, figs_dir / "fig9", fmts, dpi)
    plt.close(fig)

    # Fig10: heatmap Acc vs SNR vs N
    for method in ["sert_uni", "sert_full_grad"]:
        m = df[df["method"] == method]
        if m.empty:
            continue
        pivot = m.pivot_table(index="N", columns="snr_db", values="acc", aggfunc="mean")
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        im = ax.imshow(pivot.values, aspect="auto", origin="lower")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("N")
        ax.set_title(method)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        _save(fig, figs_dir / f"fig10_{method}", fmts, dpi)
        plt.close(fig)

    # Fig7: qualitative example
    qual_dir = run_dir / "artifacts" / "qualitative"
    qual_path = qual_dir / "sample.npz"
    if qual_path.exists():
        data = np.load(qual_path, allow_pickle=True)
        img = data["img"]
        utility = data["utility"]
        confidence = data["confidence"]
        mask = data["mask"]
        top5 = data["top5"].tolist()
    else:
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        utility = np.random.rand(16, 16)
        confidence = np.random.rand(16, 16)
        mask = (confidence < 0.5).astype(np.float32)
        top5 = ["n/a"] * 5
    plot_qualitative(img, utility, confidence, mask, top5, figs_dir / "fig7.png")
    plot_qualitative(img, utility, confidence, mask, top5, figs_dir / "fig7.pdf")
