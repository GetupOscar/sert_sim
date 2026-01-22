"""Cache tokens for dataset splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.data.cache_tokens import cache_split, ensure_tokenizer
from sert.data.datasets import DatasetConfig
from sert.utils.io import load_config, parse_overrides, save_yaml, make_run_dir
from sert.utils.seed import set_seed
from sert.utils.logger import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    cfg = load_config(args.config, "configs/default.yaml", overrides)
    run_dir = make_run_dir(cfg["paths"]["run_root"], cfg["exp_name"])
    save_yaml(cfg, run_dir / "configs.yaml")

    logger = setup_logger(run_dir / "logs.txt")
    set_seed(cfg["seed"])

    device = torch.device(cfg.get("device", "cuda"))
    dataset_cfg = DatasetConfig(
        name=cfg["dataset"]["name"],
        data_root=cfg["dataset"]["data_root"],
        img_size=int(cfg["dataset"]["img_size"]),
        num_classes=int(cfg["dataset"]["num_classes"]),
    )
    tokenizer = ensure_tokenizer(cfg, dataset_cfg, device, run_dir)

    cache_dir = run_dir / "artifacts" / "token_cache"
    for split in ["train", "val"]:
        out_path = cache_dir / f"{dataset_cfg.name}_{split}.npz"
        logger.info(f"Caching tokens for {split} -> {out_path}")
        cache_split(
            dataset_cfg,
            split,
            tokenizer,
            batch_size=cfg["train"]["batch_size"],
            device=device,
            out_path=out_path,
        )


if __name__ == "__main__":
    main()
