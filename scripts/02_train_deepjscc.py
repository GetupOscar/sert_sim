"""Train simplified DeepJSCC baseline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.data.datasets import DatasetConfig, get_dataset
from sert.models.jscc import SimpleDeepJSCC, JSCCConfig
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
    ds = get_dataset(dataset_cfg, "train")
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2)

    jscc = SimpleDeepJSCC(JSCCConfig(latent_channels=int(cfg["model"]["deepjscc"]["latent_channels"]))).to(device)
    opt = torch.optim.Adam(jscc.parameters(), lr=cfg["train"]["lr"])
    snr_db = 10.0
    noise_std = 10 ** (-snr_db / 20.0)

    for epoch in range(5):
        jscc.train()
        for x, _ in dl:
            x = x.to(device)
            x_hat = jscc(x, noise_std=noise_std)
            loss = torch.nn.functional.mse_loss(x_hat, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        logger.info(f"Epoch {epoch}: loss {loss.item():.4f}")

    ckpt_path = run_dir / "artifacts" / "checkpoints" / "deepjscc.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(jscc.state_dict(), ckpt_path)
    logger.info(f"Saved DeepJSCC to {ckpt_path}")


if __name__ == "__main__":
    main()
