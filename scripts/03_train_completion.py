"""Train masked-token completion model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.models.completion import MaskedTransformer, CompletionConfig
from sert.utils.io import load_config, parse_overrides, save_yaml, make_run_dir
from sert.utils.seed import set_seed
from sert.utils.logger import setup_logger


class TokenDataset(Dataset):
    def __init__(self, tokens: np.ndarray) -> None:
        self.tokens = tokens

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.tokens[idx]).long()


def load_npz(path: Path) -> np.ndarray:
    data = np.load(path)
    return data["tokens"]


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
    cache_dir = run_dir / "artifacts" / "token_cache"
    tokens = load_npz(cache_dir / f"{cfg['dataset']['name']}_train.npz")
    ds = TokenDataset(tokens)
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2)

    K = int(cfg["model"]["tokenizer"]["K"])
    L = int(cfg["model"]["tokenizer"]["L"])
    mask_id = K
    ccfg = CompletionConfig(
        vocab_size=K + 1,
        d_model=int(cfg["model"]["completion"]["d_model"]),
        nhead=int(cfg["model"]["completion"]["nhead"]),
        num_layers=int(cfg["model"]["completion"]["num_layers"]),
        dropout=float(cfg["model"]["completion"]["dropout"]),
        max_len=L,
        mask_id=mask_id,
    )
    model = MaskedTransformer(ccfg).to(device)

    ckpt_path = run_dir / "artifacts" / "checkpoints" / "completion.pt"
    if cfg["train"].get("resume", True) and ckpt_path.exists():
        logger.info(f"Resuming from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    mask_prob = 0.15

    for epoch in range(cfg["train"]["epochs_completion"]):
        model.train()
        for x in dl:
            x = x.to(device)
            mask = torch.rand_like(x.float()) < mask_prob
            x_mask = x.clone()
            x_mask[mask] = mask_id
            loss = model.loss(x_mask, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        logger.info(f"Epoch {epoch}: loss {loss.item():.4f}")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)


if __name__ == "__main__":
    main()
