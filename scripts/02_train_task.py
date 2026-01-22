"""Train token-based classifier."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.models.task_head import TokenClassifier, TaskHeadConfig
from sert.utils.io import load_config, parse_overrides, save_yaml, make_run_dir
from sert.utils.seed import set_seed
from sert.utils.logger import setup_logger


class TokenDataset(Dataset):
    def __init__(self, tokens: np.ndarray, labels: np.ndarray) -> None:
        self.tokens = tokens
        self.labels = labels

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.tokens[idx]).long(), torch.tensor(self.labels[idx], dtype=torch.long)


def load_npz(path: Path) -> TokenDataset:
    data = np.load(path)
    return TokenDataset(data["tokens"], data["labels"])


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
    train_ds = load_npz(cache_dir / f"{cfg['dataset']['name']}_train.npz")
    val_ds = load_npz(cache_dir / f"{cfg['dataset']['name']}_val.npz")

    train_dl = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=2)

    K = int(cfg["model"]["tokenizer"]["K"])
    L = int(cfg["model"]["tokenizer"]["L"])
    vocab = K + 1
    tcfg = TaskHeadConfig(
        vocab_size=vocab,
        num_classes=int(cfg["dataset"]["num_classes"]),
        d_model=int(cfg["model"]["task_head"]["d_model"]),
        nhead=int(cfg["model"]["task_head"]["nhead"]),
        num_layers=int(cfg["model"]["task_head"]["num_layers"]),
        dropout=float(cfg["model"]["task_head"]["dropout"]),
        max_len=L,
    )
    model = TokenClassifier(tcfg).to(device)

    ckpt_path = run_dir / "artifacts" / "checkpoints" / "task_head.pt"
    if cfg["train"].get("resume", True) and ckpt_path.exists():
        logger.info(f"Resuming from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    best = 0.0
    for epoch in range(cfg["train"]["epochs_task"]):
        model.train()
        for x, y in train_dl:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        accs = []
        with torch.no_grad():
            for x, y in val_dl:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                preds = torch.argmax(logits, dim=1)
                accs.append((preds == y).float().mean().item())
        acc = float(np.mean(accs))
        logger.info(f"Epoch {epoch}: val acc {acc:.4f}")
        if acc > best:
            best = acc
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)


if __name__ == "__main__":
    main()
