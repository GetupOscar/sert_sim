"""Compute utility maps and grouping."""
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
from sert.utility.grad_map import compute_grad_map
from sert.utility.mask_oracle_map import compute_oracle_map
from sert.grouping.grouping import make_groups
from sert.utils.io import load_config, parse_overrides, save_yaml, make_run_dir, save_json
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
    data = np.load(cache_dir / f"{cfg['dataset']['name']}_val.npz")
    tokens = data["tokens"]
    labels = data["labels"]

    ds = TokenDataset(tokens, labels)
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=2)

    K = int(cfg["model"]["tokenizer"]["K"])
    L = int(cfg["model"]["tokenizer"]["L"])
    tcfg = TaskHeadConfig(
        vocab_size=K + 1,
        num_classes=int(cfg["dataset"]["num_classes"]),
        d_model=int(cfg["model"]["task_head"]["d_model"]),
        nhead=int(cfg["model"]["task_head"]["nhead"]),
        num_layers=int(cfg["model"]["task_head"]["num_layers"]),
        dropout=float(cfg["model"]["task_head"]["dropout"]),
        max_len=L,
    )
    model = TokenClassifier(tcfg).to(device)
    ckpt_path = run_dir / "artifacts" / "checkpoints" / "task_head.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    token_batches = []
    label_batches = []
    for x, y in dl:
        token_batches.append(x)
        label_batches.append(y)
    grad_map = compute_grad_map(model, token_batches, label_batches, device, max_batches=10)
    oracle_map = compute_oracle_map(
        model,
        token_batches,
        label_batches,
        mask_id=K,
        device=device,
        position_subsample=cfg["utility"]["oracle_subsample"],
        max_batches=5,
    )

    util_dir = run_dir / "artifacts" / "utility"
    util_dir.mkdir(parents=True, exist_ok=True)
    np.save(util_dir / "grad_map.npy", grad_map)
    np.save(util_dir / "oracle_map.npy", oracle_map)

    groups_dir = run_dir / "artifacts" / "grouping"
    groups_dir.mkdir(parents=True, exist_ok=True)
    num_groups = int(cfg["utility"]["num_groups"])
    grad_groups = make_groups(grad_map, num_groups)
    oracle_groups = make_groups(oracle_map, num_groups)
    save_json({"group_ids": grad_groups["group_ids"].tolist()}, groups_dir / "grad_groups.json")
    save_json({"group_ids": oracle_groups["group_ids"].tolist()}, groups_dir / "oracle_groups.json")
    logger.info("Utility maps and groupings saved.")


if __name__ == "__main__":
    main()
