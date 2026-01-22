"""Evaluate all methods and save results.csv."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from sert.models.task_head import TokenClassifier, TaskHeadConfig
from sert.models.completion import MaskedTransformer, CompletionConfig
from sert.pipeline.eval_loop import evaluate_all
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
    K = int(cfg["model"]["tokenizer"]["K"])
    L = int(cfg["model"]["tokenizer"]["L"])

    # Load models
    tcfg = TaskHeadConfig(
        vocab_size=K + 1,
        num_classes=int(cfg["dataset"]["num_classes"]),
        d_model=int(cfg["model"]["task_head"]["d_model"]),
        nhead=int(cfg["model"]["task_head"]["nhead"]),
        num_layers=int(cfg["model"]["task_head"]["num_layers"]),
        dropout=float(cfg["model"]["task_head"]["dropout"]),
        max_len=L,
    )
    task_model = TokenClassifier(tcfg).to(device)
    task_model.load_state_dict(torch.load(run_dir / "artifacts" / "checkpoints" / "task_head.pt", map_location=device))
    task_model.eval()

    ccfg = CompletionConfig(
        vocab_size=K + 1,
        d_model=int(cfg["model"]["completion"]["d_model"]),
        nhead=int(cfg["model"]["completion"]["nhead"]),
        num_layers=int(cfg["model"]["completion"]["num_layers"]),
        dropout=float(cfg["model"]["completion"]["dropout"]),
        max_len=L,
        mask_id=K,
    )
    completion_model = MaskedTransformer(ccfg).to(device)
    completion_model.load_state_dict(torch.load(run_dir / "artifacts" / "checkpoints" / "completion.pt", map_location=device))
    completion_model.eval()

    # Load group ids and utility maps
    groups_dir = run_dir / "artifacts" / "grouping"
    grad_groups = load_json(groups_dir / "grad_groups.json")["group_ids"]
    oracle_groups = load_json(groups_dir / "oracle_groups.json")["group_ids"]
    group_ids_grad = np.array(grad_groups, dtype=np.int64)
    group_ids_oracle = np.array(oracle_groups, dtype=np.int64)

    util_dir = run_dir / "artifacts" / "utility"
    W_grad = np.load(util_dir / "grad_map.npy")
    W_oracle = np.load(util_dir / "oracle_map.npy")

    df = evaluate_all(
        cfg,
        run_dir,
        task_model,
        completion_model,
        group_ids_grad,
        group_ids_oracle,
        W_grad,
        W_oracle,
    )
    df.to_csv(run_dir / "results.csv", index=False)
    logger.info(f"Saved results to {run_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
