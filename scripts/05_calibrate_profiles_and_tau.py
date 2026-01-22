"""Calibrate UEP profiles and gating thresholds."""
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
from sert.grouping.grouping import group_lengths
from sert.algo.scheduler_uep import schedule_uep
from sert.algo.calibrate_tau import calibrate_tau
from sert.pipeline.run_method import transmit_tokens_by_group
from sert.phy.ldpc import LDPCCode, LDPCConfig
from sert.utils.io import load_config, parse_overrides, save_yaml, make_run_dir, save_json, load_json
from sert.utils.seed import set_seed
from sert.utils.logger import setup_logger


def _eps_table(
    tokens: np.ndarray,
    group_ids: np.ndarray,
    rates: list[float],
    ldpc: LDPCCode,
    channel: str,
    snr_db: float,
    channel_params: dict,
    m: int,
    K: int,
) -> np.ndarray:
    """Estimate token error per group per rate."""
    G = int(group_ids.max()) + 1
    eps = np.zeros((G, len(rates)), dtype=np.float32)
    for g in range(G):
        pos = np.where(group_ids == g)[0]
        if pos.size == 0:
            continue
        for r_idx, r in enumerate(rates):
            rate_map = {g: r}
            hard, _ = transmit_tokens_by_group(
                tokens,
                group_ids,
                rate_map,
                ldpc,
                channel,
                snr_db,
                channel_params,
                m,
                K,
            )
            eps[g, r_idx] = np.mean(hard[:, pos] != tokens[:, pos])
    return eps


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
    m = int(cfg["phy"]["m"])

    # Load tokens
    data = np.load(run_dir / "artifacts" / "token_cache" / f"{cfg['dataset']['name']}_val.npz")
    tokens = data["tokens"][:256]
    labels = data["labels"][:256]

    # Load group ids and weights
    groups_dir = run_dir / "artifacts" / "grouping"
    grad_groups = load_json(groups_dir / "grad_groups.json")["group_ids"]
    oracle_groups = load_json(groups_dir / "oracle_groups.json")["group_ids"]
    group_ids_grad = np.array(grad_groups, dtype=np.int64)
    group_ids_oracle = np.array(oracle_groups, dtype=np.int64)
    util_dir = run_dir / "artifacts" / "utility"
    grad_map = np.load(util_dir / "grad_map.npy")
    oracle_map = np.load(util_dir / "oracle_map.npy")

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

    # LDPC
    ldpc_cfg = LDPCConfig(
        k=int(cfg["phy"]["ldpc_k"]),
        parity=int(cfg["phy"]["ldpc_k"] * (1.0 / cfg["phy"]["base_rate"] - 1.0)),
        density=float(cfg["phy"]["ldpc_density"]),
        bp_iters=int(cfg["phy"]["bp_iters"]),
    )
    ldpc = LDPCCode(ldpc_cfg, seed=cfg["seed"])

    rates = [float(r) for r in cfg["phy"]["ldpc_rates"]]
    snr_grid = cfg["phy"]["snr_grid"]

    for channel_name in ["awgn", "rayleigh", "rician"]:
        channel_params = {}
        if channel_name == "rayleigh":
            channel_params = {"block": True}
        if channel_name == "rician":
            channel_params = {"block": True, "K_factor": 3.0}

        for snr_db in snr_grid:
            logger.info(f"Calibrating {channel_name} snr={snr_db}")
            eps_grad = _eps_table(tokens, group_ids_grad, rates, ldpc, channel_name, snr_db, channel_params, m, K)
            eps_oracle = _eps_table(tokens, group_ids_oracle, rates, ldpc, channel_name, snr_db, channel_params, m, K)

            W_grad = np.array([grad_map[group_ids_grad == g].mean() for g in range(int(group_ids_grad.max()) + 1)], dtype=np.float32)
            W_oracle = np.array([oracle_map[group_ids_oracle == g].mean() for g in range(int(group_ids_oracle.max()) + 1)], dtype=np.float32)
            L_g_grad = group_lengths(group_ids_grad, len(W_grad))
            L_g_oracle = group_lengths(group_ids_oracle, len(W_oracle))

            rate_map_grad = schedule_uep(W_grad, L_g_grad, rates, int(cfg["phy"]["N_grid"][0]), m, eps_grad)
            rate_map_oracle = schedule_uep(W_oracle, L_g_oracle, rates, int(cfg["phy"]["N_grid"][0]), m, eps_oracle)

            uep_dir = run_dir / "artifacts" / "uep"
            cost_grad = float(np.sum([L_g_grad[g] * (m / (4.0 * rate_map_grad[g])) for g in rate_map_grad]))
            cost_oracle = float(np.sum([L_g_oracle[g] * (m / (4.0 * rate_map_oracle[g])) for g in rate_map_oracle]))
            save_json(
                {
                    "grad": rate_map_grad,
                    "oracle": rate_map_oracle,
                    "cost_grad": cost_grad,
                    "cost_oracle": cost_oracle,
                },
                uep_dir / f"profile_{channel_name}_{snr_db}.json",
            )

            # compute hard decisions and confidence for calibration
            hard_g, conf_g = transmit_tokens_by_group(
                tokens,
                group_ids_grad,
                rate_map_grad,
                ldpc,
                channel_name,
                snr_db,
                channel_params,
                m,
                K,
            )
            hard_o, conf_o = transmit_tokens_by_group(
                tokens,
                group_ids_oracle,
                rate_map_oracle,
                ldpc,
                channel_name,
                snr_db,
                channel_params,
                m,
                K,
            )

            tau_grad = calibrate_tau(
                task_model,
                completion_model,
                hard_g,
                tokens,
                labels,
                group_ids_grad,
                conf_g,
                mask_id=K,
                tau_init=cfg["calibration"]["tau_init"],
                steps=cfg["calibration"]["tau_steps"],
                device=device,
            )
            tau_oracle = calibrate_tau(
                task_model,
                completion_model,
                hard_o,
                tokens,
                labels,
                group_ids_oracle,
                conf_o,
                mask_id=K,
                tau_init=cfg["calibration"]["tau_init"],
                steps=cfg["calibration"]["tau_steps"],
                device=device,
            )

            cal_dir = run_dir / "artifacts" / "calibration"
            save_json(
                {"grad": tau_grad.tolist(), "oracle": tau_oracle.tolist()},
                cal_dir / f"tau_{cfg['dataset']['name']}_{channel_name}_{snr_db}.json",
            )


if __name__ == "__main__":
    main()
