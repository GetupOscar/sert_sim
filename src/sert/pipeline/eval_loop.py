"""Evaluation loop for all methods."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.datasets import DatasetConfig, get_dataset
from ..data.cache_tokens import ensure_tokenizer
from ..grouping.grouping import group_lengths
from ..phy.ldpc import LDPCCode, LDPCConfig
from ..algo.scheduler_uep import schedule_uep, cost_per_token
from ..utils.io import load_json
from ..models.jscc import SimpleDeepJSCC, JSCCConfig
from .run_method import run_token_method, jpeg_digital_eval, deepjscc_eval


def _load_tokens(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path)
    return {"tokens": data["tokens"], "labels": data["labels"]}


def _budgeted_rate_map(rate_map: Dict[int, float], W_g: np.ndarray, L_g: np.ndarray, N: int, m: int) -> Dict[int, float | None]:
    cost = np.array([L_g[g] * cost_per_token(m, rate_map[g]) for g in range(len(W_g))])
    total = np.sum(cost)
    out = {g: rate_map[g] for g in range(len(W_g))}
    if total <= N:
        return out
    order = np.argsort(W_g)  # drop low-utility groups first
    for g in order:
        out[g] = None
        total -= cost[g]
        if total <= N:
            break
    return out


def evaluate_all(
    cfg: Dict,
    run_dir: Path,
    task_model: torch.nn.Module,
    completion_model: torch.nn.Module,
    group_ids_grad: np.ndarray,
    group_ids_oracle: np.ndarray,
    W_grad: np.ndarray,
    W_oracle: np.ndarray,
) -> pd.DataFrame:
    """Evaluate all methods across SNR and N grids."""
    device = torch.device(cfg.get("device", "cuda"))
    dataset_cfg = DatasetConfig(
        name=cfg["dataset"]["name"],
        data_root=cfg["dataset"]["data_root"],
        img_size=int(cfg["dataset"]["img_size"]),
        num_classes=int(cfg["dataset"]["num_classes"]),
    )

    jscc_path = cfg["model"]["deepjscc"].get("pretrained_path", "")
    jscc_model = None
    if jscc_path and Path(jscc_path).exists():
        jscc_model = SimpleDeepJSCC(JSCCConfig(latent_channels=int(cfg["model"]["deepjscc"]["latent_channels"]))).to(device)
        jscc_model.load_state_dict(torch.load(jscc_path, map_location=device))
        jscc_model.eval()

    tok_cache = Path(run_dir) / "artifacts" / "token_cache" / f"{dataset_cfg.name}_val.npz"
    tokens_data = _load_tokens(tok_cache)
    tokens_all = tokens_data["tokens"]
    labels_all = tokens_data["labels"]

    phy_cfg = cfg["phy"]
    m = int(phy_cfg["m"])
    K = int(cfg["model"]["tokenizer"]["K"])
    mask_id = K

    ldpc_cfg = LDPCConfig(
        k=int(phy_cfg["ldpc_k"]),
        parity=int(phy_cfg["ldpc_k"] * (1.0 / phy_cfg["base_rate"] - 1.0)),
        density=float(phy_cfg["ldpc_density"]),
        bp_iters=int(phy_cfg["bp_iters"]),
    )
    ldpc = LDPCCode(ldpc_cfg, seed=cfg["seed"])

    methods = cfg["methods"]["enabled"]
    snr_grid = phy_cfg["snr_grid"]
    N_grid = phy_cfg["N_grid"]

    results: List[Dict] = []

    for channel_name in ["awgn", "rayleigh", "rician"]:
        channel_params = {}
        if channel_name == "rayleigh":
            channel_params = {"block": True}
        if channel_name == "rician":
            channel_params = {"block": True, "K_factor": 3.0}

        for snr_db in snr_grid:
            # load uep profile if exists
            profile_path = run_dir / "artifacts" / "uep" / f"profile_{channel_name}_{snr_db}.json"
            if profile_path.exists():
                profile = load_json(profile_path)
                rate_map_grad = {int(k): float(v) for k, v in profile["grad"].items()}
                rate_map_oracle = {int(k): float(v) for k, v in profile["oracle"].items()}
            else:
                rate_map_grad = {g: float(phy_cfg["base_rate"]) for g in range(int(cfg["utility"]["num_groups"]))}
                rate_map_oracle = rate_map_grad.copy()

            for N in N_grid:
                beta = float(N) / float(cfg["model"]["tokenizer"]["L"])
                for method in methods:
                    if method == "deepjscc":
                        if jscc_model is None:
                            results.append(
                                {
                                    "dataset": dataset_cfg.name,
                                    "channel": channel_name,
                                    "snr_db": snr_db,
                                    "N": N,
                                    "beta": beta,
                                    "method": method,
                                    "acc": np.nan,
                                    "loss": np.nan,
                                    "TER": np.nan,
                                    "SER": np.nan,
                                    "TBER": np.nan,
                                    "seed": cfg["seed"],
                                }
                            )
                            continue
                        ds = get_dataset(dataset_cfg, "val")
                        dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
                        tokenizer = ensure_tokenizer(cfg, dataset_cfg, device, run_dir)
                        agg = {"acc": 0.0, "loss": 0.0, "TER": 0.0, "SER": 0.0, "TBER": 0.0}
                        count = 0
                        for x, y in dl:
                            metrics = deepjscc_eval(
                                x,
                                y.numpy(),
                                tokenizer,
                                task_model,
                                snr_db,
                                jscc_model,
                                device,
                                m,
                            )
                            bs = x.shape[0]
                            for k in agg:
                                agg[k] += metrics[k] * bs
                            count += bs
                        for k in agg:
                            agg[k] /= max(count, 1)
                        results.append(
                            {
                                "dataset": dataset_cfg.name,
                                "channel": channel_name,
                                "snr_db": snr_db,
                                "N": N,
                                "beta": beta,
                                "method": method,
                                **agg,
                                "seed": cfg["seed"],
                            }
                        )
                        continue

                    if method == "jpeg_digital":
                        ds = get_dataset(dataset_cfg, "val")
                        dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
                        tokenizer = ensure_tokenizer(cfg, dataset_cfg, device, run_dir)
                        agg = {"acc": 0.0, "loss": 0.0, "TER": 0.0, "SER": 0.0, "TBER": 0.0}
                        count = 0
                        payload_bits = int(4 * N * phy_cfg["base_rate"])
                        for x, y in dl:
                            metrics = jpeg_digital_eval(
                                x,
                                y.numpy(),
                                tokenizer,
                                task_model,
                                ldpc,
                                channel_name,
                                snr_db,
                                channel_params,
                                payload_bits,
                                phy_cfg["base_rate"],
                                m,
                                K,
                                device,
                            )
                            bs = x.shape[0]
                            for k in agg:
                                agg[k] += metrics[k] * bs
                            count += bs
                        for k in agg:
                            agg[k] /= max(count, 1)
                        results.append(
                            {
                                "dataset": dataset_cfg.name,
                                "channel": channel_name,
                                "snr_db": snr_db,
                                "N": N,
                                "beta": beta,
                                "method": method,
                                **agg,
                                "seed": cfg["seed"],
                            }
                        )
                        continue

                    if method in ["sert_uni", "sert_gc", "sert_uep", "sert_full_grad"]:
                        group_ids = group_ids_grad
                        W_g = np.array([W_grad[group_ids == g].mean() for g in range(int(cfg["utility"]["num_groups"]))])
                        tau = None
                        if method == "sert_uni":
                            group_ids = np.zeros_like(group_ids_grad)
                            W_g = np.array([1.0])
                            tau = np.array([0.0])
                            rate_map = {0: float(phy_cfg["base_rate"])}
                        elif method == "sert_uep":
                            tau = np.zeros(len(W_g), dtype=np.float32)
                        elif method == "sert_gc":
                            rate_map = {g: float(phy_cfg["base_rate"]) for g in range(len(W_g))}
                        else:
                            rate_map = rate_map_grad

                    elif method == "sert_full_mask_oracle":
                        group_ids = group_ids_oracle
                        W_g = np.array([W_oracle[group_ids == g].mean() for g in range(int(cfg["utility"]["num_groups"]))])
                        tau = None
                        rate_map = rate_map_oracle
                    else:
                        continue

                    # load calibrated tau if available
                    tau_path = run_dir / "artifacts" / "calibration" / f"tau_{dataset_cfg.name}_{channel_name}_{snr_db}.json"
                    if tau is None and tau_path.exists():
                        tau_data = load_json(tau_path)
                        tau = np.array(tau_data["grad"] if method != "sert_full_mask_oracle" else tau_data["oracle"], dtype=np.float32)
                    if tau is None:
                        tau = np.zeros(len(W_g), dtype=np.float32)

                    L_g = group_lengths(group_ids, len(W_g))
                    rate_map = _budgeted_rate_map(rate_map, W_g, L_g, N, m)

                    agg = {"acc": 0.0, "loss": 0.0, "TER": 0.0, "SER": 0.0, "TBER": 0.0}
                    count = 0
                    bs = 64
                    for i in range(0, len(tokens_all), bs):
                        t = tokens_all[i : i + bs]
                        y = labels_all[i : i + bs]
                        metrics = run_token_method(
                            t,
                            y,
                            task_model,
                            completion_model,
                            group_ids,
                            tau,
                            rate_map,
                            ldpc,
                            channel_name,
                            snr_db,
                            channel_params,
                            m,
                            K,
                            mask_id,
                            device,
                        )
                        cur = len(t)
                        for k in agg:
                            agg[k] += metrics[k] * cur
                        count += cur
                    for k in agg:
                        agg[k] /= max(count, 1)
                    results.append(
                        {
                            "dataset": dataset_cfg.name,
                            "channel": channel_name,
                            "snr_db": snr_db,
                            "N": N,
                            "beta": beta,
                            "method": method,
                            **agg,
                            "seed": cfg["seed"],
                        }
                    )
    return pd.DataFrame(results)
