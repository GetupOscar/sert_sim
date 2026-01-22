"""Run a single method for evaluation."""
from __future__ import annotations

from io import BytesIO
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image

from ..algo.gating import apply_gating
from ..phy.modem_16qam import bits_to_symbols, symbols_to_llr
from ..phy.channel import awgn, rayleigh, rician
from ..phy.ldpc import LDPCCode
from ..phy.posterior import token_posterior
from ..utils.metrics import compute_all_metrics, tokens_to_bits
from ..models.jscc import SimpleDeepJSCC


def _channel_dispatch(name: str):
    if name == "awgn":
        return awgn
    if name == "rayleigh":
        return rayleigh
    if name == "rician":
        return rician
    raise ValueError(f"Unknown channel: {name}")


def transmit_bits(
    bits: np.ndarray,
    rate: float,
    ldpc: LDPCCode,
    channel_name: str,
    snr_db: float,
    channel_params: Dict,
) -> np.ndarray:
    """Transmit a bitstream and return info-bit LLRs."""
    k = ldpc.k
    bits = bits.astype(np.int64)
    n_blocks = int(np.ceil(len(bits) / k))
    llr_out = []
    chan_fn = _channel_dispatch(channel_name)
    for b in range(n_blocks):
        blk = bits[b * k : (b + 1) * k]
        pad = 0
        if len(blk) < k:
            pad = k - len(blk)
            blk = np.concatenate([blk, np.zeros(pad, dtype=np.int64)])
        c = ldpc.encode(blk)
        c_send, mask = ldpc.puncture(c, rate)
        # 16QAM padding to multiple of 4
        if len(c_send) % 4 != 0:
            pad4 = 4 - (len(c_send) % 4)
            c_send = np.concatenate([c_send, np.zeros(pad4, dtype=np.int64)])
        symbols = bits_to_symbols(c_send.reshape(-1, 4))
        y, h, noise_var = chan_fn(symbols, snr_db, **channel_params)
        llr_coded = symbols_to_llr(y, h, noise_var).reshape(-1)
        # remove 4-bit padding
        llr_coded = llr_coded[: mask.sum()]
        llr_full = ldpc.depuncture_llr(llr_coded, mask)
        _, post = ldpc.decode(llr_full)
        info_llr = post[:k]
        if pad > 0:
            info_llr = info_llr[: k - pad]
        llr_out.append(info_llr)
    if not llr_out:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(llr_out, axis=0)


def transmit_tokens_by_group(
    tokens: np.ndarray,
    group_ids: np.ndarray,
    rate_map: Dict[int, float | None],
    ldpc: LDPCCode,
    channel_name: str,
    snr_db: float,
    channel_params: Dict,
    m: int,
    K: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transmit tokens for each group with potentially different rates."""
    B, L = tokens.shape
    tokens_hard = np.zeros_like(tokens)
    conf = np.zeros_like(tokens, dtype=np.float32)
    for g in np.unique(group_ids):
        rate = rate_map.get(int(g), None)
        pos = np.where(group_ids == g)[0]
        if rate is None or pos.size == 0:
            tokens_hard[:, pos] = 0
            conf[:, pos] = -1.0
            continue
        t = tokens[:, pos].reshape(-1)
        bits = tokens_to_bits(t.reshape(-1, 1), m).reshape(-1)
        llr = transmit_bits(bits, rate, ldpc, channel_name, snr_db, channel_params)
        if llr.size == 0:
            continue
        llr = llr.reshape(-1, m)
        _, hard, c = token_posterior(llr, K)
        hard = hard.reshape(B, -1)
        c = c.reshape(B, -1)
        tokens_hard[:, pos] = hard
        conf[:, pos] = c
    return tokens_hard, conf


def run_token_method(
    tokens_true: np.ndarray,
    labels: np.ndarray,
    model_task: torch.nn.Module,
    model_completion: torch.nn.Module,
    group_ids: np.ndarray,
    tau: np.ndarray,
    rate_map: Dict[int, float | None],
    ldpc: LDPCCode,
    channel_name: str,
    snr_db: float,
    channel_params: Dict,
    m: int,
    K: int,
    mask_id: int,
    device: torch.device,
) -> Dict[str, float]:
    """Run token-based method and return metrics."""
    tokens_hard, conf = transmit_tokens_by_group(
        tokens_true,
        group_ids,
        rate_map,
        ldpc,
        channel_name,
        snr_db,
        channel_params,
        m,
        K,
    )
    tokens_masked = apply_gating(tokens_hard, conf, group_ids, tau, mask_id)
    tokens_masked_t = torch.from_numpy(tokens_masked).to(device)
    with torch.no_grad():
        filled = model_completion.fill(tokens_masked_t)
        logits = model_task(filled)
    filled_np = filled.cpu().numpy()
    mask = tokens_masked == mask_id
    return compute_all_metrics(logits, torch.from_numpy(labels).to(device), filled_np, tokens_true, tokens_hard, mask, m)


def jpeg_quality_search(img: Image.Image, payload_bits: int) -> Tuple[bytes, int]:
    """Binary search JPEG quality to fit payload bits."""
    low, high = 1, 95
    best = None
    best_q = 95
    while low <= high:
        q = (low + high) // 2
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=q)
        data = buf.getvalue()
        if len(data) * 8 <= payload_bits:
            best = data
            best_q = q
            low = q + 1
        else:
            high = q - 1
    if best is None:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=1)
        best = buf.getvalue()
        best_q = 1
    return best, best_q


def jpeg_digital_eval(
    images: torch.Tensor,
    labels: np.ndarray,
    tokenizer,
    model_task: torch.nn.Module,
    ldpc: LDPCCode,
    channel_name: str,
    snr_db: float,
    channel_params: Dict,
    payload_bits: int,
    base_rate: float,
    m: int,
    K: int,
    device: torch.device,
) -> Dict[str, float]:
    """JPEG digital baseline eval for a batch."""
    tokens_all = []
    with torch.no_grad():
        tokens_true = tokenizer.encode(images.to(device)).cpu().numpy()
    for img_t in images:
        img = transforms_to_pil(img_t)
        data, _ = jpeg_quality_search(img, payload_bits)
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        if len(bits) > payload_bits:
            bits = bits[:payload_bits]
        if len(bits) < payload_bits:
            bits = np.concatenate([bits, np.zeros(payload_bits - len(bits), dtype=np.uint8)])
        llr = transmit_bits(bits, base_rate, ldpc, channel_name, snr_db, channel_params)
        if llr.size < len(bits):
            llr = np.pad(llr, (0, len(bits) - llr.size))
        hard = (llr < 0).astype(np.uint8)
        byte_len = len(data)
        hard_bits = hard[: byte_len * 8]
        data_hat = np.packbits(hard_bits).tobytes()
        try:
            img_hat = Image.open(BytesIO(data_hat)).convert("RGB")
        except Exception:
            img_hat = Image.fromarray(np.zeros_like(np.array(img)))
        img_tensor = pil_to_tensor(img_hat, images.shape[-1]).unsqueeze(0).to(device)
        tok = tokenizer.encode(img_tensor).cpu().numpy()[0]
        tokens_all.append(tok)
    tokens = np.stack(tokens_all, axis=0)
    tokens_t = torch.from_numpy(tokens).to(device)
    with torch.no_grad():
        logits = model_task(tokens_t)
    return compute_all_metrics(logits, torch.from_numpy(labels).to(device), tokens, tokens_true, tokens, np.zeros_like(tokens, dtype=bool), m)


def transforms_to_pil(x: torch.Tensor) -> Image.Image:
    """Convert tensor [C,H,W] in [0,1] to PIL."""
    x = x.detach().cpu().clamp(0, 1)
    arr = (x.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(img: Image.Image, img_size: int) -> torch.Tensor:
    """Convert PIL to tensor [C,H,W] in [0,1] with resize."""
    img = img.resize((img_size, img_size))
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return torch.from_numpy(arr.transpose(2, 0, 1))


def deepjscc_eval(
    images: torch.Tensor,
    labels: np.ndarray,
    tokenizer,
    model_task: torch.nn.Module,
    snr_db: float,
    jscc_model: SimpleDeepJSCC,
    device: torch.device,
    m: int,
) -> Dict[str, float]:
    """DeepJSCC baseline eval for a batch."""
    jscc = jscc_model
    noise_std = 10 ** (-snr_db / 20.0)
    with torch.no_grad():
        tokens_true = tokenizer.encode(images.to(device)).cpu().numpy()
        x_hat = jscc(images.to(device), noise_std=noise_std)
    tokens = tokenizer.encode(x_hat).cpu().numpy()
    tokens_t = torch.from_numpy(tokens).to(device)
    with torch.no_grad():
        logits = model_task(tokens_t)
    return compute_all_metrics(logits, torch.from_numpy(labels).to(device), tokens, tokens_true, tokens, np.zeros_like(tokens, dtype=bool), m)
