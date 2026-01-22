"""Masked-token completion model."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CompletionConfig:
    vocab_size: int
    d_model: int
    nhead: int
    num_layers: int
    dropout: float
    max_len: int
    mask_id: int


class MaskedTransformer(nn.Module):
    """BERT-style masked-token transformer."""

    def __init__(self, cfg: CompletionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_len, cfg.d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size - 1)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return logits for each position [B, L, K]."""
        x = self.token_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
        x = self.encoder(x)
        logits = self.head(x)
        return logits

    def loss(self, tokens: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute CE loss only on masked positions."""
        logits = self.forward(tokens)
        mask = tokens == self.cfg.mask_id
        if mask.sum() == 0:
            return torch.tensor(0.0, device=tokens.device)
        return F.cross_entropy(logits[mask], target[mask])

    def fill(self, tokens: torch.Tensor) -> torch.Tensor:
        """Fill masked positions with argmax predictions."""
        logits = self.forward(tokens)
        pred = torch.argmax(logits, dim=-1)
        out = tokens.clone()
        mask = tokens == self.cfg.mask_id
        out[mask] = pred[mask]
        return out

