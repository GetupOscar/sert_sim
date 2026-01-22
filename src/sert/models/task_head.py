"""Token-based classification head."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TaskHeadConfig:
    vocab_size: int
    num_classes: int
    d_model: int
    nhead: int
    num_layers: int
    dropout: float
    max_len: int


class TokenClassifier(nn.Module):
    """Transformer encoder with CLS for token classification."""

    def __init__(self, cfg: TaskHeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_len + 1, cfg.d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)
        self.head = nn.Linear(cfg.d_model, cfg.num_classes)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forward tokens [B, L] to logits [B, C]."""
        B, L = tokens.shape
        x = self.token_emb(tokens)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_emb[:, : L + 1, :]
        x = self.encoder(x)
        logits = self.head(x[:, 0])
        return logits

