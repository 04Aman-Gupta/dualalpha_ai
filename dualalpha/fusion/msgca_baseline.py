"""MSGCA-style Gated Cross-Attention Multimodal Fusion Baseline (Experiment E8b).

Inspired by Zong et al. (2024, arXiv:2406.06594): uses modality self/cross
gating to stabilize noisy conflicts without evidential abstention or decay.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class MSGCABaseline(nn.Module):
    def __init__(self, n_mod: int, feat_dim: int, d_model: int = 16):
        super().__init__()
        self.proj = nn.Linear(feat_dim, d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=2, batch_first=True, dropout=0.1)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.head = nn.Linear(d_model, 3)

    def forward(self, mod_feats: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj(mod_feats))                   # [B, M, D]
        attn_out, _ = self.attn(h, h, h)                   # cross-modal interaction
        g = torch.sigmoid(self.gate(torch.cat([h, attn_out], dim=-1)))
        fused = (g * attn_out + (1.0 - g) * h).mean(dim=1)
        return self.head(fused)


def train_and_predict_msgca(
    mod_feats_tr: np.ndarray, y_cls_tr: np.ndarray,
    mod_feats_all: np.ndarray, seed: int = 42, epochs: int = 24,
) -> Dict[str, np.ndarray]:
    torch.manual_seed(seed)
    mf_tr = mod_feats_tr.astype(np.float32)
    mf_all = mod_feats_all.astype(np.float32)
    model = MSGCABaseline(mf_tr.shape[1], mf_tr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    loader = DataLoader(TensorDataset(torch.tensor(mf_tr), torch.tensor(y_cls_tr.astype(np.int64))), batch_size=256, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(torch.tensor(mf_all)), dim=-1).numpy()
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1) / np.log(3.0)
    return {"probs": probs, "u_proxy": ent}
