"""Original DualAlpha AI v1.0 baseline — Softmax ECAF (Experiment E8a).

Implements the exact v1.0 equation:
    w_t = Softmax(g_θ(X_t)),   S_t = Σ_i w_{i,t} · z_{i,t}
Note the structural flaw: forces Σw_i = 1 with ZERO explicit abstention mass.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class SoftmaxECAF(nn.Module):
    def __init__(self, n_mod: int, feat_per_mod: int, regime_dim: int):
        super().__init__()
        self.M = n_mod
        total_in = n_mod * feat_per_mod + n_mod * 2 + regime_dim  # circular concatenation!
        self.gate = nn.Sequential(
            nn.Linear(total_in, 24),
            nn.ReLU(),
            nn.Linear(24, n_mod),
        )
        self.cls_head = nn.Linear(1, 3)

    def forward(self, x_flat: torch.Tensor, z_signals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = F.softmax(self.gate(x_flat), dim=-1)    # forced Σw_i = 1!
        s = (w * z_signals).sum(dim=-1, keepdim=True)
        logits = self.cls_head(s)
        return logits, w


def train_and_predict_softmax_ecaf(
    mod_feats_tr: np.ndarray, ages_tr: np.ndarray, rel_tr: np.ndarray, regime_tr: np.ndarray,
    z_tr: np.ndarray, y_cls_tr: np.ndarray,
    mod_feats_all: np.ndarray, ages_all: np.ndarray, rel_all: np.ndarray, regime_all: np.ndarray,
    z_all: np.ndarray, seed: int = 42, epochs: int = 24,
) -> Dict[str, np.ndarray]:
    torch.manual_seed(seed)
    n_tr, m, f = mod_feats_tr.shape

    def _pack(mf, ag, rl, rg):
        return np.concatenate([mf.reshape(len(mf), -1), np.log1p(ag), rl, rg], axis=1).astype(np.float32)

    x_tr = _pack(mod_feats_tr, ages_tr, rel_tr, regime_tr)
    x_all = _pack(mod_feats_all, ages_all, rel_all, regime_all)
    mu, sd = x_tr.mean(0, keepdims=True), np.maximum(x_tr.std(0, keepdims=True), 1e-6)
    x_tr_n, x_all_n = (x_tr - mu) / sd, (x_all - mu) / sd

    model = SoftmaxECAF(m, f, regime_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_tr_n), torch.tensor(z_tr.astype(np.float32)), torch.tensor(y_cls_tr.astype(np.int64))),
        batch_size=256, shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for bx, bz, by in loader:
            opt.zero_grad()
            logits, _ = model(bx, bz)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits, w = model(torch.tensor(x_all_n), torch.tensor(z_all.astype(np.float32)))
        probs = F.softmax(logits, dim=-1).numpy()
        weights = w.numpy()
    # Entropy proxy as weak uncertainty (no explicit vacuous abstention mass)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1) / np.log(3.0)
    return {"probs": probs, "weights": weights, "u_proxy": ent}
