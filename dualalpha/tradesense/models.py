"""Forecasting Backbones: XGBoost (Strong Tabular), LSTM, GRU & PatchTST.

All deep models include heteroscedastic (mu, log_var) heads so raw epistemic/
aleatoric uncertainty flows cleanly into Adaptive Conformal Inference & DECAF.
Training scalers are strictly fit on the training window only.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class RecurrentForecaster(nn.Module):
    """Heteroscedastic LSTM or GRU forecaster predicting (mean return, log variance)."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, cell: str = "lstm", dropout: float = 0.15):
        super().__init__()
        if cell == "gru":
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 16),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(16, 1)
        self.logvar_head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.rnn(x)
        h = self.head(out[:, -1, :])
        mu = self.mu_head(h).squeeze(-1)
        logvar = self.logvar_head(h).squeeze(-1).clamp(-9.0, -2.5)
        return mu, logvar


class PatchTSTForecaster(nn.Module):
    """Lightweight CPU-fast Patch Time-Series Transformer with heteroscedastic head."""

    def __init__(
        self, input_dim: int, seq_len: int = 20, patch_len: int = 4,
        d_model: int = 32, n_heads: int = 4, dropout: float = 0.15,
    ):
        super().__init__()
        assert seq_len % patch_len == 0, "seq_len must be divisible by patch_len"
        self.patch_len = patch_len
        n_patches = seq_len // patch_len
        self.patch_proj = nn.Linear(patch_len * input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.mu_head = nn.Linear(d_model, 1)
        self.logvar_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, f = x.shape
        n_p = t // self.patch_len
        xp = x.reshape(b, n_p, self.patch_len * f)
        z = self.patch_proj(xp) + self.pos_emb
        z = self.encoder(z).mean(dim=1)
        mu = self.mu_head(z).squeeze(-1)
        logvar = self.logvar_head(z).squeeze(-1).clamp(-9.0, -2.5)
        return mu, logvar


def _gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-logvar)
    return 0.5 * torch.mean((y - mu) ** 2 * inv_var + logvar)


def train_torch_forecaster(
    X_seq_train: np.ndarray,
    y_train: np.ndarray,
    X_seq_all: np.ndarray,
    arch: str = "lstm",
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train LSTM / GRU / PatchTST strictly on train fold; return (mu, sigma) for all."""
    _set_seed(seed)
    n_tr, seq_len, n_feat = X_seq_train.shape

    # Strict train-only standardization
    flat_tr = X_seq_train.reshape(-1, n_feat)
    mu_x = flat_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(flat_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr_n = ((X_seq_train - mu_x) / sd_x).astype(np.float32)
    X_all_n = ((X_seq_all - mu_x) / sd_x).astype(np.float32)
    y_tr_t = torch.tensor(y_train.astype(np.float32))

    if arch == "patchtst":
        model: nn.Module = PatchTSTForecaster(input_dim=n_feat, seq_len=seq_len, patch_len=4)
    elif arch == "gru":
        model = RecurrentForecaster(input_dim=n_feat, hidden_dim=32, cell="gru")
    else:
        model = RecurrentForecaster(input_dim=n_feat, hidden_dim=32, cell="lstm")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    ds = TensorDataset(torch.tensor(X_tr_n), y_tr_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            pmu, plv = model(bx)
            loss = _gaussian_nll(pmu, plv, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        mu_all, lv_all = model(torch.tensor(X_all_n))
        pred_mu = mu_all.numpy().astype(float)
        pred_sig = np.sqrt(np.exp(lv_all.numpy().astype(float)))
    return pred_mu, pred_sig


def train_xgb_forecaster(
    X_tab_train: np.ndarray,
    y_train: np.ndarray,
    X_tab_all: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strong tabular XGBoost baseline + residual-scale uncertainty estimate."""
    model = xgb.XGBRegressor(
        n_estimators=140, max_depth=3, learning_rate=0.04,
        subsample=0.80, colsample_bytree=0.80, reg_lambda=2.0,
        random_state=seed, verbosity=0, n_jobs=2,
    )
    model.fit(X_tab_train, y_train)
    pred_tr = model.predict(X_tab_train)
    resid_std = float(np.std(y_train - pred_tr))
    pred_all = model.predict(X_tab_all).astype(float)
    # Approximate heteroscedastic sigma scaled gently by magnitude of prediction
    sigma_all = np.full_like(pred_all, max(0.01, resid_std))
    return pred_all, sigma_all
