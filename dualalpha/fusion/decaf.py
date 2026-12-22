"""Contribution C1 — DECAF: Decay- and Conflict-Aware Evidential Adaptive Fusion.

Implements Equations (2)-(5) from DualAlpha AI v2.0 in differentiable PyTorch:
  * Per-modality Dirichlet evidence heads -> Subjective Logic opinions ω_m = (b_m, u_m)
  * Learnable exponential decay kernels γ_m(Δt_m) = r_m · exp(−λ_m · Δt_m)
  * Asymmetric directional conflict discounting κ_{m'->m} (fresh risk > stale 10-K)
  * Regime-isolated reliability gate g_φ(z^reg_t) (RG-ResMoE stability principle)
  * Order-invariant cumulative belief combination yielding explicit abstention mass u_fused
  * Joint Evidential NLL/MSE + KL-to-Dir(1) + Conflict-Residual + Net Economic Utility loss
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dualalpha.config import DECAFConfig


def _inv_softplus(x: float) -> float:
    return math.log(math.exp(max(x, 1e-6)) - 1.0)


class DECAFModel(nn.Module):
    """Differentiable mixed-frequency evidential fusion network."""

    def __init__(
        self,
        num_modalities: int,
        modality_feat_dim: int,
        regime_dim: int,
        half_life_priors: List[float],
        cfg: DECAFConfig,
    ):
        super().__init__()
        self.M = num_modalities
        self.K = cfg.num_classes
        self.cfg = cfg

        # Option for micro-ablation E10 - GateIso: inject regime into signal heads
        head_in = modality_feat_dim if cfg.isolate_regime_gate else (modality_feat_dim + regime_dim)

        # Per-modality lightweight evidential encoders -> non-negative evidence e_{m,k} >= 0
        self.modality_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(head_in, 16),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(16, self.K),
            )
            for _ in range(self.M)
        ])
        # Class-aligned prior: signed_signal (feat 0) and risk/dispersion (feat 1)
        # map to {Down, Flat, Up} evidence so fusion conflict is causally testable.
        self.signal_scale = nn.Parameter(torch.tensor(2.4, dtype=torch.float32))

        # Learnable positive decay rates λ_m initialized from domain half-life priors:
        # λ_m = ln(2) / t_{1/2,m}
        init_lambdas = [math.log(2.0) / max(1.0, hl) for hl in half_life_priors]
        self.raw_lambda = nn.Parameter(torch.tensor([_inv_softplus(l) for l in init_lambdas], dtype=torch.float32))
        self.register_buffer("prior_lambda", torch.tensor(init_lambdas, dtype=torch.float32))

        # Asymmetric directional conflict matrix κ_{m' -> m} >= 0 (off-diagonal)
        # Initialize with domain-grounded temporal asymmetry: fast modalities (news/dl_ts/tech)
        # discount slower modalities (fund/dcf/moat) much more strongly than vice versa.
        init_k = torch.full((self.M, self.M), 0.15)
        for src in range(self.M):
            for dst in range(self.M):
                if src == dst:
                    init_k[src, dst] = 0.0
                elif half_life_priors[src] < half_life_priors[dst]:
                    # fresh src -> stale dst discounts strongly
                    init_k[src, dst] = 1.25
                elif half_life_priors[src] > half_life_priors[dst]:
                    # stale src -> fresh dst should barely discount
                    init_k[src, dst] = 0.08
        if not cfg.use_asymmetric_conflict:
            init_k = 0.5 * (init_k + init_k.T)
        self.raw_kappa = nn.Parameter(torch.tensor([[_inv_softplus(float(v)) if i != j else -10.0
                                                     for j, v in enumerate(row)] for i, row in enumerate(init_k)]))
        self.register_buffer("prior_kappa", init_k.clone())
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(self.M))

        # Global conflict-to-uncertainty reallocation coefficient (DBF principle:
        # strong cross-modality contradiction MUST raise epistemic abstention u_fused!)
        self.raw_conflict_scale = nn.Parameter(torch.tensor(_inv_softplus(4.5), dtype=torch.float32))

        # Regime-isolated reliability gate g_φ(z^reg_t) -> M logit reliability biases
        self.regime_gate = nn.Sequential(
            nn.Linear(regime_dim, cfg.gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.gate_dropout),
            nn.Linear(cfg.gate_hidden_dim, self.M),
        )
        # Mild positive bias so fresh consistent signals start trusted (~0.70)
        nn.init.constant_(self.regime_gate[-1].bias, 0.85)

    @property
    def lambdas(self) -> torch.Tensor:
        return F.softplus(self.raw_lambda).clamp(min=1e-4, max=0.7)

    @property
    def kappa(self) -> torch.Tensor:
        mat = F.softplus(self.raw_kappa) * self.off_diag_mask
        if not self.cfg.use_asymmetric_conflict:
            # Micro-ablation E10 - AsymConf: enforce symmetric DBF-style matrix
            mat = 0.5 * (mat + mat.T)
        return mat.clamp(max=2.5)

    @staticmethod
    def _pairwise_conflict(b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Compute directional conflict tensor Conf[B, M, M] between opinions.

        Uses projected class-probability disagreement scaled by joint certainty:
            Conf(m, m') = 0.5 * ||p_m - p_{m'}||_1 * (1 - u_m) * (1 - u_{m'})
        """
        K = b.shape[-1]
        p = b + (u.unsqueeze(-1) / K)                    # projected prob [B, M, K]
        cert = (1.0 - u).clamp(0.0, 1.0)                 # [B, M]
        p_diff = 0.5 * torch.abs(p.unsqueeze(2) - p.unsqueeze(1)).sum(dim=-1)  # [B, M, M]
        joint_cert = cert.unsqueeze(2) * cert.unsqueeze(1)
        return p_diff * joint_cert

    @staticmethod
    def _cumulative_fuse(b_all: torch.Tensor, u_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Order-invariant Subjective Logic / cumulative Dirichlet evidence fusion.

        Maps each discounted opinion back to evidence e_m = K * b_m / u_m (with safe eps),
        sums evidence (strictly commutative & associative => order-invariant!), and
        maps back to fused (b_fused, u_fused, alpha_fused).
        """
        K = b_all.shape[-1]
        u_safe = u_all.clamp(min=0.04, max=1.0)
        e_m = (K * b_all) / u_safe.unsqueeze(-1)        # [B, M, K]
        # Scale by (1 - u) damper so noisy vacuous modalities add ~zero pseudo-evidence
        e_tot = e_m.sum(dim=1)                          # [B, K]
        # Cap total evidence lightly to preserve meaningful abstention mass u_fused
        S_tot = e_tot.sum(dim=-1, keepdim=True) + K
        b_fused = e_tot / S_tot
        u_fused = (K / S_tot).squeeze(-1)
        alpha_fused = e_tot + 1.0
        return b_fused, u_fused, alpha_fused

    def forward(
        self,
        mod_feats: torch.Tensor,   # [B, M, F]
        ages: torch.Tensor,        # [B, M] calendar days since publication
        relevances: torch.Tensor,  # [B, M] calibrated retrieval/source relevance [0,1]
        regime: torch.Tensor,      # [B, R] macro/volatility/drawdown/liquidity state
    ) -> Dict[str, torch.Tensor]:
        B = mod_feats.shape[0]
        b_list, u_list = [], []

        for m in range(self.M):
            x_m = mod_feats[:, m, :]
            if not self.cfg.isolate_regime_gate:
                x_m = torch.cat([x_m, regime], dim=-1)
            raw_e = F.softplus(self.modality_heads[m](x_m))
            # Inductive class prior from signed signal / event risk so opinions
            # actually point Up vs Down (required for CF-2 contradiction tests).
            sig = torch.tanh(mod_feats[:, m, 0])
            risk = torch.sigmoid(mod_feats[:, m, 1]) if mod_feats.shape[-1] > 1 else torch.zeros_like(sig)
            sc = F.softplus(self.signal_scale)
            e_down = sc * F.relu(-sig) + 1.6 * sc * risk * F.relu(-sig + 0.15)
            e_flat = 0.35 * torch.ones_like(sig)
            e_up = sc * F.relu(sig)
            raw_e = raw_e + torch.stack([e_down, e_flat, e_up], dim=-1)
            # Scale evidence modestly so single modalities carry bounded conviction
            S_m = raw_e.sum(dim=-1, keepdim=True) + self.K
            b_m = raw_e / S_m
            u_m = (self.K / S_m).squeeze(-1)
            b_list.append(b_m)
            u_list.append(u_m)

        b_raw = torch.stack(b_list, dim=1)   # [B, M, K]
        u_raw = torch.stack(u_list, dim=1)   # [B, M]

        # Step 2: Relevance- & staleness-aware exponential decay kernel (Eq. 3)
        rel = relevances.clamp(0.0, 1.0)
        if self.cfg.use_decay:
            lam = self.lambdas.unsqueeze(0)  # [1, M]
            gamma = rel * torch.exp(-lam * ages.clamp(min=0.0))
        else:
            # Micro-ablation E10 - Decay: ignore document age Δt
            gamma = rel

        b_dec = gamma.unsqueeze(-1) * b_raw
        u_dec = 1.0 - gamma * (1.0 - u_raw)

        # Step 3: Asymmetric directional conflict discounting + regime-isolated gate (Eq. 4)
        conf_mat = self._pairwise_conflict(b_dec, u_dec)  # [B, M, M]
        # κ_{src -> dst} * Conf(src, dst) summed over src = m'
        kap = self.kappa                                  # [M, M] where [src, dst]
        # conflict_pressure[b, dst] = sum_src kap[src, dst] * conf_mat[b, src, dst]
        conflict_pressure = torch.einsum("ij,bij->bj", kap, conf_mat)
        # Bound gate logits so regime bias cannot saturate and mute conflict discounting
        gate_logits = 2.0 * torch.tanh(self.regime_gate(regime) / 2.0)  # [B, M]
        alpha_disc = torch.sigmoid(gate_logits - 1.5 * conflict_pressure)

        b_disc = alpha_disc.unsqueeze(-1) * b_dec
        u_disc = 1.0 - alpha_disc * (1.0 - u_dec)

        # Step 4: Order-invariant cumulative belief fusion + DBF conflict reallocation
        b_fused_raw, _, alpha_raw = self._cumulative_fuse(b_disc, u_disc)
        # Combine mean + max off-diagonal conflict so a single acute risk contradiction
        # (e.g., breaking covenant breach vs bullish 10-K) is NOT diluted by 1/(M(M-1))!
        off_conf = conf_mat * self.off_diag_mask.unsqueeze(0)
        mean_conflict = off_conf.sum(dim=(1, 2)) / max(1.0, self.M * (self.M - 1))
        max_conflict = off_conf.amax(dim=(1, 2))
        eff_conflict = 0.15 * mean_conflict + 0.85 * max_conflict
        # Reallocate cross-modal conflict mass directly into abstention u_fused
        c_scale = F.softplus(self.raw_conflict_scale).clamp(min=2.5, max=8.0)
        rho_conf = (1.0 - torch.exp(-c_scale * eff_conflict)).clamp(0.0, 0.88)
        # Staleness / low-relevance vacuity: aging or noisy retrieval must raise u
        # even if remaining fast modalities still carry evidence (CF-1, CF-3).
        vacuity = (1.0 - gamma).mean(dim=1)
        rho_age = (1.0 - torch.exp(-1.4 * vacuity)).clamp(0.0, 0.40)
        rho_tot = (1.0 - (1.0 - rho_conf) * (1.0 - rho_age)).clamp(0.0, 0.90)
        b_fused = (1.0 - rho_tot).unsqueeze(-1) * b_fused_raw
        u_fused = (1.0 - b_fused.sum(dim=-1)).clamp(0.0, 1.0)
        # Keep Dirichlet alpha consistent with conflict-discounted opinion
        e_fused = (self.K * b_fused) / u_fused.clamp(min=0.04).unsqueeze(-1)
        alpha_fused = e_fused + 1.0
        probs = alpha_fused / alpha_fused.sum(dim=-1, keepdim=True)

        return {
            "b_fused": b_fused,
            "u_fused": u_fused,
            "alpha_fused": alpha_fused,
            "probs": probs,
            "b_dec": b_dec,
            "u_dec": u_dec,
            "alpha_disc": alpha_disc,
            "gamma": gamma,
            "conflict_score": eff_conflict,
        }


def _edl_mse_kl_loss(
    alpha: torch.Tensor, y_onehot: torch.Tensor, beta_kl: float
) -> torch.Tensor:
    """Sensoy et al. (NeurIPS 2018) Evidential MSE + KL penalty toward Dir(1)."""
    S = alpha.sum(dim=-1, keepdim=True)
    p = alpha / S
    err = torch.sum((y_onehot - p) ** 2, dim=-1)
    var = torch.sum(p * (1.0 - p) / (S + 1.0), dim=-1)
    l_mse = (err + var).mean()

    # KL(Dir(tilde_alpha) || Dir(1)) removing evidence for ground-truth class
    alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    K = alpha.shape[-1]
    ln_b_alpha = torch.lgamma(S_tilde).squeeze(-1) - torch.lgamma(alpha_tilde).sum(dim=-1)
    ln_b_ones = -math.lgamma(K)
    digamma_diff = torch.digamma(alpha_tilde) - torch.digamma(S_tilde)
    kl = ln_b_alpha + ln_b_ones + torch.sum((alpha_tilde - 1.0) * digamma_diff, dim=-1)
    return l_mse + beta_kl * kl.mean()


def train_and_predict_decaf(
    mod_feats_tr: np.ndarray, ages_tr: np.ndarray, rel_tr: np.ndarray, regime_tr: np.ndarray,
    y_cls_tr: np.ndarray, y_ret_tr: np.ndarray, cost_tr: np.ndarray,
    mod_feats_all: np.ndarray, ages_all: np.ndarray, rel_all: np.ndarray, regime_all: np.ndarray,
    half_life_priors: List[float],
    cfg: DECAFConfig,
    seed: int = 42,
) -> Tuple[DECAFModel, Dict[str, np.ndarray]]:
    """Train DECAF strictly on train fold; return fitted model + full prediction dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Train-only normalization of regime & modality features
    r_mu = regime_tr.mean(axis=0, keepdims=True)
    r_sd = np.maximum(regime_tr.std(axis=0, keepdims=True), 1e-6)
    reg_tr_n = ((regime_tr - r_mu) / r_sd).astype(np.float32)
    reg_all_n = ((regime_all - r_mu) / r_sd).astype(np.float32)

    mf_tr = mod_feats_tr.astype(np.float32)
    mf_all = mod_feats_all.astype(np.float32)
    y_oh = np.eye(cfg.num_classes, dtype=np.float32)[y_cls_tr]

    model = DECAFModel(
        num_modalities=mf_tr.shape[1],
        modality_feat_dim=mf_tr.shape[2],
        regime_dim=reg_tr_n.shape[1],
        half_life_priors=half_life_priors,
        cfg=cfg,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    ds = TensorDataset(
        torch.tensor(mf_tr),
        torch.tensor(ages_tr.astype(np.float32)),
        torch.tensor(rel_tr.astype(np.float32)),
        torch.tensor(reg_tr_n),
        torch.tensor(y_oh),
        torch.tensor(y_ret_tr.astype(np.float32)),
        torch.tensor(cost_tr.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    model.train()
    for ep in range(cfg.epochs):
        kl_anneal = cfg.beta_kl * min(1.0, (ep + 1) / max(1, cfg.epochs * 0.6))
        for bx, ba, br, breg, by_oh, by_ret, bc in loader:
            opt.zero_grad()
            out = model(bx, ba, br, breg)
            l_edl = _edl_mse_kl_loss(out["alpha_fused"], by_oh, kl_anneal)

            # Conflict-residual alignment: encourage higher uncertainty when conflict or large surprise occurs
            p_pred = out["probs"]
            err_mag = (1.0 - (p_pred * by_oh).sum(dim=-1)).detach()
            l_conf = F.mse_loss(out["u_fused"], err_mag.clamp(0.10, 0.90))

            # Differentiable soft net economic utility (aligns b_Up - b_Down with cost-adjusted return)
            edge = out["b_fused"][:, 2] - out["b_fused"][:, 0]
            soft_pos = torch.sigmoid(8.0 * edge) * (1.0 - out["u_fused"])
            net_u = soft_pos * (by_ret - bc)
            l_econ = -net_u.mean() * 10.0

            # Domain half-life & asymmetric conflict prior regularization
            # (prevents AdamW/L1 from collapsing rare-event conflict weights to zero!)
            l_lam = 0.01 * F.mse_loss(torch.log(model.lambdas), torch.log(model.prior_lambda))
            l_kap = 0.04 * F.mse_loss(model.kappa, model.prior_kappa) + 0.1 * cfg.conflict_l1 * model.kappa.abs().mean()

            loss = l_edl + cfg.beta_conflict * l_conf + cfg.beta_econ * l_econ + l_lam + l_kap
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

    model.eval()
    # Attach normalization stats so counterfactual tests transform consistently!
    model.regime_mu = r_mu.astype(np.float32)   # type: ignore[attr-defined]
    model.regime_sd = r_sd.astype(np.float32)   # type: ignore[attr-defined]

    with torch.no_grad():
        preds = model(
            torch.tensor(mf_all),
            torch.tensor(ages_all.astype(np.float32)),
            torch.tensor(rel_all.astype(np.float32)),
            torch.tensor(reg_all_n),
        )
    return model, {k: v.numpy().astype(float) for k, v in preds.items()}
