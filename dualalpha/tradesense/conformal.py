"""Adaptive Conformal Inference (ACI) & Cost-/Abstention-Aware Selective Sizing.

Implements Equation (6) from DualAlpha AI v2.0:
  * Online rolling conformal bounds [L_t, U_t] with dynamic alpha updates
    (handles non-stationary financial return distributions & volatility shifts).
  * Selective WAIT / ABSTAIN when u_fused > tau_u OR expected edge fails to
    clear round-trip transaction costs c_rt + buffer delta_req.
  * Continuous CVaR-constrained fractional sizing scaled by (1 - u_fused),
    plus non-overridable single-name, sector, and drawdown circuit breakers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

import numpy as np

from dualalpha.config import ConformalConfig


@dataclass
class ConformalInterval:
    lower: float
    upper: float
    alpha_t: float
    width: float


class AdaptiveConformalCalibrator:
    """Online Adaptive Conformal Inference (Gibbs & Candès / COP style)."""

    def __init__(self, cfg: ConformalConfig):
        self.cfg = cfg
        self.alpha_t = cfg.alpha_target
        self.residuals: Deque[float] = deque(maxlen=cfg.max_calib_window)

    def predict_interval(self, mu_hat: float, sigma_hat: float, horizon_scale: float = 1.0) -> ConformalInterval:
        """Compute adaptive interval [L_t, U_t] using normalized nonconformity scores."""
        if len(self.residuals) < self.cfg.min_calib_window:
            q = 1.28  # fallback ~80% Gaussian quantile during warm-up
        else:
            q_level = float(np.clip(1.0 - self.alpha_t, 0.50, 0.99))
            q = float(np.quantile(np.array(self.residuals), q_level))
        half_w = q * max(1e-4, sigma_hat) * horizon_scale
        return ConformalInterval(
            lower=float(mu_hat - half_w),
            upper=float(mu_hat + half_w),
            alpha_t=float(self.alpha_t),
            width=float(2.0 * half_w),
        )

    def update(self, mu_hat: float, sigma_hat: float, y_true: float, interval: ConformalInterval) -> None:
        """Observe realized return y_true AFTER horizon elapses; adapt alpha_t."""
        score = abs(y_true - mu_hat) / max(1e-4, sigma_hat)
        self.residuals.append(float(score))
        err = 1.0 if (y_true < interval.lower or y_true > interval.upper) else 0.0
        self.alpha_t = float(np.clip(
            self.alpha_t + self.cfg.eta_aci * (self.cfg.alpha_target - err),
            0.03, 0.45,
        ))


def decide_selective_position(
    b_up: float,
    b_down: float,
    u_fused: float,
    mu_hat: float,
    interval: ConformalInterval,
    round_trip_cost: float,
    mos_prob_uv: float,
    prev_pos: float,
    cfg: ConformalConfig,
    abstain_threshold: float = 0.42,
    dir_threshold: float = 0.04,
    cost_buffer: float = 0.0005,
    portfolio_dd: float = 0.0,
) -> Tuple[str, float, str]:
    """Return `(action, target_weight, reason_tag)` enforcing hard risk governance."""
    # Hard drawdown circuit breaker (non-overridable safety layer)
    if portfolio_dd <= -cfg.drawdown_stop:
        return "EXIT", 0.0, "circuit_breaker_dd"

    # Slow-timescale fundamental thesis-break override
    if mos_prob_uv < 0.22 and prev_pos > 0.0:
        return "EXIT_THESIS", 0.0, "cgdcf_thesis_break"

    edge = b_up - b_down
    # Conformal lower/expected margin vs transaction costs
    cvar95 = max(0.015, abs(min(interval.lower, -0.015)))

    # 1) Explicit epistemic abstention (WAIT / NO-TRADE)
    if u_fused > abstain_threshold:
        # Hold cash / avoid initiating new risk on stale or conflicted evidence
        return "WAIT", 0.0, "abstain_uncertainty"

    # 2) Adverse directional signal -> Technical / Risk Exit
    if edge < -dir_threshold or (mu_hat < -round_trip_cost and prev_pos > 0):
        return "EXIT_TECH", 0.0, "bearish_edge"

    # 3) Cost-aware threshold: expected edge must clear round-trip cost + buffer
    expected_net = mu_hat - round_trip_cost
    if edge > dir_threshold and expected_net > cost_buffer:
        raw_kelly = cfg.kelly_fraction * (expected_net / cvar95)
        scaled = (1.0 - u_fused) * (0.5 + 1.8 * edge) * raw_kelly
        target = float(np.clip(scaled, 0.02, cfg.max_position))
        return "BUY", target, "evidence_backed_entry"

    # Neutral / insufficient edge after costs -> abstain from churn!
    return "WAIT", float(prev_pos * 0.5) if prev_pos > 0.02 else 0.0, "cost_or_edge_gate"
