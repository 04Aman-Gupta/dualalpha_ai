"""Cost-aware daily portfolio backtester with sector & single-name caps."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from dualalpha.config import CostConfig
from dualalpha.evaluation.metrics import block_bootstrap_sharpe_ci, portfolio_summary


def simulate_portfolio(
    dates: pd.DatetimeIndex,
    tickers: List[str],
    sectors: Dict[str, str],
    target_weights: np.ndarray,   # shape [T, N], non-negative target weights per day
    daily_returns: np.ndarray,    # shape [T, N], realized NEXT-day returns (no look-ahead!)
    vol_matrix: np.ndarray,       # shape [T, N], trailing realized annualized vol
    cost_cfg: CostConfig,
    max_single: float = 0.20,
    max_sector: float = 0.40,
    seed: int = 42,
) -> Tuple[Dict[str, float], pd.Series]:
    """Simulate realistic daily execution net of STT, brokerage, taxes & slippage."""
    T, N = target_weights.shape
    w_prev = np.zeros(N, dtype=float)
    net_rets = np.zeros(T, dtype=float)
    gross_rets = np.zeros(T, dtype=float)
    turnovers = np.zeros(T, dtype=float)
    exposures = np.zeros(T, dtype=float)

    sec_groups: Dict[str, List[int]] = {}
    for i, tk in enumerate(tickers):
        sec_groups.setdefault(sectors[tk], []).append(i)

    for t in range(T):
        w = np.clip(target_weights[t], 0.0, max_single)
        # Enforce hard sector cap
        for _, idxs in sec_groups.items():
            ssum = float(w[idxs].sum())
            if ssum > max_sector:
                w[idxs] *= (max_sector / ssum)
        # Enforce gross leverage <= 1.0
        gtot = float(w.sum())
        if gtot > 1.0:
            w /= gtot

        dw = np.abs(w - w_prev)
        to = float(np.sum(dw))
        one_way = np.array([cost_cfg.one_way_cost(float(vol_matrix[t, i])) for i in range(N)])
        tx_cost = float(np.sum(dw * one_way))

        g_ret = float(np.sum(w * daily_returns[t]))
        n_ret = g_ret - tx_cost

        gross_rets[t] = g_ret
        net_rets[t] = n_ret
        turnovers[t] = to
        exposures[t] = float(w.sum())
        w_prev = w

    summary = portfolio_summary(net_rets, gross_rets, turnovers, exposures)
    ci = block_bootstrap_sharpe_ci(net_rets, seed=seed)
    summary["sharpe_ci95_low"] = ci["ci_low"]
    summary["sharpe_ci95_high"] = ci["ci_high"]
    eq_curve = pd.Series(np.cumprod(1.0 + net_rets), index=dates, name="equity")
    return summary, eq_curve
