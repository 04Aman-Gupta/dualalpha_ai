"""Forecasting, Calibration, Risk-Coverage (AURC) & Portfolio Metrics."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score


def brier_multiclass(probs: np.ndarray, y_cls: np.ndarray, num_classes: int = 3) -> float:
    y_oh = np.eye(num_classes)[y_cls]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=-1)))


def expected_calibration_error(probs: np.ndarray, y_cls: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    acc = (pred == y_cls).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_cls)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += (np.sum(m) / max(1, n)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def aurc_score(uncertainty: np.ndarray, probs: np.ndarray, y_cls: np.ndarray) -> float:
    """Area Under Risk–Coverage curve (lower = better selective abstention!)."""
    pred = np.argmax(probs, axis=-1)
    err = (pred != y_cls).astype(float)
    order = np.argsort(uncertainty)  # most certain first
    err_sorted = err[order]
    cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1)
    return float(np.mean(cum_risk))


def deflated_sharpe_ratio(sr: float, n_obs: int, n_trials: int = 12) -> float:
    """Approximate Bailey & López de Prado Deflated Sharpe Ratio probability."""
    if n_obs <= 10:
        return 0.5
    euler = 0.5772156649
    sr_std = math.sqrt(1.0 / max(1, n_obs - 1))
    # Expected max SR under null across n_trials
    z1 = stats.norm.ppf(1.0 - 1.0 / max(2, n_trials))
    z2 = stats.norm.ppf(1.0 - 1.0 / (max(2, n_trials) * math.e))
    sr0 = sr_std * ((1.0 - euler) * z1 + euler * z2)
    z = (sr - sr0) / max(1e-6, sr_std)
    return float(stats.norm.cdf(z))


def classification_summary(probs: np.ndarray, y_cls: np.ndarray, uncertainty: np.ndarray) -> Dict[str, float]:
    pred = np.argmax(probs, axis=-1)
    return {
        "accuracy": round(float(np.mean(pred == y_cls)), 4),
        "macro_f1": round(float(f1_score(y_cls, pred, average="macro", zero_division=0)), 4),
        "brier": round(brier_multiclass(probs, y_cls), 4),
        "ece": round(expected_calibration_error(probs, y_cls), 4),
        "aurc": round(aurc_score(uncertainty, probs, y_cls), 4),
    }


def portfolio_summary(
    daily_net_rets: np.ndarray,
    daily_gross_rets: np.ndarray,
    daily_turnover: np.ndarray,
    daily_exposure: np.ndarray,
    periods_per_year: float = 252.0,
    n_trials: int = 14,
) -> Dict[str, float]:
    """Compute realistic risk-adjusted net portfolio metrics."""
    r = np.asarray(daily_net_rets, dtype=float)
    rg = np.asarray(daily_gross_rets, dtype=float)
    n = len(r)
    if n == 0:
        return {}

    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = (eq - peak) / np.maximum(peak, 1e-9)
    max_dd = float(np.min(dd))

    ann_ret = float((eq[-1] ** (periods_per_year / max(1, n))) - 1.0)
    ann_gross = float((np.prod(1.0 + rg) ** (periods_per_year / max(1, n))) - 1.0)
    vol = float(np.std(r) * np.sqrt(periods_per_year))
    sharpe = float((np.mean(r) / max(np.std(r), 1e-9)) * np.sqrt(periods_per_year))
    sharpe_gross = float((np.mean(rg) / max(np.std(rg), 1e-9)) * np.sqrt(periods_per_year))

    neg = r[r < 0.0]
    downside_std = float(np.std(neg) * np.sqrt(periods_per_year)) if len(neg) > 1 else 1e-6
    sortino = float((np.mean(r) * periods_per_year) / max(downside_std, 1e-6))
    calmar = float(ann_ret / max(abs(max_dd), 1e-4))

    active = np.abs(daily_exposure) > 1e-4
    wins = float(np.sum(r[active] > 0.0))
    win_rate = float(wins / max(1, np.sum(active)))
    gain_sum = float(np.sum(r[r > 0.0]))
    loss_sum = float(abs(np.sum(r[r < 0.0])))
    profit_factor = float(gain_sum / max(loss_sum, 1e-6))

    avg_to = float(np.mean(daily_turnover))
    cost_drag_bps = float((ann_gross - ann_ret) * 10_000.0)
    dsr = deflated_sharpe_ratio(sharpe / np.sqrt(periods_per_year), n, n_trials=n_trials)

    return {
        "net_ann_ret_pct": round(ann_ret * 100.0, 2),
        "gross_ann_ret_pct": round(ann_gross * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "net_sharpe": round(sharpe, 3),
        "gross_sharpe": round(sharpe_gross, 3),
        "dsr_prob": round(dsr, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "win_rate_pct": round(win_rate * 100.0, 1),
        "profit_factor": round(min(profit_factor, 9.99), 2),
        "avg_daily_turnover_pct": round(avg_to * 100.0, 2),
        "cost_drag_bps_yr": round(cost_drag_bps, 1),
        "coverage_pct": round(float(np.mean(active)) * 100.0, 1),
    }


def diebold_mariano(
    loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1
) -> Dict[str, float]:
    """Diebold–Mariano test that model A has lower predictive loss than B.

    Returns DM statistic and two-sided p-value. Positive DM => A has *higher* loss.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 20:
        return {"dm_stat": 0.0, "p_value": 1.0}
    d_bar = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=1))
    h = max(1, int(h))
    gamma = 0.0
    for k in range(1, h):
        cov = float(np.mean((d[k:] - d_bar) * (d[:-k] - d_bar)))
        gamma += 2.0 * (1.0 - k / h) * cov
    var_d = max(gamma0 + gamma, 1e-12) / n
    dm = d_bar / math.sqrt(var_d)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(dm))))
    return {"dm_stat": round(float(dm), 4), "p_value": round(p, 4)}


def block_bootstrap_sharpe_ci(
    daily_rets: np.ndarray, block_len: int = 10, n_boot: int = 400, seed: int = 42
) -> Dict[str, float]:
    """Stationary block-bootstrap 95% confidence interval for annualized Sharpe."""
    rng = np.random.default_rng(seed)
    r = np.asarray(daily_rets, dtype=float)
    n = len(r)
    if n < block_len * 2:
        return {"ci_low": 0.0, "ci_high": 0.0}
    srs = np.zeros(n_boot)
    n_blocks = int(np.ceil(n / block_len))
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        samp = r[idx]
        srs[b] = (np.mean(samp) / max(np.std(samp), 1e-9)) * np.sqrt(252.0)
    return {
        "ci_low": round(float(np.percentile(srs, 2.5)), 3),
        "ci_high": round(float(np.percentile(srs, 97.5)), 3),
    }
