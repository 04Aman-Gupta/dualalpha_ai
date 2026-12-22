"""Vectorized causal technical indicator engineering (strictly backward-looking)."""

from __future__ import annotations

import numpy as np
import pandas as pd


TECH_FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_20d", "rsi_14_norm", "macd_norm",
    "ema_ratio_10_30", "bb_zscore", "atr_pct", "vol_20d", "vol_surge",
]


def compute_technical_features(df_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking technical features from OHLCV DataFrame."""
    c = df_ohlcv["close"].astype(float)
    h = df_ohlcv["high"].astype(float)
    l = df_ohlcv["low"].astype(float)
    v = df_ohlcv["volume"].astype(float)

    out = pd.DataFrame(index=df_ohlcv.index)
    log_c = np.log(c.clip(lower=1e-6))
    out["ret_1d"] = log_c.diff(1).fillna(0.0)
    out["ret_5d"] = log_c.diff(5).fillna(0.0)
    out["ret_20d"] = log_c.diff(20).fillna(0.0)

    # RSI(14) normalized to [-1, 1]
    delta = c.diff(1).fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    out["rsi_14"] = rsi
    out["rsi_14_norm"] = (rsi - 50.0) / 50.0

    # MACD normalized by price
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd - signal
    out["macd_norm"] = ((macd - signal) / c.clip(lower=1e-6)).clip(-0.08, 0.08) * 15.0

    # EMA trend ratio
    ema10 = c.ewm(span=10, adjust=False).mean()
    ema30 = c.ewm(span=30, adjust=False).mean()
    out["ema_ratio_10_30"] = ((ema10 / ema30.clip(lower=1e-6)) - 1.0).clip(-0.25, 0.25) * 6.0

    # Bollinger Band z-score (20d, strictly causal from row 0)
    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=2).std().fillna(c.iloc[0] * 0.015 + 1e-6).clip(lower=1e-6)
    out["bb_zscore"] = ((c - sma20) / (2.0 * std20)).clip(-2.5, 2.5)

    # ATR(14) % of price
    prev_c = c.shift(1).fillna(c)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = (atr / c.clip(lower=1e-6)).clip(0.0, 0.15)

    # Realized annualized volatility (20d)
    out["vol_20d"] = (out["ret_1d"].rolling(20, min_periods=2).std().fillna(0.015) * np.sqrt(252.0)).clip(0.05, 1.2)

    # Volume surge ratio (strictly causal)
    vol_ma = v.rolling(20, min_periods=1).mean().clip(lower=1.0)
    out["vol_surge"] = (np.log((v / vol_ma).clip(0.2, 8.0))).clip(-1.5, 2.0)

    # Composite directional technical score in [-1, 1] (mean-reversion + trend balance)
    # Note: Negative bb_zscore / oversold RSI leans bullish only modestly until conditioned by DuraFund!
    tech_sig = -0.35 * out["bb_zscore"] / 2.0 + 0.30 * out["macd_norm"] + 0.25 * out["ema_ratio_10_30"] - 0.10 * out["rsi_14_norm"]
    out["tech_signal"] = np.tanh(tech_sig * 0.9)

    return out
