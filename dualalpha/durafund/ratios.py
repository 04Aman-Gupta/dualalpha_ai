"""Deterministic financial ratio calculator & Fundamental Quality Score.

All arithmetic executes in verified Python code (never delegated to LLM text).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def compute_quality_score(row: pd.Series) -> Dict[str, float]:
    """Compute standardized sub-scores and overall Fundamental Quality in [-1, 1]."""
    g = float(row.get("revenue_growth", 0.0))
    pg = float(row.get("profit_growth", g))
    opm = float(row.get("operating_margin", 0.0))
    nm = float(row.get("net_margin", 0.0))
    roce = float(row.get("roce", 0.0))
    roe = float(row.get("roe", 0.0))
    de = float(row.get("debt_to_equity", 1.0))
    cr = float(row.get("current_ratio", 1.0))
    fcf_c = float(row.get("fcf_conversion", 0.5))

    # Bounded economic normalizations -> [0, 1]
    growth_sc = float(np.clip((0.5 * g + 0.5 * pg + 0.05) / 0.28, 0.0, 1.0))
    margin_sc = float(np.clip((0.6 * opm + 0.4 * nm) / 0.30, 0.0, 1.0))
    return_sc = float(np.clip((0.65 * roce + 0.35 * roe) / 0.30, 0.0, 1.0))
    balance_sc = float(np.clip(0.55 * (1.0 - np.clip(de / 2.2, 0.0, 1.0)) + 0.45 * np.clip((cr - 0.8) / 2.2, 0.0, 1.0), 0.0, 1.0))
    cash_sc = float(np.clip(fcf_c / 1.1, 0.0, 1.0))

    raw_01 = 0.22 * growth_sc + 0.20 * margin_sc + 0.26 * return_sc + 0.18 * balance_sc + 0.14 * cash_sc
    signed = float(np.clip((raw_01 - 0.5) * 2.0, -1.0, 1.0))

    return {
        "growth_score": round(growth_sc, 4),
        "margin_score": round(margin_sc, 4),
        "return_score": round(return_sc, 4),
        "balance_score": round(balance_sc, 4),
        "cash_score": round(cash_sc, 4),
        "quality_01": round(raw_01, 4),
        "quality_signed": round(signed, 4),
    }
