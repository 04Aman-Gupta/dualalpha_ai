"""Strict Point-in-Time (AS-OF) query utilities and entity anonymizer.

Guarantees no future filing, financial statement, or corporate disclosure can
ever leak into a historical decision timestamp `as_of_date`.
Also provides pluggable CSV / yfinance loading for real-market research.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import pandas as pd


def assert_no_future_leakage(records: List[Dict], as_of_date: pd.Timestamp, date_key: str = "effective_date") -> None:
    """Hard assertion verifying strict point-in-time boundary compliance."""
    cutoff = pd.Timestamp(as_of_date)
    for rec in records:
        eff = pd.Timestamp(rec[date_key])
        if eff > cutoff:
            raise AssertionError(
                f"LOOK-AHEAD LEAKAGE DETECTED: {rec.get('doc_id', '?')} has {date_key}={eff} > as_of={cutoff}"
            )


def get_latest_fundamental_asof(
    fund_df: pd.DataFrame, ticker: str, as_of_date: pd.Timestamp
) -> Optional[pd.Series]:
    """Return the most recent publicly released quarterly statement <= as_of_date."""
    cutoff = pd.Timestamp(as_of_date)
    sub = fund_df[(fund_df["ticker"] == ticker) & (fund_df["effective_date"] <= cutoff)]
    if sub.empty:
        return None
    return sub.sort_values("effective_date").iloc[-1]


def anonymize_text(
    text: str,
    company_name: str,
    ticker: str,
    exec_name: Optional[str] = None,
    placeholder_corp: str = "[CORP_X]",
) -> str:
    """Entity- & date-anonymizer for Memorization Gap (ΔSharpe) leakage audits.

    Masks company names, ticker symbols, executive names, and explicit calendar
    years so pretrained LLMs cannot shortcut historical predictions from memory.
    """
    out = text
    for raw, rep in [
        (company_name, placeholder_corp),
        (ticker, placeholder_corp),
        (ticker.replace("_SIM", ""), placeholder_corp),
    ]:
        if raw:
            out = re.sub(re.escape(raw), rep, out, flags=re.IGNORECASE)
    if exec_name:
        out = re.sub(re.escape(exec_name), "[EXEC_X]", out, flags=re.IGNORECASE)
    # Mask FY2024 / 2024-style year tokens
    out = re.sub(r"\bFY\s?20\d{2}\b", "FY[YEAR_T]", out)
    out = re.sub(r"\b20[12]\d\b", "[YEAR_T]", out)
    return out


def try_load_yfinance_prices(tickers: List[str], start: str = "2020-01-01", end: str = "2026-12-01") -> Optional[pd.DataFrame]:
    """Optional real-data helper for prototyping (requires `pip install yfinance`)."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        return None
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return None
    close = raw["Close"] if "Close" in raw else raw
    return close.dropna(how="all")
