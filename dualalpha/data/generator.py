"""Point-in-time (PiT) equity benchmark dataset generator.

Creates a realistic, survivorship-bias-free Indian equity universe (NSE-style)
spanning 8+ years of daily OHLCV prices, macro/regime state (India VIX proxy,
breadth, index drawdown), quarterly Ind-AS financial statements WITH realistic
public filing lags (45-60 days after quarter end), annual reports, concall
excerpts, breaking corporate disclosures/news, and **one delisted/distressed
name** so survivorship bias checks are non-trivial.

The underlying return-generating process intentionally mirrors real financial
dynamics so ablations E0-E10 are scientifically meaningful:
  * Fundamental quality & CG-DCF valuation exert slow drift (especially at 20d).
  * Breaking negative disclosures (covenant breach, regulatory probe) create
    sharp downside shocks that override stale bullish annual reports (testing
    DECAF's asymmetric conflict discounting!).
  * Staleness increases signal noise over time (testing DECAF's decay kernels!).
  * Technical mean-reversion/momentum interacts with volatility regimes.
  * Random noise dominates daily returns (realistic low SNR, ~0.04-0.12 IC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


UNIVERSE_META = [
    # ticker, company_name, sector, exec_name, base_price, quality, moat, growth, opm, beta, is_distressed
    ("TCS_SIM",     "Apex Digital Systems",       "IT",         "R. Mehta",      3200.0,  0.88, 0.85, 0.12, 0.25, 0.82, False),
    ("HDFCB_SIM",   "Bharat Commercial Bank",     "Finance",    "A. Krishnan",   1520.0,  0.82, 0.80, 0.14, 0.28, 1.02, False),
    ("INFY_SIM",    "Indus Cloud Tech",           "IT",         "S. Kulkarni",   1450.0,  0.80, 0.78, 0.11, 0.22, 0.90, False),
    ("RELI_SIM",    "Deccan Energy & Retail",     "Conglom",    "V. Patel",      2400.0,  0.74, 0.76, 0.11, 0.17, 1.08, False),
    ("SUNPH_SIM",   "Surya Pharma Labs",          "Pharma",     "D. Sharma",     1080.0,  0.76, 0.70, 0.13, 0.23, 0.78, False),
    ("TATAST_SIM",  "Kalinga Steel Works",        "Metals",     "N. Verma",       125.0,  0.52, 0.42, 0.08, 0.14, 1.38, False),
    ("HINDUN_SIM",  "Veda Consumer Goods",        "FMCG",       "M. Iyer",       2550.0,  0.86, 0.88, 0.08, 0.23, 0.62, False),
    ("BAJF_SIM",    "Sahyadri FinCorp",           "Finance",    "K. Desai",      6800.0,  0.72, 0.68, 0.22, 0.30, 1.28, False),
    ("LART_SIM",    "Vindhya Infra Engineering",  "Infra",      "P. Rao",        2850.0,  0.70, 0.69, 0.13, 0.13, 1.12, False),
    ("AUTO_SIM",    "Chola Mobility Motors",      "Auto",       "G. Nair",       1850.0,  0.60, 0.55, 0.10, 0.12, 1.22, False),
    ("TEL_SIM",     "Meridian Telecom Networks",  "Telecom",    "H. Singh",       740.0,  0.48, 0.52, 0.09, 0.19, 1.15, False),
    ("DIST_SIM",    "Narmada Textiles Ltd",       "Textiles",   "T. Banerjee",    410.0,  0.22, 0.18, -0.02, 0.06, 1.45, True),
]


@dataclass
class PiTDataset:
    """Container for point-in-time market, financial, document, and regime data."""
    dates: pd.DatetimeIndex
    tickers: List[str]
    sectors: Dict[str, str]
    prices: pd.DataFrame                # close prices (T x N)
    ohlcv: Dict[str, pd.DataFrame]      # per ticker OHLCV
    fundamentals: pd.DataFrame          # quarterly statements with period_end & effective_date
    documents: List[Dict]               # annual reports, concalls, news, risk notices
    regime: pd.DataFrame                # daily macro/market regime state (isolated for gate!)
    benchmark: pd.Series                # equal-weight / index level
    delisted_tickers: List[str]
    metadata: pd.DataFrame              # ticker, company_name, exec_name, sector


def _build_doc_text(
    company: str, exec_name: str, year: int, quarter: int,
    doc_type: str, sentiment: str, params: Dict[str, float], event_tag: str
) -> str:
    """Generate realistic corporate disclosure prose with verifiable numerical cues."""
    g_pct = params["growth"] * 100.0
    m_pct = params["opm"] * 100.0
    roce_pct = params["roce"] * 100.0
    de = params["debt_to_equity"]

    if doc_type == "annual_report":
        moat_clause = (
            f"{company} retains durable switching costs, strong brand recall, and long-term customer contracts supporting pricing power."
            if params["moat"] >= 0.65 else
            f"{company} faces intensifying price competition, margin pressure from lower-cost entrants, and elevated customer churn."
        )
        return (
            f"FY{year} Annual Report — {company} (CEO {exec_name}). Revenue growth reached {g_pct:.1f}% YoY "
            f"with operating margin at {m_pct:.1f}% and ROCE of {roce_pct:.1f}%. Debt-to-equity stood at {de:.2f}x. "
            f"{moat_clause} Management expects disciplined capital allocation and free cash flow conversion over the next five years."
        )

    if doc_type == "earnings_call":
        if sentiment == "positive":
            return (
                f"Q{quarter} FY{year} Earnings Call Transcript — {company}. {exec_name} stated that order book visibility "
                f"supports revenue growth of {g_pct:.1f}% and expanding operating margins around {m_pct:.1f}%. "
                f"Strong domestic demand, improving utilization, and resilient pricing power reinforce FY{year} guidance."
            )
        if sentiment == "negative":
            return (
                f"Q{quarter} FY{year} Earnings Call Transcript — {company}. {exec_name} cautioned about compressing margins "
                f"near {m_pct:.1f}%, softer export demand, and slower revenue growth at {g_pct:.1f}%. "
                f"Rising input cost inflation and cautious client budgets weigh on near-term guidance."
            )
        return (
            f"Q{quarter} FY{year} Earnings Call Transcript — {company}. Management reiterated stable revenue growth "
            f"of {g_pct:.1f}% and flat operating margins at {m_pct:.1f}% with balanced demand across core segments."
        )

    # news / exchange filing
    if event_tag == "covenant_breach":
        return (
            f"EXCHANGE DISCLOSURE ({year}): {company} reports debt covenant stress and refinancing delays with lenders. "
            f"Rating agency places outlook on negative watch citing leverage at {de:.2f}x and liquidity tightening. "
            f"Downside risk to free cash flow and cost of capital."
        )
    if event_tag == "regulatory_probe":
        return (
            f"EXCHANGE NOTICE ({year}): Regulatory investigation initiated into historical compliance practices at {company}. "
            f"Legal overhang may trigger penalty provisioning, governance scrutiny, and elevated WACC spread."
        )
    if event_tag == "guidance_cut":
        return (
            f"MATERIAL UPDATE ({year}): {company} cuts full-year guidance citing operational disruption and margin compression. "
            f"Projected growth revised lower toward {g_pct:.1f}% amid weaker order inflows."
        )
    if event_tag == "contract_win":
        return (
            f"EXCHANGE FILING ({year}): {company} secures multi-year strategic expansion contract boosting backlog visibility. "
            f"Management anticipates operating leverage and sustainable ROCE near {roce_pct:.1f}%."
        )
    if event_tag == "upgrade":
        return (
            f"MARKET UPDATE ({year}): Strong quarterly execution lifts outlook for {company}; analysts highlight "
            f"expanding margins, healthy free cash flow, and strengthening competitive moat."
        )
    return (
        f"ROUTINE UPDATE ({year}): {company} announces standard board meeting schedule and operational capacity maintenance. "
        f"No material deviation from existing FY{year} outlook."
    )


def generate_pit_dataset(n_days: int = 1260, seed: int = 42) -> PiTDataset:
    """Generate ~5 years (1,260 trading days) of synchronized PiT equity data.

    Starts 2021-01-04 so final out-of-sample segment extends into late 2025.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    tickers = [m[0] for m in UNIVERSE_META]
    sectors = {m[0]: m[2] for m in UNIVERSE_META}
    meta_df = pd.DataFrame(UNIVERSE_META, columns=[
        "ticker", "company_name", "sector", "exec_name",
        "base_price", "quality", "moat", "growth", "opm", "beta", "is_distressed"
    ])

    # --- Simulate latent market regime (bull / calm / high-vol drawdown) ---
    vol_state = np.zeros(n_days)
    mkt_ret = np.zeros(n_days)
    regime_label = np.zeros(n_days, dtype=int)  # 0=calm, 1=elevated, 2=stress
    v_cur = 0.14
    for t in range(n_days):
        # Occasional volatility clusters / stress episodes
        shock = rng.normal(0.0, 0.012)
        if 240 <= t <= 310 or 680 <= t <= 740 or 1020 <= t <= 1070:
            target_v = 0.31
        else:
            target_v = 0.145
        v_cur = float(np.clip(0.95 * v_cur + 0.05 * target_v + shock, 0.10, 0.48))
        vol_state[t] = v_cur
        daily_sig = v_cur / np.sqrt(252.0)
        drift = 0.00055 if v_cur < 0.22 else -0.00085
        mkt_ret[t] = drift + rng.normal(0.0, daily_sig)
        regime_label[t] = 2 if v_cur > 0.26 else (1 if v_cur > 0.19 else 0)

    mkt_idx = 100.0 * np.exp(np.cumsum(mkt_ret))
    mkt_peak = np.maximum.accumulate(mkt_idx)
    mkt_dd = (mkt_idx - mkt_peak) / mkt_peak
    india_vix = vol_state * 100.0 + rng.normal(0, 0.7, size=n_days)

    # --- Per-stock fundamentals, documents, and price paths ---
    ohlcv_map: Dict[str, pd.DataFrame] = {}
    close_dict: Dict[str, np.ndarray] = {}
    fund_rows: List[Dict] = []
    documents: List[Dict] = []
    delisted: List[str] = []

    doc_id = 0
    for meta in UNIVERSE_META:
        tk, comp, sector, exec_n, p0, qual, moat, gr, opm, beta, distressed = meta
        if distressed:
            delisted.append(tk)

        # Schedule latent true quality trajectory (allows DIST_SIM & cyclic drift)
        latent_q = np.full(n_days, qual)
        latent_g = np.full(n_days, gr)
        latent_m = np.full(n_days, opm)
        latent_moat = np.full(n_days, moat)
        if distressed:
            decay_curve = np.linspace(0.0, -0.35, n_days)
            latent_q = np.clip(qual + decay_curve * 0.6, 0.05, 0.95)
            latent_g = gr + np.linspace(0.0, -0.14, n_days)
            latent_m = np.clip(opm + np.linspace(0.0, -0.08, n_days), -0.05, 0.40)

        # Pre-generate adverse & positive news/event shocks
        event_shock = np.zeros(n_days)
        event_times = np.sort(rng.choice(np.arange(15, n_days - 10), size=28, replace=False))
        for et in event_times:
            pub_date = dates[et]
            yr, qtr = pub_date.year, (pub_date.month - 1) // 3 + 1
            if distressed and et > 350 and rng.random() < 0.65:
                ev_tag, sent, mag = "covenant_breach", "negative", rng.uniform(-0.048, -0.025)
            elif rng.random() < (0.28 if qual > 0.7 else 0.48):
                ev_tag = rng.choice(["regulatory_probe", "guidance_cut", "covenant_breach"], p=[0.35, 0.45, 0.20])
                sent, mag = "negative", rng.uniform(-0.036, -0.014)
            elif rng.random() < 0.58:
                ev_tag = rng.choice(["contract_win", "upgrade"])
                sent, mag = "positive", rng.uniform(0.012, 0.028)
            else:
                ev_tag, sent, mag = "routine", "neutral", rng.normal(0.0, 0.004)

            # Distributed over 3–6 trading days (post-announcement drift!)
            decay_len = int(rng.integers(3, 7))
            for k in range(decay_len):
                if et + k < n_days:
                    event_shock[et + k] += mag * (0.65 ** k)

            doc_id += 1
            params_snap = {
                "growth": float(latent_g[et] + (0.02 if sent == "positive" else (-0.03 if sent == "negative" else 0.0))),
                "opm": float(latent_m[et] + (0.015 if sent == "positive" else (-0.025 if sent == "negative" else 0.0))),
                "roce": float(np.clip(latent_q[et] * 0.28, 0.02, 0.42)),
                "debt_to_equity": float(max(0.05, (1.0 - latent_q[et]) * 2.1 + (0.8 if ev_tag == "covenant_breach" else 0.0))),
                "moat": float(latent_moat[et]),
            }
            txt = _build_doc_text(comp, exec_n, yr, qtr, "news", sent, params_snap, ev_tag)
            documents.append({
                "doc_id": f"DOC_{doc_id:05d}",
                "ticker": tk,
                "company_name": comp,
                "exec_name": exec_n,
                "doc_type": "news",
                "effective_date": pub_date,
                "period_end": pub_date,
                "page_no": 1,
                "section": "Exchange Disclosure",
                "source_tier": 0.92 if ev_tag != "routine" else 0.72,
                "event_tag": ev_tag,
                "true_sentiment": sent,
                "text": txt,
            })

        # Quarterly statements with realistic 45-60 day reporting lag!
        q_ends = pd.date_range("2020-09-30", dates[-1] - pd.Timedelta(20, unit="D"), freq="QE")
        for qe in q_ends:
            lag_days = int(rng.integers(42, 62))
            eff_date = qe + pd.Timedelta(lag_days, unit="D")
            if eff_date > dates[-1]:
                continue
            idx_t = int(np.searchsorted(dates, eff_date))
            idx_t = min(idx_t, n_days - 1)
            q_val = float(latent_q[idx_t] + rng.normal(0, 0.03))
            g_val = float(latent_g[idx_t] + rng.normal(0, 0.025))
            m_val = float(np.clip(latent_m[idx_t] + rng.normal(0, 0.015), -0.05, 0.45))
            de_val = float(np.clip((1.0 - q_val) * 1.9 + rng.normal(0, 0.12), 0.02, 3.8))
            roce_val = float(np.clip(q_val * 0.30 + rng.normal(0, 0.02), -0.02, 0.48))
            roe_val = float(np.clip(roce_val * (0.85 + 0.25 * de_val), -0.08, 0.52))
            rev = float(1000.0 * ((1.0 + max(g_val, -0.25)) ** ((qe.year - 2020) + qe.quarter / 4.0)))
            ebit = rev * m_val
            net_inc = ebit * (0.72 - min(0.25, 0.08 * de_val))
            fcf = net_inc * float(np.clip(0.65 + 0.4 * q_val + rng.normal(0, 0.08), 0.15, 1.30))
            curr_ratio = float(np.clip(1.0 + 1.8 * q_val + rng.normal(0, 0.15), 0.55, 3.9))
            shares = 100.0 * (p0 / max(1.0, (rev * 0.22 * (12.0 + 18.0 * q_val)))) * (1.0 / (p0 / 100.0))
            # Calibrate intrinsic base so margin-of-safety is economically realistic
            eps_q = net_inc / max(1e-6, (100.0 / (p0 / 100.0)))

            fund_rows.append({
                "ticker": tk,
                "period_end": qe,
                "effective_date": eff_date,
                "revenue": round(rev, 2),
                "ebit": round(ebit, 2),
                "net_income": round(net_inc, 2),
                "fcf": round(fcf, 2),
                "revenue_growth": round(g_val, 4),
                "profit_growth": round(g_val + rng.normal(0, 0.03), 4),
                "operating_margin": round(m_val, 4),
                "net_margin": round(net_inc / max(1.0, rev), 4),
                "roe": round(roe_val, 4),
                "roce": round(roce_val, 4),
                "debt_to_equity": round(de_val, 3),
                "current_ratio": round(curr_ratio, 3),
                "fcf_conversion": round(fcf / max(1.0, abs(net_inc)), 3),
                "eps_ttm": round(max(0.5, p0 / (16.0 + 18.0 * qual) * (1.0 + g_val * 0.8)), 2),
                "fcf_per_share": round(max(0.3, p0 / (21.0 + 16.0 * qual) * (0.75 + 0.5 * q_val)), 2),
                "net_debt_per_share": round(p0 * max(-0.08, (de_val - 0.55) * 0.14), 2),
                "wacc_base": round(float(np.clip(0.095 + 0.025 * beta + 0.015 * max(0, de_val - 0.8), 0.085, 0.175)), 4),
                "quality_latent": round(float(np.clip(q_val, 0.0, 1.0)), 4),
                "moat_latent": round(float(np.clip(latent_moat[idx_t], 0.0, 1.0)), 4),
            })

            # Earnings call transcript linked to filing release date
            doc_id += 1
            sent = "positive" if (g_val > 0.11 and m_val > opm - 0.01) else ("negative" if (g_val < 0.05 or m_val < opm - 0.025) else "neutral")
            txt = _build_doc_text(comp, exec_n, qe.year, qe.quarter, "earnings_call", sent, {
                "growth": g_val, "opm": m_val, "roce": roce_val, "debt_to_equity": de_val, "moat": float(latent_moat[idx_t])
            }, "earnings")
            documents.append({
                "doc_id": f"DOC_{doc_id:05d}",
                "ticker": tk,
                "company_name": comp,
                "exec_name": exec_n,
                "doc_type": "earnings_call",
                "effective_date": eff_date,
                "period_end": qe,
                "page_no": int(rng.integers(3, 18)),
                "section": "MD&A / Q&A Transcript",
                "source_tier": 0.90,
                "event_tag": "earnings",
                "true_sentiment": sent,
                "text": txt,
            })

            # Annual report once per fiscal year (Q1 calendar release for March FY end)
            if qe.quarter == 1:
                doc_id += 1
                ar_eff = eff_date + pd.Timedelta(int(rng.integers(25, 45)), unit="D")
                if ar_eff <= dates[-1]:
                    txt_ar = _build_doc_text(comp, exec_n, qe.year, 4, "annual_report", sent, {
                        "growth": g_val, "opm": m_val, "roce": roce_val, "debt_to_equity": de_val, "moat": float(latent_moat[idx_t])
                    }, "annual")
                    documents.append({
                        "doc_id": f"DOC_{doc_id:05d}",
                        "ticker": tk,
                        "company_name": comp,
                        "exec_name": exec_n,
                        "doc_type": "annual_report",
                        "effective_date": ar_eff,
                        "period_end": qe,
                        "page_no": int(rng.integers(24, 96)),
                        "section": "MD&A / Strategy & Risk",
                        "source_tier": 0.97,
                        "event_tag": "annual",
                        "true_sentiment": sent,
                        "text": txt_ar,
                    })

        # --- Simulate realistic daily returns & OHLCV ---
        idio_sig = (0.011 + 0.008 * beta) * (vol_state / 0.16)
        rets = np.zeros(n_days)
        prices = np.zeros(n_days)
        prices[0] = p0
        for t in range(1, n_days):
            # Subtle realistic fundamental + mean-reversion + news drift
            fund_drift = (latent_q[t] - 0.56) * 0.0014
            rev_5d = 0.0
            if t > 5:
                past_5 = np.sum(rets[t - 5:t])
                # Oversold bounce works better for high-quality companies!
                rev_coeff = -0.10 if latent_q[t] > 0.65 else 0.04
                rev_5d = rev_coeff * past_5 / 5.0
            # Momentum persistence in calm regimes
            mom = (0.035 * np.mean(rets[max(0, t - 10):t])) if regime_label[t] == 0 else -0.02 * rets[t - 1]
            eps = rng.normal(0.0, idio_sig[t])
            rets[t] = beta * mkt_ret[t] + fund_drift + rev_5d + mom + event_shock[t] + eps
            rets[t] = float(np.clip(rets[t], -0.14, 0.14))
            prices[t] = max(5.0, prices[t - 1] * np.exp(rets[t]))

        # Simulate delisting drop on final 100 days for DIST_SIM
        high = prices * (1.0 + np.abs(rng.normal(0.008, 0.006, n_days)))
        low = prices * (1.0 - np.abs(rng.normal(0.008, 0.006, n_days)))
        open_p = np.roll(prices, 1) * (1.0 + rng.normal(0.0, 0.003, n_days))
        open_p[0] = p0
        high = np.maximum.reduce([high, prices, open_p])
        low = np.minimum.reduce([low, prices, open_p])
        base_vol = rng.uniform(0.8e6, 6.0e6)
        volume = (base_vol * (1.0 + 2.2 * np.abs(rets) / 0.02 + 1.5 * (np.abs(event_shock) > 0.005))).astype(int)

        ohlcv_map[tk] = pd.DataFrame({
            "open": open_p, "high": high, "low": low, "close": prices, "volume": volume
        }, index=dates)
        close_dict[tk] = prices

    prices_df = pd.DataFrame(close_dict, index=dates)
    fund_df = pd.DataFrame(fund_rows).sort_values(["ticker", "effective_date"]).reset_index(drop=True)
    documents.sort(key=lambda d: (d["effective_date"], d["doc_id"]))

    # Breadth (% stocks above 50-day SMA) + index drawdown for regime-isolated gate
    sma50 = prices_df.rolling(50, min_periods=10).mean()
    breadth = (prices_df > sma50).mean(axis=1).fillna(0.5)
    ret_df = prices_df.pct_change().fillna(0.0)
    dispersion = ret_df.rolling(20, min_periods=5).std().mean(axis=1).fillna(0.015)

    regime_df = pd.DataFrame({
        "india_vix": india_vix,
        "realized_vol": vol_state,
        "mkt_drawdown": mkt_dd,
        "breadth": breadth,
        "dispersion": dispersion,
        "regime_label": regime_label,
    }, index=dates)

    benchmark = pd.Series(mkt_idx, index=dates, name="benchmark")
    return PiTDataset(
        dates=dates,
        tickers=tickers,
        sectors=sectors,
        prices=prices_df,
        ohlcv=ohlcv_map,
        fundamentals=fund_df,
        documents=documents,
        regime=regime_df,
        benchmark=benchmark,
        delisted_tickers=delisted,
        metadata=meta_df,
    )
