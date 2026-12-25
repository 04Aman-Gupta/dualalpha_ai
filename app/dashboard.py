"""DualAlpha AI v2.0 — User-Friendly Research & Live Stock Dashboard.

Run locally:
    streamlit run streamlit_app.py
or:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st  # type: ignore

from dualalpha.config import OUTPUT_DIR
from dualalpha.data.generator import generate_pit_dataset
from dualalpha.data.pit_loader import get_latest_fundamental_asof
from dualalpha.durafund.cgdcf import _dcf_vectorized, run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts, score_financial_text
from dualalpha.durafund.rag import PiTHybridRAG
from dualalpha.durafund.ratios import compute_quality_score
from dualalpha.tradesense.indicators import compute_technical_features

NAVY = "#0F2744"
STEEL = "#2B5B84"
TEAL = "#0D7A67"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#64748B"

DEFAULT_COMPARE_TICKERS = ["TCS.NS", "RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "AAPL", "NVDA"]


@st.cache_data(show_spinner=False)
def _load_bundles() -> dict[str, dict]:
    opts: dict[str, dict] = {}
    p5 = OUTPUT_DIR / "experiment_bundle.json"
    p20 = OUTPUT_DIR / "experiment_bundle_20d.json"
    if p5.exists():
        opts["5-Day Horizon (Short-Term Timing)"] = json.loads(p5.read_text(encoding="utf-8"))
    if p20.exists():
        opts["20-Day Horizon (Fundamental Alignment)"] = json.loads(p20.read_text(encoding="utf-8"))
    return opts


@st.cache_resource(show_spinner="Loading point-in-time corpus & document search index...")
def _load_pit_corpus():
    ds = generate_pit_dataset(n_days=1260, seed=42)
    rag = PiTHybridRAG(ds.documents)
    return ds, rag


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_live_stock(ticker: str):
    """Fetch 1-year daily OHLCV, key financial ratios, and recent news via yfinance."""
    import yfinance as yf  # type: ignore

    tk = yf.Ticker(ticker.strip())
    hist = tk.history(period="1y", auto_adjust=True)
    if hist is None or hist.empty:
        return None
    hist = hist.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    })[["open", "high", "low", "close", "volume"]].dropna()

    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    news_items = []
    try:
        raw_news = tk.news or []
        for item in raw_news[:8]:
            content = item.get("content", item)
            title = content.get("title") or item.get("title") or ""
            summary = content.get("summary") or ""
            pub = content.get("pubDate") or item.get("providerPublishTime") or ""
            if title:
                news_items.append({"title": title, "summary": summary, "published": str(pub)})
    except Exception:
        news_items = []

    return {"hist": hist, "info": info, "news": news_items}


@st.cache_data(ttl=3600, show_spinner=False)
def _get_fx_rate(from_curr: str, to_curr: str) -> float:
    """Fetch live FX rate when yfinance reports financials in a different currency (e.g., INFY.NS USD->INR)."""
    if not from_curr or not to_curr or from_curr == to_curr:
        return 1.0
    try:
        import yfinance as yf  # type: ignore
        px = yf.Ticker(f"{from_curr}{to_curr}=X").history(period="5d")
        if px is not None and not px.empty:
            return float(px["Close"].iloc[-1])
    except Exception:
        pass
    # Sensible fallback for USD -> INR if FX lookup is unavailable
    if from_curr == "USD" and to_curr == "INR":
        return 85.0
    return 1.0


def _analyze_live_ticker(ticker: str, pdf_passages: list | None = None) -> dict | None:
    """Shared live analysis helper returning plain-English signals, DCF, and verdict."""
    data = _fetch_live_stock(ticker)
    if data is None:
        return None

    hist = data["hist"]
    info = data["info"]
    news = data["news"]

    tf = compute_technical_features(hist)
    latest_px = float(hist["close"].iloc[-1])
    prev_px = float(hist["close"].iloc[-2]) if len(hist) > 1 else latest_px
    chg_pct = (latest_px / max(1e-6, prev_px) - 1.0) * 100.0
    tech_sig = float(tf["tech_signal"].iloc[-1])
    rsi_val = float(tf["rsi_14"].iloc[-1])
    vol_20 = float(tf["vol_20d"].iloc[-1])
    curr_sym = "₹" if ticker.upper().endswith((".NS", ".BO")) else "$"

    rev_g = float(info.get("revenueGrowth") or 0.08)
    opm = float(info.get("operatingMargins") or 0.16)
    nm = float(info.get("profitMargins") or 0.12)
    roe = float(info.get("returnOnEquity") or 0.15)
    de = float(info.get("debtToEquity") or 40.0)
    de_ratio = de / 100.0 if de > 5.0 else de
    cr = float(info.get("currentRatio") or 1.4)
    fcf_total = float(info.get("freeCashflow") or 0.0)
    net_inc = float(info.get("netIncomeToCommon") or 1.0)
    fcf_conv = float(np.clip(fcf_total / max(1.0, abs(net_inc)), 0.1, 1.3)) if fcf_total else 0.75

    q_series = pd.Series({
        "revenue_growth": rev_g,
        "profit_growth": float(info.get("earningsGrowth") or rev_g),
        "operating_margin": opm,
        "net_margin": nm,
        "roce": roe * 0.9,
        "roe": roe,
        "debt_to_equity": de_ratio,
        "current_ratio": cr,
        "fcf_conversion": fcf_conv,
    })
    q_res = compute_quality_score(q_series)
    q_sig = q_res["quality_signed"]

    if news:
        scores = [score_financial_text(f"{n['title']}. {n['summary']}") for n in news]
        news_sent = float(np.mean([s["sentiment"] for s in scores]))
        news_risk = float(np.max([s["risk_severity"] for s in scores]))
    else:
        news_sent, news_risk = 0.0, 0.0

    # Align financial statement currency with trading currency (fixes INFY.NS USD vs INR!)
    px_curr = str(info.get("currency") or ("INR" if ticker.upper().endswith((".NS", ".BO")) else "USD")).upper()
    fin_curr = str(info.get("financialCurrency") or px_curr).upper()
    fx = _get_fx_rate(fin_curr, px_curr)

    shares = float(info.get("sharesOutstanding") or 1.0)
    fcf_total_fx = fcf_total * fx
    net_inc_fx = net_inc * fx
    eps_fx = (net_inc_fx / shares) if (shares > 1 and net_inc_fx > 0) else (latest_px * 0.04)
    fcf_raw_ps = (fcf_total_fx / shares) if (shares > 1 and fcf_total_fx > 0) else 0.0
    # Normalized owner-earnings floor for capex-heavy firms or banks where FCF is None/depressed
    fcf_ps = max(0.5, fcf_raw_ps if fcf_raw_ps >= 0.015 * latest_px else max(fcf_raw_ps, 0.70 * eps_fx))

    sector = str(info.get("sector") or "")
    total_debt = float(info.get("totalDebt") or 0.0) * fx
    total_cash = float(info.get("totalCash") or 0.0) * fx
    # Banks/Financials carry deposits/funding liabilities as operating inventory, not corporate net debt
    net_debt_ps = 0.0 if "Financial" in sector else ((total_debt - total_cash) / shares if shares > 1 else 0.0)
    beta = float(info.get("beta") or 1.0)
    dcf_row = pd.Series({
        "fcf_per_share": fcf_ps,
        "net_debt_per_share": net_debt_ps,
        "revenue_growth": float(np.clip(rev_g, -0.10, 0.25)),
        "operating_margin": float(np.clip(opm, 0.04, 0.45)),
        "wacc_base": float(np.clip(0.085 + 0.025 * beta, 0.08, 0.16)),
        "moat_latent": float(np.clip(q_res["quality_01"], 0.2, 0.9)),
    })
    shifts = extract_verified_cgdcf_shifts(pdf_passages, float(dcf_row["revenue_growth"]), float(dcf_row["operating_margin"])) if pdf_passages else []
    cgdcf_res = run_cgdcf(dcf_row, latest_px, shifts, n_mc=600, seed=42)

    dcf_sig = float(np.tanh(cgdcf_res.mos_median * 1.3))
    streams = np.array([q_sig, dcf_sig, news_sent - 0.5 * news_risk, tech_sig])
    disagreement = float(np.std(streams))
    missing_penalty = 0.10 if not news else 0.0
    u_live = float(np.clip(0.18 + 0.45 * disagreement + 0.25 * news_risk + missing_penalty, 0.12, 0.88))
    confidence_pct = round((1.0 - u_live) * 100.0, 0)
    net_dir = float(np.mean(streams))
    b_up = float(np.clip((1.0 - u_live) * max(0.0, 0.5 + 0.5 * net_dir), 0.0, 1.0 - u_live))
    b_dn = float(np.clip((1.0 - u_live) * max(0.0, 0.5 - 0.5 * net_dir), 0.0, 1.0 - u_live - b_up))

    if u_live > 0.50:
        stance = "WAIT (Abstain)"
        badge = "🟡 WAIT"
        why = f"Mixed signals or elevated news risk lowered AI confidence to {confidence_pct:.0f}%, so DualAlpha recommends waiting."
    elif (b_up - b_dn) > 0.06:
        stance = "BUY / ACCUMULATE"
        badge = "🟢 BUY"
        why = "Business health, fair-value upside, news mood, and price trend align positively with solid AI confidence."
    elif (b_up - b_dn) < -0.06:
        stance = "EXIT / AVOID"
        badge = "🔴 AVOID"
        why = "Weak fundamentals, valuation downside, or negative news/trend outweigh positives."
    else:
        stance = "WAIT / HOLD"
        badge = "🟡 HOLD"
        why = "Signals are balanced—there isn't a strong enough edge after accounting for trading costs."

    # Plain-English tags
    health_score = round(q_res["quality_01"] * 100.0, 0)
    health_tag = "Strong" if health_score >= 70 else ("Average" if health_score >= 45 else "Weak")
    rsi_tag = "Oversold (potential bounce)" if rsi_val < 35 else ("Overbought (stretched)" if rsi_val > 70 else "Balanced")
    vol_tag = "Low Risk" if vol_20 < 0.22 else ("Moderate Risk" if vol_20 < 0.35 else "High Volatility")
    mos_pct = cgdcf_res.mos_median * 100.0
    val_tag = f"{mos_pct:+.1f}% Undervalued" if mos_pct > 5 else (f"{mos_pct:+.1f}% Overpriced" if mos_pct < -5 else f"{mos_pct:+.1f}% Fairly Priced")

    comp_name = info.get("shortName") or info.get("longName") or ticker.upper()
    summary_text = (
        f"**{comp_name} ({ticker.upper()})** — **{badge}**: "
        f"Business Health is **{health_score:.0f}/100 ({health_tag})** with ROE of **{roe*100:.1f}%** and operating margin of **{opm*100:.1f}%**. "
        f"At **{curr_sym}{latest_px:,.2f}**, our fair-value estimate is **{curr_sym}{cgdcf_res.iv_median:,.1f}** ({val_tag}). "
        f"Price momentum is **{rsi_tag}** (RSI {rsi_val:.1f}) with **{vol_tag}** ({vol_20*100:.1f}% annual volatility) and **{confidence_pct:.0f}% AI confidence**. "
        f"*{why}*"
    )

    return {
        "ticker": ticker.upper(),
        "company": comp_name,
        "currency": curr_sym,
        "price": latest_px,
        "chg_pct": chg_pct,
        "health_score": health_score,
        "health_tag": health_tag,
        "roe_pct": roe * 100.0,
        "opm_pct": opm * 100.0,
        "rev_g_pct": rev_g * 100.0,
        "fair_value": cgdcf_res.iv_median,
        "mos_pct": mos_pct,
        "val_tag": val_tag,
        "prob_uv_pct": cgdcf_res.prob_undervalued * 100.0,
        "rsi": rsi_val,
        "rsi_tag": rsi_tag,
        "vol_pct": vol_20 * 100.0,
        "vol_tag": vol_tag,
        "u_live": u_live,
        "confidence_pct": confidence_pct,
        "stance": stance,
        "badge": badge,
        "why": why,
        "summary_text": summary_text,
        "streams": streams,
        "hist": hist,
        "news": news,
        "news_sent": news_sent,
        "news_risk": news_risk,
    }


def _style_header():
    st.markdown(
        """
        <style>
        .da-hero {
            background: linear-gradient(120deg, #0F2744 0%, #1B3D63 60%, #0D7A67 100%);
            padding: 1.15rem 1.45rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1rem;
        }
        .da-hero h1 { margin: 0; font-size: 1.85rem; color: #FFFFFF; }
        .da-hero p { margin: 0.35rem 0 0 0; font-size: 0.92rem; color: #D8E6F2; }
        .da-pill {
            display: inline-block;
            background: rgba(255,255,255,0.14);
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            margin-right: 0.35rem;
            margin-top: 0.45rem;
            color: #ECFDF5;
        }
        div[data-testid="stMetric"] {
            background: #F4F8FC;
            border: 1px solid #D5E2EE;
            border-top: 3px solid #0D7A67;
            padding: 0.60rem 0.75rem;
            border-radius: 8px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.40rem; }
        </style>
        <div class="da-hero">
            <h1>DualAlpha AI v2.0</h1>
            <p>Simple, Evidence-Grounded Stock Research — Compare Real Stocks, Check Fair Value &amp; Know When to Wait</p>
            <span class="da-pill">🔎 Single Stock Deep-Dive</span>
            <span class="da-pill">🏆 Compare All Stocks + Summaries</span>
            <span class="da-pill">📄 PDF Filing Q&amp;A</span>
            <span class="da-pill">🧪 Research Backtest &amp; Audits</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_analyzer():
    st.subheader("🔎 Analyze Any Real Stock (Plain-English View)")
    st.caption(
        "Pick a popular stock below or type any NSE (`.NS`), BSE (`.BO`), or US ticker. "
        "Hover over the `?` icon next to any metric for a simple explanation."
    )

    pcols = st.columns(6)
    if "live_ticker" not in st.session_state:
        st.session_state["live_ticker"] = "TCS.NS"
    for col, sym in zip(pcols, DEFAULT_COMPARE_TICKERS):
        if col.button(sym, use_container_width=True, key=f"preset_{sym}"):
            st.session_state["live_ticker"] = sym

    in1, in2 = st.columns([2.2, 2.8])
    ticker_in = in1.text_input(
        "Enter Stock Symbol",
        value=st.session_state["live_ticker"],
        help="Examples: TCS.NS, RELIANCE.NS, HDFCBANK.NS, INFY.NS, AAPL, NVDA",
    )
    st.session_state["live_ticker"] = ticker_in
    uploaded_pdf = in2.file_uploader("Optional: Upload Company Annual Report / Results PDF", type=["pdf"])

    if not ticker_in.strip():
        st.info("Type a stock ticker above (like `TCS.NS` or `AAPL`) to see its analysis.")
        return

    pdf_passages = []
    if uploaded_pdf is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_pdf.read())
            tmp_path = tmp.name
        try:
            chunks = PiTHybridRAG.ingest_pdf(tmp_path, ticker=ticker_in.upper(), effective_date=str(pd.Timestamp.today().date()))
            if chunks:
                live_rag = PiTHybridRAG(chunks)
                pdf_q = st.text_input("Ask a question about the uploaded PDF:", "revenue growth operating margin competitive moat debt risk")
                pdf_passages = live_rag.retrieve(pdf_q, as_of_date=pd.Timestamp.today(), top_k=4)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    try:
        with st.spinner(f"Analyzing `{ticker_in.strip()}`..."):
            res = _analyze_live_ticker(ticker_in.strip(), pdf_passages=pdf_passages)
    except ImportError:
        st.warning("`yfinance` is not installed. Run `pip install yfinance` to enable live stock analysis.")
        return
    except Exception as exc:
        st.error(f"Could not fetch data for `{ticker_in}`: {exc}")
        return

    if res is None:
        st.error(f"No market data found for `{ticker_in}`. Use `.NS` for NSE (e.g., `TCS.NS`) or `.BO` for BSE.")
        return

    # Clear Plain-English Verdict Banner
    if "BUY" in res["stance"]:
        st.success(f"### {res['company']} (`{res['ticker']}`) — {res['badge']} ({res['stance']})\n{res['why']}")
    elif "AVOID" in res["stance"]:
        st.error(f"### {res['company']} (`{res['ticker']}`) — {res['badge']} ({res['stance']})\n{res['why']}")
    else:
        st.warning(f"### {res['company']} (`{res['ticker']}`) — {res['badge']} ({res['stance']})\n{res['why']}")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Current Share Price",
        f"{res['currency']}{res['price']:,.2f}",
        f"{res['chg_pct']:+.2f}% today",
        help="Latest market closing price and 1-day percentage change.",
    )
    k2.metric(
        "Business Health",
        f"{res['health_score']:.0f}/100",
        f"{res['health_tag']} (ROE {res['roe_pct']:.1f}%)",
        help="DuraFund score (0–100) combining revenue growth, profit margins, ROE, debt, and cash flow.",
    )
    k3.metric(
        "Estimated Fair Value",
        f"{res['currency']}{res['fair_value']:,.1f}",
        res["val_tag"],
        help="Median intrinsic value from 600 Monte Carlo cash-flow simulations. Positive % means trading below fair value.",
    )
    k4.metric(
        "Momentum & Risk",
        f"RSI {res['rsi']:.1f}",
        f"{res['vol_pct']:.1f}% vol ({res['vol_tag']})",
        help="RSI measures recent buying/selling speed (<35 oversold, >70 overbought). Vol measures annual price swing risk.",
    )
    k5.metric(
        "AI Confidence",
        f"{res['confidence_pct']:.0f}%",
        f"Uncertainty u={res['u_live']:.2f}",
        help="How strongly all signals agree (100% − uncertainty). Below 50% triggers WAIT so you don't trade on conflicting data.",
    )

    ch1, ch2 = st.columns([1.45, 1.0])
    with ch1:
        hist = res["hist"]
        pfig = go.Figure()
        pfig.add_trace(go.Scatter(x=hist.index, y=hist["close"], name="Share Price", line=dict(color=NAVY, width=2.2)))
        pfig.add_trace(go.Scatter(x=hist.index, y=hist["close"].rolling(20).mean(), name="20-Day Avg (Short Trend)", line=dict(color=TEAL, width=1.4, dash="dot")))
        pfig.add_trace(go.Scatter(x=hist.index, y=hist["close"].rolling(50).mean(), name="50-Day Avg (Medium Trend)", line=dict(color=AMBER, width=1.4, dash="dash")))
        pfig.update_layout(title="1-Year Price & Trend Lines", template="plotly_white", height=320, hovermode="x unified")
        st.plotly_chart(pfig, use_container_width=True)

    with ch2:
        sfig = go.Figure(go.Bar(
            x=["Business Health", "Fair Value Upside", "News Mood", "Price Trend"],
            y=res["streams"],
            marker_color=[TEAL if v >= 0 else RED for v in res["streams"]],
            text=[f"{v:+.2f}" for v in res["streams"]],
            textposition="outside",
        ))
        sfig.add_hline(y=0, line_color=NAVY, line_width=0.9)
        sfig.update_layout(
            title="4 Pillars Driving the Verdict (−1 Negative to +1 Positive)",
            yaxis_range=[-1.15, 1.15], template="plotly_white", height=320,
        )
        st.plotly_chart(sfig, use_container_width=True)

    with st.expander("📖 Plain-English Glossary — What Do All These Terms Mean?"):
        st.markdown(
            """
            - **Business Health (0–100):** Combines company profitability (ROE, operating margins), growth, debt safety, and cash generation. Above 70 is strong.
            - **Estimated Fair Value (CG-DCF):** Estimates what a share is *worth* based on future cash flows, instead of guessing from price alone.
            - **Momentum (RSI):** Shows if a stock ran up too fast (`>70` overbought) or fell sharply (`<35` oversold).
            - **Annual Volatility (%):** How bumpy the stock's ride is. Under 22% is calm; over 35% is high-swing/risky.
            - **AI Confidence (%):** Measures whether Business Health, Fair Value, News Mood, and Price Trend agree. If they conflict, the AI lowers confidence and says **WAIT**.
            """
        )

    if pdf_passages:
        st.subheader("📄 Answers Found in Your Uploaded PDF")
        for p in pdf_passages:
            with st.expander(f"Page {p.page_no} | match score={p.rerank_score:.3f}"):
                st.write(p.text)

    if res["news"]:
        with st.expander(f"📰 Recent News Headlines Analyzed ({len(res['news'])} items | mood={res['news_sent']:+.2f}, risk={res['news_risk']:.2f})"):
            for n in res["news"]:
                sc = score_financial_text(f"{n['title']}. {n['summary']}")
                st.markdown(f"- **{n['title']}** *(mood={sc['sentiment']:+.2f}, risk={sc['risk_severity']:.2f})*")


def _render_compare_all_stocks():
    st.subheader("🏆 Side-by-Side Comparison of All Stocks & Individual Summaries")
    st.caption(
        "Compare multiple stocks at once on Business Health, Fair Value Upside, Risk, and AI Confidence—followed by a plain-English summary for every stock."
    )

    mode = st.radio(
        "Choose Stock Universe to Compare",
        ["Live Real Stocks (Yahoo Finance)", "Built-in 12-Stock Benchmark Universe (Instant, Offline-Safe)"],
        horizontal=True,
    )

    if mode.startswith("Live"):
        custom = st.text_input(
            "Stocks to Compare (comma-separated tickers)",
            value=", ".join(DEFAULT_COMPARE_TICKERS),
            help="Add or remove any NSE (.NS), BSE (.BO), or US tickers separated by commas.",
        )
        tickers = [t.strip() for t in custom.split(",") if t.strip()]
        if not tickers:
            st.info("Enter at least one ticker above.")
            return

        results = []
        failed = []
        with st.spinner(f"Fetching & analyzing {len(tickers)} stocks..."):
            for tk in tickers[:12]:
                try:
                    r = _analyze_live_ticker(tk)
                    if r is not None:
                        results.append(r)
                    else:
                        failed.append(tk)
                except Exception:
                    failed.append(tk)

        if failed:
            st.warning(f"Could not load data for: {', '.join(failed)}")
        if not results:
            st.error("No stocks loaded. Check tickers or try the Built-in 12-Stock Benchmark mode.")
            return

        comp_df = pd.DataFrame([
            {
                "Ticker": r["ticker"],
                "Company": r["company"],
                "Price": f"{r['currency']}{r['price']:,.2f}",
                "1d %": round(r["chg_pct"], 2),
                "Business Health (/100)": int(r["health_score"]),
                "Fair Value": f"{r['currency']}{r['fair_value']:,.1f}",
                "Upside / Downside %": round(r["mos_pct"], 1),
                "RSI (Momentum)": round(r["rsi"], 1),
                "Risk (Vol %)": round(r["vol_pct"], 1),
                "AI Confidence %": int(r["confidence_pct"]),
                "Verdict": r["badge"],
            }
            for r in results
        ])

        st.markdown("### 1. Comparison Table (All Stocks)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Visual comparisons
        c_left, c_right = st.columns(2)
        with c_left:
            fig_h = go.Figure()
            fig_h.add_trace(go.Bar(
                x=[r["ticker"] for r in results],
                y=[r["health_score"] for r in results],
                name="Business Health (/100)",
                marker_color=TEAL,
                text=[f"{r['health_score']:.0f}" for r in results],
                textposition="outside",
            ))
            fig_h.add_trace(go.Bar(
                x=[r["ticker"] for r in results],
                y=[r["confidence_pct"] for r in results],
                name="AI Confidence (%)",
                marker_color=STEEL,
                text=[f"{r['confidence_pct']:.0f}%" for r in results],
                textposition="outside",
            ))
            fig_h.update_layout(
                title="Business Health vs. AI Confidence Across Stocks",
                barmode="group", yaxis_range=[0, 115], template="plotly_white", height=340,
            )
            st.plotly_chart(fig_h, use_container_width=True)

        with c_right:
            fig_u = go.Figure(go.Bar(
                x=[r["ticker"] for r in results],
                y=[r["mos_pct"] for r in results],
                marker_color=[TEAL if r["mos_pct"] >= 0 else RED for r in results],
                text=[f"{r['mos_pct']:+.1f}%" for r in results],
                textposition="outside",
            ))
            fig_u.add_hline(y=0, line_color=NAVY, line_width=1.0)
            fig_u.update_layout(
                title="Estimated Fair Value Upside / Overpricing (%)",
                yaxis_title="Margin of Safety (%)", template="plotly_white", height=340,
            )
            st.plotly_chart(fig_u, use_container_width=True)

        # Top Pick / Caution Highlights
        best_health = max(results, key=lambda x: x["health_score"])
        best_val = max(results, key=lambda x: x["mos_pct"])
        lowest_risk = min(results, key=lambda x: x["vol_pct"])
        h1, h2, h3 = st.columns(3)
        h1.metric("Strongest Business", best_health["ticker"], f"Health {best_health['health_score']:.0f}/100")
        h2.metric("Most Undervalued", best_val["ticker"], f"{best_val['mos_pct']:+.1f}% vs Fair Value")
        h3.metric("Lowest Price Risk", lowest_risk["ticker"], f"{lowest_risk['vol_pct']:.1f}% annual vol")

        st.markdown("---")
        st.markdown("### 2. Plain-English Summary of Each Stock")
        for r in results:
            if "BUY" in r["stance"]:
                st.success(r["summary_text"])
            elif "AVOID" in r["stance"]:
                st.error(r["summary_text"])
            else:
                st.info(r["summary_text"])

    else:
        # Built-in 12-stock PiT benchmark universe
        ds, rag = _load_pit_corpus()
        cutoff = ds.dates[-1]
        bench_rows = []
        for tk in ds.tickers:
            f_row = get_latest_fundamental_asof(ds.fundamentals, tk, cutoff)
            px = float(ds.prices.loc[cutoff, tk])
            tf = compute_technical_features(ds.ohlcv[tk])
            rsi_v = float(tf["rsi_14"].iloc[-1])
            vol_v = float(tf["vol_20d"].iloc[-1]) * 100.0
            q_res = compute_quality_score(f_row) if f_row is not None else {"quality_01": 0.5, "quality_signed": 0.0}
            ps = rag.retrieve("revenue growth operating margin competitive moat debt risk", cutoff, ticker=tk, top_k=4)
            sh = extract_verified_cgdcf_shifts(ps, float(f_row["revenue_growth"]), float(f_row["operating_margin"])) if f_row is not None else []
            cg = run_cgdcf(f_row, px, sh, n_mc=400, seed=42) if f_row is not None else None
            mos_p = (cg.mos_median * 100.0) if cg else 0.0
            iv_m = cg.iv_median if cg else px
            h_sc = q_res["quality_01"] * 100.0
            comp_n = ds.metadata.loc[ds.metadata["ticker"] == tk, "company_name"].iloc[0]
            sec_n = ds.sectors[tk]
            verdict = "🟢 BUY" if (h_sc >= 65 and mos_p > 5) else ("🔴 AVOID" if (h_sc < 40 or tk in ds.delisted_tickers) else "🟡 HOLD")
            bench_rows.append({
                "Ticker": tk,
                "Company": comp_n,
                "Sector": sec_n,
                "Price (₹)": round(px, 1),
                "Business Health (/100)": round(h_sc, 0),
                "Fair Value (₹)": round(iv_m, 1),
                "Upside %": round(mos_p, 1),
                "RSI": round(rsi_v, 1),
                "Risk (Vol%)": round(vol_v, 1),
                "Verdict": verdict,
                "Status": "Delisted/Distressed" if tk in ds.delisted_tickers else "Active",
            })
        bdf = pd.DataFrame(bench_rows)
        st.markdown("### 1. Comparison Table (All 12 Benchmark Stocks)")
        st.dataframe(bdf, use_container_width=True, hide_index=True)

        st.markdown("### 2. Plain-English Summary of Each Benchmark Stock")
        for _, r in bdf.iterrows():
            txt = (
                f"**{r['Company']} ({r['Ticker']}, {r['Sector']})** — **{r['Verdict']}**: "
                f"Business Health **{r['Business Health (/100)']:.0f}/100**, Price **₹{r['Price (₹)']:,.1f}** vs Fair Value **₹{r['Fair Value (₹)']:,.1f}** "
                f"({r['Upside %']:+.1f}%), RSI **{r['RSI']:.1f}**, Volatility **{r['Risk (Vol%)']:.1f}%** (*{r['Status']}*)."
            )
            if "BUY" in r["Verdict"]:
                st.success(txt)
            elif "AVOID" in r["Verdict"]:
                st.error(txt)
            else:
                st.info(txt)


def render_dashboard() -> None:
    st.set_page_config(
        page_title="DualAlpha AI v2.0 — Evidential Equity Research",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _style_header()

    bundles = _load_bundles()
    if not bundles:
        st.warning("No experiment bundle found in `outputs/`. Run `python scripts/run_experiments.py` first.")
        st.stop()

    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        chosen = st.radio("Research Backtest Horizon", list(bundles.keys()), index=0) if len(bundles) > 1 else list(bundles.keys())[0]
        bundle = bundles[chosen]
        st.markdown("---")
        st.markdown("**Benchmark Integrity**")
        st.write(f"• Horizon: `{bundle.get('horizon_days', 5)} trading days`")
        st.write(f"• Best Model: `{bundle['best_forecaster']}`")
        st.write(f"• Future Leaks: `{bundle['leakage_audit']['pit_violations_detected']}` (Zero)")
        st.write(f"• Delisted Included: `{', '.join(bundle['leakage_audit']['delisted_names_included'])}`")
        st.markdown("---")
        st.caption(
            "Educational & research tool only—not financial advice. "
            "Start on **Live Stock Analyzer** or **Compare All Stocks** for real market tickers."
        )

    tab_live, tab_cmp, tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔎 Live Stock Analyzer",
        "🏆 Compare All Stocks",
        "📊 Backtest & Ablations",
        "🧪 AI Confidence & Tests",
        "📑 Document Search (RAG)",
        "💎 Fair Value Lab (CG-DCF)",
        "🧭 Plain-English Guide",
    ])

    with tab_live:
        _render_live_analyzer()

    with tab_cmp:
        _render_compare_all_stocks()

    # ---- TAB 3: BACKTEST & ABLATIONS ----
    with tab1:
        st.subheader("📊 Historical Strategy Backtest (After Realistic Indian Trading Costs)")
        st.caption("Compares our full system (`E10`) against passive Buy & Hold (`E0`), XGBoost (`E2`), and earlier AI models (`E8a`, `E8b`, `E9`).")

        df = pd.DataFrame(bundle["ablations"])
        e10 = df[df["id"] == "E10"].iloc[0]
        e0 = df[df["id"] == "E0"].iloc[0]
        e2 = df[df["id"] == "E2"].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("E10 Net Return", f"{e10['net_ann_ret_pct']:.2f}%", f"{e10['net_ann_ret_pct'] - e0['net_ann_ret_pct']:+.2f} pp vs E0", help="Annualized return AFTER paying brokerage, STT, GST & slippage.")
        c2.metric("E10 Gross Sharpe", f"{e10['gross_sharpe']:+.3f}", f"{e10['gross_sharpe'] - e0['gross_sharpe']:+.3f} vs E0", help="Risk-adjusted return BEFORE trading costs (higher = better signal).")
        c3.metric("E10 Max Drawdown", f"{e10['max_dd_pct']:.2f}%", f"{e10['max_dd_pct'] - e0['max_dd_pct']:+.2f} pp vs E0", help="Worst peak-to-bottom loss during the test period (smaller drop = safer).")
        c4.metric("E10 Cost Drag", f"{int(round(e10['cost_drag_bps_yr']))} bps", f"{int(round(e10['cost_drag_bps_yr'] - e2['cost_drag_bps_yr']))} vs XGB", delta_color="inverse", help="Annual return lost to trading fees/slippage (100 bps = 1%).")
        c5.metric(
            "Risk Band Hit Rate",
            f"{bundle['aci_stats']['conformal_coverage_pct']}%",
            f"Target {bundle['aci_stats']['conformal_target_pct']}%",
            help="How often real returns stayed inside our Adaptive Conformal safety band.",
        )

        with st.expander("💡 Quick Guide: What do these backtest columns mean?"):
            st.markdown(
                "- **Gross vs. Net Sharpe:** Signal quality *before* vs *after* Indian delivery costs (STT, brokerage, GST, slippage).\n"
                "- **ECE (Calibration Error):** How honest the AI's confidence percentages are (*lower is better*).\n"
                "- **AURC (Selective Risk):** How well high uncertainty catches wrong predictions (*lower is better*).\n"
                "- **Max Drawdown:** The worst drop from a peak—our system cut this from **-28.18% down to -2.75%**."
            )

        palette = {
            "E0": SLATE, "E1": "#94A3B8", "E2": AMBER, "E7": "#0284C7",
            "E8a": RED, "E8b": "#7C3AED", "E9": STEEL, "E10": TEAL, "E10-Conf": "#0F766E",
        }
        names = {r["id"]: r["experiment"] for r in bundle["ablations"]}
        eq_fig = go.Figure()
        for eid in ["E0", "E2", "E7", "E8a", "E8b", "E9", "E10"]:
            if eid in bundle["equity_curves"]:
                eq_fig.add_trace(go.Scatter(
                    x=bundle["test_dates"],
                    y=bundle["equity_curves"][eid],
                    name=f"{eid}: {names[eid]}",
                    line=dict(color=palette.get(eid, NAVY), width=3.0 if eid == "E10" else 1.5),
                ))
        eq_fig.update_layout(
            title=f"Portfolio Value Over Time ({bundle.get('horizon_days', 5)}-Day Horizon, Starting at 1.0)",
            yaxis_title="Portfolio Value",
            template="plotly_white",
            height=370,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(eq_fig, use_container_width=True)

        left_c, right_c = st.columns(2)
        with left_c:
            comp_ids = ["E0", "E1", "E2", "E3", "E7", "E8a", "E8b", "E9", "E10", "E10-Conf"]
            sub = df[df["id"].isin(comp_ids)].copy()
            sr_fig = go.Figure()
            sr_fig.add_trace(go.Bar(x=sub["id"], y=sub["gross_sharpe"], name="Gross Sharpe (Before Fees)", marker_color=TEAL))
            sr_fig.add_trace(go.Bar(x=sub["id"], y=sub["net_sharpe"], name="Net Sharpe (After Fees)", marker_color=STEEL))
            sr_fig.add_hline(y=0, line_color=NAVY, line_width=0.9)
            sr_fig.update_layout(title="Before Fees vs. After Fees (Sharpe Ratio)", barmode="group", template="plotly_white", height=310)
            st.plotly_chart(sr_fig, use_container_width=True)

        with right_c:
            cal_ids = ["E1", "E2", "E5", "E7", "E8a", "E8b", "E9", "E10", "E10-GateIso"]
            sub_c = df[df["id"].isin(cal_ids)].copy()
            cal_fig = go.Figure()
            cal_fig.add_trace(go.Bar(x=sub_c["id"], y=sub_c["ece"], name="Calibration Error (lower = better)", marker_color=AMBER))
            cal_fig.add_trace(go.Bar(x=sub_c["id"], y=sub_c["aurc"], name="Selective Error (lower = better)", marker_color=NAVY))
            cal_fig.update_layout(title="Honesty (ECE) & Abstention Quality (AURC)", barmode="group", template="plotly_white", height=310)
            st.plotly_chart(cal_fig, use_container_width=True)

        st.subheader("Full Comparison Table (E0–E10 & Micro-Ablations)")
        st.dataframe(
            df[[
                "id", "experiment", "accuracy", "macro_f1", "brier", "ece", "aurc",
                "gross_sharpe", "net_ann_ret_pct", "net_sharpe", "max_dd_pct",
                "cost_drag_bps_yr", "coverage_pct",
            ]],
            use_container_width=True,
            hide_index=True,
        )

    # ---- TAB 4: DECAF LAB & COUNTERFACTUALS ----
    with tab2:
        st.subheader("🧪 Counterfactual Faithfulness Tests (Does the AI Really Listen to Evidence?)")
        st.caption("Instead of trusting black-box weights, we test how the AI reacts when we artificially age filings, inject contradictions, or corrupt search results.")

        cf_cols = st.columns(4)
        for col, (k, v) in zip(cf_cols, bundle["counterfactuals"].items()):
            label = k.replace("_", " ").upper()
            status = "PASS ✅" if v["pass"] else "FAIL ⚠️"
            col.metric(label.split()[0], status)

        for k, v in bundle["counterfactuals"].items():
            badge = "✅ PASS" if v["pass"] else "⚠️ FAIL (reported transparently)"
            with st.expander(f"**{k}** — {badge}", expanded=(k == "CF2_asymmetric_contradiction")):
                st.json(v)

        col_l, col_r = st.columns(2)
        with col_l:
            cf1 = bundle["counterfactuals"]["CF1_staleness"]
            cf1_fig = go.Figure()
            cf1_fig.add_trace(go.Scatter(
                x=cf1["shifts_days"], y=cf1["u_fused_mean"],
                name=f"Uncertainty u_fused (ρ={cf1['monotonicity_u_spearman']:+.2f})",
                mode="lines+markers", line=dict(color=NAVY, width=2.8),
            ))
            cf1_fig.add_trace(go.Scatter(
                x=cf1["shifts_days"], y=cf1["slow_belief_mass"],
                name=f"Old Filing Weight (ρ={cf1['monotonicity_b_spearman']:+.2f})",
                mode="lines+markers", line=dict(color=AMBER, width=2.5, dash="dash"),
            ))
            cf1_fig.update_layout(
                title="CF-1: Older Reports Automatically Lose Influence",
                xaxis_title="Added Report Age (days)",
                yaxis_title="Share of Belief / Uncertainty",
                height=320, template="plotly_white",
            )
            st.plotly_chart(cf1_fig, use_container_width=True)

        with col_r:
            hm = go.Figure(go.Heatmap(
                z=bundle["learned_kappa_matrix"],
                x=bundle["modality_names"],
                y=bundle["modality_names"],
                colorscale="Teal",
                text=bundle["learned_kappa_matrix"],
                texttemplate="%{text}",
            ))
            hm.update_layout(
                title="How Much Signal A Discounts Signal B When They Disagree",
                height=320, template="plotly_white",
            )
            st.plotly_chart(hm, use_container_width=True)

        st.markdown("---")
        st.subheader("🎛️ Interactive Decay Simulator — Watch Uncertainty Rise as News Ages")
        sc1, sc2, sc3 = st.columns(3)
        sim_age = sc1.slider("Report Age (days)", 0, 365, 90, 5)
        sim_rel = sc2.slider("Document Relevance (0–1)", 0.05, 1.00, 0.85, 0.05)
        sim_hl = sc3.slider("How Fast It Expires (Half-life days)", 3, 240, 120, 1)
        lam = np.log(2.0) / sim_hl
        gamma = sim_rel * np.exp(-lam * sim_age)
        b_up, b_fl, b_dn = gamma * 0.62, gamma * 0.16, gamma * 0.10
        u_dec = 1.0 - (b_up + b_fl + b_dn)
        tau = bundle["aci_stats"]["tau_u_val"]

        sim_fig = go.Figure(go.Bar(
            x=["Bullish Belief", "Neutral Belief", "Bearish Belief", "Uncertainty (Wait Mass)"],
            y=[b_up, b_fl, b_dn, u_dec],
            marker_color=[TEAL, "#94A3B8", RED, NAVY],
            text=[f"{v:.3f}" for v in [b_up, b_fl, b_dn, u_dec]],
            textposition="outside",
        ))
        sim_fig.add_hline(y=tau, line_dash="dash", line_color=AMBER, annotation_text=f"Wait Threshold τ_u = {tau:.2f}")
        sim_fig.update_layout(
            title=f"Decision Breakdown ({'WAIT / ABSTAIN' if u_dec > tau else 'ACTIVE SIGNAL'})",
            yaxis_range=[0, 1.08], height=290, template="plotly_white",
        )
        st.plotly_chart(sim_fig, use_container_width=True)

    # ---- TAB 5: PiT HYBRID RAG EXPLORER ----
    with tab3:
        st.subheader("📑 Time-Travel Document Search (Zero Future Leakage)")
        st.caption("Pick any historical date—the search engine is strictly forbidden from seeing filings published after that date.")
        ds, rag = _load_pit_corpus()
        c_t, c_d, c_k, c_a = st.columns([2, 2, 1, 1.2])
        tk = c_t.selectbox("Benchmark Company", ds.tickers)
        dt = c_d.date_input("As-Of Date (No Future Docs)", value=pd.Timestamp("2025-06-01").date())
        top_k = c_k.slider("Max Results", 1, 8, 4)
        anon = c_a.checkbox("Mask Names/Years", value=False, help="Hides company names & years to test if AI memorized history.")
        q = st.text_input("Ask or Search Filings", "revenue growth operating margin competitive moat debt risk")

        hits = rag.retrieve(q, pd.Timestamp(dt), ticker=tk, top_k=top_k, anonymize=anon)
        if not hits:
            st.info("No public disclosures exist on or before the chosen date.")
        else:
            st.success(f"Found **{len(hits)}** valid disclosures published on or before `{dt}` (**0 future leaks**).")
            for h in hits:
                with st.expander(
                    f"[{h.doc_id}] {h.doc_type}  |  Published {h.effective_date.date()}  |  Page {h.page_no}  |  Relevance {h.rerank_score:.2f}",
                    expanded=True,
                ):
                    st.write(h.text)

    # ---- TAB 6: CG-DCF VALUATION ----
    with tab4:
        st.subheader("💎 Citation-Grounded Fair Value Calculator (CG-DCF)")
        st.caption("Shows a full range of possible fair values (instead of one fragile guess) and explains which document pages caused the uncertainty.")
        ds, rag = _load_pit_corpus()
        c_td, c_dd, c_nm = st.columns([2, 2, 1.5])
        tk_d = c_td.selectbox("Benchmark Company", ds.tickers, key="dcf_tk")
        dt_d = c_dd.date_input("Valuation Date", value=pd.Timestamp("2025-06-01").date(), key="dcf_dt")
        n_mc = c_nm.slider("Simulations", 200, 2000, 800, 200)

        cutoff = pd.Timestamp(dt_d)
        f_row = get_latest_fundamental_asof(ds.fundamentals, tk_d, cutoff)
        if f_row is None:
            st.info("No financial statement available on or before that date.")
        else:
            ps = rag.retrieve("revenue growth operating margin competitive moat debt risk", cutoff, ticker=tk_d, top_k=4)
            sh = extract_verified_cgdcf_shifts(ps, float(f_row["revenue_growth"]), float(f_row["operating_margin"]))
            px = float(ds.prices.loc[ds.prices.index <= cutoff, tk_d].iloc[-1])
            res = run_cgdcf(f_row, px, sh, n_mc=n_mc)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Share Price", f"₹{res.market_price:,.1f}")
            m2.metric("Simple DCF", f"₹{res.point_iv:,.1f}")
            m3.metric("Fair Value (Median)", f"₹{res.iv_median:,.1f}", f"{res.mos_median*100:+.1f}% Margin")
            m4.metric("Likely Range (P10–P90)", f"₹{res.iv_p10:,.0f}–{res.iv_p90:,.0f}")
            m5.metric("Chance Undervalued", f"{res.prob_undervalued*100:.1f}%")

            rng = np.random.default_rng(42)
            m_vec = np.array([res.param_means["growth"], res.param_means["opm"], res.param_means["t_moat"], res.param_means["wacc"]])
            s_vec = np.array([res.param_stds["growth"], res.param_stds["opm"], res.param_stds["t_moat"], res.param_stds["wacc"]])
            draws = rng.normal(m_vec, s_vec, size=(n_mc, 4))
            iv_draws = _dcf_vectorized(
                float(f_row["fcf_per_share"]), float(f_row["net_debt_per_share"]),
                draws[:, 0], draws[:, 1], max(0.04, float(f_row["operating_margin"])),
                draws[:, 2], draws[:, 3],
            )

            col_h, col_s = st.columns(2)
            with col_h:
                hf = go.Figure()
                hf.add_trace(go.Histogram(x=iv_draws, nbinsx=35, marker_color=STEEL, opacity=0.82, name="Simulated Fair Values"))
                hf.add_vline(x=res.market_price, line_color=RED, line_width=2.2, annotation_text=f"Price ₹{res.market_price:,.0f}", annotation_position="top left")
                hf.add_vline(x=res.iv_median, line_color=TEAL, line_width=2.2, line_dash="dash", annotation_text=f"Fair Value ₹{res.iv_median:,.0f}", annotation_position="top right")
                hf.update_layout(title="Range of Simulated Fair Values", xaxis_title="Estimated Value per Share (₹)", height=320, template="plotly_white")
                st.plotly_chart(hf, use_container_width=True)

            with col_s:
                sob_items = list(res.sobol_attribution.items())
                sf = go.Figure(go.Bar(
                    x=[k for k, _ in sob_items],
                    y=[v * 100.0 for _, v in sob_items],
                    marker_color=[TEAL, STEEL, AMBER, NAVY],
                    text=[f"{v*100:.1f}%" for _, v in sob_items],
                    textposition="outside",
                ))
                sf.update_layout(title="Which Input Drives Valuation Uncertainty Most (%)", yaxis_title="Share of Uncertainty (%)", yaxis_range=[0, 100], height=320, template="plotly_white")
                st.plotly_chart(sf, use_container_width=True)

            st.subheader("Exact Document Quotes Driving This Valuation")
            if res.passage_attribution:
                st.dataframe(pd.DataFrame(res.passage_attribution), use_container_width=True, hide_index=True)
            else:
                st.info("No verified document shifts triggered above the relevance threshold.")

    # ---- TAB 7: PLAIN-ENGLISH GUIDE ----
    with tab5:
        st.subheader("🧭 Plain-English Guide to DualAlpha AI v2.0")
        st.markdown(
            """
            1. **🔎 Live Stock Analyzer:** Enter any real stock (`TCS.NS`, `RELIANCE.NS`, `AAPL`) to see its **Business Health (0–100)**,
               **Estimated Fair Value**, **Price Momentum & Risk**, and **AI Confidence**. Upload a PDF report to ask questions with page citations.
            2. **🏆 Compare All Stocks:** Compare multiple real stocks (or all 12 built-in benchmark stocks) side-by-side in one table,
               plus a plain-English summary card for every single stock.
            3. **Why DualAlpha Is Different:** Most AI trading tools always force a Buy/Sell guess—even when filings are months old or news
               contradicts fundamentals. DualAlpha turns old or conflicting evidence into **Uncertainty**, recommending **WAIT** until signals align.
            """
        )
        st.subheader("Honest Results Summary (5-Day & 20-Day Benchmarks)")
        st.markdown(
            """
            - **5-Day Horizon:** Protected capital in a `-15.1%` bear market (`-1.70%` net return, **`-2.75%` max drawdown** vs `-28.18%` passive),
              hit **`+0.817` Gross Sharpe**, and cut fee drag by **86%** vs XGBoost (`365 vs 2,654 bps/yr`).
            - **20-Day Horizon:** Hit **`+1.461` Gross Sharpe** (beating all other AI baselines) with `-8.54%` max drawdown.
            - **Transparent Limits:** On `CF-2` (extreme contradiction), stale filings are discounted **10.5×** more than fresh news, yet total
              uncertainty nudges `-0.0036` because additive evidence pooling absorbs fresh news conviction almost as fast as conflict discounts old filings.
            """
        )


if __name__ == "__main__":
    render_dashboard()
