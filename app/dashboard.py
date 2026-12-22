"""Streamlit Interactive Research Dashboard for DualAlpha AI v2.0.

Requires optional install: `pip install streamlit`.
Run: `streamlit run app/dashboard.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st  # type: ignore

from dualalpha.config import OUTPUT_DIR
from dualalpha.data.generator import generate_pit_dataset
from dualalpha.data.pit_loader import get_latest_fundamental_asof
from dualalpha.durafund.cgdcf import run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts
from dualalpha.durafund.rag import PiTHybridRAG

st.set_page_config(page_title="DualAlpha AI v2.0", layout="wide")
st.title("DualAlpha AI v2.0 — Evidential Equity Research & Trading")
st.caption("DuraFund v2 (PiT Hybrid RAG + CG-DCF)  →  DECAF (Decay & Asymmetric Conflict Fusion)  →  TradeSense v2 (ACI Conformal Sizing)")

bundle_options = {}
if (OUTPUT_DIR / "experiment_bundle.json").exists():
    bundle_options["5-Day Horizon (Timing)"] = OUTPUT_DIR / "experiment_bundle.json"
if (OUTPUT_DIR / "experiment_bundle_20d.json").exists():
    bundle_options["20-Day Horizon (Fundamental Alignment)"] = OUTPUT_DIR / "experiment_bundle_20d.json"

if not bundle_options:
    st.warning("No experiment bundle found yet. Run `python scripts/run_experiments.py` first.")
    st.stop()

chosen_label = st.sidebar.radio("Evaluation Horizon", list(bundle_options.keys()), index=0) if len(bundle_options) > 1 else list(bundle_options.keys())[0]
bundle = json.loads(bundle_options[chosen_label].read_text(encoding="utf-8"))
st.sidebar.markdown("---")
st.sidebar.caption(f"Horizon: **{bundle.get('horizon_days', 5)}d**  |  Seed: **{bundle.get('seed', 42)}**")
st.sidebar.caption(f"PiT Leaks: **{bundle['leakage_audit']['pit_violations_detected']}**  |  Delisted: **{', '.join(bundle['leakage_audit']['delisted_names_included'])}**")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 E0–E10 Ablations & Equity Curves",
    "🧪 DECAF & Counterfactuals (C1/C3)",
    "📑 PiT Hybrid RAG Explorer",
    "💎 Citation-Grounded DCF (C2)",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    e10 = next(r for r in bundle["ablations"] if r["id"] == "E10")
    c1.metric("Best Val Forecaster", bundle["best_forecaster"])
    c2.metric("DECAF E10 Net Sharpe", f"{e10['net_sharpe']:.3f}")
    c3.metric("DECAF E10 MaxDD", f"{e10['max_dd_pct']:.2f}%")
    c4.metric("Conformal Coverage", f"{bundle['aci_stats']['conformal_coverage_pct']}% (tgt {bundle['aci_stats']['conformal_target_pct']}%)")

    df = pd.DataFrame(bundle["ablations"])
    st.dataframe(df[["id", "experiment", "accuracy", "macro_f1", "brier", "ece", "aurc", "gross_sharpe", "net_ann_ret_pct", "net_sharpe", "max_dd_pct", "cost_drag_bps_yr", "coverage_pct"]], use_container_width=True)

    fig = go.Figure()
    for eid in ["E0", "E2", "E8a", "E8b", "E9", "E10"]:
        if eid in bundle["equity_curves"]:
            fig.add_trace(go.Scatter(x=bundle["test_dates"], y=bundle["equity_curves"][eid], name=eid))
    fig.update_layout(title=f"Out-of-Sample Net-of-Cost Equity Curves ({bundle.get('horizon_days', 5)}d Horizon)", template="plotly_white", height=380)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Counterfactual Faithfulness Tests (CF-1 to CF-4)")
    cf_cols = st.columns(4)
    for col, (k, v) in zip(cf_cols, bundle["counterfactuals"].items()):
        badge = "✅ PASS" if v["pass"] else "❌ FAIL"
        col.metric(k.split("_")[0].upper(), badge)
    for k, v in bundle["counterfactuals"].items():
        badge = "✅ PASS" if v["pass"] else "❌ FAIL"
        st.markdown(f"**{k}** — {badge}  |  `{v}`")

    cf1 = bundle["counterfactuals"]["CF1_staleness"]
    cf1_fig = go.Figure()
    cf1_fig.add_trace(go.Scatter(x=cf1["shifts_days"], y=cf1["u_fused_mean"], name="u_fused (abstention)", mode="lines+markers"))
    cf1_fig.add_trace(go.Scatter(x=cf1["shifts_days"], y=cf1["slow_belief_mass"], name="Slow belief mass", mode="lines+markers", line=dict(dash="dash")))
    cf1_fig.update_layout(title="CF-1: Staleness Aging → Monotonic Uncertainty Reallocation", xaxis_title="Added Age Δt (days)", yaxis_title="Simplex Mass", height=290, template="plotly_white")
    st.plotly_chart(cf1_fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Learned Decay Half-Lives (Days)")
        st.json(bundle["learned_half_lives_days"])
    with col_b:
        st.subheader("Learned Asymmetric Conflict Matrix κ")
        hm = go.Figure(go.Heatmap(
            z=bundle["learned_kappa_matrix"],
            x=bundle["modality_names"], y=bundle["modality_names"],
            colorscale="Teal", text=bundle["learned_kappa_matrix"], texttemplate="%{text}",
        ))
        hm.update_layout(height=320, template="plotly_white")
        st.plotly_chart(hm, use_container_width=True)

@st.cache_resource
def _load_rag():
    ds = generate_pit_dataset(n_days=1260, seed=42)
    return ds, PiTHybridRAG(ds.documents)

with tab3:
    ds, rag = _load_rag()
    c_t, c_d, c_a = st.columns([2, 2, 1])
    tk = c_t.selectbox("Ticker", ds.tickers)
    dt = c_d.date_input("Point-in-Time Cutoff (effective_date ≤ t)", value=pd.Timestamp("2025-06-01").date())
    anon = c_a.checkbox("Anonymize", value=False)
    q = st.text_input("Query", "revenue growth operating margin competitive moat debt risk")
    hits = rag.retrieve(q, pd.Timestamp(dt), ticker=tk, top_k=4, anonymize=anon)
    for h in hits:
        with st.expander(f"[{h.doc_id}] {h.doc_type} | {h.effective_date.date()} | p.{h.page_no} | rel={h.rerank_score:.3f}"):
            st.write(h.text)

with tab4:
    ds, rag = _load_rag()
    tk_d = st.selectbox("DCF Ticker", ds.tickers, key="dcf_tk")
    dt_d = st.date_input("Valuation Date", value=pd.Timestamp("2025-06-01").date(), key="dcf_dt")
    cutoff = pd.Timestamp(dt_d)
    f_row = get_latest_fundamental_asof(ds.fundamentals, tk_d, cutoff)
    if f_row is not None:
        ps = rag.retrieve("revenue growth operating margin competitive moat debt risk", cutoff, ticker=tk_d, top_k=4)
        sh = extract_verified_cgdcf_shifts(ps, float(f_row["revenue_growth"]), float(f_row["operating_margin"]))
        px = float(ds.prices.loc[ds.prices.index <= cutoff, tk_d].iloc[-1])
        res = run_cgdcf(f_row, px, sh, n_mc=800)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Market Price", f"₹{res.market_price:,.1f}")
        m2.metric("CG-DCF Median IV", f"₹{res.iv_median:,.1f}")
        m3.metric("P10 / P90 Band", f"₹{res.iv_p10:,.0f} – ₹{res.iv_p90:,.0f}")
        m4.metric("P(Undervalued)", f"{res.prob_undervalued*100:.1f}%")
        st.subheader("Sobol Variance Attribution (Parameter → Page Provenance)")
        st.json(res.sobol_attribution)
        st.dataframe(pd.DataFrame(res.passage_attribution), use_container_width=True)
