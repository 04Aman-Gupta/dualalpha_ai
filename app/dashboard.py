"""DualAlpha AI v2.0 — Interactive Research & Deployment Dashboard.

Run locally:
    streamlit run streamlit_app.py
or:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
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
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts
from dualalpha.durafund.rag import PiTHybridRAG

NAVY = "#0F2744"
STEEL = "#2B5B84"
TEAL = "#0D7A67"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#64748B"


@st.cache_data(show_spinner=False)
def _load_bundles() -> dict[str, dict]:
    opts: dict[str, dict] = {}
    p5 = OUTPUT_DIR / "experiment_bundle.json"
    p20 = OUTPUT_DIR / "experiment_bundle_20d.json"
    if p5.exists():
        opts["5-Day Horizon (Timing)"] = json.loads(p5.read_text(encoding="utf-8"))
    if p20.exists():
        opts["20-Day Horizon (Fundamental Alignment)"] = json.loads(p20.read_text(encoding="utf-8"))
    return opts


@st.cache_resource(show_spinner="Initializing point-in-time corpus & Hybrid RAG index...")
def _load_pit_corpus():
    ds = generate_pit_dataset(n_days=1260, seed=42)
    rag = PiTHybridRAG(ds.documents)
    return ds, rag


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
        div[data-testid="stMetricValue"] { font-size: 1.45rem; }
        </style>
        <div class="da-hero">
            <h1>DualAlpha AI v2.0</h1>
            <p>Decay- &amp; Conflict-Aware Evidential Fusion (DECAF) with Citation-Grounded Distributional Valuation (CG-DCF)</p>
            <span class="da-pill">C1 • DECAF Evidential Fusion</span>
            <span class="da-pill">C2 • CG-DCF + Sobol Attribution</span>
            <span class="da-pill">C3 • PiT Leakage &amp; CF-1..CF-4 Audits</span>
            <span class="da-pill">ACI Conformal Risk Sizing</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        st.markdown("### ⚙️ Control Panel")
        chosen = st.radio("Evaluation Horizon", list(bundles.keys()), index=0) if len(bundles) > 1 else list(bundles.keys())[0]
        bundle = bundles[chosen]
        st.markdown("---")
        st.markdown("**Run Integrity**")
        st.write(f"• Horizon: `{bundle.get('horizon_days', 5)} trading days`")
        st.write(f"• Seed: `{bundle.get('seed', 42)}`")
        st.write(f"• Best Val Backbone: `{bundle['best_forecaster']}`")
        st.write(f"• PiT Violations: `{bundle['leakage_audit']['pit_violations_detected']}`")
        st.write(f"• Delisted Included: `{', '.join(bundle['leakage_audit']['delisted_names_included'])}`")
        st.markdown("---")
        st.caption(
            "Research & decision-support prototype only. Built-in benchmark uses synthetic NSE-style "
            "point-in-time disclosures with realistic Indian delivery costs (STT, brokerage, GST, slippage)."
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Ablations & Equity Curves",
        "🧪 DECAF Lab & Counterfactuals",
        "📑 PiT Hybrid RAG Explorer",
        "💎 CG-DCF Valuation (C2)",
        "🧭 Methodology & Honest Findings",
    ])

    # ---- TAB 1: ABLATIONS & EQUITY CURVES ----
    with tab1:
        df = pd.DataFrame(bundle["ablations"])
        e10 = df[df["id"] == "E10"].iloc[0]
        e0 = df[df["id"] == "E0"].iloc[0]
        e2 = df[df["id"] == "E2"].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("E10 Net Return", f"{e10['net_ann_ret_pct']:.2f}%", f"{e10['net_ann_ret_pct'] - e0['net_ann_ret_pct']:+.2f} pp vs E0")
        c2.metric("E10 Gross Sharpe", f"{e10['gross_sharpe']:+.3f}", f"{e10['gross_sharpe'] - e0['gross_sharpe']:+.3f} vs E0")
        c3.metric("E10 Max Drawdown", f"{e10['max_dd_pct']:.2f}%", f"{e10['max_dd_pct'] - e0['max_dd_pct']:+.2f} pp vs E0")
        c4.metric("E10 Cost Drag", f"{int(round(e10['cost_drag_bps_yr']))} bps", f"{int(round(e10['cost_drag_bps_yr'] - e2['cost_drag_bps_yr']))} vs XGB", delta_color="inverse")
        c5.metric(
            "ACI Coverage",
            f"{bundle['aci_stats']['conformal_coverage_pct']}%",
            f"Target {bundle['aci_stats']['conformal_target_pct']}%",
        )

        # Equity curves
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
            title=f"Out-of-Sample Net-of-Cost Equity Curves ({bundle.get('horizon_days', 5)}-Day Horizon)",
            yaxis_title="Cumulative Wealth (Base = 1.0)",
            template="plotly_white",
            height=390,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(eq_fig, use_container_width=True)

        left_c, right_c = st.columns(2)
        with left_c:
            comp_ids = ["E0", "E1", "E2", "E3", "E7", "E8a", "E8b", "E9", "E10", "E10-Conf"]
            sub = df[df["id"].isin(comp_ids)].copy()
            sr_fig = go.Figure()
            sr_fig.add_trace(go.Bar(x=sub["id"], y=sub["gross_sharpe"], name="Gross Sharpe", marker_color=TEAL))
            sr_fig.add_trace(go.Bar(x=sub["id"], y=sub["net_sharpe"], name="Net Sharpe", marker_color=STEEL))
            sr_fig.add_hline(y=0, line_color=NAVY, line_width=0.9)
            sr_fig.update_layout(
                title="Gross vs. Net Sharpe (Cost Friction Impact)",
                barmode="group", template="plotly_white", height=320,
            )
            st.plotly_chart(sr_fig, use_container_width=True)

        with right_c:
            cal_ids = ["E1", "E2", "E5", "E7", "E8a", "E8b", "E9", "E10", "E10-GateIso"]
            sub_c = df[df["id"].isin(cal_ids)].copy()
            cal_fig = go.Figure()
            cal_fig.add_trace(go.Bar(x=sub_c["id"], y=sub_c["ece"], name="ECE (lower = better)", marker_color=AMBER))
            cal_fig.add_trace(go.Bar(x=sub_c["id"], y=sub_c["aurc"], name="AURC (lower = better)", marker_color=NAVY))
            cal_fig.update_layout(
                title="Calibration Error (ECE) & Selective Risk (AURC)",
                barmode="group", template="plotly_white", height=320,
            )
            st.plotly_chart(cal_fig, use_container_width=True)

        st.subheader("Full E0–E10 + Micro-Ablation Results")
        st.dataframe(
            df[[
                "id", "experiment", "accuracy", "macro_f1", "brier", "ece", "aurc",
                "gross_sharpe", "net_ann_ret_pct", "net_sharpe", "max_dd_pct",
                "cost_drag_bps_yr", "coverage_pct",
            ]],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Stage 2 Forecasting Backbone Selection (Locked on Validation RMSE)")
        st.dataframe(pd.DataFrame(bundle["forecast_comparison"]), use_container_width=True, hide_index=True)

    # ---- TAB 2: DECAF LAB & COUNTERFACTUALS ----
    with tab2:
        st.subheader("Counterfactual Faithfulness Tests (CF-1 to CF-4)")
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
                name=f"u_fused (abstention, ρ={cf1['monotonicity_u_spearman']:+.2f})",
                mode="lines+markers", line=dict(color=NAVY, width=2.8),
            ))
            cf1_fig.add_trace(go.Scatter(
                x=cf1["shifts_days"], y=cf1["slow_belief_mass"],
                name=f"Slow belief mass (ρ={cf1['monotonicity_b_spearman']:+.2f})",
                mode="lines+markers", line=dict(color=AMBER, width=2.5, dash="dash"),
            ))
            cf1_fig.update_layout(
                title="CF-1: Staleness Aging → Belief Drains Into u_fused",
                xaxis_title="Added Filing Age Δt (days)",
                yaxis_title="Simplex Mass (Σb_k + u = 1)",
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
                title="Learned Asymmetric Conflict Matrix κ (Row → Col)",
                height=320, template="plotly_white",
            )
            st.plotly_chart(hm, use_container_width=True)

        # Learned decay half-lives
        hl_df = pd.DataFrame([
            {"modality": k, "half_life_days": v, "timescale": "Slow" if v > 30 else "Fast"}
            for k, v in bundle["learned_half_lives_days"].items()
        ])
        hl_fig = go.Figure(go.Bar(
            x=hl_df["modality"],
            y=hl_df["half_life_days"],
            marker_color=[STEEL if t == "Slow" else AMBER for t in hl_df["timescale"]],
            text=[f"{v:.1f} d" for v in hl_df["half_life_days"]],
            textposition="outside",
        ))
        hl_fig.update_layout(
            title="Learned Exponential Decay Half-Lives (Slow Filings vs. Fast Market Signals)",
            yaxis_title="Half-life t₁/₂ (calendar days)",
            height=290, template="plotly_white",
        )
        st.plotly_chart(hl_fig, use_container_width=True)

        # Live interactive Subjective Logic decay simulator
        st.markdown("---")
        st.subheader("🎛️ Interactive DECAF Decay & Abstention Simulator")
        sc1, sc2, sc3 = st.columns(3)
        sim_age = sc1.slider("Filing Age Δt (days)", 0, 365, 90, 5)
        sim_rel = sc2.slider("Cross-Encoder Relevance r_m", 0.05, 1.00, 0.85, 0.05)
        sim_hl = sc3.slider("Modality Half-Life t₁/₂ (days)", 3, 240, 120, 1)
        lam = np.log(2.0) / sim_hl
        gamma = sim_rel * np.exp(-lam * sim_age)
        b_up0, b_fl0, b_dn0, u0 = 0.62, 0.16, 0.10, 0.12
        b_up, b_fl, b_dn = gamma * b_up0, gamma * b_fl0, gamma * b_dn0
        u_dec = 1.0 - (b_up + b_fl + b_dn)
        tau = bundle["aci_stats"]["tau_u_val"]

        sim_fig = go.Figure(go.Bar(
            x=["b_Up (bullish)", "b_Flat (neutral)", "b_Down (bearish)", "u (abstention mass)"],
            y=[b_up, b_fl, b_dn, u_dec],
            marker_color=[TEAL, "#94A3B8", RED, NAVY],
            text=[f"{v:.3f}" for v in [b_up, b_fl, b_dn, u_dec]],
            textposition="outside",
        ))
        sim_fig.add_hline(y=tau, line_dash="dash", line_color=AMBER, annotation_text=f"τ_u = {tau:.2f}")
        sim_fig.update_layout(
            title=f"Decayed Opinion Simplex (γ = {gamma:.3f} | {'WAIT / ABSTAIN' if u_dec > tau else 'ACTIVE EVIDENCE'})",
            yaxis_range=[0, 1.08], height=290, template="plotly_white",
        )
        st.plotly_chart(sim_fig, use_container_width=True)

    # ---- TAB 3: PiT HYBRID RAG EXPLORER ----
    with tab3:
        ds, rag = _load_pit_corpus()
        c_t, c_d, c_k, c_a = st.columns([2, 2, 1, 1.2])
        tk = c_t.selectbox("Ticker", ds.tickers)
        dt = c_d.date_input("Point-in-Time Cutoff (effective_date ≤ t)", value=pd.Timestamp("2025-06-01").date())
        top_k = c_k.slider("Top-K", 1, 8, 4)
        anon = c_a.checkbox("Anonymize Entities", value=False)
        q = st.text_input("Search Query", "revenue growth operating margin competitive moat debt risk")

        hits = rag.retrieve(q, pd.Timestamp(dt), ticker=tk, top_k=top_k, anonymize=anon)
        if not hits:
            st.info("No public disclosures exist on or before the chosen cutoff date.")
        else:
            st.success(f"Retrieved **{len(hits)}** strictly point-in-time passages (`effective_date ≤ {dt}`) — **0 future leaks.**")
            for h in hits:
                with st.expander(
                    f"[{h.doc_id}] {h.doc_type}  |  {h.effective_date.date()}  |  p.{h.page_no}  |  "
                    f"rerank r={h.rerank_score:.3f}  |  BM25={h.bm25_score:.2f}  |  dense={h.dense_score:.2f}",
                    expanded=True,
                ):
                    st.write(h.text)

    # ---- TAB 4: CG-DCF DISTRIBUTIONAL VALUATION ----
    with tab4:
        ds, rag = _load_pit_corpus()
        c_td, c_dd, c_nm = st.columns([2, 2, 1.5])
        tk_d = c_td.selectbox("DCF Ticker", ds.tickers, key="dcf_tk")
        dt_d = c_dd.date_input("Valuation Date", value=pd.Timestamp("2025-06-01").date(), key="dcf_dt")
        n_mc = c_nm.slider("Monte Carlo Draws", 200, 2000, 800, 200)

        cutoff = pd.Timestamp(dt_d)
        f_row = get_latest_fundamental_asof(ds.fundamentals, tk_d, cutoff)
        if f_row is None:
            st.info("No public financial statement available on or before that date.")
        else:
            ps = rag.retrieve("revenue growth operating margin competitive moat debt risk", cutoff, ticker=tk_d, top_k=4)
            sh = extract_verified_cgdcf_shifts(ps, float(f_row["revenue_growth"]), float(f_row["operating_margin"]))
            px = float(ds.prices.loc[ds.prices.index <= cutoff, tk_d].iloc[-1])
            res = run_cgdcf(f_row, px, sh, n_mc=n_mc)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Market Price", f"₹{res.market_price:,.1f}")
            m2.metric("Point DCF (v1)", f"₹{res.point_iv:,.1f}")
            m3.metric("CG-DCF Median", f"₹{res.iv_median:,.1f}", f"{res.mos_median*100:+.1f}% MoS")
            m4.metric("P10–P90 Band", f"₹{res.iv_p10:,.0f}–{res.iv_p90:,.0f}")
            m5.metric("P(Undervalued)", f"{res.prob_undervalued*100:.1f}%")

            # Draw posterior histogram consistent with returned param_means / param_stds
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
                hf.add_trace(go.Histogram(x=iv_draws, nbinsx=35, marker_color=STEEL, opacity=0.82, name="Posterior IV"))
                hf.add_vline(x=res.market_price, line_color=RED, line_width=2.2, annotation_text=f"Price ₹{res.market_price:,.0f}", annotation_position="top left")
                hf.add_vline(x=res.iv_median, line_color=TEAL, line_width=2.2, line_dash="dash", annotation_text=f"Median ₹{res.iv_median:,.0f}", annotation_position="top right")
                hf.update_layout(title="Posterior Intrinsic Value Distribution P(IV_t | D≤t)", xaxis_title="Intrinsic Value (₹)", height=320, template="plotly_white")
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
                sf.update_layout(title="First-Order Sobol Variance Attribution (%)", yaxis_title="Share of Var(IV)", yaxis_range=[0, 100], height=320, template="plotly_white")
                st.plotly_chart(sf, use_container_width=True)

            st.subheader("Page-Level Quote Provenance Attribution")
            if res.passage_attribution:
                st.dataframe(pd.DataFrame(res.passage_attribution), use_container_width=True, hide_index=True)
            else:
                st.info("No verified passage shifts triggered above the relevance threshold.")

    # ---- TAB 5: METHODOLOGY & HONEST FINDINGS ----
    with tab5:
        st.subheader("Three Defensible Research Contributions")
        st.markdown(
            """
            1. **C1 — DECAF (Decay- and Conflict-Aware Evidential Adaptive Fusion):** Differentiable PyTorch Subjective Logic
               opinions (`Σb_k + u = 1`) with modality-specific exponential decay kernels, asymmetric directional conflict matrix `κ`,
               regime-isolated gating (*RG-ResMoE* rule), and DBF conflict-to-uncertainty reallocation.
            2. **C2 — CG-DCF (Citation-Grounded Distributional DCF):** Maps page-cited, verbatim-verified disclosure spans
               directly to bounded parameter shifts over `(growth, operating_margin, t_moat, wacc)` → Monte Carlo `P(IV_t | D≤t)`
               and Saltelli/Jansen Sobol provenance attribution.
            3. **C3 — Leakage-Audited Evaluation & Counterfactual Faithfulness:** Hard pre-retrieval `effective_date ≤ t`
               filtering, entity/date anonymization hooks (`[CORP_X]`, `[YEAR_T]`), survivorship-safe universe including delisted
               `DIST_SIM`, Indian delivery cost modeling, and four controlled counterfactual tests (`CF-1` to `CF-4`).
            """
        )
        st.subheader("Honest Empirical Takeaways (Including Negative Results)")
        st.markdown(
            """
            - **5-Day Horizon (Timing):** `E10` cut drawdown from **`-28.18% → -2.75%`**, lifted Net Return by **`+13.4 pp`** vs passive `E0`,
              turned Gross Sharpe positive (**`+0.817`** vs `E0 -0.605`), and slashed cost drag by **86%** vs XGBoost (`365 vs 2,654 bps/yr`).
              Breaking regime-gate isolation (`E10-GateIso`) more than doubled ECE (**`0.067 → 0.147`**).
            - **20-Day Horizon (Fundamental Alignment):** `E10` Gross Sharpe climbed to **`+1.461`** (vs Softmax ECAF `E8a -0.735`,
              MSGCA `E8b +0.185`, FinAbstain `E9 -0.118`), and `E10-Conf` achieved **`-0.246` Net Sharpe** (beating `E0 -0.522` net of full STT/slippage).
            - **Transparent Limitations:** `CF-2` achieves **`10.465×` asymmetric discounting** (`stale_fund` discounted far more than `fresh_news`),
              yet `u_fused_jump` is slightly negative (`-0.0036`) because additive pooling absorbs fresh news conviction almost as fast as conflict discounts stale priors.
              Real licensed NSE/BSE filings + post-cutoff paper trading remain the required gate before live capital use.
            """
        )
        st.info("Companion API: run `uvicorn app.api:app --reload` for `/health`, `/rag/query`, `/dcf/evaluate`, and `/ablation/results?horizon=5|20`.")


if __name__ == "__main__":
    render_dashboard()
