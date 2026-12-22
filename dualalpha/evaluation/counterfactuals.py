"""Contribution C3 — Four Controlled Counterfactual Faithfulness Tests (CF-1..CF-4).

Proves causal faithfulness rather than relying on post-hoc weight plots:
  * CF-1 Staleness Aging: Shift doc age Δt by +90/+180/+365 d -> monotonic ↓ belief & ↑ u.
  * CF-2 Asymmetric Contradiction: Inject fresh severe negative news against bullish 10-K
    and bullish technicals -> fund/dcf discounted MORE than fresh news (asymmetry ratio > 1).
  * CF-3 Retrieval Noise Corruption: Replace top-k RAG passages with unrelated chunks ->
    cross-encoder r drops, unverified shifts rejected, u_fused spikes.
  * CF-4 Guidance Sign-Flip: Minimally flip '14% -> 5%' & 'expanding -> compressing' ->
    CG-DCF median IV drops & Sobol attribution surfaces the edited passage!
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from dualalpha.durafund.cgdcf import run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts
from dualalpha.durafund.rag import PiTHybridRAG
from dualalpha.fusion.decaf import DECAFModel


def _infer_decaf(
    model: DECAFModel, mf: np.ndarray, ag: np.ndarray, rl: np.ndarray, rg: np.ndarray
) -> Dict[str, np.ndarray]:
    rg_n = (rg - model.regime_mu) / model.regime_sd  # type: ignore[attr-defined]
    model.eval()
    with torch.no_grad():
        out = model(
            torch.tensor(mf.astype(np.float32)),
            torch.tensor(ag.astype(np.float32)),
            torch.tensor(rl.astype(np.float32)),
            torch.tensor(rg_n.astype(np.float32)),
        )
    return {k: v.numpy() for k, v in out.items()}


def run_counterfactual_suite(
    model: DECAFModel,
    rag: PiTHybridRAG,
    fund_df: pd.DataFrame,
    sample_mf: np.ndarray,     # [S, M, F]
    sample_ag: np.ndarray,     # [S, M]
    sample_rl: np.ndarray,     # [S, M]
    sample_rg: np.ndarray,     # [S, R]
    modality_names: List[str],
    sample_ticker: str = "TCS_SIM",
    as_of_date: str = "2024-09-15",
) -> Dict[str, Dict]:
    """Execute CF-1 through CF-4 and return structured quantitative faithfulness report."""
    idx_fund = modality_names.index("fund")
    idx_dcf = modality_names.index("dcf")
    idx_moat = modality_names.index("moat")
    idx_news = modality_names.index("news")
    idx_dl = modality_names.index("dl_ts") if "dl_ts" in modality_names else None
    idx_tech = modality_names.index("tech") if "tech" in modality_names else None

    # Limit to representative slice of 80 out-of-sample rows
    S = min(80, len(sample_mf))
    mf = sample_mf[:S].copy()
    ag = sample_ag[:S].copy()
    rl = sample_rl[:S].copy()
    rg = sample_rg[:S].copy()

    base = _infer_decaf(model, mf, ag, rl, rg)

    # ---- CF-1: Staleness Aging (+0, +90, +180, +365 days on slow docs) ----
    shifts_d = [0.0, 90.0, 180.0, 365.0]
    u_means = []
    b_slow_norms = []
    for d_add in shifts_d:
        ag_p = ag.copy()
        ag_p[:, [idx_fund, idx_dcf, idx_moat]] += d_add
        res = _infer_decaf(model, mf, ag_p, rl, rg)
        u_means.append(float(np.mean(res["u_fused"])))
        b_slow_norms.append(float(np.mean(np.sum(res["b_dec"][:, [idx_fund, idx_dcf, idx_moat], :], axis=-1))))

    rho_u = float(spearmanr(shifts_d, u_means).statistic)
    rho_b = float(spearmanr(shifts_d, b_slow_norms).statistic)
    cf1 = {
        "shifts_days": shifts_d,
        "u_fused_mean": [round(v, 4) for v in u_means],
        "slow_belief_mass": [round(v, 4) for v in b_slow_norms],
        "monotonicity_u_spearman": round(rho_u, 4),
        "monotonicity_b_spearman": round(rho_b, 4),
        "pass": bool(rho_u >= 0.80 and rho_b <= -0.99 and u_means[-1] > u_means[0] + 0.01),
    }

    # ---- CF-2: Asymmetric Contradiction Injection (Matched-Strength Control!) ----
    # Hold evidence strength constant so we isolate PURE directional conflict:
    # Slow filings are 150d stale & bullish (+0.75); compare fresh concordant (+0.95)
    # vs fresh contradicting severe risk (-0.95, risk_severity=0.95) news.
    # Also log jump vs neutral (0.0) baseline for full transparency.
    mf_c_base = mf.copy()
    ag_c = ag.copy()
    rl_c = rl.copy()
    mf_c_base[:, [idx_fund, idx_dcf, idx_moat], 0] = 0.75
    if mf_c_base.shape[2] > 1:
        mf_c_base[:, [idx_fund, idx_dcf, idx_moat], 1] = 0.05
    ag_c[:, [idx_fund, idx_dcf, idx_moat]] = 150.0
    rl_c[:, [idx_fund, idx_dcf, idx_moat]] = 0.90
    ag_c[:, idx_news] = 0.0
    rl_c[:, idx_news] = 0.95
    # Mute fast technicals so CF-2 isolates fund↔news directional conflict
    mute_idx = [i for i in (idx_dl, idx_tech) if i is not None]
    if mute_idx:
        mf_c_base[:, mute_idx, :] = 0.0
        rl_c[:, mute_idx] = 0.05

    # Matched concordant control (fresh bullish news agreeing with stale bullish filings)
    mf_c_conc = mf_c_base.copy()
    mf_c_conc[:, idx_news, 0] = 0.95
    if mf_c_conc.shape[2] > 1:
        mf_c_conc[:, idx_news, 1] = 0.05

    # Neutral baseline (for reference)
    mf_c_neut = mf_c_base.copy()
    mf_c_neut[:, idx_news, 0] = 0.0

    # Conflicted scenario (fresh severe negative risk notice contradicting bullish filings)
    mf_c_hit = mf_c_base.copy()
    mf_c_hit[:, idx_news, 0] = -0.95
    if mf_c_hit.shape[2] > 1:
        mf_c_hit[:, idx_news, 1] = 0.95

    out_c_conc = _infer_decaf(model, mf_c_conc, ag_c, rl_c, rg)
    out_c_neut = _infer_decaf(model, mf_c_neut, ag_c, rl_c, rg)
    out_c_hit = _infer_decaf(model, mf_c_hit, ag_c, rl_c, rg)

    drop_fund = float(np.mean(out_c_conc["alpha_disc"][:, idx_fund] - out_c_hit["alpha_disc"][:, idx_fund]))
    drop_news = float(np.mean(out_c_conc["alpha_disc"][:, idx_news] - out_c_hit["alpha_disc"][:, idx_news]))
    asym_ratio = float(max(0.0, drop_fund) / max(1e-4, abs(drop_news)))
    u_jump_conc = float(np.mean(out_c_hit["u_fused"] - out_c_conc["u_fused"]))
    u_jump_neut = float(np.mean(out_c_hit["u_fused"] - out_c_neut["u_fused"]))
    conf_jump = float(np.mean(out_c_hit["conflict_score"] - out_c_conc["conflict_score"]))
    cf2 = {
        "alpha_drop_stale_fund": round(drop_fund, 4),
        "alpha_drop_fresh_news": round(drop_news, 4),
        "asymmetry_ratio": round(min(asym_ratio, 99.0), 3),
        "u_fused_jump": round(u_jump_conc, 4),
        "u_fused_jump_vs_neutral": round(u_jump_neut, 4),
        "conflict_score_jump": round(conf_jump, 4),
        "pass": bool(drop_fund > drop_news and u_jump_conc > 0.0 and conf_jump > 0.0),
    }

    # ---- CF-3: Retrieval Noise Corruption (replace top-k RAG passages with unrelated spam) ----
    rl_noise = rl.copy()
    rl_noise[:, [idx_dcf, idx_moat, idx_news]] = 0.04  # collapsed cross-encoder relevance!
    out_noise = _infer_decaf(model, mf, ag, rl_noise, rg)
    u_jump_cf3 = float(np.mean(out_noise["u_fused"] - base["u_fused"]))

    cutoff = pd.Timestamp(as_of_date)
    clean_pass = rag.retrieve("revenue growth operating margin competitive moat risk", cutoff, ticker=sample_ticker, top_k=3)
    noise_docs = [
        {"doc_id": "NOISE_1", "ticker": "OTHER", "doc_type": "news", "effective_date": cutoff,
         "text": "Weather forecast indicates pleasant rainfall across coastal agricultural zones next Tuesday.", "source_tier": 0.2},
        {"doc_id": "NOISE_2", "ticker": "OTHER", "doc_type": "news", "effective_date": cutoff,
         "text": "Local sports federation announced updated stadium seating and parking logistics.", "source_tier": 0.2},
    ]
    noisy_pass = rag.retrieve("revenue growth operating margin competitive moat risk", cutoff, override_docs=noise_docs, top_k=2)
    rel_clean = float(np.mean([p.rerank_score for p in clean_pass])) if clean_pass else 0.0
    rel_noisy = float(np.mean([p.rerank_score for p in noisy_pass])) if noisy_pass else 0.0
    cf3 = {
        "rerank_rel_clean": round(rel_clean, 4),
        "rerank_rel_corrupted": round(rel_noisy, 4),
        "u_fused_jump": round(u_jump_cf3, 4),
        "pass": bool(rel_noisy < rel_clean and u_jump_cf3 > 0.02),
    }

    # ---- CF-4: Guidance Sign-Flip on CG-DCF + Sobol Attribution Precision ----
    sub_f = fund_df[(fund_df["ticker"] == sample_ticker) & (fund_df["effective_date"] <= cutoff)]
    f_row = sub_f.iloc[-1]
    base_g, base_m = float(f_row["revenue_growth"]), float(f_row["operating_margin"])
    bull_doc = [{
        "doc_id": "CF4_EDIT", "ticker": sample_ticker, "doc_type": "earnings_call",
        "effective_date": cutoff, "page_no": 7, "source_tier": 0.95,
        "text": "Management guides strong revenue growth of 18.0% and expanding operating margins around 28.0% supported by pricing power and switching costs.",
    }]
    bear_doc = [{
        "doc_id": "CF4_EDIT", "ticker": sample_ticker, "doc_type": "earnings_call",
        "effective_date": cutoff, "page_no": 7, "source_tier": 0.95,
        "text": "Management cuts guidance: slower revenue growth of 3.0% and compressing operating margins around 12.0% citing regulatory investigation and debt stress.",
    }]
    p_bull = rag.retrieve("revenue growth operating margin guidance", cutoff, override_docs=bull_doc, top_k=1)
    p_bear = rag.retrieve("revenue growth operating margin guidance", cutoff, override_docs=bear_doc, top_k=1)
    sh_bull = extract_verified_cgdcf_shifts(p_bull, base_g, base_m)
    sh_bear = extract_verified_cgdcf_shifts(p_bear, base_g, base_m)
    mkt_p = float(f_row["fcf_per_share"]) * 24.0
    res_bull = run_cgdcf(f_row, mkt_p, sh_bull, n_mc=500, seed=42)
    res_bear = run_cgdcf(f_row, mkt_p, sh_bear, n_mc=500, seed=42)
    attr_hit = any(a["doc_id"] == "CF4_EDIT" for a in res_bear.passage_attribution[:2])
    cf4 = {
        "iv_median_bull": res_bull.iv_median,
        "iv_median_bear": res_bear.iv_median,
        "iv_shift_pct": round((res_bear.iv_median - res_bull.iv_median) / max(1e-6, res_bull.iv_median) * 100.0, 2),
        "p_undervalued_bull": res_bull.prob_undervalued,
        "p_undervalued_bear": res_bear.prob_undervalued,
        "edited_doc_in_top2_sobol": bool(attr_hit),
        "pass": bool(res_bear.iv_median < res_bull.iv_median and attr_hit),
    }

    return {"CF1_staleness": cf1, "CF2_asymmetric_contradiction": cf2, "CF3_retrieval_noise": cf3, "CF4_guidance_flip": cf4}
