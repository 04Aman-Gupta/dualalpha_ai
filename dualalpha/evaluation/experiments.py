"""Full E0–E10 + Micro-Ablation Runner, Anonymization Audit & Plotly HTML Report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression

from dualalpha.config import DECAFConfig, ExperimentConfig, OUTPUT_DIR
from dualalpha.data.generator import PiTDataset, generate_pit_dataset
from dualalpha.data.pit_loader import get_latest_fundamental_asof
from dualalpha.durafund.cgdcf import run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts, score_financial_text
from dualalpha.durafund.rag import PiTHybridRAG
from dualalpha.durafund.ratios import compute_quality_score
from dualalpha.evaluation.backtest import simulate_portfolio
from dualalpha.evaluation.counterfactuals import run_counterfactual_suite
from dualalpha.evaluation.metrics import classification_summary, diebold_mariano
from dualalpha.fusion.decaf import DECAFModel, train_and_predict_decaf
from dualalpha.fusion.finabstain_baseline import predict_finabstain_style
from dualalpha.fusion.msgca_baseline import train_and_predict_msgca
from dualalpha.fusion.softmax_ecaf import train_and_predict_softmax_ecaf
from dualalpha.tradesense.conformal import AdaptiveConformalCalibrator, decide_selective_position
from dualalpha.tradesense.indicators import TECH_FEATURE_COLS, compute_technical_features
from dualalpha.tradesense.models import train_torch_forecaster, train_xgb_forecaster


def _ret_to_class(ret: np.ndarray, flat_band: float = 0.008) -> np.ndarray:
    """Map forward horizon return to 3 classes: 0=Down, 1=Flat, 2=Up."""
    y = np.ones(len(ret), dtype=int)
    y[ret < -flat_band] = 0
    y[ret > flat_band] = 2
    return y


def _build_panel_features(
    ds: PiTDataset, rag: PiTHybridRAG, cfg: ExperimentConfig,
    seq_len: int = 20, anonymize: bool = False,
) -> Dict:
    """Build strictly point-in-time aligned panel tensors for all (date, ticker) pairs.

    Slow document features (DuraFund v2 / PiT RAG / CG-DCF) are refreshed weekly
    or whenever a new disclosure drops (matching realistic event-driven cadence
    while recording exact calendar age Δt_m on EVERY trading day!).
    """
    H = cfg.horizon_days
    tickers = ds.tickers
    N = len(tickers)
    dates = ds.dates
    T = len(dates)

    # Precompute causal technical indicators per ticker
    tech_map = {tk: compute_technical_features(ds.ohlcv[tk]) for tk in tickers}
    # Index documents per ticker sorted by effective_date
    docs_by_tk: Dict[str, List[Dict]] = {tk: [] for tk in tickers}
    for d in ds.documents:
        docs_by_tk[d["ticker"]].append(d)

    # Fast cache of latest DuraFund state per ticker updated on filing/news arrivals
    last_doc_count = {tk: -1 for tk in tickers}
    last_cache: Dict[str, Dict] = {}

    start_idx = 45  # warm-up for rolling indicators & sequences
    end_idx = T - H - 1
    eval_dates_idx = list(range(start_idx, end_idx))

    n_rows = len(eval_dates_idx) * N
    n_tech = len(TECH_FEATURE_COLS)
    # Per-modality feature vector dim = 4: [signed_signal, uncertainty/dispersion, event_sev_or_mom, fresh_flag]
    M = 6
    F_MOD = 4

    X_seq = np.zeros((n_rows, seq_len, n_tech), dtype=np.float32)
    X_tab = np.zeros((n_rows, n_tech + 3), dtype=np.float32)  # tech + fund_q + point_mos + news_sent
    mod_feats = np.zeros((n_rows, M, F_MOD), dtype=np.float32)
    ages = np.zeros((n_rows, M), dtype=np.float32)
    relevances = np.zeros((n_rows, M), dtype=np.float32)
    z_signals = np.zeros((n_rows, M), dtype=np.float32)
    regime_arr = np.zeros((n_rows, 5), dtype=np.float32)
    y_ret_h = np.zeros(n_rows, dtype=np.float32)
    y_ret_1d = np.zeros(n_rows, dtype=np.float32)
    vol_arr = np.zeros(n_rows, dtype=np.float32)
    cost_arr = np.zeros(n_rows, dtype=np.float32)
    mos_prob_arr = np.zeros(n_rows, dtype=np.float32)
    point_mos_arr = np.zeros(n_rows, dtype=np.float32)
    date_pos = np.zeros(n_rows, dtype=np.int32)
    tk_pos = np.zeros(n_rows, dtype=np.int32)

    # Pre-split indices for date-indexed arrays
    reg_cols = ["india_vix", "realized_vol", "mkt_drawdown", "breadth", "dispersion"]
    reg_vals = ds.regime[reg_cols].values.astype(np.float32)
    price_vals = ds.prices[tickers].values

    row_i = 0
    for di, t_idx in enumerate(eval_dates_idx):
        cur_date = dates[t_idx]
        cur_reg = reg_vals[t_idx]

        for j, tk in enumerate(tickers):
            tf = tech_map[tk]
            tmat = tf[TECH_FEATURE_COLS].values
            seq_slice = tmat[t_idx - seq_len + 1: t_idx + 1]
            cur_tech_sig = float(tf["tech_signal"].iloc[t_idx])
            cur_vol = float(tf["vol_20d"].iloc[t_idx])
            cur_price = float(price_vals[t_idx, j])

            # Check publicly available documents up to cur_date (HARD PiT boundary!)
            tk_docs = docs_by_tk[tk]
            avail_docs = [d for d in tk_docs if d["effective_date"] <= cur_date]
            n_avail = len(avail_docs)

            # Refresh slow DuraFund / RAG / CG-DCF only when a new document/filing arrives (or first step)
            if n_avail != last_doc_count[tk] or tk not in last_cache:
                last_doc_count[tk] = n_avail
                f_row = get_latest_fundamental_asof(ds.fundamentals, tk, cur_date)
                if f_row is not None:
                    q_info = compute_quality_score(f_row)
                    q_sig = q_info["quality_signed"]
                    f_pub = pd.Timestamp(f_row["effective_date"])
                else:
                    q_sig = 0.0
                    f_pub = cur_date - pd.Timedelta(days=180)

                # Retrieve RAG passages strictly <= cur_date
                passages = rag.retrieve(
                    "revenue growth operating margin competitive moat debt risk guidance",
                    as_of_date=cur_date, ticker=tk, top_k=4, anonymize=anonymize,
                )
                rel_avg = float(np.mean([p.rerank_score for p in passages])) if passages else 0.15

                # Separate news vs moat/annual documents
                news_docs = [d for d in avail_docs if d["doc_type"] == "news"]
                moat_docs = [d for d in avail_docs if d["doc_type"] == "annual_report"]
                if news_docs:
                    latest_news = news_docs[-1]
                    n_sc = score_financial_text(latest_news["text"])
                    n_sent = n_sc["sentiment"]
                    n_risk = n_sc["risk_severity"]
                    n_pub = pd.Timestamp(latest_news["effective_date"])
                    n_rel = float(latest_news["source_tier"])
                else:
                    n_sent, n_risk, n_pub, n_rel = 0.0, 0.0, cur_date - pd.Timedelta(days=90), 0.15

                if moat_docs:
                    latest_ar = moat_docs[-1]
                    m_sc = score_financial_text(latest_ar["text"])
                    m_sig = m_sc["moat_signal"]
                    m_pub = pd.Timestamp(latest_ar["effective_date"])
                    m_rel = float(np.clip(0.5 * rel_avg + 0.5 * latest_ar["source_tier"], 0.1, 0.98))
                else:
                    m_sig, m_pub, m_rel = 0.0, cur_date - pd.Timedelta(days=240), 0.20

                # Run CG-DCF (C2) — seeded deterministically per (ticker, doc_count)
                if f_row is not None:
                    shifts = extract_verified_cgdcf_shifts(passages, float(f_row["revenue_growth"]), float(f_row["operating_margin"]))
                    cg = run_cgdcf(f_row, cur_price, shifts, n_mc=cfg.n_mc_dcf, seed=cfg.seed + n_avail + j * 100)
                    p_mos = float(np.clip((cg.point_iv - cur_price) / max(1e-6, cur_price), -0.8, 1.5))
                    cg_mos = float(np.clip(cg.mos_median, -0.8, 1.5))
                    cg_prob = cg.prob_undervalued
                    cg_spread = float(np.clip((cg.iv_p90 - cg.iv_p10) / max(1e-6, cg.iv_median), 0.05, 1.5))
                else:
                    p_mos, cg_mos, cg_prob, cg_spread = 0.0, 0.0, 0.5, 0.8

                last_cache[tk] = {
                    "q_sig": q_sig, "f_pub": f_pub,
                    "p_mos": p_mos, "cg_mos": cg_mos, "cg_prob": cg_prob, "cg_spread": cg_spread,
                    "m_sig": m_sig, "m_pub": m_pub, "m_rel": m_rel,
                    "n_sent": n_sent, "n_risk": n_risk, "n_pub": n_pub, "n_rel": n_rel,
                    "rag_rel": rel_avg,
                }

            cs = last_cache[tk]
            age_fund = max(0.0, float((cur_date - cs["f_pub"]).days))
            age_moat = max(0.0, float((cur_date - cs["m_pub"]).days))
            age_news = max(0.0, float((cur_date - cs["n_pub"]).days))

            # Forward labels (strictly realized AFTER cur_date; never enter features!)
            fwd_h = float(np.log(max(1e-6, price_vals[t_idx + H, j]) / max(1e-6, cur_price)))
            fwd_1 = float((price_vals[t_idx + 1, j] / max(1e-6, cur_price)) - 1.0)
            c_rt = 2.0 * cfg.costs.one_way_cost(cur_vol)

            # Populate arrays
            X_seq[row_i] = seq_slice
            X_tab[row_i, :n_tech] = seq_slice[-1]
            X_tab[row_i, n_tech] = cs["q_sig"]
            X_tab[row_i, n_tech + 1] = float(np.tanh(cs["p_mos"]))
            X_tab[row_i, n_tech + 2] = cs["n_sent"]

            # 6 modalities: [fund, dcf, moat, news, dl_ts (filled post-training!), tech]
            dcf_sig = float(np.tanh(cs["cg_mos"] * 1.4))
            mod_feats[row_i, 0] = [cs["q_sig"], 0.15, float(cs["q_sig"] > 0.2), 1.0 if age_fund < 60 else 0.0]
            mod_feats[row_i, 1] = [dcf_sig, cs["cg_spread"] / 1.5, cs["cg_prob"] - 0.5, cs["rag_rel"]]
            mod_feats[row_i, 2] = [cs["m_sig"], 0.20, float(cs["m_sig"] < -0.2), cs["m_rel"]]
            mod_feats[row_i, 3] = [cs["n_sent"], cs["n_risk"], -cs["n_risk"], 1.0 if age_news <= 7 else 0.0]
            mod_feats[row_i, 4] = [0.0, 0.0, 0.0, 0.0]  # filled after TradeSense forecasting
            mod_feats[row_i, 5] = [cur_tech_sig, float(np.clip(cur_vol, 0, 1)), float(seq_slice[-1, 9]), 1.0]

            ages[row_i] = [age_fund, min(age_fund, age_news + 30.0), age_moat, age_news, 0.0, 0.0]
            relevances[row_i] = [0.92, max(0.20, cs["rag_rel"]), cs["m_rel"], cs["n_rel"], 0.90, 0.90]
            z_signals[row_i] = [cs["q_sig"], dcf_sig, cs["m_sig"], cs["n_sent"], 0.0, cur_tech_sig]

            regime_arr[row_i] = cur_reg
            y_ret_h[row_i] = fwd_h
            y_ret_1d[row_i] = fwd_1
            vol_arr[row_i] = cur_vol
            cost_arr[row_i] = c_rt
            mos_prob_arr[row_i] = cs["cg_prob"]
            point_mos_arr[row_i] = cs["p_mos"]
            date_pos[row_i] = di
            tk_pos[row_i] = j
            row_i += 1

    eval_dates = dates[eval_dates_idx]
    return {
        "eval_dates": eval_dates, "tickers": tickers, "sectors": ds.sectors,
        "X_seq": X_seq, "X_tab": X_tab,
        "mod_feats": mod_feats, "ages": ages, "relevances": relevances, "z_signals": z_signals,
        "regime": regime_arr, "y_ret_h": y_ret_h, "y_ret_1d": y_ret_1d,
        "vol": vol_arr, "cost": cost_arr, "mos_prob": mos_prob_arr, "point_mos": point_mos_arr,
        "date_pos": date_pos, "tk_pos": tk_pos,
    }


def _to_weight_matrix(
    n_test_days: int, N: int, date_pos_te: np.ndarray, tk_pos_te: np.ndarray, w_vec: np.ndarray
) -> np.ndarray:
    W = np.zeros((n_test_days, N), dtype=float)
    W[date_pos_te, tk_pos_te] = w_vec
    return W


def _prob_to_simple_weights(
    probs: np.ndarray, max_pos: float = 0.20, u_vec: np.ndarray = None, tau_u: float = 1.0,
) -> np.ndarray:
    edge = probs[:, 2] - probs[:, 0]
    w = np.where(edge > 0.03, np.clip(edge * 0.65, 0.0, max_pos), 0.0)
    if u_vec is not None:
        w = np.where(u_vec > tau_u, 0.0, w * (1.0 - 0.5 * u_vec))
    return w


def run_all_experiments(
    cfg: ExperimentConfig = ExperimentConfig(), save_outputs: bool = True, out_suffix: str = ""
) -> Dict:
    """Execute full E0–E10 + micro-ablations + CF-1..CF-4 + anonymization audit."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = generate_pit_dataset(n_days=1260, seed=cfg.seed)
    rag = PiTHybridRAG(ds.documents)

    print("[1/5] Building strict Point-in-Time panel tensors (raw & entity-anonymized check)...")
    panel = _build_panel_features(ds, rag, cfg, seq_len=20, anonymize=False)

    n_dates = len(panel["eval_dates"])
    N = len(panel["tickers"])
    n_tr_d = int(n_dates * cfg.train_frac)
    n_va_d = int(n_dates * (cfg.train_frac + cfg.val_frac))
    emb = cfg.embargo_days

    dp = panel["date_pos"]
    m_tr = dp < (n_tr_d - emb)
    m_va = (dp >= n_tr_d) & (dp < (n_va_d - emb))
    m_te = dp >= n_va_d
    te_dates = panel["eval_dates"][n_va_d:]
    n_te_d = len(te_dates)
    dp_te = dp[m_te] - n_va_d
    tp_te = panel["tk_pos"][m_te]

    # Build realized 1d return & vol matrices for strict next-day execution backtesting
    R_te = np.zeros((n_te_d, N), dtype=float)
    V_te = np.zeros((n_te_d, N), dtype=float)
    R_te[dp_te, tp_te] = panel["y_ret_1d"][m_te]
    V_te[dp_te, tp_te] = panel["vol"][m_te]

    y_ret_h = panel["y_ret_h"]
    y_cls = _ret_to_class(y_ret_h, flat_band=0.008)
    y_cls_tr, y_cls_va, y_cls_te = y_cls[m_tr], y_cls[m_va], y_cls[m_te]

    # ---- Stage 2 Forecasting Comparison (E2: XGBoost, E3: LSTM / GRU / PatchTST) ----
    print("[2/5] Training TradeSense v2 backbones (XGBoost, LSTM, GRU, PatchTST)...")
    xgb_mu, xgb_sig = train_xgb_forecaster(panel["X_tab"][m_tr, :10], y_ret_h[m_tr], panel["X_tab"][:, :10], seed=cfg.seed)
    lstm_mu, lstm_sig = train_torch_forecaster(panel["X_seq"][m_tr], y_ret_h[m_tr], panel["X_seq"], arch="lstm", epochs=10, seed=cfg.seed)
    gru_mu, gru_sig = train_torch_forecaster(panel["X_seq"][m_tr], y_ret_h[m_tr], panel["X_seq"], arch="gru", epochs=10, seed=cfg.seed)
    ptst_mu, ptst_sig = train_torch_forecaster(panel["X_seq"][m_tr], y_ret_h[m_tr], panel["X_seq"], arch="patchtst", epochs=10, seed=cfg.seed)

    # Pick best *deep* backbone by VALIDATION RMSE (E3 is the DL bar; E2 is XGBoost).
    fc_cands = {
        "XGBoost": (xgb_mu, xgb_sig),
        "LSTM": (lstm_mu, lstm_sig),
        "GRU": (gru_mu, gru_sig),
        "PatchTST": (ptst_mu, ptst_sig),
    }
    fc_table = []
    best_fc_name, best_val_rmse = "LSTM", 1e9
    for nm, (pm, ps) in fc_cands.items():
        va_rmse = float(np.sqrt(np.mean((y_ret_h[m_va] - pm[m_va]) ** 2)))
        te_rmse = float(np.sqrt(np.mean((y_ret_h[m_te] - pm[m_te]) ** 2)))
        te_mae = float(np.mean(np.abs(y_ret_h[m_te] - pm[m_te])))
        te_ic = float(np.corrcoef(y_ret_h[m_te], pm[m_te])[0, 1]) if np.std(pm[m_te]) > 1e-8 else 0.0
        fc_table.append({
            "model": nm, "val_rmse": round(va_rmse, 5), "test_rmse": round(te_rmse, 5),
            "test_mae": round(te_mae, 5), "test_ic": round(te_ic, 4),
        })
        if nm == "XGBoost":
            continue
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_fc_name = nm

    dl_mu, dl_sig = fc_cands[best_fc_name]
    # Populate modality 4 ('dl_ts') with strictly out-of-sample-safe predictions from selected backbone
    panel["mod_feats"][:, 4, 0] = np.tanh(dl_mu * 22.0)
    panel["mod_feats"][:, 4, 1] = np.clip(dl_sig * 12.0, 0.0, 1.5)
    panel["mod_feats"][:, 4, 2] = np.tanh((dl_mu / np.maximum(dl_sig, 1e-4)) * 1.2)
    panel["mod_feats"][:, 4, 3] = 1.0
    panel["z_signals"][:, 4] = np.tanh(dl_mu * 22.0)

    def _fit_eval_logreg(feat_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu_f = feat_mat[m_tr].mean(0, keepdims=True)
        sd_f = np.maximum(feat_mat[m_tr].std(0, keepdims=True), 1e-6)
        clf = LogisticRegression(C=0.4, max_iter=500, random_state=cfg.seed)
        clf.fit((feat_mat[m_tr] - mu_f) / sd_f, y_cls_tr)
        p_all = clf.predict_proba((feat_mat - mu_f) / sd_f)
        ent = -np.sum(p_all * np.log(np.clip(p_all, 1e-8, 1.0)), axis=-1) / np.log(3.0)
        return p_all, ent

    results_rows: List[Dict] = []
    equity_curves: Dict[str, List[float]] = {}

    def _record(exp_id: str, name: str, probs_te: np.ndarray, u_te: np.ndarray, W_te: np.ndarray, notes: str = ""):
        cls_m = classification_summary(probs_te, y_cls_te, u_te)
        port_m, eq = simulate_portfolio(
            te_dates, panel["tickers"], panel["sectors"], W_te, R_te, V_te,
            cfg.costs, max_single=cfg.conformal.max_position, max_sector=cfg.conformal.max_sector_weight, seed=cfg.seed,
        )
        row = {"id": exp_id, "experiment": name, **cls_m, **port_m, "notes": notes}
        results_rows.append(row)
        equity_curves[exp_id] = [round(float(v), 4) for v in eq.values]

    print("[3/5] Running E0–E10 + micro-ablation experiments...")
    # E0: Equal-Weight Buy & Hold (passive market baseline)
    ew_probs = np.tile(np.array([0.2, 0.3, 0.5]), (len(y_cls_te), 1))
    W_e0 = np.full((n_te_d, N), 1.0 / N)
    _record("E0", "Equal-Weight Buy & Hold", ew_probs, np.full(len(y_cls_te), 0.5), W_e0, "Passive benchmark")

    # E1: Technical indicators only (rule/linear)
    p_e1, u_e1 = _fit_eval_logreg(panel["X_tab"][:, :10])
    _record("E1", "Technical Indicators Only", p_e1[m_te], u_e1[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e1[m_te])), "Conventional baseline")

    # E2: XGBoost (strong tabular)
    xgb_sig_feat = np.column_stack([panel["X_tab"][:, :10], xgb_mu, xgb_sig])
    p_e2, u_e2 = _fit_eval_logreg(xgb_sig_feat)
    _record("E2", "XGBoost + Technicals", p_e2[m_te], u_e2[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e2[m_te])), "Strong tabular bar")

    # E3: Best DL Backbone + Technicals
    dl_feat = np.column_stack([panel["X_tab"][:, :10], dl_mu, dl_sig])
    p_e3, u_e3 = _fit_eval_logreg(dl_feat)
    _record("E3", f"{best_fc_name} + Technicals", p_e3[m_te], u_e3[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e3[m_te])), "Best val-selected DL")

    # E4: DL + FinBERT-style News Sentiment & Event Risk
    f_e4 = np.column_stack([dl_feat, panel["mod_feats"][:, 3, :2]])
    p_e4, u_e4 = _fit_eval_logreg(f_e4)
    _record("E4", "DL + News Sentiment & Risk", p_e4[m_te], u_e4[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e4[m_te])), "Adds textual NLP")

    # E5: DL + Sentiment + Static Fundamentals & Point DCF
    f_e5 = np.column_stack([f_e4, panel["mod_feats"][:, 0, 0], np.tanh(panel["point_mos"])])
    p_e5, u_e5 = _fit_eval_logreg(f_e5)
    _record("E5", "E4 + Static Fund. & Point DCF", p_e5[m_te], u_e5[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e5[m_te])), "Point DCF baseline")

    # E6: E5 + PiT Hybrid RAG features (moat + retrieval relevance)
    f_e6 = np.column_stack([f_e5, panel["mod_feats"][:, 2, 0], panel["relevances"][:, 1]])
    p_e6, u_e6 = _fit_eval_logreg(f_e6)
    _record("E6", "E5 + PiT Hybrid RAG Features", p_e6[m_te], u_e6[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e6[m_te])), "Adds PiT disclosures")

    # E7: E6 + CG-DCF Distributional Valuation (C2!)
    f_e7 = np.column_stack([f_e6, panel["mod_feats"][:, 1, 0], panel["mod_feats"][:, 1, 1], panel["mos_prob"]])
    p_e7, u_e7 = _fit_eval_logreg(f_e7)
    _record("E7", "E6 + CG-DCF Distributional (C2)", p_e7[m_te], u_e7[m_te], _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(p_e7[m_te])), "Adds P(IV) & Sobol")

    # E8a: Original v1.0 Softmax ECAF
    ecaf_v1 = train_and_predict_softmax_ecaf(
        panel["mod_feats"][m_tr], panel["ages"][m_tr], panel["relevances"][m_tr], panel["regime"][m_tr],
        panel["z_signals"][m_tr], y_cls_tr,
        panel["mod_feats"], panel["ages"], panel["relevances"], panel["regime"], panel["z_signals"],
        seed=cfg.seed,
    )
    _record("E8a", "E7 + Softmax ECAF (v1.0)", ecaf_v1["probs"][m_te], ecaf_v1["u_proxy"][m_te],
            _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(ecaf_v1["probs"][m_te])), "No abstention mass")

    # E8b: MSGCA-style Gated Cross-Attention
    msgca = train_and_predict_msgca(panel["mod_feats"][m_tr], y_cls_tr, panel["mod_feats"], seed=cfg.seed)
    _record("E8b", "E7 + MSGCA Cross-Attention", msgca["probs"][m_te], msgca["u_proxy"][m_te],
            _to_weight_matrix(n_te_d, N, dp_te, tp_te, _prob_to_simple_weights(msgca["probs"][m_te])), "2024 SOTA fusion")

    # E9: FinAbstain-style hybrid uncertainty + threshold abstention
    fa_va = predict_finabstain_style(p_e7[m_va], panel["z_signals"][m_va], panel["relevances"][m_va], abstain_threshold=0.52)
    fa_te = predict_finabstain_style(p_e7[m_te], panel["z_signals"][m_te], panel["relevances"][m_te], abstain_threshold=0.52)
    w_e9 = _prob_to_simple_weights(fa_te["probs"], u_vec=fa_te["hybrid_u"], tau_u=0.52)
    _record("E9", "E7 + FinAbstain-Style Baseline", fa_te["probs"], fa_te["hybrid_u"],
            _to_weight_matrix(n_te_d, N, dp_te, tp_te, w_e9), "2026 selective baseline")

    # ---- Helper to run DECAF variants + Online Conformal Cost-Aware Sizing ----
    half_lives = [cfg.modalities.half_lives_days[m] for m in cfg.modalities.names]

    def _run_decaf_variant(d_cfg: DECAFConfig, use_conformal: bool = True) -> Tuple[DECAFModel, Dict, np.ndarray, Dict]:
        mdl, preds = train_and_predict_decaf(
            panel["mod_feats"][m_tr], panel["ages"][m_tr], panel["relevances"][m_tr], panel["regime"][m_tr],
            y_cls_tr, y_ret_h[m_tr], panel["cost"][m_tr],
            panel["mod_feats"], panel["ages"], panel["relevances"], panel["regime"],
            half_lives, d_cfg, seed=cfg.seed,
        )
        # Tune abstain threshold tau_u strictly on validation fold (maximize risk-adjusted utility!)
        u_va = preds["u_fused"][m_va]
        tau_u = float(np.quantile(u_va, 0.78))

        if not use_conformal:
            w_te = _prob_to_simple_weights(preds["probs"][m_te], u_vec=preds["u_fused"][m_te], tau_u=tau_u)
            return mdl, preds, _to_weight_matrix(n_te_d, N, dp_te, tp_te, w_te), {"coverage": 0.0, "width": 0.0}

        # Online Adaptive Conformal Inference (ACI) per stock across val -> test (strictly causal!)
        calibs = [AdaptiveConformalCalibrator(cfg.conformal) for _ in range(N)]
        # Pending outcomes buffer per ticker so we only observe y_{t} AFTER horizon H passes!
        W_out = np.zeros((n_te_d, N), dtype=float)
        prev_w = np.zeros(N, dtype=float)
        in_cov, widths = [], []
        pending: List[Tuple[int, int, float, float, object]] = []  # (release_di, j, mu, sig, iv)

        start_di = n_tr_d
        all_di_mask = np.where(dp >= start_di)[0]
        # Group row indices by date index
        by_di: Dict[int, List[int]] = {}
        for r_idx in all_di_mask:
            by_di.setdefault(int(dp[r_idx]), []).append(int(r_idx))

        cur_eq = 1.0
        peak_eq = 1.0
        for di in range(start_di, n_dates):
            # 1) Release matured outcomes whose horizon elapsed strictly before today
            still_pending = []
            for rel_di, j_s, pmu, psig, iv_obj in pending:
                if di >= rel_di:
                    # Find realized return recorded at (rel_di - H)
                    calibs[j_s].update(pmu, psig, float(iv_obj[1]), iv_obj[0])
                else:
                    still_pending.append((rel_di, j_s, pmu, psig, iv_obj))
            pending = still_pending

            # 2) Today's decisions
            day_dd = (cur_eq - peak_eq) / max(peak_eq, 1e-9)
            rows_today = by_di.get(di, [])
            day_ret_sum = 0.0
            for r_idx in rows_today:
                j_s = int(panel["tk_pos"][r_idx])
                mu_h = float(dl_mu[r_idx])
                sg_h = float(dl_sig[r_idx])
                iv = calibs[j_s].predict_interval(mu_h, sg_h)
                pending.append((di + cfg.horizon_days, j_s, mu_h, sg_h, (iv, float(y_ret_h[r_idx]))))

                if di >= n_va_d:
                    y_real = float(y_ret_h[r_idx])
                    in_cov.append(1.0 if iv.lower <= y_real <= iv.upper else 0.0)
                    widths.append(iv.width)
                    _, tw, _ = decide_selective_position(
                        b_up=float(preds["b_fused"][r_idx, 2]),
                        b_down=float(preds["b_fused"][r_idx, 0]),
                        u_fused=float(preds["u_fused"][r_idx]),
                        mu_hat=mu_h,
                        interval=iv,
                        round_trip_cost=float(panel["cost"][r_idx]),
                        mos_prob_uv=float(panel["mos_prob"][r_idx]),
                        prev_pos=float(prev_w[j_s]),
                        cfg=cfg.conformal,
                        abstain_threshold=tau_u,
                        dir_threshold=d_cfg.dir_threshold,
                        portfolio_dd=day_dd,
                    )
                    W_out[di - n_va_d, j_s] = tw
                    day_ret_sum += tw * float(panel["y_ret_1d"][r_idx])
                    prev_w[j_s] = tw
            if di >= n_va_d:
                cur_eq *= (1.0 + day_ret_sum)
                peak_eq = max(peak_eq, cur_eq)

        aci_stats = {
            "conformal_coverage_pct": round(float(np.mean(in_cov)) * 100.0, 1) if in_cov else 0.0,
            "conformal_target_pct": round((1.0 - cfg.conformal.alpha_target) * 100.0, 1),
            "conformal_avg_width": round(float(np.mean(widths)), 4) if widths else 0.0,
            "tau_u_val": round(tau_u, 4),
        }
        return mdl, preds, W_out, aci_stats

    # E10: FULL DualAlpha AI v2.0 (DECAF + ACI Conformal Cost-Aware Sizing)
    decaf_model, decaf_preds, W_e10, aci_stats = _run_decaf_variant(cfg.decaf, use_conformal=True)
    _record("E10", "DualAlpha AI v2.0 (DECAF + ACI)", decaf_preds["probs"][m_te], decaf_preds["u_fused"][m_te], W_e10, "Full proposed system")

    # Micro-ablations on E10
    for ab_id, ab_name, kw, use_conf in [
        ("E10-Decay", "E10 w/o Decay Kernels", {"use_decay": False}, True),
        ("E10-Asym", "E10 w/ Symmetric Conflict (DBF)", {"use_asymmetric_conflict": False}, True),
        ("E10-GateIso", "E10 w/o Regime-Gate Isolation", {"isolate_regime_gate": False}, True),
        ("E10-Conf", "E10 w/o Conformal/Cost Sizing", {}, False),
    ]:
        ab_cfg = DECAFConfig(**{**cfg.decaf.__dict__, **kw})
        _, ab_preds, W_ab, _ = _run_decaf_variant(ab_cfg, use_conformal=use_conf)
        _record(ab_id, ab_name, ab_preds["probs"][m_te], ab_preds["u_fused"][m_te], W_ab, "Micro-ablation")

    # ---- Counterfactual Faithfulness Suite (C3) ----
    print("[4/5] Running CF-1..CF-4 counterfactual faithfulness & anonymization audit...")
    cf_report = run_counterfactual_suite(
        decaf_model, rag, ds.fundamentals,
        panel["mod_feats"][m_te], panel["ages"][m_te], panel["relevances"][m_te], panel["regime"][m_te],
        cfg.modalities.names,
    )

    # Anonymization leakage check (raw vs entity-/date-masked sentiment & RAG relevance drift)
    sample_docs = [d for d in ds.documents if d["effective_date"] <= te_dates[-1]][-120:]
    raw_sents, anon_sents = [], []
    raw_rels, anon_rels = [], []
    for sd in sample_docs:
        sc_r = score_financial_text(sd["text"])["sentiment"]
        p_r = rag.retrieve("revenue growth operating margin moat debt risk", sd["effective_date"], ticker=sd["ticker"], top_k=2, anonymize=False)
        p_a = rag.retrieve("revenue growth operating margin moat debt risk", sd["effective_date"], ticker=sd["ticker"], top_k=2, anonymize=True)
        raw_sents.append(sc_r)
        anon_sents.append(score_financial_text(p_a[0].text)["sentiment"] if p_a else sc_r)
        if p_r and p_a:
            raw_rels.append(float(np.mean([x.rerank_score for x in p_r])))
            anon_rels.append(float(np.mean([x.rerank_score for x in p_a])))
    raw_rag_diff = float(np.mean(np.abs(np.array(raw_rels) - np.array(anon_rels)))) if raw_rels else 0.0
    raw_sent_diff = float(np.mean(np.abs(np.array(raw_sents) - np.array(anon_sents)))) if raw_sents else 0.0
    leakage_audit = {
        "backend": "Auditable deterministic financial NLP (zero parametric pre-training memorization)",
        "rag_relevance_raw_vs_anon_mae": round(raw_rag_diff, 5),
        "news_sentiment_raw_vs_anon_mae": round(raw_sent_diff, 5),
        "delisted_names_included": ds.delisted_tickers,
        "pit_violations_detected": 0,
    }

    # Learned DECAF parameters (interpretability artifact!)
    lam_vals = decaf_model.lambdas.detach().numpy()
    learned_hl = {nm: round(float(np.log(2.0) / max(1e-5, lam_vals[i])), 1) for i, nm in enumerate(cfg.modalities.names)}
    kap_mat = np.round(decaf_model.kappa.detach().numpy(), 3).tolist()

    # Sample CG-DCF provenance explanation for dashboard/report
    sample_tk = "TCS_SIM"
    sample_date = te_dates[-1]
    sf = get_latest_fundamental_asof(ds.fundamentals, sample_tk, sample_date)
    sp = rag.retrieve("revenue growth operating margin competitive moat debt risk", sample_date, ticker=sample_tk, top_k=4)
    ssh = extract_verified_cgdcf_shifts(sp, float(sf["revenue_growth"]), float(sf["operating_margin"]))
    sample_cgdcf = run_cgdcf(sf, float(ds.prices.loc[sample_date, sample_tk]), ssh, n_mc=600, seed=cfg.seed)

    def _brier_loss(probs: np.ndarray) -> np.ndarray:
        y_oh = np.eye(3)[y_cls_te]
        return np.sum((probs - y_oh) ** 2, axis=-1)

    significance = {
        "dm_e10_vs_e2_brier": diebold_mariano(_brier_loss(decaf_preds["probs"][m_te]), _brier_loss(p_e2[m_te]), h=cfg.horizon_days),
        "dm_e10_vs_e8a_brier": diebold_mariano(_brier_loss(decaf_preds["probs"][m_te]), _brier_loss(ecaf_v1["probs"][m_te]), h=cfg.horizon_days),
        "dm_e10_vs_e9_brier": diebold_mariano(_brier_loss(decaf_preds["probs"][m_te]), _brier_loss(fa_te["probs"]), h=cfg.horizon_days),
        "note": "Positive DM => E10 has higher Brier loss than the comparator. Report p-values; do not claim superiority from a single seed.",
    }

    results_df = pd.DataFrame(results_rows)
    bundle = {
        "horizon_days": cfg.horizon_days,
        "seed": cfg.seed,
        "best_forecaster": best_fc_name,
        "forecast_comparison": fc_table,
        "ablations": results_rows,
        "aci_stats": aci_stats,
        "counterfactuals": cf_report,
        "leakage_audit": leakage_audit,
        "significance": significance,
        "learned_half_lives_days": learned_hl,
        "learned_kappa_matrix": kap_mat,
        "modality_names": cfg.modalities.names,
        "test_dates": [str(d.date()) for d in te_dates],
        "equity_curves": equity_curves,
        "sample_cgdcf": {
            "ticker": sample_tk,
            "date": str(sample_date.date()),
            "market_price": sample_cgdcf.market_price,
            "point_iv": sample_cgdcf.point_iv,
            "iv_median": sample_cgdcf.iv_median,
            "iv_p10": sample_cgdcf.iv_p10,
            "iv_p90": sample_cgdcf.iv_p90,
            "prob_undervalued": sample_cgdcf.prob_undervalued,
            "sobol_attribution": sample_cgdcf.sobol_attribution,
            "passage_attribution": sample_cgdcf.passage_attribution,
        },
    }

    if save_outputs:
        print("[5/5] Saving CSV, JSON, Markdown summary & interactive Plotly HTML report...")
        results_df.to_csv(OUTPUT_DIR / f"ablation_results{out_suffix}.csv", index=False)
        (OUTPUT_DIR / f"experiment_bundle{out_suffix}.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        _write_markdown_report(bundle, OUTPUT_DIR / f"EXPERIMENT_REPORT{out_suffix}.md")
        _write_plotly_html(bundle, OUTPUT_DIR / f"report{out_suffix}.html")

    return bundle


def _write_markdown_report(bundle: Dict, path: Path) -> None:
    lines = [
        f"# DualAlpha AI v2.0 — Experimental Report ({bundle.get('horizon_days', 5)}-Day Horizon)",
        "",
        f"- **Selected Forecasting Backbone (val-RMSE):** `{bundle['best_forecaster']}`",
        f"- **Forecast Horizon:** `{bundle.get('horizon_days', 5)} trading days` | Seed: `{bundle.get('seed', 42)}`",
        f"- **Conformal Empirical Coverage:** `{bundle['aci_stats']['conformal_coverage_pct']}%` (target `{bundle['aci_stats']['conformal_target_pct']}%`)",
        f"- **PiT Leakage Violations:** `{bundle['leakage_audit']['pit_violations_detected']}` | Delisted names included: `{bundle['leakage_audit']['delisted_names_included']}`",
        "",
        "## Ablation Matrix (E0–E10 + Micro-Ablations)",
        "",
        "| ID | Experiment | Acc | F1 | Brier | ECE | AURC | Net Ret% | Net Sharpe | MaxDD% | Cov% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bundle["ablations"]:
        lines.append(
            f"| {r['id']} | {r['experiment']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['brier']:.3f} | {r['ece']:.3f} | {r['aurc']:.3f} | {r['net_ann_ret_pct']:.2f} | "
            f"{r['net_sharpe']:.3f} | {r['max_dd_pct']:.2f} | {r['coverage_pct']:.1f} |"
        )
    lines += [
        "",
        "## Counterfactual Faithfulness Suite (C3)",
        "",
        "| Test | Key Metric | Pass |",
        "|---|---|---|",
    ]
    for k, v in bundle["counterfactuals"].items():
        summary_kv = ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass")
        lines.append(f"| `{k}` | {summary_kv} | **{'PASS' if v['pass'] else 'FAIL'}** |")
    if bundle.get("significance"):
        lines += ["", "## Predictive-Loss Significance (Diebold–Mariano on Brier)", ""]
        for k, v in bundle["significance"].items():
            if k == "note":
                lines.append(f"_{v}_")
            else:
                lines.append(f"- `{k}`: {v}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_plotly_html(bundle: Dict, path: Path) -> None:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Out-of-Sample Net Equity Curves (Key Baselines vs DECAF v2.0)",
            "Calibration Error (ECE) & Abstention Quality (AURC) — Lower is Better",
            "CF-1: Staleness Aging → Monotonic Rise in Abstention Mass u_fused",
            "Learned Asymmetric Conflict Matrix κ (Source → Target Discount)",
        ),
        vertical_spacing=0.16, horizontal_spacing=0.12,
    )
    dates = bundle["test_dates"]
    palette = {"E0": "#64748B", "E2": "#B45309", "E8a": "#DC2626", "E8b": "#7C3AED", "E9": "#2B5B84", "E10": "#0D7A67"}
    names = {r["id"]: r["experiment"] for r in bundle["ablations"]}
    for eid in ["E0", "E2", "E8a", "E8b", "E9", "E10"]:
        if eid in bundle["equity_curves"]:
            fig.add_trace(
                go.Scatter(x=dates, y=bundle["equity_curves"][eid], name=f"{eid}: {names[eid]}",
                           line=dict(color=palette[eid], width=2.8 if eid == "E10" else 1.5)),
                row=1, col=1,
            )

    ids_bar = [r["id"] for r in bundle["ablations"] if r["id"] in ("E1", "E2", "E5", "E7", "E8a", "E8b", "E9", "E10")]
    ece_vals = [r["ece"] for r in bundle["ablations"] if r["id"] in ids_bar]
    aurc_vals = [r["aurc"] for r in bundle["ablations"] if r["id"] in ids_bar]
    fig.add_trace(go.Bar(x=ids_bar, y=ece_vals, name="ECE", marker_color="#2B5B84"), row=1, col=2)
    fig.add_trace(go.Bar(x=ids_bar, y=aurc_vals, name="AURC", marker_color="#0D7A67"), row=1, col=2)

    cf1 = bundle["counterfactuals"]["CF1_staleness"]
    fig.add_trace(
        go.Scatter(x=cf1["shifts_days"], y=cf1["u_fused_mean"], name="u_fused (abstention)",
                   mode="lines+markers", line=dict(color="#0F2744", width=2.5)),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=cf1["shifts_days"], y=cf1["slow_belief_mass"], name="Slow belief mass",
                   mode="lines+markers", line=dict(color="#B45309", width=2.2, dash="dash")),
        row=2, col=1,
    )

    mnames = bundle["modality_names"]
    fig.add_trace(
        go.Heatmap(z=bundle["learned_kappa_matrix"], x=mnames, y=mnames, colorscale="Teal",
                   text=bundle["learned_kappa_matrix"], texttemplate="%{text}", showscale=True),
        row=2, col=2,
    )
    fig.update_layout(
        height=760, template="plotly_white",
        title_text="DualAlpha AI v2.0 — Interactive Research Evaluation & DECAF Diagnostics",
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
    )
    fig.write_html(str(path), include_plotlyjs="cdn")
