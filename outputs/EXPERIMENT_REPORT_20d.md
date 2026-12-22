# DualAlpha AI v2.0 — Experimental Report (20-Day Horizon)

- **Selected Forecasting Backbone (val-RMSE):** `XGBoost`
- **Forecast Horizon:** `20 trading days` | Seed: `42`
- **Conformal Empirical Coverage:** `75.0%` (target `80.0%`)
- **PiT Leakage Violations:** `0` | Delisted names included: `['DIST_SIM']`

## Ablation Matrix (E0–E10 + Micro-Ablations)

| ID | Experiment | Acc | F1 | Brier | ECE | AURC | Net Ret% | Net Sharpe | MaxDD% | Cov% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | Equal-Weight Buy & Hold | 0.420 | 0.197 | 0.717 | 0.080 | 0.646 | -13.19 | -0.522 | -28.18 | 100.0 |
| E1 | Technical Indicators Only | 0.521 | 0.353 | 0.546 | 0.022 | 0.419 | -7.39 | -0.548 | -17.05 | 97.0 |
| E2 | XGBoost + Technicals | 0.484 | 0.331 | 0.594 | 0.135 | 0.463 | -20.82 | -1.062 | -26.00 | 100.0 |
| E3 | XGBoost + Technicals | 0.484 | 0.331 | 0.594 | 0.135 | 0.463 | -20.82 | -1.062 | -26.00 | 100.0 |
| E4 | DL + News Sentiment & Risk | 0.484 | 0.331 | 0.594 | 0.133 | 0.464 | -20.69 | -1.056 | -25.86 | 100.0 |
| E5 | E4 + Static Fund. & Point DCF | 0.487 | 0.332 | 0.600 | 0.152 | 0.467 | -22.08 | -1.093 | -26.91 | 100.0 |
| E6 | E5 + PiT Hybrid RAG Features | 0.482 | 0.330 | 0.593 | 0.144 | 0.457 | -22.35 | -1.185 | -27.32 | 99.7 |
| E7 | E6 + CG-DCF Distributional (C2) | 0.495 | 0.338 | 0.614 | 0.160 | 0.459 | -17.67 | -0.761 | -23.25 | 100.0 |
| E8a | E7 + Softmax ECAF (v1.0) | 0.477 | 0.327 | 0.683 | 0.226 | 0.465 | -24.39 | -1.362 | -32.87 | 100.0 |
| E8b | E7 + MSGCA Cross-Attention | 0.477 | 0.323 | 0.603 | 0.143 | 0.489 | -17.96 | -0.860 | -24.03 | 100.0 |
| E9 | E7 + FinAbstain-Style Baseline | 0.495 | 0.338 | 0.614 | 0.160 | 0.460 | -13.84 | -1.019 | -21.34 | 99.7 |
| E10 | DualAlpha AI v2.0 (DECAF + ACI) | 0.493 | 0.334 | 0.606 | 0.104 | 0.509 | -6.60 | -0.962 | -8.54 | 95.3 |
| E10-Decay | E10 w/o Decay Kernels | 0.482 | 0.327 | 0.612 | 0.100 | 0.532 | -5.11 | -0.702 | -9.34 | 94.6 |
| E10-Asym | E10 w/ Symmetric Conflict (DBF) | 0.493 | 0.334 | 0.605 | 0.100 | 0.509 | -5.26 | -0.749 | -8.17 | 97.0 |
| E10-GateIso | E10 w/o Regime-Gate Isolation | 0.502 | 0.338 | 0.613 | 0.123 | 0.461 | -6.26 | -1.167 | -7.90 | 61.2 |
| E10-Conf | E10 w/o Conformal/Cost Sizing | 0.493 | 0.334 | 0.606 | 0.104 | 0.509 | -4.17 | -0.246 | -11.54 | 98.3 |

## Counterfactual Faithfulness Suite (C3)

| Test | Key Metric | Pass |
|---|---|---|
| `CF1_staleness` | shifts_days=[0.0, 90.0, 180.0, 365.0], u_fused_mean=[0.4892, 0.4873, 0.4936, 0.5036], slow_belief_mass=[0.3277, 0.225, 0.1577, 0.0814], monotonicity_u_spearman=0.8, monotonicity_b_spearman=-1.0 | **FAIL** |
| `CF2_asymmetric_contradiction` | alpha_drop_stale_fund=0.0248, alpha_drop_fresh_news=0.0085, asymmetry_ratio=2.926, u_fused_jump=-0.0782, u_fused_jump_vs_neutral=-0.0304 | **FAIL** |
| `CF3_retrieval_noise` | rerank_rel_clean=0.7217, rerank_rel_corrupted=0.08, u_fused_jump=0.0274 | **FAIL** |
| `CF4_guidance_flip` | iv_median_bull=2692.08, iv_median_bear=1308.73, iv_shift_pct=-51.39, p_undervalued_bull=0.568, p_undervalued_bear=0.0, edited_doc_in_top2_sobol=True | **PASS** |