# DualAlpha AI v2.0 — Experimental Report (5-Day Horizon)

- **Selected Forecasting Backbone (val-RMSE):** `PatchTST`
- **Forecast Horizon:** `5 trading days` | Seed: `42`
- **Conformal Empirical Coverage:** `78.1%` (target `80.0%`)
- **PiT Leakage Violations:** `0` | Delisted names included: `['DIST_SIM']`

## Ablation Matrix (E0–E10 + Micro-Ablations)

| ID | Experiment | Acc | F1 | Brier | ECE | AURC | Net Ret% | Net Sharpe | MaxDD% | Cov% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | Equal-Weight Buy & Hold | 0.406 | 0.193 | 0.713 | 0.094 | 0.623 | -15.12 | -0.614 | -28.18 | 100.0 |
| E1 | Technical Indicators Only | 0.448 | 0.310 | 0.600 | 0.033 | 0.522 | -8.98 | -0.849 | -14.97 | 98.7 |
| E2 | XGBoost + Technicals | 0.450 | 0.318 | 0.659 | 0.118 | 0.553 | -27.67 | -1.347 | -33.15 | 99.7 |
| E3 | PatchTST + Technicals | 0.451 | 0.318 | 0.605 | 0.056 | 0.524 | -19.71 | -1.350 | -24.36 | 99.7 |
| E4 | DL + News Sentiment & Risk | 0.452 | 0.319 | 0.605 | 0.058 | 0.520 | -17.60 | -1.216 | -21.82 | 99.7 |
| E5 | E4 + Static Fund. & Point DCF | 0.454 | 0.320 | 0.605 | 0.058 | 0.517 | -16.15 | -1.059 | -21.56 | 100.0 |
| E6 | E5 + PiT Hybrid RAG Features | 0.458 | 0.325 | 0.604 | 0.053 | 0.508 | -15.87 | -1.148 | -19.50 | 99.0 |
| E7 | E6 + CG-DCF Distributional (C2) | 0.468 | 0.332 | 0.605 | 0.062 | 0.490 | -10.25 | -0.625 | -16.65 | 98.7 |
| E8a | E7 + Softmax ECAF (v1.0) | 0.438 | 0.310 | 0.620 | 0.078 | 0.514 | -17.67 | -0.911 | -24.16 | 100.0 |
| E8b | E7 + MSGCA Cross-Attention | 0.444 | 0.301 | 0.614 | 0.064 | 0.560 | -23.85 | -1.525 | -29.21 | 100.0 |
| E9 | E7 + FinAbstain-Style Baseline | 0.468 | 0.332 | 0.605 | 0.062 | 0.507 | 2.21 | 0.477 | -2.44 | 59.1 |
| E10 | DualAlpha AI v2.0 (DECAF + ACI) | 0.460 | 0.326 | 0.625 | 0.067 | 0.545 | -1.70 | -0.710 | -2.75 | 64.4 |
| E10-Decay | E10 w/o Decay Kernels | 0.458 | 0.323 | 0.629 | 0.069 | 0.546 | -3.40 | -1.348 | -4.10 | 55.8 |
| E10-Asym | E10 w/ Symmetric Conflict (DBF) | 0.461 | 0.325 | 0.624 | 0.070 | 0.531 | -2.26 | -1.048 | -2.91 | 60.1 |
| E10-GateIso | E10 w/o Regime-Gate Isolation | 0.468 | 0.330 | 0.661 | 0.147 | 0.497 | -2.65 | -1.129 | -3.20 | 45.2 |
| E10-Conf | E10 w/o Conformal/Cost Sizing | 0.460 | 0.326 | 0.625 | 0.067 | 0.545 | -9.13 | -0.647 | -13.52 | 83.2 |

## Counterfactual Faithfulness Suite (C3)

| Test | Key Metric | Pass |
|---|---|---|
| `CF1_staleness` | shifts_days=[0.0, 90.0, 180.0, 365.0], u_fused_mean=[0.4849, 0.4981, 0.5227, 0.5612], slow_belief_mass=[0.3826, 0.2593, 0.1785, 0.0872], monotonicity_u_spearman=1.0, monotonicity_b_spearman=-1.0 | **PASS** |
| `CF2_asymmetric_contradiction` | alpha_drop_stale_fund=0.0368, alpha_drop_fresh_news=0.0035, asymmetry_ratio=10.465, u_fused_jump=-0.0036, u_fused_jump_vs_neutral=-0.0001 | **FAIL** |
| `CF3_retrieval_noise` | rerank_rel_clean=0.7217, rerank_rel_corrupted=0.08, u_fused_jump=0.0432 | **PASS** |
| `CF4_guidance_flip` | iv_median_bull=2692.08, iv_median_bear=1308.73, iv_shift_pct=-51.39, p_undervalued_bull=0.568, p_undervalued_bear=0.0, edited_doc_in_top2_sobol=True | **PASS** |