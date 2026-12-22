# DualAlpha AI v2.0

**Decay- and Conflict-Aware Evidential Fusion (DECAF) with Citation-Grounded Distributional Valuation (CG-DCF) for Leakage-Audited Equity Research & Trading.**

Implements the full novelty-upgraded research framework described in `DualAlpha_AI_v2_Novel_Research_Proposal.pdf`.

## Key Modules & Novel Contributions

| Contribution | Module | Description |
|---|---|---|
| **C1 — DECAF Core** | `dualalpha/fusion/decaf.py` | Differentiable PyTorch Subjective Logic fusion (`Σb_k + u = 1`), learnable exponential decay kernels, asymmetric conflict matrix `κ_{m'→m}`, regime-isolated gate (*RG-ResMoE* rule), order-invariant cumulative pooling, and joint EDL + KL + conflict + net-utility loss. |
| **C2 — CG-DCF** | `dualalpha/durafund/cgdcf.py` | Maps page-cited RAG passages into bounded shifts over `(growth, opm, t_moat, wacc)` → Monte Carlo `P(IV_t | D≤t)` + Saltelli/Sobol provenance attribution back to exact document pages. |
| **C3 — Leakage Audit & CF-1..CF-4** | `dualalpha/data/pit_loader.py`, `dualalpha/evaluation/counterfactuals.py` | Hard `effective_date <= t` PiT retrieval gate, entity/date anonymizer, survivorship-bias-free universe (incl. delisted `DIST_SIM`), and 4 controlled counterfactual faithfulness tests. |
| **TradeSense v2 + ACI** | `dualalpha/tradesense/` | Strong `XGBoost` baseline + heteroscedastic `LSTM`, `GRU`, `PatchTST` + online **Adaptive Conformal Inference** + CVaR-/cost-aware selective sizing (Indian STT/brokerage/slippage). |
| **E0–E10 Ablations** | `dualalpha/evaluation/experiments.py` | Includes Passive Index, Technicals, XGBoost, best DL, Sentiment, Static Fund+Point DCF, PiT RAG, CG-DCF, Softmax ECAF (v1.0), MSGCA, FinAbstain-style baseline, full DECAF v2.0, and 4 micro-ablations. |

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
# or: pip install -e ".[web,dev]"
```

## Quickstart

```bash
# 1. Run unit, mathematical invariant & zero-leakage tests
python -m unittest discover -s tests -v
# or: pytest

# 2. Run full E0–E10 ablation matrix, CF-1..CF-4 faithfulness tests & interactive Plotly report
python scripts/run_experiments.py
# alias: python -m dualalpha

# Optional: run 20-day horizon experiment
python scripts/run_experiments.py --horizon 20 --suffix _20d

# 3. Optional web UI / API
pip install streamlit fastapi uvicorn
streamlit run app/dashboard.py
uvicorn app.api:app --reload
```

Generated artifacts appear in `outputs/`:
- `ablation_results.csv` — Complete E0–E10 + micro-ablation table
- `experiment_bundle.json` — Full structured output (curves, learned `κ` & half-lives, CF-1..CF-4, CG-DCF provenance)
- `EXPERIMENT_REPORT.md` — Clean Markdown report
- `report.html` — Interactive Plotly diagnostic report

## What is complete

- **C1 DECAF:** Subjective Logic fusion, learnable decay, asymmetric κ, regime-isolated gate, joint EDL/conflict/utility loss.
- **C2 CG-DCF:** Citation-grounded Monte Carlo DCF + first-order Sobol page attribution.
- **C3 audits:** Hard PiT gate, entity/date anonymizer, delisted name, CF-1..CF-4 harness, Diebold–Mariano vs E2/E8a/E9.
- **TradeSense v2:** XGBoost + LSTM/GRU/PatchTST (E3 is val-best *deep* model), ACI conformal + Indian cost sizing.
- **E0–E10 + micro-ablations**, Streamlit dashboard, FastAPI (`/health`, `/rag/query`, `/dcf/evaluate`, `/ablation/results`).

> **Disclaimer:** Research and decision-support prototype only. Not financial advice. The built-in dataset (`generate_pit_dataset`) is a realistic synthetic point-in-time NSE-style benchmark for reproducible zero-leakage testing; plug in real licensed exchange filings/prices via `PiTHybridRAG.ingest_pdf()` and `try_load_yfinance_prices()` for empirical studies.
