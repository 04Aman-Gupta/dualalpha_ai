# DualAlpha AI v2.0

**Decay- and Conflict-Aware Evidential Fusion (DECAF) with Citation-Grounded Distributional Valuation (CG-DCF) for Leakage-Audited Equity Research & Trading.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0F2744?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DECAF-0D7A67?style=flat-square)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-B45309?style=flat-square)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20PASS-0D7A67?style=flat-square)](#quickstart)

## Core Contributions

| Contribution | Module | What It Does |
|---|---|---|
| **C1 — DECAF Core** | `dualalpha/fusion/decaf.py` | Differentiable PyTorch Subjective Logic fusion (`Σb_k + u = 1`), learnable exponential decay kernels, `prior_kappa`-anchored asymmetric conflict matrix `κ_{m'→m}`, regime-isolated gate (*RG-ResMoE* rule), `mean+max` DBF conflict-to-uncertainty reallocation, and joint EDL + KL + conflict + net-utility loss. |
| **C2 — CG-DCF** | `dualalpha/durafund/cgdcf.py` | Maps verbatim-verified, page-cited RAG passages into bounded shifts over `(growth, opm, t_moat, wacc)` → Monte Carlo `P(IV_t | D≤t)` + Saltelli/Jansen Sobol provenance attribution back to exact document pages. |
| **C3 — Leakage & CF Audits** | `dualalpha/data/pit_loader.py`, `dualalpha/evaluation/counterfactuals.py` | Hard pre-retrieval `effective_date <= t` PiT filter, entity/date anonymizer, survivorship-safe universe (incl. delisted `DIST_SIM`), and 4 controlled counterfactual faithfulness tests (`CF-1..CF-4`). |
| **TradeSense v2 + ACI** | `dualalpha/tradesense/` | Strong `XGBoost` baseline + heteroscedastic `LSTM`, `GRU`, `PatchTST` + online **Adaptive Conformal Inference** (`78.1%` vs `80%` target) + CVaR-/cost-aware sizing (Indian STT, brokerage, GST, slippage). |
| **Interactive App & API** | `streamlit_app.py`, `app/dashboard.py`, `app/api.py` | 5-tab Streamlit research dashboard (5d/20d switcher, live DECAF decay simulator, PiT RAG explorer, CG-DCF Monte Carlo + Sobol) + FastAPI REST service. |

## Verified Out-of-Sample Benchmark Results

**5-Day Horizon** (`PatchTST` selected on val-RMSE | `0` PiT leaks | Delisted `DIST_SIM` included):

| ID | Experiment | Acc | F1 | ECE | Gross SR | Net Ret% | Net SR | MaxDD% | Cost (bps/yr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0` | Equal-Weight Buy & Hold | 0.406 | 0.193 | 0.094 | -0.605 | -15.12% | -0.614 | -28.18% | 17 |
| `E2` | XGBoost + Technicals | 0.450 | 0.318 | 0.118 | +0.060 | -27.67% | -1.347 | -33.15% | 2,654 |
| `E8a` | E7 + Softmax ECAF (v1.0) | 0.438 | 0.310 | 0.078 | -0.074 | -17.67% | -0.911 | -24.16% | 1,445 |
| `E8b` | E7 + MSGCA Cross-Attention | 0.444 | 0.301 | 0.064 | -0.680 | -23.85% | -1.525 | -29.21% | 1,171 |
| `E9` | E7 + FinAbstain-Style | 0.468 | 0.332 | 0.062 | +1.189 | +2.21% | +0.477 | -2.44% | 359 |
| **`E10`** | **DualAlpha AI v2.0 (DECAF + ACI)** | 0.460 | 0.326 | **0.067** | **+0.817** | **-1.70%** | **-0.710** | **-2.75%** | **365** |
| `E10-Decay` | E10 w/o Decay Kernels | 0.458 | 0.323 | 0.069 | +0.003 | -3.40% | -1.348 | -4.10% | 338 |
| `E10-Asym` | E10 w/ Symmetric Conflict (DBF) | 0.461 | 0.325 | 0.070 | +0.510 | -2.26% | -1.048 | -2.91% | 335 |
| `E10-GateIso` | E10 w/o Regime-Gate Isolation | 0.468 | 0.330 | **0.147** | +0.214 | -2.65% | -1.129 | -3.20% | 313 |

**20-Day Horizon** (`XGBoost` selected on val-RMSE): `E10` hits **`+1.461` Gross Sharpe** (vs `E0 -0.512`, `E8a -0.735`, `E8b +0.185`, `E9 -0.118`), **`-8.54%` MaxDD** (vs `E0 -28.18%`), and `E10-Conf` achieves **`-0.246` Net Sharpe** (beating `E0 -0.522`).

**Counterfactual Faithfulness (`5d`):** `CF-1` **PASS** (`ρ_u=+1.00, ρ_b=-1.00`) | `CF-2` near-miss (`10.465×` asymmetry ratio, `u_fused_jump=-0.0036`) | `CF-3` **PASS** (`rel 0.72→0.08, u_jump=+0.0432`) | `CF-4` **PASS** (`IV -51.39%`, edited doc in top-2 Sobol).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit, math-invariant & zero-leakage tests (9/9 PASS)
python -m unittest discover -s tests -v

# 3. Re-run 5-day and 20-day E0–E10 benchmarks + counterfactual audits
python scripts/run_experiments.py --horizon 5
python scripts/run_experiments.py --horizon 20 --suffix _20d

# 4. Launch Streamlit dashboard (local URL: http://localhost:8501)
streamlit run streamlit_app.py

# 5. Optional FastAPI REST service
uvicorn app.api:app --reload
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (the root `streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, and `outputs/*.json` are pre-configured).
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your GitHub repo, branch `main`, and main file path: **`streamlit_app.py`**.
4. Click **Deploy** — no API keys or secrets required!

> **Disclaimer:** Research and decision-support prototype only. Not financial advice. The built-in dataset (`generate_pit_dataset`) is a realistic synthetic point-in-time NSE-style benchmark for reproducible zero-leakage testing; plug in real licensed exchange filings/prices via `PiTHybridRAG.ingest_pdf()` and `try_load_yfinance_prices()` for live empirical studies.
