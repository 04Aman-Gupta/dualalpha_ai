"""FastAPI Research Backend for DualAlpha AI v2.0.

Requires optional install: `pip install fastapi uvicorn`.
Run: `uvicorn app.api:app --reload`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query  # type: ignore
import pandas as pd

from dualalpha.config import OUTPUT_DIR
from dualalpha.data.generator import generate_pit_dataset
from dualalpha.data.pit_loader import get_latest_fundamental_asof
from dualalpha.durafund.cgdcf import run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts
from dualalpha.durafund.rag import PiTHybridRAG

app = FastAPI(title="DualAlpha AI v2.0 API", version="2.0.0")

# Lazy-initialized in-memory benchmark store
_STATE = {}


def _get_state():
    if not _STATE:
        ds = generate_pit_dataset(n_days=1260, seed=42)
        _STATE["ds"] = ds
        _STATE["rag"] = PiTHybridRAG(ds.documents)
    return _STATE["ds"], _STATE["rag"]


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/rag/query")
def rag_query(
    query: str = Query(..., min_length=3),
    as_of_date: str = Query("2025-06-01"),
    ticker: Optional[str] = Query(None),
    top_k: int = Query(4, ge=1, le=10),
    anonymize: bool = Query(False),
):
    _, rag = _get_state()
    passages = rag.retrieve(query, pd.Timestamp(as_of_date), ticker=ticker, top_k=top_k, anonymize=anonymize)
    return [
        {
            "doc_id": p.doc_id, "ticker": p.ticker, "doc_type": p.doc_type,
            "effective_date": str(p.effective_date.date()), "page_no": p.page_no,
            "relevance": round(p.rerank_score, 4), "text": p.text,
        }
        for p in passages
    ]


@app.get("/dcf/evaluate")
def dcf_evaluate(ticker: str = Query("TCS_SIM"), as_of_date: str = Query("2025-06-01"), n_mc: int = Query(600, ge=100, le=5000)):
    ds, rag = _get_state()
    if ticker not in ds.tickers:
        raise HTTPException(status_code=404, detail=f"Unknown ticker: {ticker}")
    cutoff = pd.Timestamp(as_of_date)
    f_row = get_latest_fundamental_asof(ds.fundamentals, ticker, cutoff)
    if f_row is None:
        raise HTTPException(status_code=404, detail="No public statement available as of requested date.")
    passages = rag.retrieve("revenue growth operating margin competitive moat debt risk", cutoff, ticker=ticker, top_k=4)
    shifts = extract_verified_cgdcf_shifts(passages, float(f_row["revenue_growth"]), float(f_row["operating_margin"]))
    price = float(ds.prices.loc[ds.prices.index <= cutoff, ticker].iloc[-1])
    res = run_cgdcf(f_row, price, shifts, n_mc=n_mc)
    return {
        "ticker": ticker, "as_of_date": as_of_date, "market_price": res.market_price,
        "point_iv": res.point_iv, "iv_median": res.iv_median,
        "iv_p10": res.iv_p10, "iv_p90": res.iv_p90,
        "prob_undervalued": res.prob_undervalued,
        "sobol_attribution": res.sobol_attribution,
        "passage_attribution": res.passage_attribution,
    }


@app.get("/ablation/results")
def ablation_results(horizon: int = Query(5, description="Evaluation horizon in trading days (5 or 20)")):
    fname = "experiment_bundle_20d.json" if horizon == 20 else "experiment_bundle.json"
    p = OUTPUT_DIR / fname
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"{fname} not found. Run `python scripts/run_experiments.py` first.")
    return json.loads(p.read_text(encoding="utf-8"))
