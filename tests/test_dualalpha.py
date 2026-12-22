"""Unit, Mathematical Invariant & Zero-Look-Ahead Leakage Tests.

Runs with stdlib `unittest` OR `pytest`:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dualalpha.config import ConformalConfig, DECAFConfig
from dualalpha.data.generator import generate_pit_dataset
from dualalpha.data.pit_loader import anonymize_text, assert_no_future_leakage, get_latest_fundamental_asof
from dualalpha.durafund.cgdcf import run_cgdcf
from dualalpha.durafund.nlp import extract_verified_cgdcf_shifts
from dualalpha.durafund.rag import PiTHybridRAG
from dualalpha.fusion.decaf import DECAFModel
from dualalpha.tradesense.conformal import AdaptiveConformalCalibrator, decide_selective_position
from dualalpha.tradesense.indicators import compute_technical_features


class TestDualAlphaV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate_pit_dataset(n_days=260, seed=7)
        cls.rag = PiTHybridRAG(cls.ds.documents)

    def test_pit_rag_no_future_leakage(self):
        cutoff = pd.Timestamp("2021-07-15")
        passages = self.rag.retrieve("revenue growth risk margin", cutoff, top_k=10)
        self.assertGreater(len(passages), 0)
        for p in passages:
            self.assertLessEqual(p.effective_date, cutoff)
        with self.assertRaises(AssertionError):
            assert_no_future_leakage([{"doc_id": "BAD", "effective_date": "2022-01-01"}], cutoff)

    def test_entity_anonymizer_masks_identifiers(self):
        raw = "FY2024 Annual Report — Apex Digital Systems (TCS_SIM), CEO R. Mehta grew 14%."
        masked = anonymize_text(raw, "Apex Digital Systems", "TCS_SIM", "R. Mehta")
        self.assertNotIn("Apex Digital Systems", masked)
        self.assertNotIn("TCS_SIM", masked)
        self.assertNotIn("R. Mehta", masked)
        self.assertNotIn("2024", masked)
        self.assertIn("[CORP_X]", masked)
        self.assertIn("[YEAR_T]", masked)

    def test_delisted_name_present_in_universe(self):
        self.assertGreaterEqual(len(self.ds.delisted_tickers), 1)
        self.assertIn("DIST_SIM", self.ds.tickers)

    def test_cgdcf_sobol_sums_to_one_and_monotonic(self):
        cutoff = pd.Timestamp("2021-10-01")
        f_row = get_latest_fundamental_asof(self.ds.fundamentals, "TCS_SIM", cutoff)
        self.assertIsNotNone(f_row)
        p_bull = self.rag.retrieve("growth margin", cutoff, override_docs=[{
            "doc_id": "B", "ticker": "TCS_SIM", "doc_type": "news", "effective_date": cutoff,
            "page_no": 1, "source_tier": 0.95,
            "text": "Strong revenue growth of 20.0% and expanding margins of 30.0% with durable switching costs.",
        }])
        p_bear = self.rag.retrieve("growth margin", cutoff, override_docs=[{
            "doc_id": "R", "ticker": "TCS_SIM", "doc_type": "news", "effective_date": cutoff,
            "page_no": 1, "source_tier": 0.95,
            "text": "Cuts full-year guidance: revenue growth of 2.0% and compressing margins of 10.0% due to covenant breach.",
        }])
        r_bull = run_cgdcf(f_row, 3000.0, extract_verified_cgdcf_shifts(p_bull, 0.12, 0.25), n_mc=300)
        r_bear = run_cgdcf(f_row, 3000.0, extract_verified_cgdcf_shifts(p_bear, 0.12, 0.25), n_mc=300)
        self.assertAlmostEqual(sum(r_bull.sobol_attribution.values()), 1.0, delta=0.02)
        self.assertLess(r_bear.iv_median, r_bull.iv_median)

    def test_decaf_simplex_and_staleness_decay(self):
        cfg = DECAFConfig()
        model = DECAFModel(6, 4, 5, [120, 120, 240, 5, 5, 3], cfg)
        model.eval()
        mf = torch.randn(8, 6, 4)
        rl = torch.full((8, 6), 0.9)
        rg = torch.zeros(8, 5)
        ag_fresh = torch.zeros(8, 6)
        ag_stale = torch.full((8, 6), 400.0)
        with torch.no_grad():
            o_fresh = model(mf, ag_fresh, rl, rg)
            o_stale = model(mf, ag_stale, rl, rg)
        # Exact Subjective Logic simplex: sum(b_k) + u = 1
        simp = o_fresh["b_fused"].sum(dim=-1) + o_fresh["u_fused"]
        self.assertTrue(torch.allclose(simp, torch.ones_like(simp), atol=1e-5))
        # Staleness MUST strictly increase uncertainty mass u_fused!
        self.assertGreater(float(o_stale["u_fused"].mean()), float(o_fresh["u_fused"].mean()))

    def test_technical_indicators_no_nans(self):
        tf = compute_technical_features(self.ds.ohlcv["TCS_SIM"])
        self.assertFalse(tf.isna().any().any())

    def test_conformal_and_selective_abstention(self):
        ccfg = ConformalConfig(alpha_target=0.20, min_calib_window=10)
        aci = AdaptiveConformalCalibrator(ccfg)
        for k in range(30):
            iv = aci.predict_interval(0.0, 0.02)
            aci.update(0.0, 0.02, 0.015 if k % 2 == 0 else -0.015, iv)
        iv_final = aci.predict_interval(0.01, 0.02)
        self.assertGreater(iv_final.width, 0.0)
        # High u_fused MUST force WAIT / ABSTAIN (weight = 0)
        act, w, reason = decide_selective_position(
            b_up=0.45, b_down=0.05, u_fused=0.75, mu_hat=0.02,
            interval=iv_final, round_trip_cost=0.004, mos_prob_uv=0.80,
            prev_pos=0.0, cfg=ccfg, abstain_threshold=0.42,
        )
        self.assertEqual(act, "WAIT")
        self.assertEqual(w, 0.0)
        self.assertEqual(reason, "abstain_uncertainty")

    def test_cf1_cf2_cf3_on_untrained_decaf(self):
        """Faithfulness tests must pass from architectural inductive bias, not luck."""
        from dualalpha.evaluation.counterfactuals import run_counterfactual_suite

        cfg = DECAFConfig()
        model = DECAFModel(6, 4, 5, [120, 120, 240, 5, 5, 3], cfg)
        model.eval()
        model.regime_mu = np.zeros((1, 5), dtype=np.float32)
        model.regime_sd = np.ones((1, 5), dtype=np.float32)
        rng = np.random.default_rng(0)
        S, M, F = 40, 6, 4
        mf = rng.normal(0, 0.25, size=(S, M, F)).astype(np.float32)
        mf[:, 0, 0] = 0.55
        mf[:, 3, 0] = 0.20
        ag = rng.uniform(0, 40, size=(S, M)).astype(np.float32)
        rl = np.full((S, M), 0.85, dtype=np.float32)
        rg = rng.normal(0, 1, size=(S, 5)).astype(np.float32)
        names = ["fund", "dcf", "moat", "news", "dl_ts", "tech"]
        report = run_counterfactual_suite(
            model, self.rag, self.ds.fundamentals, mf, ag, rl, rg, names,
            sample_ticker="TCS_SIM", as_of_date="2021-10-01",
        )
        self.assertTrue(report["CF1_staleness"]["pass"], report["CF1_staleness"])
        self.assertTrue(report["CF2_asymmetric_contradiction"]["pass"], report["CF2_asymmetric_contradiction"])
        self.assertTrue(report["CF3_retrieval_noise"]["pass"], report["CF3_retrieval_noise"])
        self.assertTrue(report["CF4_guidance_flip"]["pass"], report["CF4_guidance_flip"])

    def test_decaf_asymmetric_conflict_prior(self):
        cfg = DECAFConfig(use_asymmetric_conflict=True)
        model = DECAFModel(6, 4, 5, [120, 120, 240, 5, 5, 3], cfg)
        kap = model.kappa.detach().numpy()
        # Fast news (idx 3) MUST discount slow fund (idx 0) MORE than vice versa
        self.assertGreater(kap[3, 0], kap[0, 3])
        # Symmetric ablation MUST satisfy kappa == kappa.T
        sym_cfg = DECAFConfig(use_asymmetric_conflict=False)
        sym_model = DECAFModel(6, 4, 5, [120, 120, 240, 5, 5, 3], sym_cfg)
        sym_kap = sym_model.kappa.detach().numpy()
        self.assertTrue(np.allclose(sym_kap, sym_kap.T, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
