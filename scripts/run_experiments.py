"""CLI Entrypoint — Run DualAlpha AI v2.0 end-to-end benchmark & audits.

Usage:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --horizon 20 --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dualalpha.config import ExperimentConfig, OUTPUT_DIR
from dualalpha.evaluation.experiments import run_all_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DualAlpha AI v2.0 E0–E10 + Counterfactual Suite")
    parser.add_argument("--horizon", type=int, default=5, choices=[5, 20], help="Forecast horizon in trading days")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=24, help="DECAF training epochs")
    parser.add_argument("--suffix", type=str, default="", help="Optional output filename suffix, e.g. _20d")
    args = parser.parse_args()

    cfg = ExperimentConfig(seed=args.seed, horizon_days=args.horizon, embargo_days=args.horizon)
    cfg.decaf.epochs = args.epochs

    bundle = run_all_experiments(cfg=cfg, save_outputs=True, out_suffix=args.suffix)

    print("\n" + "=" * 78)
    print(f"DUALALPHA AI v2.0 — COMPLETE (horizon={args.horizon}d, best_fc={bundle['best_forecaster']})")
    print("=" * 78)
    print(f"{'ID':<11} {'Experiment':<34} {'F1':>6} {'ECE':>6} {'AURC':>6} {'NetSR':>7} {'MDD%':>7}")
    print("-" * 78)
    for r in bundle["ablations"]:
        print(
            f"{r['id']:<11} {r['experiment'][:33]:<34} {r['macro_f1']:>6.3f} "
            f"{r['ece']:>6.3f} {r['aurc']:>6.3f} {r['net_sharpe']:>7.3f} {r['max_dd_pct']:>7.2f}"
        )
    print("-" * 78)
    print("Conformal ACI:", bundle["aci_stats"])
    print("Learned half-lives (days):", bundle["learned_half_lives_days"])
    print("Counterfactual Faithfulness:")
    for k, v in bundle["counterfactuals"].items():
        print(f"  {k:<30s} -> PASS={v['pass']}  {v}")
    print("\nOutputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
