"""Allow `python -m dualalpha` to run the E0–E10 experiment CLI."""

from __future__ import annotations

import argparse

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
    for r in bundle["ablations"]:
        print(f"{r['id']:<11} {r['experiment'][:33]:<34} F1={r['macro_f1']:.3f} NetSR={r['net_sharpe']:.3f}")
    print("Outputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
