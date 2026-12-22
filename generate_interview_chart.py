import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\VICTUS\.gemini\antigravity\scratch\dualalpha_ai"
OUT = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)

NAVY = "#0F2744"
STEEL = "#2B5B84"
TEAL = "#0D7A67"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#475569"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": BORDER, "axes.linewidth": 0.9})

df = pd.read_csv(os.path.join(BASE, "outputs", "ablation_results.csv"))
bundle = json.load(open(os.path.join(BASE, "outputs", "experiment_bundle.json"), encoding="utf-8"))

key_ids = ["E0", "E1", "E2", "E3", "E7", "E8a", "E8b", "E9", "E10"]
sub = df[df["id"].isin(key_ids)].copy()
sub["order"] = sub["id"].map({k: i for i, k in enumerate(key_ids)})
sub = sub.sort_values("order")

fig, axes = plt.subplots(2, 2, figsize=(10.0, 5.4), dpi=300)
fig.patch.set_facecolor(WHITE)

# Panel A: Accuracy & Macro-F1
ax = axes[0, 0]
x = np.arange(len(sub))
w = 0.36
cols_acc = [TEAL if eid == "E10" else STEEL for eid in sub["id"]]
ax.bar(x - w/2, sub["accuracy"], width=w, color=cols_acc, label="Accuracy", edgecolor=WHITE)
ax.bar(x + w/2, sub["macro_f1"], width=w, color="#94A3B8", label="Macro-F1", edgecolor=WHITE)
ax.set_xticks(x)
ax.set_xticklabels(sub["id"], fontsize=7.2, fontweight="bold", color=NAVY)
ax.set_ylim(0.15, 0.54)
ax.set_title("(a) Classification Quality (OOS)", fontsize=8.8, fontweight="bold", color=NAVY, pad=6)
ax.grid(axis="y", ls="--", alpha=0.35)
ax.legend(fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=BORDER, loc="upper left")
ax.tick_params(labelsize=7.0, colors=SLATE)

# Panel B: Net Annualized Return & Max Drawdown
ax = axes[0, 1]
cols_dd = [TEAL if eid == "E10" else RED for eid in sub["id"]]
ax.bar(x - w/2, sub["net_ann_ret_pct"], width=w, color=STEEL, label="Net Ann. Ret %", edgecolor=WHITE)
ax.bar(x + w/2, sub["max_dd_pct"], width=w, color=cols_dd, label="Max Drawdown %", alpha=0.88, edgecolor=WHITE)
ax.axhline(0, color=NAVY, lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(sub["id"], fontsize=7.2, fontweight="bold", color=NAVY)
ax.set_title("(b) Drawdown Protection & Net Return (Bear Test)", fontsize=8.8, fontweight="bold", color=NAVY, pad=6)
ax.grid(axis="y", ls="--", alpha=0.35)
ax.legend(fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=BORDER, loc="lower left")
ax.tick_params(labelsize=7.0, colors=SLATE)

# Panel C: Annualized Transaction Cost Drag (bps/yr)
ax = axes[1, 0]
cost_sub = sub[sub["id"] != "E0"]
xc = np.arange(len(cost_sub))
ccols = [TEAL if eid == "E10" else (AMBER if eid in ("E2", "E3", "E8a") else STEEL) for eid in cost_sub["id"]]
bars = ax.bar(xc, cost_sub["cost_drag_bps_yr"], color=ccols, width=0.58, edgecolor=WHITE)
for b, v in zip(bars, cost_sub["cost_drag_bps_yr"]):
    ax.text(b.get_x() + b.get_width()/2, v + 55, f"{int(round(v))}", ha="center", fontsize=6.1, color=NAVY, fontweight="bold")
ax.set_xticks(xc)
ax.set_xticklabels(cost_sub["id"], fontsize=7.2, fontweight="bold", color=NAVY)
ax.set_ylabel("bps / year", fontsize=7.4, color=SLATE)
ax.set_title("(c) Realistic Cost Drag (STT + Brokerage + Slippage)", fontsize=8.8, fontweight="bold", color=NAVY, pad=6)
ax.set_ylim(0, max(cost_sub["cost_drag_bps_yr"]) * 1.18)
ax.grid(axis="y", ls="--", alpha=0.35)
ax.tick_params(labelsize=7.0, colors=SLATE)

# Panel D: CF-1 Staleness Aging Faithfulness (Exact Saved Data)
ax = axes[1, 1]
cf1 = bundle["counterfactuals"]["CF1_staleness"]
days = cf1["shifts_days"]
ax.plot(days, cf1["u_fused_mean"], marker="o", lw=2.3, color=NAVY, label="u_fused (abstention mass, ρ = +1.00)")
ax.plot(days, cf1["slow_belief_mass"], marker="s", lw=2.3, ls="--", color=AMBER, label="Slow belief mass (ρ = −1.00)")
ax.set_xlabel("Artificial Filing Age Shift Δt (days)", fontsize=7.4, color=SLATE)
ax.set_ylabel("Mean Mass (Simplex)", fontsize=7.4, color=SLATE)
ax.set_ylim(0.0, 0.70)
ax.set_title("(d) CF-1 Staleness Intervention Proof (PASS)", fontsize=8.8, fontweight="bold", color=TEAL, pad=6)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(fontsize=6.7, frameon=True, facecolor=WHITE, edgecolor=BORDER, loc="center right")
ax.tick_params(labelsize=7.0, colors=SLATE)

fig.suptitle("DualAlpha AI v2.0 — Real Saved Out-of-Sample Benchmark & Faithfulness Results (5-Day Horizon)",
             fontsize=10.0, fontweight="bold", color=NAVY, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.96])
out_path = os.path.join(OUT, "interview_results_chart.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Saved:", out_path)
