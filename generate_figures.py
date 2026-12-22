import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.patches as mpatches

OUT_DIR = r"C:\Users\VICTUS\.gemini\antigravity\scratch\dualalpha_ai\figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Unified color palette (institutional navy + steel blue + emerald + amber + slate)
NAVY = "#0F2744"
STEEL = "#2B5B84"
BLUE_LT = "#EAF1F8"
BLUE_BD = "#9BB7D4"
TEAL = "#0D7A67"
TEAL_LT = "#E6F5F2"
TEAL_BD = "#7FC4B8"
AMBER = "#B45309"
AMBER_LT = "#FEF3E2"
AMBER_BD = "#E8BA7D"
SLATE = "#475569"
SLATE_LT = "#F1F5F9"
SLATE_BD = "#CBD5E1"
RED_ACC = "#B91C1C"
RED_LT = "#FDECEC"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def draw_box(ax, x, y, w, h, title, body="", fc=BLUE_LT, ec=BLUE_BD, tc=NAVY,
             lw=1.3, radius=0.015, title_fs=9.0, body_fs=7.1, title_y=None, valign="center"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if body:
        ty = title_y if title_y is not None else (y + h * 0.72)
        ax.text(x + w / 2, ty, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                fontsize=body_fs, color="#334155", linespacing=1.32, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va=valign,
                fontsize=title_fs, fontweight="bold", color=tc, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.4, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"{style},head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    # Outer lane bands
    # Lane 1: Slow Timescale (top)
    lane_slow = FancyBboxPatch((0.02, 0.655), 0.96, 0.29, boxstyle="round,pad=0.005,rounding_size=0.018",
                               facecolor="#F4F8FC", edgecolor=BLUE_BD, linewidth=1.2, linestyle="-", zorder=0)
    ax.add_patch(lane_slow)
    ax.text(0.038, 0.922, "SLOW TIMESCALE  |  STAGE 1: DURAFUND v2  (Quarterly / Filing- & Event-Driven)",
            fontsize=8.3, fontweight="bold", color=STEEL, va="center")
    ax.text(0.962, 0.922, "Strict Point-in-Time: effective_date ≤ t",
            fontsize=7.3, style="italic", color=SLATE, va="center", ha="right")

    # Lane 2: Fusion Core (middle)
    lane_mid = FancyBboxPatch((0.02, 0.365), 0.96, 0.24, boxstyle="round,pad=0.005,rounding_size=0.018",
                              facecolor="#F0FAF8", edgecolor=TEAL_BD, linewidth=1.4, zorder=0)
    ax.add_patch(lane_mid)
    ax.text(0.038, 0.585, "NOVEL FUSION CORE  |  DECAF: Decay- & Conflict-Aware Evidential Fusion",
            fontsize=7.7, fontweight="bold", color=TEAL, va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F0FAF8", ec="none"), zorder=5)
    ax.text(0.962, 0.585, "Regime-Isolated Gate  |  Abstention u(t)",
            fontsize=6.7, style="italic", color=SLATE, va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F0FAF8", ec="none"), zorder=5)

    # Lane 3: Fast Timescale (bottom)
    lane_fast = FancyBboxPatch((0.02, 0.045), 0.96, 0.27, boxstyle="round,pad=0.005,rounding_size=0.018",
                               facecolor="#FDF8F0", edgecolor=AMBER_BD, linewidth=1.2, zorder=0)
    ax.add_patch(lane_fast)
    ax.text(0.038, 0.292, "FAST TIMESCALE  |  STAGE 2: TRADESENSE v2  (Daily / Weekly Timing)",
            fontsize=7.8, fontweight="bold", color=AMBER, va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FDF8F0", ec="none"), zorder=5)
    ax.text(0.962, 0.292, "Online Coverage + Cost Control",
            fontsize=6.8, style="italic", color=SLATE, va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FDF8F0", ec="none"), zorder=5)

    # Stage 1 boxes
    draw_box(ax, 0.038, 0.685, 0.21, 0.20,
             "PiT Hybrid RAG Engine",
             "Annual Reports • 10-K / Ind-AS\nConcalls • Disclosures\nBM25 + Dense + Cross-Encoder\nHard timestamp filter (≤ t)",
             fc=WHITE, ec=BLUE_BD, tc=NAVY, title_fs=8.0, body_fs=6.5, title_y=0.845)

    draw_box(ax, 0.268, 0.685, 0.22, 0.20,
             "Citation-Grounded\nDistributional DCF (C2)",
             "Passage → (Δμg, Δσg, margin,\nT_moat, WACC spread)\nMonte Carlo P(IV | D≤t)\nSobol provenance attribution",
             fc="#E6EFFA", ec=STEEL, tc=NAVY, title_fs=7.9, body_fs=6.3, title_y=0.835)

    draw_box(ax, 0.508, 0.685, 0.205, 0.20,
             "Fundamentals & Moat",
             "Financial ratios (ROCE, FCF,\nleverage, margins, growth)\nMoat durability vs. erosion\nStructured evidence spans",
             fc=WHITE, ec=BLUE_BD, tc=NAVY, title_fs=8.0, body_fs=6.5, title_y=0.845)

    draw_box(ax, 0.733, 0.685, 0.228, 0.20,
             "News, Events & Risk",
             "Open-weight PiT NLP / FinBERT\nEntity & covenant extraction\nEntity-anonymization audit\nSource tier + timestamp tag",
             fc=WHITE, ec=BLUE_BD, tc=NAVY, title_fs=8.0, body_fs=6.5, title_y=0.845)

    # Arrows inside Stage 1
    draw_arrow(ax, 0.248, 0.785, 0.268, 0.785, STEEL, lw=1.2)

    # Stage 1 -> DECAF arrows (routed cleanly without crossing lane title)
    for sx in [0.143, 0.378, 0.610, 0.847]:
        draw_arrow(ax, sx, 0.685, sx, 0.642, STEEL, lw=1.2)
    ax.text(0.50, 0.629, "Evidential Opinions  ω_m(t) = (b_m, u_m, a_m)  +  Age Δt_m  +  Relevance & Source Tier r_m",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=BLUE_BD, lw=0.8), zorder=5)
    # Single clean bus drops into DECAF below header text
    for sx in [0.143, 0.378, 0.610, 0.847]:
        draw_arrow(ax, sx, 0.614, sx, 0.556, STEEL, lw=1.0)

    # DECAF core boxes
    draw_box(ax, 0.038, 0.39, 0.215, 0.165,
             "1. Decay Kernels",
             "γ_m(Δt_m) = exp(−λ_m·Δt_m)·r_m\nAging moves belief mass b_m\ninto uncertainty mass u_m\n(no forced conviction)",
             fc=WHITE, ec=TEAL_BD, tc=TEAL, title_fs=7.9, body_fs=6.4, title_y=0.520)

    draw_box(ax, 0.278, 0.39, 0.225, 0.165,
             "2. Asymmetric Conflict\nDiscounting (DBF+)",
             "Directional matrix C_{m,m'}(t)\nFresh risk discounts stale 10-K;\nstale report never mutes crisis\nReallocates conflict → u_m",
             fc=TEAL_LT, ec=TEAL, tc=NAVY, title_fs=7.8, body_fs=6.3, title_y=0.512)

    draw_box(ax, 0.528, 0.39, 0.215, 0.165,
             "3. Regime-Isolated Gate",
             "Inputs ONLY: VIX, vol, liquidity,\ndrawdown, dispersion\n(RG-ResMoE separation rule)\nOutputs discount factors α_m",
             fc=WHITE, ec=TEAL_BD, tc=TEAL, title_fs=7.8, body_fs=6.3, title_y=0.520)

    draw_box(ax, 0.768, 0.39, 0.193, 0.165,
             "4. Fused Opinion &\nAbstention Mass",
             "ω_fused = (b_Up, b_Flat, b_Dn,\nu_fused)  |  Σb_k + u = 1\nExplicit 'Don't Know' state\nDifferentiable end-to-end",
             fc=TEAL_LT, ec=TEAL, tc=NAVY, title_fs=7.8, body_fs=6.3, title_y=0.512)

    draw_arrow(ax, 0.253, 0.472, 0.278, 0.472, TEAL, lw=1.3)
    draw_arrow(ax, 0.503, 0.472, 0.528, 0.472, TEAL, lw=1.3)
    draw_arrow(ax, 0.743, 0.472, 0.768, 0.472, TEAL, lw=1.3)

    # Bottom Stage 2 boxes
    draw_box(ax, 0.038, 0.075, 0.225, 0.185,
             "Forecasting Backbones",
             "OHLCV + RSI, MACD, EMA, BB\nStrong Baseline: LightGBM\nSequence: LSTM / GRU\nAttention: PatchTST / TS-Trans.\nPredicts h-day r_t & σ_t",
             fc=WHITE, ec=AMBER_BD, tc=NAVY, title_fs=7.9, body_fs=6.4, title_y=0.228)

    draw_box(ax, 0.290, 0.075, 0.215, 0.185,
             "Online Conformal\nPrediction Layer",
             "Adaptive Conformal Inference\nNon-stationary return bounds\n[L_t, U_t] at target coverage 1−α\nCalibrated risk bands",
             fc=AMBER_LT, ec=AMBER, tc=NAVY, title_fs=7.9, body_fs=6.3, title_y=0.218)

    draw_box(ax, 0.532, 0.075, 0.220, 0.185,
             "Cost- & Abstention-\nAware Controller",
             "WAIT if u_fused > τ_u  OR\nE[r] − c_rt ≤ 0  (STT + slip.)\nCVaR / Fractional Kelly sizing\nscaled by (1 − u_fused)",
             fc=AMBER_LT, ec=AMBER, tc=NAVY, title_fs=7.9, body_fs=6.3, title_y=0.218)

    draw_box(ax, 0.778, 0.075, 0.183, 0.185,
             "Audited Decision\n& Provenance Output",
             "BUY / WAIT / EXIT / SIZE%\nConformal stop & target\nTech exit vs. Thesis break\nCounterfactual check + Cites",
             fc=NAVY, ec=NAVY, tc=WHITE, title_fs=7.8, body_fs=6.2, title_y=0.218)
    # Fix text color inside dark navy box
    ax.texts[-1].set_color("#E2E8F0")

    draw_arrow(ax, 0.263, 0.168, 0.290, 0.168, AMBER, lw=1.3)
    draw_arrow(ax, 0.505, 0.168, 0.532, 0.168, AMBER, lw=1.3)
    draw_arrow(ax, 0.752, 0.168, 0.778, 0.168, NAVY, lw=1.3)

    # Cross-lane arrows: Stage 2 Forecasting -> DECAF (fast signals up)
    draw_arrow(ax, 0.150, 0.260, 0.150, 0.390, AMBER, lw=1.3)
    ax.text(0.158, 0.335, "Fast ω_TS, ω_Tech\n(high refresh)", fontsize=6.1, color=AMBER, fontweight="bold", va="center")

    # Cross-lane arrow: DECAF fused opinion -> Cost-Aware Controller (routed cleanly through gap)
    ax.plot([0.864, 0.864, 0.642, 0.642], [0.390, 0.340, 0.340, 0.264], color=TEAL, lw=1.45, zorder=4)
    draw_arrow(ax, 0.642, 0.280, 0.642, 0.260, TEAL, lw=1.45)
    ax.text(0.753, 0.340, "b_fused, u_fused & conflict", fontsize=6.1, color=TEAL, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec=TEAL_BD, lw=0.75), zorder=5)

    # Feedback line routed cleanly ABOVE boxes and down right outer gutter (zero overlap!)
    ax.plot([0.378, 0.378, 0.972, 0.972], [0.885, 0.902, 0.902, 0.168], color=STEEL, lw=1.05, ls="--", zorder=4)
    draw_arrow(ax, 0.972, 0.168, 0.961, 0.168, STEEL, lw=1.05, ls="--")
    ax.text(0.990, 0.475, "CG-DCF thesis-break override", fontsize=5.9, color=STEEL, style="italic",
            rotation=90, va="center", ha="center",
            bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none"))

    # Title strip
    ax.text(0.5, 0.975, "Figure 1. DualAlpha AI v2.0 — Two-Timescale Evidential Architecture & Information Flow",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.016, "Dashed line denotes slow-timescale fundamental thesis-break override separated from short-horizon technical exits.",
            ha="center", va="center", fontsize=6.9, style="italic", color=SLATE)

    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_fig2_decay_curves():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=300)
    fig.patch.set_facecolor(WHITE)

    days = np.linspace(0, 180, 400)
    # Decay kernels: γ_m(Δt) = exp(-λ_m * Δt) assuming relevance r_m = 0.90
    r = 0.90
    lam_news = np.log(2) / 5.0        # half-life 5 days
    lam_call = np.log(2) / 35.0       # half-life 35 days
    lam_qtr  = np.log(2) / 90.0       # half-life 90 days
    lam_ann  = np.log(2) / 240.0      # half-life 240 days

    g_news = r * np.exp(-lam_news * days)
    g_call = r * np.exp(-lam_call * days)
    g_qtr  = r * np.exp(-lam_qtr * days)
    g_ann  = r * np.exp(-lam_ann * days)

    ax1.plot(days, g_news, color=RED_ACC, lw=2.2, label="Breaking News (t₁/₂ ≈ 5 d)")
    ax1.plot(days, g_call, color=AMBER, lw=2.2, label="Earnings Call (t₁/₂ ≈ 35 d)")
    ax1.plot(days, g_qtr,  color=TEAL, lw=2.2, label="Quarterly Filing (t₁/₂ ≈ 90 d)")
    ax1.plot(days, g_ann,  color=STEEL, lw=2.2, label="Annual Report / Moat (t₁/₂ ≈ 240 d)")
    ax1.axhline(0.90, color=SLATE, ls=":", lw=1.0, alpha=0.6)
    ax1.text(176, 0.915, "r_m = 0.90", fontsize=6.8, color=SLATE, ha="right")

    ax1.set_title("(a) Modality-Specific Evidence Retention γ_m(Δt)", fontsize=9.0, fontweight="bold", color=NAVY, pad=8)
    ax1.set_xlabel("Document Age Δt (calendar days since publication)", fontsize=8.0, color=SLATE)
    ax1.set_ylabel("Retention Factor γ_m(Δt)", fontsize=8.0, color=SLATE)
    ax1.set_ylim(0, 1.04)
    ax1.set_xlim(0, 180)
    ax1.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.legend(fontsize=6.9, frameon=True, facecolor=WHITE, edgecolor=SLATE_BD, loc="center right")
    ax1.tick_params(labelsize=7.5, colors=SLATE)

    # Panel (b): Belief vs Uncertainty reallocation for a Quarterly Filing
    # Raw opinion: b_up = 0.65, b_flat = 0.15, b_dn = 0.08, u_0 = 0.12
    b_up0, b_fl0, b_dn0, u0 = 0.65, 0.15, 0.08, 0.12
    g = np.exp(-lam_qtr * days) * 0.92
    b_up = g * b_up0
    b_fl = g * b_fl0
    b_dn = g * b_dn0
    u = 1.0 - (b_up + b_fl + b_dn)

    ax2.stackplot(
        days, b_up, b_fl, b_dn, u,
        labels=["b_Up (bullish)", "b_Flat (neutral)", "b_Down (bearish)", "u (vacuous uncertainty)"],
        colors=[TEAL, "#94A3B8", RED_ACC, "#E2E8F0"],
        alpha=0.88, edgecolor=WHITE, linewidth=0.3
    )
    ax2.axvline(90, color=NAVY, ls="--", lw=1.1)
    ax2.text(92, 0.56, "90 d old:\n~50% mass\nmoved to u", fontsize=6.7, color=NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec=SLATE_BD, alpha=0.9))

    ax2.set_title("(b) Aging Reallocates Belief → Abstention Mass u(t)", fontsize=9.0, fontweight="bold", color=NAVY, pad=8)
    ax2.set_xlabel("Filing Age Δt (days since exchange timestamp)", fontsize=8.0, color=SLATE)
    ax2.set_ylabel("Simplex Mass (Σb_k + u = 1)", fontsize=8.0, color=SLATE)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlim(0, 180)
    ax2.legend(fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=SLATE_BD, loc="upper left")
    ax2.tick_params(labelsize=7.5, colors=SLATE)

    fig.suptitle("Figure 2. Illustrative Information-Decay Kernels & Uncertainty Reallocation in DECAF",
                 fontsize=9.8, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_decay_curves.png"), dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_fig3_ecaf_vs_decaf():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.35), dpi=300)
    fig.patch.set_facecolor(WHITE)

    scenario_text = "High-Conflict Scenario:  Bullish RSI / DL (+0.8)  vs.  Fresh Debt-Stress Disclosure (−0.9)  +  Stale 10-K (+0.5)"
    fig.text(0.5, 0.99, "Figure 3. Structural Failure of Softmax ECAF (v1.0) vs. Evidential DECAF (v2.0) Under Conflict",
             ha="center", va="top", fontsize=9.6, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.915, scenario_text, ha="center", va="top", fontsize=7.6, style="italic", color=SLATE)

    # Panel 1: Softmax ECAF v1.0
    cats1 = ["Fund.\n(stale)", "CG-DCF\n(stale)", "News/Risk\n(fresh −)", "Tech/DL\n(bullish +)", "Abstain\nMass u"]
    vals1 = [0.22, 0.18, 0.28, 0.32, 0.00]
    cols1 = [BLUE_BD, BLUE_BD, RED_ACC, AMBER, "#CBD5E1"]
    bars1 = ax1.bar(cats1, vals1, color=cols1, edgecolor=NAVY, linewidth=0.7, width=0.58)
    for b, v in zip(bars1, vals1):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.018, f"{v:.2f}", ha="center", fontsize=7.3, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 0.62)
    ax1.set_title("v1.0 Softmax ECAF  (Σ w_i = 1 forced)", fontsize=8.8, fontweight="bold", color=RED_ACC, pad=6)
    ax1.set_ylabel("Assigned Weight / Mass", fontsize=7.8, color=SLATE)
    ax1.grid(axis="y", ls="--", alpha=0.35, color="#94A3B8")
    ax1.tick_params(labelsize=7.0, colors=SLATE)
    ax1.text(0.5, 0.87, "Result: Forced decision!\nNo 'I don't know' state; stale bullish\nweights still inflate net score.",
             transform=ax1.transAxes, ha="center", va="top", fontsize=6.6, color=RED_ACC,
             bbox=dict(boxstyle="round,pad=0.25", fc=RED_LT, ec="#FCA5A5", lw=0.8))

    # Panel 2: DECAF v2.0
    cats2 = ["b_Up\n(bullish)", "b_Flat\n(neutral)", "b_Down\n(risk −)", "u_fused\n(abstain!)"]
    vals2 = [0.14, 0.09, 0.25, 0.52]
    cols2 = [TEAL, "#94A3B8", RED_ACC, NAVY]
    bars2 = ax2.bar(cats2, vals2, color=cols2, edgecolor=NAVY, linewidth=0.7, width=0.52)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.018, f"{v:.2f}", ha="center", fontsize=7.3, fontweight="bold", color=NAVY)
    ax2.axhline(0.40, color=AMBER, ls="--", lw=1.2)
    ax2.text(0.03, 0.415, "τ_u = 0.40 (abstain threshold)", fontsize=6.4, color=AMBER, fontweight="bold",
             ha="left", bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none", alpha=0.88))
    ax2.set_ylim(0, 0.62)
    ax2.set_title("v2.0 Evidential DECAF  (Σ b_k + u = 1)", fontsize=8.8, fontweight="bold", color=TEAL, pad=6)
    ax2.grid(axis="y", ls="--", alpha=0.35, color="#94A3B8")
    ax2.tick_params(labelsize=7.3, colors=SLATE)
    ax2.text(0.32, 0.87, "Result: u_fused = 0.52 > τ_u\n→ WAIT / CUT SIZE!\nStale filings discounted by conflict.",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.6, color=TEAL,
             bbox=dict(boxstyle="round,pad=0.25", fc=TEAL_LT, ec=TEAL_BD, lw=0.8))

    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(os.path.join(OUT_DIR, "fig3_ecaf_vs_decaf.png"), dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_fig4_roadmap():
    fig, ax = plt.subplots(figsize=(9.8, 4.15), dpi=300)
    fig.patch.set_facecolor(WHITE)

    tasks = [
        ("Paper Draft, Reproducible Repo & Artifacts", 5.0, 1.0, NAVY),
        ("Leakage Audit (Anonymized) & Counterfactuals", 4.2, 1.1, RED_ACC),
        ("Full Ablations (E0–E10) & Regime/Cost Tests", 3.8, 1.3, STEEL),
        ("Conformal Intervals & Cost-Aware Sizing", 3.1, 1.0, AMBER),
        ("DECAF Engine (Decay + Asym. DBF + Gate)", 2.3, 1.3, TEAL),
        ("TradeSense v2 (LightGBM, LSTM, PatchTST)", 1.7, 1.0, AMBER),
        ("CG-DCF Distributional Valuation + Sobol Attr.", 1.2, 1.2, STEEL),
        ("PiT Hybrid RAG + Entity-Masking Pipeline", 0.5, 1.2, STEEL),
        ("PiT Dataset, Delisted Univ. & Cost Model", 0.0, 1.0, NAVY),
    ]

    y_pos = np.arange(len(tasks))
    for i, (label, start, dur, col) in enumerate(tasks):
        ax.barh(i, dur, left=start, height=0.58, color=col, edgecolor=WHITE, linewidth=0.8, alpha=0.92, zorder=3)
        ax.text(start + dur / 2, i, f"M{int(np.floor(start)+1)}–M{int(np.ceil(start+dur))}" if dur > 1.05 else f"M{int(np.floor(start)+1)}",
                ha="center", va="center", color=WHITE, fontsize=6.5, fontweight="bold", zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=7.6, color=NAVY, fontweight="bold")
    ax.set_xlim(0, 6.0)
    ax.set_xticks(np.arange(0, 6.5, 1.0))
    ax.set_xticklabels(["Start", "Month 1", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6"],
                       fontsize=7.8, color=SLATE, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Milestone diamond
    ax.scatter([6.0], [0], marker="D", s=45, color=TEAL, zorder=5)
    ax.text(5.90, -0.58, "Submission", fontsize=6.3, color=TEAL, fontweight="bold", ha="right", va="center")

    legend_handles = [
        mpatches.Patch(color=NAVY, label="Data / Paper"),
        mpatches.Patch(color=STEEL, label="DuraFund v2 / RAG / CG-DCF"),
        mpatches.Patch(color=TEAL, label="DECAF Core (C1)"),
        mpatches.Patch(color=AMBER, label="TradeSense v2 & Conformal"),
        mpatches.Patch(color=RED_ACC, label="Leakage & Counterfactuals (C3)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", ncol=5, fontsize=6.3, frameon=True,
              facecolor=WHITE, edgecolor=SLATE_BD, bbox_to_anchor=(0.47, 1.13))

    ax.set_title("Figure 4. Research-First Six-Month Implementation Roadmap (DualAlpha AI v2.0)",
                 fontsize=9.8, fontweight="bold", color=NAVY, pad=36)
    fig.text(0.50, -0.025,
             "Scope discipline (v2.0): UI dashboard & Docker containerization deferred to post-submission to protect time for core theory, benchmark quality & ablations.",
             ha="center", va="top", fontsize=6.6, style="italic", color=SLATE)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_roadmap_gantt.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_equation_png(name, tex, fontsize=11.8, figsize=(7.6, 0.62)):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor("#F6F9FC")
    ax.set_facecolor("#F6F9FC")
    ax.axis("off")
    ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize, color=NAVY)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#F6F9FC")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_decay_curves()
    make_fig3_ecaf_vs_decaf()
    make_fig4_roadmap()

    # Crisp STIX math equation cards
    make_equation_png(
        "eq1_opinion.png",
        r"$\omega_{m,t} = (\mathbf{b}_{m,t},\, u_{m,t},\, \mathbf{a}_{m,t}), \quad b_{m,k,t} = \frac{e_{m,k,t}}{S_{m,t}}, \quad u_{m,t} = \frac{K}{S_{m,t}}, \quad S_{m,t} = \sum_{k=1}^{K} e_{m,k,t} + K$",
        fontsize=10.6, figsize=(8.2, 0.64)
    )
    make_equation_png(
        "eq2_decay.png",
        r"$\gamma_m(\Delta t_{m,t}) = r_{m,t} \cdot \exp(-\lambda_m \Delta t_{m,t}) \;\in\; [0,1], \qquad \tilde{\mathbf{b}}_{m,t} = \gamma_m \mathbf{b}_{m,t}, \qquad \tilde{u}_{m,t} = 1 - \gamma_m(1 - u_{m,t})$",
        fontsize=10.4, figsize=(8.2, 0.60)
    )
    make_equation_png(
        "eq3_conflict.png",
        r"$\alpha_{m,t} = \sigma\left(g_\phi(\mathbf{z}^{\mathrm{reg}}_t)_m - \sum_{m' \neq m} \kappa_{m' \to m} \cdot \mathrm{Conf}(\tilde{\omega}_{m,t},\,\tilde{\omega}_{m',t})\right), \quad \mathbf{b}^{\mathrm{disc}}_{m,t} = \alpha_{m,t}\,\tilde{\mathbf{b}}_{m,t}$",
        fontsize=9.9, figsize=(8.6, 0.68)
    )
    make_equation_png(
        "eq4_loss.png",
        r"$\mathcal{L}_{\mathrm{DECAF}} = \mathcal{L}_{\mathrm{edl}}(\mathbf{y}_t, \boldsymbol{\alpha}_t) + \beta_{\mathrm{kl}}\,\mathrm{KL}\left(\mathrm{Dir}(\tilde{\boldsymbol{\alpha}}_t) \,\|\, \mathrm{Dir}(\mathbf{1})\right) + \beta_{\mathrm{cf}}\,\mathcal{L}_{\mathrm{conflict}} - \beta_{\mathrm{ec}}\,\mathbb{E}\left[U_{\mathrm{net}}(w^{\mathrm{pos}}_t, r_{t:t+h}, c_{\mathrm{rt}})\right]$",
        fontsize=9.4, figsize=(8.6, 0.66)
    )
    make_equation_png(
        "eq5_cgdcf.png",
        r"$P\left(IV_t \mid \mathcal{D}_{\leq t}\right) = \int \mathrm{DCF}\left(\boldsymbol{\psi}_0 + \Delta\boldsymbol{\psi}(\mathcal{E}_{\leq t})\right)\,p\left(\Delta\boldsymbol{\psi} \mid \mathcal{E}_{\leq t}\right)\,d(\Delta\boldsymbol{\psi}), \qquad \mathrm{MoS}_t = \frac{IV_t - P_t}{P_t}$",
        fontsize=9.9, figsize=(8.5, 0.64)
    )
    # Piecewise Equation 6 rendered cleanly without \begin{cases}
    fig, ax = plt.subplots(figsize=(8.6, 0.88), dpi=300)
    fig.patch.set_facecolor("#F6F9FC")
    ax.set_facecolor("#F6F9FC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.115, 0.50, r"$w^{\mathrm{pos}}_t \;=\;$", ha="right", va="center", fontsize=11.0, color=NAVY)
    ax.text(0.130, 0.50, r"$\{$", ha="center", va="center", fontsize=40, color=NAVY, fontweight="light")
    ax.text(0.160, 0.72, r"$0 \;\; (\mathrm{WAIT\;/\;ABSTAIN}),$", ha="left", va="center", fontsize=10.0, color=NAVY)
    ax.text(0.495, 0.72, r"$\mathrm{if}\;\; u^{\mathrm{fused}}_t > \tau_u \;\;\mathrm{or}\;\; L^{\mathrm{conf}}_t + \delta_{\mathrm{req}} \leq c_{\mathrm{rt}}$", ha="left", va="center", fontsize=9.8, color=NAVY)
    ax.text(0.160, 0.28, r"$\mathrm{clip}\left(\eta \cdot (1 - u^{\mathrm{fused}}_t) \cdot \frac{\hat{\mu}_t - c_{\mathrm{rt}}}{\mathrm{CVaR}_{0.95}(r_t)},\; 0,\; w_{\max}\right),$", ha="left", va="center", fontsize=9.6, color=NAVY)
    ax.text(0.640, 0.28, r"$\mathrm{otherwise}$", ha="left", va="center", fontsize=9.8, color=NAVY)
    fig.savefig(os.path.join(OUT_DIR, "eq6_sizing.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#F6F9FC")
    plt.close(fig)
    print("Generated all figures and equation cards in:", OUT_DIR)
