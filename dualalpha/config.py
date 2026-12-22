"""Central typed configuration for DualAlpha AI v2.0."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data_store"


@dataclass
class CostConfig:
    """Realistic Indian NSE/BSE delivery equity round-trip cost parameters."""
    brokerage_bps: float = 2.0        # per side (discount broker cap / institutional)
    stt_bps: float = 10.0             # 0.1% per side on delivery
    exchange_sebi_bps: float = 0.4    # exchange + SEBI turnover fee
    stamp_duty_bps: float = 1.5       # buy side only (approx amortized per side: 0.75)
    gst_rate: float = 0.18            # 18% GST on brokerage + exchange fees
    slippage_bps: float = 8.0         # base half-spread + impact
    vol_slippage_scale: float = 15.0  # extra bps scaled by annualized vol

    def one_way_cost(self, realized_vol: float = 0.25) -> float:
        """Total one-way fractional cost (e.g., 0.0022 ≈ 22 bps)."""
        service = self.brokerage_bps + self.exchange_sebi_bps
        gst = service * self.gst_rate
        total_bps = (
            service + gst + self.stt_bps + 0.5 * self.stamp_duty_bps
            + self.slippage_bps + self.vol_slippage_scale * max(0.0, realized_vol - 0.15)
        )
        return total_bps / 10_000.0

    @property
    def round_trip_base(self) -> float:
        return 2.0 * self.one_way_cost(0.25)


@dataclass
class ModalityConfig:
    """Modality ordering and domain half-life priors (calendar days)."""
    names: List[str] = field(default_factory=lambda: [
        "fund", "dcf", "moat", "news", "dl_ts", "tech"
    ])
    half_lives_days: Dict[str, float] = field(default_factory=lambda: {
        "fund": 120.0,   # quarterly financials
        "dcf": 120.0,    # CG-DCF updates on filings/events
        "moat": 240.0,   # annual report durability
        "news": 5.0,     # breaking news / risk events
        "dl_ts": 5.0,    # fast sequence forecast
        "tech": 3.0,     # momentum/oscillators
    })


@dataclass
class DECAFConfig:
    """Hyperparameters for DECAF evidential fusion core."""
    num_classes: int = 3              # {0: Down, 1: Flat, 2: Up}
    gate_hidden_dim: int = 16
    gate_dropout: float = 0.20
    epochs: int = 24
    lr: float = 4.0e-3
    weight_decay: float = 1e-3
    batch_size: int = 256
    beta_kl: float = 0.08             # KL penalty on misleading evidence
    beta_conflict: float = 0.10       # conflict-residual alignment weight
    beta_econ: float = 0.25           # cost-aware economic utility weight
    conflict_l1: float = 0.01         # sparsity on asymmetric conflict matrix
    abstain_threshold: float = 0.42   # τ_u (tuned on validation fold)
    dir_threshold: float = 0.04       # τ_dir minimum (b_Up - b_Down) edge
    use_decay: bool = True
    use_asymmetric_conflict: bool = True
    isolate_regime_gate: bool = True


@dataclass
class ConformalConfig:
    """Adaptive Conformal Inference (ACI) & CVaR sizing parameters."""
    alpha_target: float = 0.20        # 80% target coverage interval
    eta_aci: float = 0.025            # adaptive step size
    min_calib_window: int = 40
    max_calib_window: int = 180
    kelly_fraction: float = 0.45
    max_position: float = 0.20        # hard single-name cap (20%)
    max_sector_weight: float = 0.40   # hard sector cap (40%)
    drawdown_stop: float = 0.18       # portfolio circuit breaker


@dataclass
class ExperimentConfig:
    """Top-level reproducible research experiment config."""
    seed: int = 42
    horizon_days: int = 5             # primary timing horizon (also supports 20)
    train_frac: float = 0.55
    val_frac: float = 0.20            # final 0.25 is strictly unseen out-of-sample
    embargo_days: int = 5             # purged gap >= horizon_days
    n_bootstrap: int = 400
    n_mc_dcf: int = 600               # Monte Carlo draws for CG-DCF (fast & accurate)
    costs: CostConfig = field(default_factory=CostConfig)
    modalities: ModalityConfig = field(default_factory=ModalityConfig)
    decaf: DECAFConfig = field(default_factory=DECAFConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
