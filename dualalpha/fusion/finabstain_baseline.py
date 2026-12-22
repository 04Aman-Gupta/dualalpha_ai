"""FinAbstain-style Selective Prediction Baseline (Experiment E9).

Inspired by Torres et al. (July 2026, arXiv:2607.24875): combines independent
modality disagreement + retrieval relevance into a hybrid uncertainty score and
abstains when uncertainty exceeds a validation-tuned threshold (without
differentiable decay kernels, asymmetric conflict matrix, or CVaR cost sizing).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def predict_finabstain_style(
    probs_base: np.ndarray,
    z_signals: np.ndarray,
    relevances: np.ndarray,
    abstain_threshold: float = 0.45,
) -> Dict[str, np.ndarray]:
    """Compute hybrid uncertainty score from cross-signal disagreement + relevance."""
    # Cross-modality directional disagreement (std across [-1, 1] signals)
    disagree = np.clip(np.std(z_signals, axis=1) / 0.85, 0.0, 1.0)
    weak_rel = 1.0 - np.clip(np.mean(relevances, axis=1), 0.0, 1.0)
    ent = -np.sum(probs_base * np.log(np.clip(probs_base, 1e-8, 1.0)), axis=-1) / np.log(3.0)
    hybrid_u = np.clip(0.40 * disagree + 0.30 * weak_rel + 0.30 * ent, 0.0, 1.0)
    abstain = hybrid_u > abstain_threshold
    return {"probs": probs_base, "hybrid_u": hybrid_u, "abstain": abstain}
