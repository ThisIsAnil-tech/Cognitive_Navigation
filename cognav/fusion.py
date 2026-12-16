"""Dynamic Weighting Logic (205).

S(r) = w1*f201(r) + w2*f202(r) + w3*f203(r) + w4*f204(r),  w = softmax(theta)

theta (the layer logits) lives in the Local User Model and is recalibrated by
the Behavior Drift Learning Engine. Under an active stress-elevated state a
bounded upward adjustment is applied to theta_4 for this request only (the
others fall correspondingly through softmax re-normalisation); the stored
logits are not changed. In a nominal state -- or when telemetry is degraded --
layer 204 is masked out and the weights re-normalise over layers 201-203.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cognitive import CognitiveState
from .config import FusionConfig
from .context import LayerFeatures
from .user_model import LocalUserModel, softmax


MASKED = -50.0   # logit of an inactive layer (softmax weight ~ 0)


@dataclass
class FusionResult:
    S: np.ndarray            # fused suitability per route
    weights: np.ndarray      # effective w1..w4 used for this request
    logits: np.ndarray       # effective logits (stored + transient stress boost)
    features: LayerFeatures


def effective_logits(model: LocalUserModel, cog: CognitiveState, cfg: FusionConfig,
                     use_cognitive: bool = True) -> np.ndarray:
    theta = model.layer_logits.copy()
    if use_cognitive and cog.elevated:
        theta[3] += min(cfg.max_stress_boost, cfg.stress_logit_boost * (0.5 + cog.stress))
    else:
        theta[3] = MASKED
    return theta


def fuse(features: LayerFeatures, theta: np.ndarray) -> FusionResult:
    w = softmax(theta)
    S = features.F @ w
    return FusionResult(S=S, weights=w, logits=theta, features=features)


def grad_S_theta(fr: FusionResult) -> np.ndarray:
    """dS/dtheta for each route, shape (n, 4): w_j (f_j - S)."""
    return fr.weights[None, :] * (fr.features.F - fr.S[:, None])


def grad_S_style(fr: FusionResult, style: np.ndarray) -> np.ndarray:
    """dS/dphi for the route-style logits, shape (n, 3)."""
    frac = fr.features.frac
    m = frac @ style
    return fr.weights[0] * fr.features.style_coef * style[None, :] * (frac - m[:, None])
