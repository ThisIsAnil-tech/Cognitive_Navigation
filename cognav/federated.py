"""Optional, opt-in privacy-preserving federated aggregation of cold-start priors.

Only abstracted personalisation parameters (the layer and style logits) are
shared -- never telemetry, trip logs or acceptance records. Each client clips
its update to a bounded L2 norm and adds Gaussian noise before sharing
(the Gaussian mechanism of differential privacy); the aggregator averages the
noisy updates into a new cold-start prior for future users.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .user_model import LocalUserModel


@dataclass
class ClientUpdate:
    layer_delta: np.ndarray
    style_delta: np.ndarray


def client_update(model: LocalUserModel, prior_layer, prior_style, clip: float = 1.0,
                  noise_multiplier: float = 0.5, rng: np.random.Generator | None = None,
                  opted_in: bool = True) -> ClientUpdate | None:
    if not opted_in:
        return None
    rng = rng or np.random.default_rng()
    d = np.concatenate([model.layer_logits - np.asarray(prior_layer), model.style_logits - np.asarray(prior_style)])
    d = d * min(1.0, clip / (np.linalg.norm(d) + 1e-12))
    d = d + rng.normal(0.0, noise_multiplier * clip, size=d.shape)
    k = len(model.layer_logits)
    return ClientUpdate(d[:k], d[k:])


def aggregate(prior_layer, prior_style, updates: list[ClientUpdate | None]):
    ups = [u for u in updates if u is not None]
    if not ups:
        return np.asarray(prior_layer, float), np.asarray(prior_style, float)
    return (np.asarray(prior_layer, float) + np.mean([u.layer_delta for u in ups], axis=0),
            np.asarray(prior_style, float) + np.mean([u.style_delta for u in ups], axis=0))
