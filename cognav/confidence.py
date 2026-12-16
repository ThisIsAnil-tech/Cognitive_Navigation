"""Suitability Confidence Score (206) and confidence-weighted multi-route ranking.

Weighted embodiment:  C = alpha*S + beta*A + gamma*M
  S  fused contextual suitability (205)
  A  Laplace-smoothed historical acceptance rate of routes of the same type (307)
  M  model certainty: share of a perturbed-weight ensemble (Dirichlet samples
     around w) whose members vote this route the most suitable

Bayesian embodiment: posterior mean acceptance of the route, with the
choice-model probability as prior and the type's acceptance record as
evidence, shrunk towards 1/n in proportion to ensemble disagreement
(1 - largest vote share).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ConfidenceConfig
from .fusion import FusionResult
from .map_data import Route
from .user_model import LocalUserModel, softmax


@dataclass
class ScoredRoute:
    route: Route
    S: float
    A: float
    M: float
    C: float
    rank: int = -1


def model_certainty(fr: FusionResult, cfg: ConfidenceConfig, rng: np.random.Generator) -> np.ndarray:
    n = fr.features.F.shape[0]
    if n == 1:
        return np.ones(1)
    active = fr.weights > 1e-6                              # masked layers stay masked
    alpha = np.clip(cfg.ensemble_concentration * fr.weights[active], 1e-3, None)
    W = rng.dirichlet(alpha, size=cfg.ensemble_size)
    Sk = W @ fr.features.F[:, active].T                    # (K, n)
    votes = np.bincount(np.argmax(Sk, axis=1), minlength=n)
    return votes / cfg.ensemble_size


def score(routes: list[Route], fr: FusionResult, model: LocalUserModel, cfg: ConfidenceConfig,
          rng: np.random.Generator, choice_temperature: float = 10.0, bucket: str | None = None) -> list[ScoredRoute]:
    A = np.array([model.acceptance_rate(r.route_type, cfg.laplace, bucket) for r in routes])
    M = model_certainty(fr, cfg, rng)
    if cfg.mode == "bayesian":
        p = softmax(choice_temperature * fr.S)
        shown = np.array([model.acceptance[r.route_type][1] for r in routes])
        chosen = np.array([model.acceptance[r.route_type][0] for r in routes])
        kappa = 5.0
        post = (chosen + kappa * p * len(routes)) / (shown + kappa * len(routes))
        disagreement = 1.0 - float(M.max())
        C = (1 - disagreement) * post + disagreement / len(routes)
    else:
        C = cfg.alpha * fr.S + cfg.beta * A + cfg.gamma * M
    out = [ScoredRoute(r, float(s), float(a), float(m), float(c))
           for r, s, a, m, c in zip(routes, fr.S, A, M, C)]
    return rank(out, cfg.tie_tolerance)


def rank(scored: list[ScoredRoute], tol: float) -> list[ScoredRoute]:
    """Sort by descending C; routes within `tol` of each other are tie-broken
    in favour of the route type the user has most consistently accepted (A)."""
    s = sorted(scored, key=lambda x: -x.C)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[i].C - s[j].C <= tol:
            j += 1
        s[i:j] = sorted(s[i:j], key=lambda x: (-x.A, -x.C))
        i = j
    for k, x in enumerate(s):
        x.rank = k
    return s


def present(ranked: list[ScoredRoute], top_k: int) -> list[ScoredRoute]:
    """Surface the top-k, always preserving at least one alternative."""
    return ranked[:max(2, top_k)] if len(ranked) > 1 else ranked[:1]
