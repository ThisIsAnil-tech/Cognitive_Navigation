"""Baselines and ablations used in the evaluation.

* FastestRoute        -- conventional static optimisation (min travel time).
* StaticAttribute     -- attribute-based personalisation with fixed weights and
                         the user's stated style; no cognitive layer, no
                         learning (in the spirit of static attribute models).
* Ablations of CogNav -- built through ``make_policy`` by switching individual
                         components off.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .cognitive import CognitiveState
from .config import Config
from .confidence import ScoredRoute
from .context import TripContext
from .core import CognitiveNavigator, Recommendation
from .drift import DriftDecision, classify_outcome
from .user_model import UserProfile


class FastestRoute:
    name = "Fastest route (static)"

    def __init__(self, profile: UserProfile | None = None, top_k: int = 3, **_):
        self.top_k = top_k

    def recommend_routes(self, routes, ctx: TripContext, telemetry=(), now=0.0, status=None) -> Recommendation:
        t0 = time.perf_counter()
        order = sorted(routes, key=lambda r: r.time_min)
        tmin = order[0].time_min
        ranked = [ScoredRoute(r, tmin / r.time_min, 0.0, 1.0, tmin / r.time_min, k) for k, r in enumerate(order)]
        return Recommendation(routes, ranked, ranked[:max(2, self.top_k)], None, CognitiveState.neutral(), ctx,
                              None, now, (time.perf_counter() - t0) * 1e3)

    def feedback(self, rec, driven) -> DriftDecision:
        return DriftDecision(classify_outcome(rec.top.route, driven), 0, 0, False, False, "static")


POLICIES = {
    "fastest": "Fastest route (static)",
    "static_attr": "Static attribute personalisation",
    "cognav": "CogNav (proposed)",
    "no_cognitive": "CogNav w/o cognitive layer (204)",
    "no_stress_guard": "CogNav w/o stress guard (Claim 2)",
    "strict_guard": "CogNav w/ strict stress guard (freeze all)",
    "ungated": "CogNav w/o drift gating (always update)",
    "no_confidence": "CogNav w/o A,M confidence terms",
}


def make_policy(key: str, profile: UserProfile, config: Config | None = None, seed: int = 0):
    cfg = copy.deepcopy(config or Config())
    cfg.seed = seed
    if key == "fastest":
        return FastestRoute(profile, cfg.confidence.top_k)
    if key == "static_attr":
        cfg.use_cognitive_layer = False
        p = CognitiveNavigator(profile, cfg, learn=False, explain_enabled=False)
    elif key == "cognav":
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    elif key == "no_cognitive":
        cfg.use_cognitive_layer = False
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    elif key == "no_stress_guard":
        cfg.drift.stress_guard = "off"
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    elif key == "strict_guard":
        cfg.drift.stress_guard = "strict"
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    elif key == "ungated":
        cfg.drift.gated = False
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    elif key == "no_confidence":
        cfg.confidence.alpha, cfg.confidence.beta, cfg.confidence.gamma = 1.0, 0.0, 0.0
        p = CognitiveNavigator(profile, cfg, explain_enabled=False)
    else:
        raise KeyError(key)
    p.name = POLICIES[key]
    return p
