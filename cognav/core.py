"""Localized Intelligence Core (105).

Couples the Multi-Layer Contextual Fusion Mechanism (106/200), the Behavior
Drift Learning Engine (107/300) and the Explainable Routing Justification
Module (108/400) through the shared Local User Model (307). Nothing in this
class performs network I/O: every step runs on the client device.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .cognitive import CognitiveState, CognitiveStateEstimator
from .config import Config
from .confidence import ScoredRoute, present, score
from .context import TripContext, encode
from .drift import BehaviorDriftEngine, DriftDecision, classify_outcome
from .explain import Explanation, explain
from .fusion import FusionResult, effective_logits, fuse
from .map_data import CandidateRouteGenerator, Route
from .telemetry import TelemetryStatus
from .user_model import STRESS_BUCKET, LocalUserModel, UserProfile


@dataclass
class Recommendation:
    routes: list                 # all candidate routes (207), indexed by route_id
    ranked: list                 # list[ScoredRoute] ordered by confidence
    presented: list              # top-k shown on the UI (110)
    fusion: FusionResult
    cognitive: CognitiveState
    context: TripContext
    explanation: Explanation | None
    now: float
    latency_ms: float = 0.0

    @property
    def top(self) -> ScoredRoute:
        return self.presented[0]


class CognitiveNavigator:
    """The proposed system (100)."""

    name = "CogNav (proposed)"

    def __init__(self, profile: UserProfile | None = None, config: Config | None = None,
                 generator: CandidateRouteGenerator | None = None, model: LocalUserModel | None = None,
                 learn: bool = True, explain_enabled: bool = True):
        self.cfg = config or Config()
        self.model = model or LocalUserModel.cold_start(profile or UserProfile(), self.cfg.fusion.prior_logits)
        self.generator = generator
        self.estimator = CognitiveStateEstimator(self.cfg.cognitive)
        self.drift = BehaviorDriftEngine(self.cfg.drift)
        self.learn = learn
        self.explain_enabled = explain_enabled
        self.rng = np.random.default_rng(self.cfg.seed)

    # ----------------------------------------------------------------- 301
    def recommend(self, origin, dest, ctx: TripContext, telemetry=(), now: float = 0.0,
                  status: TelemetryStatus | None = None) -> Recommendation:
        if self.generator is None:
            raise ValueError("a CandidateRouteGenerator (local map data) is required")
        return self.recommend_routes(self.generator.generate(origin, dest, ctx.hour), ctx,
                                     telemetry, now, status)

    def recommend_routes(self, routes: list[Route], ctx: TripContext, telemetry=(), now: float = 0.0,
                         status: TelemetryStatus | None = None) -> Recommendation:
        t0 = time.perf_counter()
        use_cog = self.cfg.use_cognitive_layer
        cog = self.estimator.estimate(list(telemetry), now, status) if use_cog else CognitiveState.neutral()
        feats = encode(routes, ctx, self.model, cog, use_cognitive=use_cog)
        fr = fuse(feats, effective_logits(self.model, cog, self.cfg.fusion, use_cog))
        ranked = score(routes, fr, self.model, self.cfg.confidence, self.rng,
                       self.cfg.drift.choice_temperature,
                       STRESS_BUCKET if (use_cog and cog.elevated) else ctx.bucket)
        shown = present(ranked, self.cfg.confidence.top_k)
        expl = explain(shown[0].route.route_id, ranked, fr, ctx, self.model, cog,
                       self.cfg.confidence) if self.explain_enabled else None
        return Recommendation(routes, ranked, shown, fr, cog, ctx, expl, now,
                              (time.perf_counter() - t0) * 1e3)

    # ------------------------------------------------------------- 302-307
    def feedback(self, rec: Recommendation, driven: Route | None) -> DriftDecision:
        outcome = classify_outcome(rec.top.route, driven)
        if not self.learn:
            from .drift import DriftDecision as D
            return D(outcome, 0.0, 0.0, False, False, "learning disabled")
        chosen_idx = driven.route_id if driven is not None else None
        return self.drift.observe(self.model, rec.fusion, [s.route.route_id for s in rec.presented],
                                  chosen_idx, outcome, rec.cognitive, rec.now, rec.context.bucket,
                                  rec.routes)
