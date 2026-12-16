"""Context input layers 201-204 of the Multi-Layer Contextual Fusion Mechanism.

Each layer maps (route, context) to a normalised contribution f in [0, 1].
Every layer is itself a fixed convex combination of named sub-factors, so the
explainability module can attribute a decision down to individual factors
(e.g. "vehicle suitability", "routine pattern", "flood exposure").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cognitive import CognitiveState
from .config import LAYERS, ROAD_CLASSES
from .map_data import Route, time_bucket
from .user_model import LocalUserModel

VEHICLE_SUITABILITY = {
    # penalty coefficients per road class fraction
    "car": {"highway": 0.0, "arterial": 0.0, "local": 0.3},
    "two_wheeler": {"highway": 0.8, "arterial": 0.0, "local": 0.0},
    "truck": {"highway": 0.0, "arterial": 0.2, "local": 0.8},
    "ev": {"highway": 0.4, "arterial": 0.0, "local": 0.1},
}

SUB_COEF = {
    "static": {"route style preference": 0.5, "vehicle suitability": 0.3, "speed preference": 0.2},
    "environmental": {"weather/flood exposure": 0.75, "night-time visibility": 0.25},
    "cognitive": {"fewer turns and intersections": 0.6, "less high-speed merging": 0.4},
}


@dataclass
class TripContext:
    """Temporal (202) and environmental (203) context of one routing request."""

    hour: float = 9.0
    urgency: float = 0.5          # 0 = leisure, 1 = must arrive ASAP
    rain: float = 0.0             # 0 = dry, 1 = heavy rain
    night: bool = False

    @property
    def bucket(self) -> str:
        return time_bucket(self.hour)


@dataclass
class LayerFeatures:
    F: np.ndarray                       # (n_routes, 4) layer contributions f(201..204)
    sub: list = field(default_factory=list)   # per layer: {name: (coef, values[n])}
    frac: np.ndarray | None = None      # (n_routes, 3) road-class fractions (for style gradient)
    style_coef: float = 0.5


def encode(routes: list[Route], ctx: TripContext, model: LocalUserModel,
           cog: CognitiveState, use_cognitive: bool = True) -> LayerFeatures:
    n = len(routes)
    frac = np.array([r.frac_vec for r in routes])
    times = np.array([r.time_min for r in routes])
    t_min = times.min()
    prof = model.profile

    # ---- 201 static user attributes ------------------------------------------------
    style = frac @ model.style
    pen = VEHICLE_SUITABILITY.get(prof.vehicle, VEHICLE_SUITABILITY["car"])
    vehicle = 1.0 - frac @ np.array([pen[c] for c in ROAD_CLASSES])
    speed = np.array([r.distance_km / max(r.time_min, 1e-6) * 60.0 for r in routes]) / 80.0
    speed = np.clip(speed, 0, 1)
    speed_term = prof.speed_pref * speed + (1 - prof.speed_pref) * (1 - speed)
    s_static = {"route style preference": style, "vehicle suitability": vehicle,
                "speed preference": speed_term}

    # ---- 202 temporal: urgency + routine ------------------------------------------
    lam = 0.5 + 0.5 * ctx.urgency
    eff = t_min / times
    mix = model.routine_mix(ctx.bucket)
    routine = np.full(n, 0.5) if mix is None else 1.0 - 0.5 * np.abs(frac - mix).sum(axis=1)
    s_temporal = {"time efficiency": eff, "routine pattern": routine}
    temporal_coef = {"time efficiency": lam, "routine pattern": 1.0 - lam}

    # ---- 203 environmental ---------------------------------------------------------
    flood = np.array([r.flood_exposure for r in routes])
    weather = 1.0 - ctx.rain * np.clip(0.7 * flood / 0.3 + 0.3 * frac[:, 2], 0, 1)
    night = 1.0 - float(ctx.night) * 0.6 * frac[:, 2]
    s_env = {"weather/flood exposure": weather, "night-time visibility": night}

    # ---- 204 inferred cognitive ----------------------------------------------------
    # driving-workload index: dense turns/intersections and high-speed merging
    # both raise workload; under stress, low-workload routes score higher. The
    # layer is only *active* (non-zero weight) in a stress-elevated state, see
    # fusion.effective_logits; otherwise it is masked out, as in the
    # degraded-telemetry fallback to layers 201-203.
    s_cog = {"fewer turns and intersections": np.array([1.0 - r.complexity for r in routes]),
             "less high-speed merging": 1.0 - frac[:, 0]}

    sub = [
        {k: (SUB_COEF["static"][k], v) for k, v in s_static.items()},
        {k: (temporal_coef[k], v) for k, v in s_temporal.items()},
        {k: (SUB_COEF["environmental"][k], v) for k, v in s_env.items()},
        {k: (SUB_COEF["cognitive"][k], v) for k, v in s_cog.items()},
    ]
    F = np.stack([sum(c * v for c, v in layer.values()) for layer in sub], axis=1)
    assert F.shape == (n, len(LAYERS))
    return LayerFeatures(F=np.clip(F, 0, 1), sub=sub, frac=frac, style_coef=SUB_COEF["static"]["route style preference"])
