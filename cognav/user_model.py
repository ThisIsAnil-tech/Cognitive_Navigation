"""Local User Model (307): the single on-device source of truth.

Holds the *personalisation layer* only (layer-weight logits w1..w4, the
learned route-style preference, acceptance statistics, routine patterns and
cognitive-state history). The base model (context encoders) is fixed code and
never modified on-device, which bounds the cost of on-device learning and
gives a stable fallback if personalisation data is corrupted or reset.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import LAYERS, ROAD_CLASSES

SCHEMA_VERSION = 2
STRESS_BUCKET = "stress"   # acceptance statistics recorded in stress-elevated states


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=float)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


@dataclass
class UserProfile:
    """Static User Attributes (102 / layer 201)."""

    vehicle: str = "car"                  # car | two_wheeler | truck | ev
    stated_style: dict = field(default_factory=lambda: {"highway": 0.5, "arterial": 0.3, "local": 0.2})
    speed_pref: float = 0.5               # 0 = relaxed, 1 = speed-seeking


@dataclass
class LocalUserModel:
    profile: UserProfile = field(default_factory=UserProfile)
    layer_logits: np.ndarray = field(default_factory=lambda: np.zeros(len(LAYERS)))
    style_logits: np.ndarray = field(default_factory=lambda: np.zeros(len(ROAD_CLASSES)))
    acceptance: dict = field(default_factory=lambda: {c: [0.0, 0.0] for c in ROAD_CLASSES})
    routine: dict = field(default_factory=dict)          # time bucket -> [mix(3), count]
    residuals: deque = field(default_factory=lambda: deque(maxlen=200))
    outcomes: deque = field(default_factory=lambda: deque(maxlen=200))   # observed y
    stress_history: deque = field(default_factory=lambda: deque(maxlen=500))
    recalibration_times: deque = field(default_factory=lambda: deque(maxlen=1000))
    dev_fast: float = 0.0
    dev_slow: float = 0.0
    drift_active: bool = False
    trip_count: int = 0
    n_recalibrations: int = 0
    n_suppressed_stress: int = 0
    n_rollbacks: int = 0
    checkpoint: dict | None = None
    version: int = SCHEMA_VERSION

    # ------------------------------------------------------------------ init
    @classmethod
    def cold_start(cls, profile: UserProfile, prior_logits, prior_style=None) -> "LocalUserModel":
        m = cls(profile=profile)
        m.layer_logits = np.array(prior_logits, dtype=float)
        s = np.array([profile.stated_style.get(c, 1e-3) for c in ROAD_CLASSES], dtype=float)
        m.style_logits = np.log(np.clip(s / s.sum(), 1e-3, None)) if prior_style is None \
            else np.array(prior_style, dtype=float)
        return m

    # ------------------------------------------------------------- accessors
    @property
    def weights(self) -> np.ndarray:
        return softmax(self.layer_logits)

    @property
    def style(self) -> np.ndarray:
        return softmax(self.style_logits)

    def acceptance_rate(self, route_type: str, laplace: float = 1.0, bucket: str | None = None) -> float:
        """Smoothed acceptance rate of routes of similar character.

        Type-level rate with additive (Laplace) smoothing; if a time bucket is
        given, the (type, bucket) rate is shrunk towards the type-level rate,
        so newly seen contexts are not artificially depressed.
        """
        chosen, shown = self.acceptance[route_type]
        base = (chosen + laplace) / (shown + 2 * laplace)
        if bucket is None:
            return base
        if bucket == STRESS_BUCKET:
            # calm-state history is not evidence about stressed behaviour:
            # use stress-state statistics only, shrunk towards an uninformative 0.5
            base = 0.5
        c_b, s_b = self.acceptance.get(f"{route_type}@{bucket}", (0.0, 0.0))
        k = 2.0 * laplace
        return (c_b + k * base) / (s_b + k)

    def routine_mix(self, bucket: str):
        r = self.routine.get(bucket)
        return None if r is None else np.asarray(r[0])

    def recent_acceptance(self, n: int) -> float | None:
        if len(self.outcomes) < n:
            return None
        return float(np.mean(list(self.outcomes)[-n:]))

    # ------------------------------------------------------------- updates
    def record_presented(self, routes, chosen_route, bucket: str | None = None, include_base: bool = True) -> None:
        keys = lambda r: ([r.route_type] if include_base else []) + ([f"{r.route_type}@{bucket}"] if bucket else [])
        for r in routes:
            for k in keys(r):
                self.acceptance.setdefault(k, [0.0, 0.0])[1] += 1.0
        if chosen_route is not None:
            for k in keys(chosen_route):
                self.acceptance.setdefault(k, [0.0, 0.0])[0] += 1.0

    def record_routine(self, bucket: str, frac_vec: np.ndarray, rate: float = 0.2) -> None:
        if bucket not in self.routine:
            self.routine[bucket] = [frac_vec.tolist(), 1]
            return
        mix, n = self.routine[bucket]
        mix = (1 - rate) * np.asarray(mix) + rate * frac_vec
        self.routine[bucket] = [mix.tolist(), n + 1]

    # --------------------------------------------------- rollback checkpoint
    def personalization_state(self) -> dict:
        return {"layer_logits": self.layer_logits.copy(), "style_logits": self.style_logits.copy(),
                "acceptance": copy.deepcopy(self.acceptance), "routine": copy.deepcopy(self.routine)}

    def save_checkpoint(self) -> None:
        st = self.personalization_state()
        st["trip"] = self.trip_count
        st["acceptance_before"] = self.recent_acceptance(20)
        self.checkpoint = st

    def rollback(self) -> bool:
        if not self.checkpoint:
            return False
        self.layer_logits = self.checkpoint["layer_logits"].copy()
        self.style_logits = self.checkpoint["style_logits"].copy()
        self.n_rollbacks += 1
        return True

    def reset_personalization(self, prior_logits) -> None:
        """Fallback when the personalisation layer is corrupted: revert to priors."""
        fresh = LocalUserModel.cold_start(self.profile, prior_logits)
        self.layer_logits, self.style_logits = fresh.layer_logits, fresh.style_logits

    # ------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        p = self.profile
        return {
            "version": self.version,
            "profile": {"vehicle": p.vehicle, "stated_style": p.stated_style, "speed_pref": p.speed_pref},
            "layer_logits": self.layer_logits.tolist(),
            "style_logits": self.style_logits.tolist(),
            "acceptance": self.acceptance,
            "routine": self.routine,
            "residuals": list(self.residuals),
            "outcomes": list(self.outcomes),
            "stress_history": list(self.stress_history),
            "recalibration_times": list(self.recalibration_times),
            "dev_fast": self.dev_fast,
            "dev_slow": self.dev_slow,
            "trip_count": self.trip_count,
            "n_recalibrations": self.n_recalibrations,
            "n_suppressed_stress": self.n_suppressed_stress,
            "n_rollbacks": self.n_rollbacks,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LocalUserModel":
        d = migrate(d)
        m = cls(profile=UserProfile(**d["profile"]))
        m.layer_logits = np.array(d["layer_logits"], dtype=float)
        m.style_logits = np.array(d["style_logits"], dtype=float)
        m.acceptance = {k: list(v) for k, v in d["acceptance"].items()}
        m.routine = d["routine"]
        m.residuals.extend(d["residuals"])
        m.outcomes.extend(d["outcomes"])
        m.stress_history.extend(d["stress_history"])
        m.recalibration_times.extend(d["recalibration_times"])
        for k in ("dev_fast", "dev_slow", "trip_count", "n_recalibrations",
                  "n_suppressed_stress", "n_rollbacks"):
            setattr(m, k, d[k])
        return m


def migrate(d: dict) -> dict:
    """Versioned migration so app updates keep the user's personalisation layer."""
    d = dict(d)
    v = d.get("version", 1)
    if v < 2:
        # v1 stored weights directly instead of logits and had no style vector
        w = np.clip(np.array(d.pop("weights")), 1e-6, None)
        d["layer_logits"] = np.log(w / w.sum()).tolist()
        style = np.array([d["profile"]["stated_style"][c] for c in ROAD_CLASSES], dtype=float)
        d["style_logits"] = np.log(np.clip(style / style.sum(), 1e-3, None)).tolist()
        for k, default in (("residuals", []), ("outcomes", []), ("stress_history", []),
                           ("recalibration_times", []), ("dev_fast", 0.0), ("dev_slow", 0.0),
                           ("n_recalibrations", 0), ("n_suppressed_stress", 0), ("n_rollbacks", 0)):
            d.setdefault(k, default)
        d["version"] = 2
    return d
