"""Closed-loop simulation: policy <-> driver over a stream of trips."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..baselines import FastestRoute, make_policy
from ..confidence import ScoredRoute
from ..config import Config, LAYERS
from ..drift import Outcome
from ..telemetry import TelemetryStatus
from .driver import DriftSchedule, SimDriver
from .world import World


@dataclass
class Scenario:
    name: str
    drift: DriftSchedule = field(default_factory=DriftSchedule)
    p_stress: float = 0.15
    telemetry_loss: float = 0.0       # probability telemetry quality < threshold
    n_trips: int = 300


SCENARIOS = {
    "stationary": Scenario("stationary"),
    "abrupt_drift": Scenario("abrupt_drift", DriftSchedule("abrupt", start=150)),
    "gradual_drift": Scenario("gradual_drift", DriftSchedule("gradual", start=100, end=220)),
    "high_stress": Scenario("high_stress", DriftSchedule("abrupt", start=150), p_stress=0.35),
    "degraded_telemetry": Scenario("degraded_telemetry", DriftSchedule("abrupt", start=150), telemetry_loss=0.5),
}


class OraclePolicy(FastestRoute):
    """Upper bound (simulation only): ranks by the driver's hidden true utility."""

    name = "Oracle (true utility, upper bound)"

    def __init__(self, driver: SimDriver):
        super().__init__(top_k=3)
        self.driver = driver
        self._t, self._stressed = 0, False

    def prepare(self, t: int, stressed: bool) -> None:
        self._t, self._stressed = t, stressed

    def recommend_routes(self, routes, ctx, telemetry=(), now=0.0, status=None):
        rec = super().recommend_routes(routes, ctx, telemetry, now, status)
        u = self.driver.utilities(routes, ctx, self._stressed, self._t)
        order = [routes[i] for i in np.argsort(-u)]
        rec.ranked = [ScoredRoute(r, 0, 0, 1, float(u[r.route_id]), k) for k, r in enumerate(order)]
        rec.presented = rec.ranked[:3]
        return rec


def run_episode(world: World, policy_key: str, scenario: Scenario, driver_seed: int,
                config: Config | None = None, keep_trace: bool = False) -> list[dict]:
    # independent, identically-seeded streams so every policy faces the same
    # driver, the same trips, the same stress episodes and the same telemetry
    ss = np.random.SeedSequence([driver_seed, 1234])
    r_driver, r_trips, r_stress, r_tele, r_choice = (np.random.default_rng(s) for s in ss.spawn(5))
    driver = SimDriver.random(r_driver, scenario.drift, scenario.p_stress)
    home, work = world.driver_anchors(r_driver)
    driver.rng = r_tele
    choice_driver = driver
    policy = OraclePolicy(driver) if policy_key == "oracle" else \
        make_policy(policy_key, driver.profile, config, seed=driver_seed)

    rows = []
    for trip in world.trips(r_trips, scenario.n_trips, home, work):
        routes = world.generator.generate(trip.origin, trip.dest, trip.ctx.hour)
        p = scenario.p_stress * (1.6 if trip.ctx.bucket == "evening_peak" else 0.8)
        stressed = bool(r_stress.random() < p)
        quality = float(r_stress.uniform(0.0, 0.5)) if r_stress.random() < scenario.telemetry_loss else 1.0
        tele = driver.telemetry(trip.now, stressed)
        if policy_key == "oracle":
            policy.prepare(trip.index, stressed)
        rec = policy.recommend_routes(routes, trip.ctx, tele, trip.now, TelemetryStatus(quality))
        presented = [s.route.route_id for s in rec.presented]
        choice_driver.rng = r_choice
        driven, u = choice_driver.choose(routes, presented, trip.ctx, stressed, trip.index)
        choice_driver.rng = r_tele
        dec = policy.feedback(rec, driven)
        top = presented[0]
        # nominal-preference utility (what the user wants when not stressed)
        u_nom = driver.utilities(routes, trip.ctx, False, trip.index)
        row = {
            "policy": policy_key, "scenario": scenario.name, "driver": driver_seed, "trip": trip.index,
            "stressed": stressed, "detected": bool(rec.cognitive.elevated),
            "outcome": dec.outcome.value, "full": dec.outcome == Outcome.FULL,
            "hit_topk": driven.route_id in presented,
            "regret": float(u.max() - u[top]), "regret_nominal": float(u_nom.max() - u_nom[top]),
            "recalibrated": bool(dec.recalibrated), "latency_ms": rec.latency_ms,
            "conf_top": float(rec.top.C), "drifted": scenario.drift.mix(trip.index) > 0.5,
        }
        if keep_trace and hasattr(policy, "model"):
            m = policy.model
            row.update({f"w_{l}": float(w) for l, w in zip(LAYERS, m.weights)})
            row.update({f"style_{c}": float(v) for c, v in zip(("highway", "arterial", "local"), m.style)})
            true = driver.style_at(trip.index)
            ts = np.exp(true) / np.exp(true).sum()
            row.update({f"true_{c}": float(v) for c, v in zip(("highway", "arterial", "local"), ts)})
        rows.append(row)
    return rows
