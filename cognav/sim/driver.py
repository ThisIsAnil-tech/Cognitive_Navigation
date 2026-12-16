"""Synthetic driver with hidden, drifting preferences and transient stress.

The driver is a random-utility (multinomial-logit) agent. Its *true* utility
is defined over raw route attributes -- not over the system's layer features
-- so the system faces genuine model mismatch. Preferences drift over time
(abrupt or gradual), and stress episodes temporarily raise aversion to
complex, high-speed roads while also producing stress-indicative telemetry.
The system never observes the hidden parameters, the true stress state or
the utilities: only telemetry and which route was actually driven.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import ROAD_CLASSES
from ..context import VEHICLE_SUITABILITY, TripContext
from ..telemetry import EventType, TelemetryEvent
from ..user_model import UserProfile

STYLE_ARCHETYPES = {
    "highway": np.array([1.6, 0.2, -0.8]),
    "arterial": np.array([-0.4, 1.4, -0.2]),
    "local": np.array([-0.8, 0.2, 1.0]),
}


@dataclass
class DriftSchedule:
    kind: str = "none"            # none | abrupt | gradual | recurring
    start: int = 150
    end: int = 250                # gradual: end of transition
    period: int = 100             # recurring: switch back and forth

    def mix(self, t: int) -> float:
        """0 -> initial style, 1 -> drifted style."""
        if self.kind == "none":
            return 0.0
        if self.kind == "abrupt":
            return float(t >= self.start)
        if self.kind == "gradual":
            return float(np.clip((t - self.start) / max(1, self.end - self.start), 0, 1))
        if self.kind == "recurring":
            return float(t >= self.start and ((t - self.start) // self.period) % 2 == 0)
        raise ValueError(self.kind)


@dataclass
class SimDriver:
    rng: np.random.Generator
    vehicle: str
    style0: np.ndarray
    style1: np.ndarray
    drift: DriftSchedule
    time_sensitivity: float
    complexity_aversion: float
    flood_aversion: float
    stress_complexity: float
    stress_highway: float
    p_stress: float
    trust_top1: float
    trust_alt: float
    noise: float
    stated_noise: float = 0.3
    silent_stress: float = 0.25       # P(stress produces nominal-looking telemetry)
    detour_prob: float = 0.04         # P(calm trip with road-work detour reroutes)
    profile: UserProfile = field(init=False)

    def __post_init__(self):
        s = np.exp(2.0 * (self.style0 + self.stated_noise * self.rng.standard_normal(3)) / 2.0)
        s = s / s.sum()
        self.profile = UserProfile(vehicle=self.vehicle,
                                   stated_style={c: float(v) for c, v in zip(ROAD_CLASSES, s)},
                                   speed_pref=float(np.clip(0.5 + 0.3 * self.rng.standard_normal(), 0, 1)))

    @classmethod
    def random(cls, rng: np.random.Generator, drift: DriftSchedule, p_stress: float = 0.15) -> "SimDriver":
        keys = list(STYLE_ARCHETYPES)
        a = keys[rng.integers(len(keys))]
        b = keys[(keys.index(a) + 1 + rng.integers(len(keys) - 1)) % len(keys)]
        jitter = lambda v: v + 0.25 * rng.standard_normal(3)
        return cls(rng=rng, vehicle=str(rng.choice(["car", "car", "car", "two_wheeler", "ev", "truck"])),
                   style0=jitter(STYLE_ARCHETYPES[a]), style1=jitter(STYLE_ARCHETYPES[b]), drift=drift,
                   time_sensitivity=float(rng.uniform(1.5, 3.5)), complexity_aversion=float(rng.uniform(0.2, 1.0)),
                   flood_aversion=float(rng.uniform(0.8, 2.0)), stress_complexity=float(rng.uniform(1.5, 4.0)),
                   stress_highway=float(rng.uniform(0.0, 2.5)), p_stress=p_stress,
                   trust_top1=float(rng.uniform(0.2, 0.6)), trust_alt=0.1, noise=float(rng.uniform(0.25, 0.45)))

    # ------------------------------------------------------------- truth
    def style_at(self, t: int) -> np.ndarray:
        m = self.drift.mix(t)
        return (1 - m) * self.style0 + m * self.style1

    def utilities(self, routes, ctx: TripContext, stressed: bool, t: int) -> np.ndarray:
        style = self.style_at(t)
        tmin = min(r.time_min for r in routes)
        pen = VEHICLE_SUITABILITY[self.vehicle]
        u = []
        for r in routes:
            f = r.frac_vec
            v = (float(f @ style)
                 - self.time_sensitivity * (r.time_min / tmin - 1.0) * (0.5 + ctx.urgency)
                 - self.complexity_aversion * r.complexity
                 - self.flood_aversion * ctx.rain * r.flood_exposure / 0.3
                 - 1.5 * sum(pen[c] * r.frac[c] for c in ROAD_CLASSES)
                 - 0.6 * float(ctx.night) * r.frac["local"])
            if stressed:
                v -= self.stress_complexity * r.complexity + self.stress_highway * r.frac["highway"]
            u.append(v)
        return np.array(u)

    def choose(self, routes, presented_ids: list[int], ctx: TripContext, stressed: bool, t: int):
        u = self.utilities(routes, ctx, stressed, t)
        bonus = np.zeros(len(routes))
        if presented_ids:
            bonus[presented_ids[0]] += self.trust_top1
            for i in presented_ids[1:]:
                bonus[i] += self.trust_alt
        g = self.rng.gumbel(size=len(routes)) * self.noise
        return routes[int(np.argmax(u + bonus + g))], u

    # --------------------------------------------------------- telemetry 103
    def telemetry(self, now: float, stressed: bool, window_s: float = 600.0) -> list[TelemetryEvent]:
        rng = self.rng
        ev = []
        # imperfect observability: some stress episodes leave little trace in
        # telemetry, and some calm trips see detour-induced reroutes
        expressive = stressed and rng.random() >= self.silent_stress
        detour = (not stressed) and rng.random() < self.detour_prob
        lam_reroute = 4.5 if expressive else (3.5 if detour else 0.35)
        lam_harsh = 3.0 if expressive else 0.6
        stressed = expressive
        for _ in range(rng.poisson(lam_reroute)):
            kind = EventType.MANUAL_REROUTE if rng.random() < 0.6 else EventType.AUTO_REROUTE
            ev.append(TelemetryEvent(now - rng.uniform(0, 300), kind))
        for _ in range(rng.poisson(lam_harsh)):
            kind = EventType.HARSH_BRAKE if rng.random() < 0.5 else EventType.HARSH_ACCEL
            ev.append(TelemetryEvent(now - rng.uniform(0, window_s), kind))
        # GNSS fixes every 15 s; stressed drivers drift off-route in runs
        t = now - window_s
        off_run = 0
        while t < now:
            if off_run == 0 and rng.random() < (0.08 if stressed else 0.01):
                off_run = int(rng.poisson(5 if stressed else 2)) + 1
            if off_run > 0:
                ev.append(TelemetryEvent(t, EventType.OFF_ROUTE_FIX, float(rng.uniform(60, 250))))
                off_run -= 1
            else:
                ev.append(TelemetryEvent(t, EventType.ON_ROUTE_FIX, float(rng.uniform(0, 20))))
            t += 15.0
        return ev
