"""Inferred Cognitive Context layer (204): telemetry -> stress state.

No biometric sensors, cameras or self-report are used. The state is inferred
from objective navigation telemetry only:

* aggressive rerouting  : >= ``reroute_threshold`` manual/automatic
  recalculations inside ``reroute_window_s``;
* repeated route deviation: >= ``offroute_min_consecutive`` consecutive
  off-route GNSS fixes farther than ``offroute_distance_m``;
* an exponentially weighted moving average of the per-minute deviation
  frequency (reroutes + deviations + weighted harsh events).

If the telemetry quality is below ``min_telemetry_quality`` the layer falls
back to a neutral, non-elevated state (graceful degradation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import CognitiveConfig
from .telemetry import EventType, TelemetryEvent, TelemetryStatus

REROUTES = (EventType.AUTO_REROUTE, EventType.MANUAL_REROUTE)
HARSH = (EventType.HARSH_BRAKE, EventType.HARSH_ACCEL)


@dataclass
class CognitiveState:
    elevated: bool
    stress: float                     # continuous stress level in [0, 1]
    reroutes_in_window: int = 0
    max_consecutive_offroute: int = 0
    ewma_rate: float = 0.0
    degraded: bool = False
    triggers: list = field(default_factory=list)

    @staticmethod
    def neutral(degraded: bool = False) -> "CognitiveState":
        return CognitiveState(elevated=False, stress=0.0, degraded=degraded)


class CognitiveStateEstimator:
    def __init__(self, cfg: CognitiveConfig | None = None):
        self.cfg = cfg or CognitiveConfig()

    def estimate(self, events: list[TelemetryEvent], now: float,
                 status: TelemetryStatus | None = None) -> CognitiveState:
        c = self.cfg
        status = status or TelemetryStatus()
        if status.quality < c.min_telemetry_quality:
            return CognitiveState.neutral(degraded=True)

        win = sorted((e for e in events if now - c.window_s <= e.t <= now), key=lambda e: e.t)

        reroutes = sum(1 for e in win if e.kind in REROUTES and now - e.t <= c.reroute_window_s)

        consec = best = 0
        for e in win:
            if e.kind == EventType.OFF_ROUTE_FIX and e.value >= c.offroute_distance_m:
                consec += 1
                best = max(best, consec)
            elif e.kind in (EventType.ON_ROUTE_FIX, EventType.OFF_ROUTE_FIX):
                consec = 0

        # EWMA of per-minute deviation frequency across the window
        n_min = max(1, int(round(c.window_s / 60.0)))
        start = now - c.window_s
        counts = [0.0] * n_min
        for e in win:
            k = min(n_min - 1, int((e.t - start) // 60))
            if e.kind in REROUTES:
                counts[k] += 1.0
            elif e.kind in HARSH:
                counts[k] += c.harsh_event_weight
            elif e.kind == EventType.OFF_ROUTE_FIX and e.value >= c.offroute_distance_m:
                counts[k] += 0.25
        ewma = 0.0
        for x in counts:
            ewma = c.ewma_alpha * x + (1 - c.ewma_alpha) * ewma

        triggers = []
        if reroutes >= c.reroute_threshold:
            triggers.append(f"{reroutes} reroutes in {c.reroute_window_s / 60:.0f} min")
        if best >= c.offroute_min_consecutive:
            triggers.append(f"{best} consecutive off-route fixes")
        if ewma >= c.ewma_threshold:
            triggers.append(f"deviation EWMA {ewma:.2f}/min")

        stress = max(min(1.0, reroutes / (2.0 * c.reroute_threshold) + 0.5 * (reroutes >= c.reroute_threshold)),
                     min(1.0, best / (2.0 * c.offroute_min_consecutive)),
                     min(1.0, ewma / (2.0 * c.ewma_threshold)))
        stress *= min(1.0, status.quality)  # attenuate on partially degraded telemetry
        return CognitiveState(elevated=bool(triggers), stress=float(stress),
                              reroutes_in_window=reroutes, max_consecutive_offroute=best,
                              ewma_rate=ewma, triggers=triggers)
