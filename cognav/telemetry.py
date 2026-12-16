"""Real-Time Telemetry (103) signal definitions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EventType(str, Enum):
    AUTO_REROUTE = "auto_reroute"        # recalculation triggered by the navigation engine
    MANUAL_REROUTE = "manual_reroute"    # driver pressed "recalculate"/"change route"
    OFF_ROUTE_FIX = "off_route_fix"      # GNSS fix farther than threshold from the route
    ON_ROUTE_FIX = "on_route_fix"
    HARSH_BRAKE = "harsh_brake"          # CAN-bus / IMU proxy for driving smoothness
    HARSH_ACCEL = "harsh_accel"


@dataclass(frozen=True)
class TelemetryEvent:
    t: float                 # seconds (monotonic, device clock)
    kind: EventType
    value: float = 0.0       # e.g. off-route distance in metres


@dataclass
class TelemetryStatus:
    """Quality of the telemetry feed, used for graceful degradation."""

    quality: float = 1.0     # 0 = unavailable (GNSS loss / sensor fault), 1 = nominal
