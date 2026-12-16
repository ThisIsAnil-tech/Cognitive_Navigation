"""Configurable parameters of the framework.

Every threshold named in the specification is a configurable parameter rather
than a hard-coded constant, so the sensitivity of each module can be tuned per
device, per vehicle class or per regional driving norm without touching the
inference code.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

LAYERS = ("static", "temporal", "environmental", "cognitive")  # 201, 202, 203, 204
ROAD_CLASSES = ("highway", "arterial", "local")


@dataclass
class CognitiveConfig:
    """Inferred Cognitive Context layer (204)."""

    window_s: float = 600.0           # rolling telemetry window (3-10 min in spec)
    reroute_window_s: float = 300.0   # "aggressive rerouting": >= N reroutes in 5 min
    reroute_threshold: int = 3
    offroute_min_consecutive: int = 6  # repeated route deviation: consecutive off-route fixes
    offroute_distance_m: float = 50.0
    harsh_event_weight: float = 0.5   # CAN-bus / IMU harsh braking-acceleration weight
    ewma_alpha: float = 0.3           # EWMA of deviation frequency (per minute)
    ewma_threshold: float = 0.6       # events / minute above which state is elevated
    min_telemetry_quality: float = 0.5  # below -> neutral fallback (failure mode)


@dataclass
class FusionConfig:
    """Dynamic Weighting Logic (205)."""

    prior_logits: tuple = (0.6, 0.4, 0.2, 0.0)  # cold-start non-personalised prior
    stress_logit_boost: float = 1.2   # bounded upward adjustment of w4 under stress
    max_stress_boost: float = 2.0


@dataclass
class ConfidenceConfig:
    """Suitability Confidence Score (206): C = alpha*S + beta*A + gamma*M."""

    alpha: float = 0.7
    beta: float = 0.2
    gamma: float = 0.1
    top_k: int = 3
    tie_tolerance: float = 0.01
    ensemble_size: int = 16           # perturbed-weight ensemble for model certainty M
    ensemble_concentration: float = 40.0
    laplace: float = 1.0              # additive smoothing for acceptance rate A
    mode: str = "weighted"            # "weighted" | "bayesian"


@dataclass
class DriftConfig:
    """Behavior Drift Learning Engine (300)."""

    choice_temperature: float = 10.0  # tau in P(route) = softmax(tau * S)
    learning_rate: float = 0.5
    style_learning_rate: float = 1.0
    drift_boost: float = 1.0          # learning-rate multiplier while drift is detected
    max_step: float = 0.5             # bound on any single logit update
    fast_lambda: float = 0.15         # fast EWMA of the deviation rate
    slow_lambda: float = 0.02         # slow (reference) EWMA of the deviation rate
    ewma_delta: float = 0.15          # drift if fast - slow > delta
    z_threshold: float = 2.0          # ... or z-score of recent vs reference window
    window: int = 30                  # sliding observation window (10-50 trips)
    min_observations: int = 8         # cold-start suppression of drift detection
    rate_limit_updates: int = 12      # max recalibrations ...
    rate_limit_window_s: float = 86400.0  # ... per time window (anti-tampering)
    stress_guard: str = "partitioned"  # Claim 2 safeguard: "partitioned" | "strict" | "off"
    # partitioned: under stress only the stress-sensitivity logit theta_4 may
    #   learn; long-term preferences (theta_1..3, style, acceptance, routine) are
    #   frozen. strict: no recalibration at all under stress. off: ablation.
    gated: bool = True                # False -> constant-rate update on every trip (ablation)
    validation_rate: float = 0.0      # error mode: step factor on full-adherence trips (305)
    gate_mode: str = "error"          # "adaptive": base step every trip, boosted on drift
                                      # "error": step only on partial/abandon outcomes
    rollback_window: int = 20
    rollback_drop: float = 0.25       # revert if acceptance falls by this much


@dataclass
class Config:
    cognitive: CognitiveConfig = field(default_factory=CognitiveConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    use_cognitive_layer: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
