"""Explainable Routing Justification Module (400).

401 selected candidate -> 402 Feature Contribution Vector -> 403 dominant
factors -> 404 natural-language generation -> 405 displayed justification.

Because C = alpha*sum_i w_i f_i + beta*A + gamma*M is additive, the Shapley
value of each factor w.r.t. a baseline (the mean over the candidates, or the
runner-up route) is exactly  phi_k = coef_k * (x_k(route) - x_k(baseline)),
so the attribution is exact (efficiency: sum phi_k = C(route) - C(baseline))
and costs O(#factors) -- cheap enough for on-device use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cognitive import CognitiveState
from .config import LAYERS, ROAD_CLASSES, ConfidenceConfig
from .confidence import ScoredRoute
from .context import TripContext
from .fusion import FusionResult
from .user_model import LocalUserModel

BUCKET_TEXT = {"morning_peak": "morning commutes", "midday": "midday trips",
               "evening_peak": "evening trips", "night": "night-time trips"}


@dataclass
class Contribution:
    factor: str
    layer: str
    value: float


@dataclass
class Explanation:
    route_id: int
    short: str
    detailed: str
    contributions: list = field(default_factory=list)   # Feature Contribution Vector (402)
    baseline: str = "mean"
    audit: dict = field(default_factory=dict)

    def bars(self, width: int = 20) -> str:
        """Compact bar-style summary for glanceable displays."""
        if not self.contributions:
            return ""
        m = max(abs(c.value) for c in self.contributions) or 1.0
        lines = []
        for c in self.contributions[:6]:
            n = int(round(abs(c.value) / m * width))
            bar = ("+" if c.value >= 0 else "-") * n
            lines.append(f"{c.factor[:28]:<28} {bar:<{width}} {c.value:+.3f}")
        return "\n".join(lines)


def feature_contributions(idx: int, fr: FusionResult, scored_by_id: dict, cfg: ConfidenceConfig,
                          baseline_idx: int | None = None) -> list[Contribution]:
    """402: exact additive attribution of C(route) relative to a baseline."""
    n = fr.features.F.shape[0]
    base = (lambda v: v[baseline_idx]) if baseline_idx is not None else (lambda v: float(np.mean(v)))
    out = []
    for li, layer in enumerate(fr.features.sub):
        for name, (coef, vals) in layer.items():
            out.append(Contribution(name, LAYERS[li], cfg.alpha * fr.weights[li] * coef * (vals[idx] - base(vals))))
    A = np.array([scored_by_id[i].A for i in range(n)])
    M = np.array([scored_by_id[i].M for i in range(n)])
    out.append(Contribution("historical acceptance", "behavioral", cfg.beta * (A[idx] - base(A))))
    out.append(Contribution("model certainty", "confidence", cfg.gamma * (M[idx] - base(M))))
    return sorted(out, key=lambda c: -abs(c.value))


def _phrase(c: Contribution, route, ctx: TripContext, model: LocalUserModel, cog: CognitiveState) -> str:
    pos = c.value >= 0
    style_cls = ROAD_CLASSES[int(np.argmax(model.style))]
    when = BUCKET_TEXT[ctx.bucket]
    f = c.factor
    if f == "route style preference":
        return f"your preference for {style_cls} roads" if pos else f"it departs from your usual preference for {style_cls} roads"
    if f == "routine pattern":
        return f"it matches the roads you usually take on {when}" if pos else f"it differs from your usual {when}"
    if f == "time efficiency":
        tag = "given the urgency of this trip" if ctx.urgency >= 0.6 else ""
        return f"a shorter travel time ({route.time_min:.0f} min) {tag}".strip() if pos else "a longer travel time"
    if f == "vehicle suitability":
        return f"better suitability for your {model.profile.vehicle.replace('_', '-')}" if pos else f"roads less suited to your {model.profile.vehicle.replace('_', '-')}"
    if f == "speed preference":
        return "a driving pace that matches your speed preference" if pos else "a pace that differs from your speed preference"
    if f == "weather/flood exposure":
        return "lower exposure to flood-prone roads in the current rain" if pos else "more flood-prone segments in the current rain"
    if f == "night-time visibility":
        return "better-lit major roads at night" if pos else "more poorly-lit local streets at night"
    if f == "fewer turns and intersections":
        return "lower driving-stress indicators (fewer turns and intersections)" if pos else "a more turn-heavy layout"
    if f == "less high-speed merging":
        return "less high-speed merging and lane changing" if pos else "more high-speed merging"
    if f == "historical acceptance":
        when_s = " when under stress" if cog.elevated else ""
        return (f"your history of choosing {route.route_type} routes{when_s}" if pos
                else f"you rarely choose {route.route_type} routes{when_s}")
    if f == "model certainty":
        return "a stable ranking under uncertainty" if pos else "a less certain ranking"
    return f


def explain(idx: int, ranked: list[ScoredRoute], fr: FusionResult, ctx: TripContext,
            model: LocalUserModel, cog: CognitiveState, cfg: ConfidenceConfig,
            versus_runner_up: bool = True) -> Explanation:
    by_id = {s.route.route_id: s for s in ranked}
    sel = by_id[idx]
    # contrast with the best alternative of a different character (route type);
    # fall back to the runner-up if every candidate has the same type
    runner = next((s for s in ranked if s.route.route_id != idx and s.route.route_type != sel.route.route_type),
                  next((s for s in ranked if s.route.route_id != idx), None))
    base_idx = runner.route.route_id if (versus_runner_up and runner is not None) else None
    contribs = feature_contributions(idx, fr, by_id, cfg, base_idx)      # 402
    # 403: dominant user-meaningful factors (model certainty stays in the audit view)
    positives = [c for c in contribs if c.value > 1e-4 and c.factor != "model certainty"][:2]
    route = sel.route

    # 404 natural language generation (template based)
    if cog.elevated:
        head = "Suggested an alternate route due to detected driving stress signals" \
            if route.route_type != ROAD_CLASSES[int(np.argmax(model.style))] else \
            "Detected driving stress signals; this route keeps driving demands low"
        reasons = [_phrase(c, route, ctx, model, cog) for c in positives if c.layer != "cognitive"]
        tail = f"; your usual {ROAD_CLASSES[int(np.argmax(model.style))]} preference remains unchanged."
        short = head + (f", also offering {reasons[0]}" if reasons else "") + tail
    else:
        reasons = [_phrase(c, route, ctx, model, cog) for c in positives] or ["it scored highest overall"]
        short = "This route was prioritized due to " + " and ".join(reasons) + "."

    lines = [f"Route {idx} [{route.route_type}] {route.time_min:.1f} min, {route.distance_km:.1f} km, "
             f"confidence C={sel.C:.3f} (S={sel.S:.3f}, A={sel.A:.3f}, M={sel.M:.3f})",
             "Layer weights: " + ", ".join(f"{l}={w:.2f}" for l, w in zip(LAYERS, fr.weights)),
             f"Cognitive state: {'ELEVATED' if cog.elevated else 'nominal'} (stress={cog.stress:.2f}"
             + (f"; {', '.join(cog.triggers)}" if cog.triggers else "") + (", telemetry degraded" if cog.degraded else "") + ")",
             "Feature contributions vs " + (f"best alternative route {base_idx} [{runner.route.route_type}]"
                                            if base_idx is not None else "candidate mean") + ":"]
    lines += [f"  {c.factor:<26} ({c.layer:<13}) {c.value:+.4f}" for c in contribs]
    audit = {"route_id": idx, "C": sel.C, "S": sel.S, "A": sel.A, "M": sel.M,
             "weights": dict(zip(LAYERS, map(float, fr.weights))),
             "cognitive": {"elevated": cog.elevated, "stress": cog.stress, "triggers": cog.triggers},
             "contributions": [(c.factor, c.layer, float(c.value)) for c in contribs],
             "baseline_route": base_idx}
    return Explanation(idx, short, "\n".join(lines), contribs,
                       "runner-up" if base_idx is not None else "mean", audit)
