/** Explainable Routing Justification Module (400) -- port of cognav/explain.py. */
import type { CognitiveState } from "./cognitive";
import { LAYERS, ROAD_CLASSES, type ConfidenceConfig } from "./config";
import type { ScoredRoute } from "./confidence";
import type { FusionResult } from "./fusion";
import { argmax, mean } from "./math";
import { timeBucket, type Route, type TripContext } from "./types";
import { styleOf, type LocalUserModel } from "./userModel";

const BUCKET_TEXT: Record<string, string> = {
  morning_peak: "morning commutes", midday: "midday trips", evening_peak: "evening trips", night: "night-time trips",
};

export interface Contribution {
  factor: string;
  layer: string;
  value: number;
}

export interface Explanation {
  routeId: number;
  short: string;
  detailed: string;
  contributions: Contribution[];
  baselineRouteId: number | null;
}

/** 402: exact additive (Shapley) attribution of C(route) vs a baseline route. */
export function featureContributions(
  idx: number, fr: FusionResult, byId: Map<number, ScoredRoute>, cfg: ConfidenceConfig, baselineIdx: number | null,
): Contribution[] {
  const n = fr.features.F.length;
  const base = (v: number[]) => (baselineIdx !== null ? v[baselineIdx] : mean(v));
  const out: Contribution[] = [];
  fr.features.sub.forEach((layer, li) => {
    for (const [name, [coef, vals]] of Object.entries(layer))
      out.push({ factor: name, layer: LAYERS[li], value: cfg.alpha * fr.weights[li] * coef * (vals[idx] - base(vals)) });
  });
  const A = Array.from({ length: n }, (_, i) => byId.get(i)!.A);
  const M = Array.from({ length: n }, (_, i) => byId.get(i)!.M);
  out.push({ factor: "historical acceptance", layer: "behavioral", value: cfg.beta * (A[idx] - base(A)) });
  out.push({ factor: "model certainty", layer: "confidence", value: cfg.gamma * (M[idx] - base(M)) });
  return out.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

function phrase(c: Contribution, route: Route, ctx: TripContext, m: LocalUserModel, cog: CognitiveState): string {
  const pos = c.value >= 0;
  const styleCls = ROAD_CLASSES[argmax(styleOf(m))];
  const when = BUCKET_TEXT[timeBucket(ctx.hour)];
  const veh = m.profile.vehicle.replace("_", "-");
  switch (c.factor) {
    case "route style preference":
      return pos ? `your preference for ${styleCls} roads` : `it departs from your usual preference for ${styleCls} roads`;
    case "routine pattern":
      return pos ? `it matches the roads you usually take on ${when}` : `it differs from your usual ${when}`;
    case "time efficiency": {
      const tag = ctx.urgency >= 0.6 ? " given the urgency of this trip" : "";
      return pos ? `a shorter travel time (${Math.round(route.timeMin)} min)${tag}` : "a longer travel time";
    }
    case "vehicle suitability":
      return pos ? `better suitability for your ${veh}` : `roads less suited to your ${veh}`;
    case "speed preference":
      return pos ? "a driving pace that matches your speed preference" : "a pace that differs from your speed preference";
    case "weather/flood exposure":
      return pos ? "fewer rain-exposed minor streets in the current weather" : "more rain-exposed minor streets";
    case "night-time visibility":
      return pos ? "better-lit major roads at night" : "more poorly-lit local streets at night";
    case "fewer turns and intersections":
      return pos ? "lower driving-stress indicators (fewer turns and intersections)" : "a more turn-heavy layout";
    case "less high-speed merging":
      return pos ? "less high-speed merging and lane changing" : "more high-speed merging";
    case "historical acceptance": {
      const s = cog.elevated ? " when under stress" : "";
      return pos ? `your history of choosing ${route.routeType} routes${s}` : `you rarely choose ${route.routeType} routes${s}`;
    }
    case "model certainty":
      return pos ? "a stable ranking under uncertainty" : "a less certain ranking";
    default:
      return c.factor;
  }
}

export function explain(
  idx: number, ranked: ScoredRoute[], fr: FusionResult, ctx: TripContext, m: LocalUserModel,
  cog: CognitiveState, cfg: ConfidenceConfig,
): Explanation {
  const byId = new Map(ranked.map((s) => [s.route.id, s]));
  const sel = byId.get(idx)!;
  const runner =
    ranked.find((s) => s.route.id !== idx && s.route.routeType !== sel.route.routeType) ??
    ranked.find((s) => s.route.id !== idx) ?? null;
  const baseIdx = runner ? runner.route.id : null;
  const contribs = featureContributions(idx, fr, byId, cfg, baseIdx);
  const positives = contribs.filter((c) => c.value > 1e-4 && c.factor !== "model certainty").slice(0, 2);
  const route = sel.route;
  const usual = ROAD_CLASSES[argmax(styleOf(m))];

  let short: string;
  if (cog.elevated) {
    const head = route.routeType !== usual
      ? "Suggested an alternate route due to detected driving stress signals"
      : "Detected driving stress signals; this route keeps driving demands low";
    const reasons = positives.filter((c) => c.layer !== "cognitive").map((c) => phrase(c, route, ctx, m, cog));
    short = head + (reasons.length ? `, also offering ${reasons[0]}` : "") + `; your usual ${usual} preference remains unchanged.`;
  } else {
    const reasons = positives.map((c) => phrase(c, route, ctx, m, cog));
    short = "This route was prioritized due to " + (reasons.length ? reasons.join(" and ") : "it scored highest overall") + ".";
  }

  const lines = [
    `Route ${idx} [${route.routeType}] ${route.timeMin.toFixed(1)} min, ${route.distanceKm.toFixed(1)} km, ` +
      `confidence C=${sel.C.toFixed(3)} (S=${sel.S.toFixed(3)}, A=${sel.A.toFixed(3)}, M=${sel.M.toFixed(3)})`,
    "Layer weights: " + LAYERS.map((l, i) => `${l}=${fr.weights[i].toFixed(2)}`).join(", "),
    `Cognitive state: ${cog.elevated ? "ELEVATED" : "nominal"} (stress=${cog.stress.toFixed(2)}` +
      (cog.triggers.length ? `; ${cog.triggers.join(", ")}` : "") + (cog.degraded ? ", telemetry degraded" : "") + ")",
    "Feature contributions vs " + (runner ? `best alternative route ${baseIdx} [${runner.route.routeType}]` : "candidate mean") + ":",
    ...contribs.map((c) => `  ${c.factor} (${c.layer}) ${c.value >= 0 ? "+" : ""}${c.value.toFixed(4)}`),
  ];
  return { routeId: idx, short, detailed: lines.join("\n"), contributions: contribs, baselineRouteId: baseIdx };
}
