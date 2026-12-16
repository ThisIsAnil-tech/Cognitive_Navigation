/** Inferred Cognitive Context layer (204) -- port of cognav/cognitive.py. */
import type { CognitiveConfig } from "./config";
import type { TelemetryEvent } from "./types";

export interface CognitiveState {
  elevated: boolean;
  stress: number;
  reroutesInWindow: number;
  maxConsecutiveOffroute: number;
  ewmaRate: number;
  degraded: boolean;
  triggers: string[];
}

export const neutralState = (degraded = false): CognitiveState => ({
  elevated: false, stress: 0, reroutesInWindow: 0, maxConsecutiveOffroute: 0, ewmaRate: 0, degraded, triggers: [],
});

const REROUTES = new Set(["auto_reroute", "manual_reroute"]);
const HARSH = new Set(["harsh_brake", "harsh_accel"]);

export function estimateCognitiveState(
  events: TelemetryEvent[], now: number, c: CognitiveConfig, quality = 1.0,
): CognitiveState {
  if (quality < c.minTelemetryQuality) return neutralState(true);
  const win = events.filter((e) => e.t >= now - c.windowS && e.t <= now).sort((a, b) => a.t - b.t);

  const reroutes = win.filter((e) => REROUTES.has(e.kind) && now - e.t <= c.rerouteWindowS).length;

  let consec = 0;
  let best = 0;
  for (const e of win) {
    if (e.kind === "off_route_fix" && (e.value ?? 0) >= c.offrouteDistanceM) {
      consec += 1;
      best = Math.max(best, consec);
    } else if (e.kind === "on_route_fix" || e.kind === "off_route_fix") consec = 0;
  }

  const nMin = Math.max(1, Math.round(c.windowS / 60));
  const start = now - c.windowS;
  const counts = new Array(nMin).fill(0);
  for (const e of win) {
    const k = Math.min(nMin - 1, Math.floor((e.t - start) / 60));
    if (REROUTES.has(e.kind)) counts[k] += 1;
    else if (HARSH.has(e.kind)) counts[k] += c.harshEventWeight;
    else if (e.kind === "off_route_fix" && (e.value ?? 0) >= c.offrouteDistanceM) counts[k] += 0.25;
  }
  let ewma = 0;
  for (const x of counts) ewma = c.ewmaAlpha * x + (1 - c.ewmaAlpha) * ewma;

  const triggers: string[] = [];
  if (reroutes >= c.rerouteThreshold) triggers.push(`${reroutes} reroutes in ${Math.round(c.rerouteWindowS / 60)} min`);
  if (best >= c.offrouteMinConsecutive) triggers.push(`${best} consecutive off-route fixes`);
  if (ewma >= c.ewmaThreshold) triggers.push(`deviation EWMA ${ewma.toFixed(2)}/min`);

  let stress = Math.max(
    Math.min(1, reroutes / (2 * c.rerouteThreshold) + 0.5 * Number(reroutes >= c.rerouteThreshold)),
    Math.min(1, best / (2 * c.offrouteMinConsecutive)),
    Math.min(1, ewma / (2 * c.ewmaThreshold)),
  );
  stress *= Math.min(1, quality);
  return {
    elevated: triggers.length > 0, stress, reroutesInWindow: reroutes, maxConsecutiveOffroute: best,
    ewmaRate: ewma, degraded: false, triggers,
  };
}
