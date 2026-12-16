/** Context input layers 201-204 -- port of cognav/context.py. */
import type { CognitiveState } from "./cognitive";
import { ROAD_CLASSES, type RoadClass } from "./config";
import { clip, dot } from "./math";
import { fracVec, timeBucket, type Route, type TripContext } from "./types";
import { routineMix, styleOf, type LocalUserModel } from "./userModel";

export const VEHICLE_SUITABILITY: Record<string, Record<RoadClass, number>> = {
  car: { highway: 0.0, arterial: 0.0, local: 0.3 },
  two_wheeler: { highway: 0.8, arterial: 0.0, local: 0.0 },
  truck: { highway: 0.0, arterial: 0.2, local: 0.8 },
  ev: { highway: 0.4, arterial: 0.0, local: 0.1 },
};

const SUB_COEF = {
  static: { "route style preference": 0.5, "vehicle suitability": 0.3, "speed preference": 0.2 },
  environmental: { "weather/flood exposure": 0.75, "night-time visibility": 0.25 },
  cognitive: { "fewer turns and intersections": 0.6, "less high-speed merging": 0.4 },
};

/** per layer: factor name -> [coefficient, value per route] */
export type SubFactors = Record<string, [number, number[]]>;

export interface LayerFeatures {
  F: number[][]; // n x 4
  sub: SubFactors[]; // 4 layers
  frac: number[][]; // n x 3
  styleCoef: number;
}

export function encode(routes: Route[], ctx: TripContext, model: LocalUserModel, cog: CognitiveState): LayerFeatures {
  const n = routes.length;
  const frac = routes.map(fracVec);
  const times = routes.map((r) => r.timeMin);
  const tMin = Math.min(...times);
  const prof = model.profile;
  const style = styleOf(model);

  // 201 static
  const pen = VEHICLE_SUITABILITY[prof.vehicle] ?? VEHICLE_SUITABILITY.car;
  const penVec = ROAD_CLASSES.map((c) => pen[c]);
  const sStyle = frac.map((f) => dot(f, style));
  const sVehicle = frac.map((f) => 1 - dot(f, penVec));
  const speed = routes.map((r) => clip(((r.distanceKm / Math.max(r.timeMin, 1e-6)) * 60) / 80, 0, 1));
  const sSpeed = speed.map((s) => prof.speedPref * s + (1 - prof.speedPref) * (1 - s));

  // 202 temporal
  const lam = 0.5 + 0.5 * ctx.urgency;
  const eff = times.map((t) => tMin / t);
  const mix = routineMix(model, timeBucket(ctx.hour));
  const routine = mix === null
    ? new Array(n).fill(0.5)
    : frac.map((f) => 1 - 0.5 * f.reduce((s, v, i) => s + Math.abs(v - mix[i]), 0));

  // 203 environmental
  const weather = routes.map((r, i) => 1 - ctx.rain * clip((0.7 * r.floodExposure) / 0.3 + 0.3 * frac[i][2], 0, 1));
  const night = frac.map((f) => 1 - Number(ctx.night) * 0.6 * f[2]);

  // 204 cognitive workload (masked in fusion unless stress-elevated)
  const calmTurns = routes.map((r) => 1 - r.complexity);
  const calmSpeed = frac.map((f) => 1 - f[0]);

  const sub: SubFactors[] = [
    {
      "route style preference": [SUB_COEF.static["route style preference"], sStyle],
      "vehicle suitability": [SUB_COEF.static["vehicle suitability"], sVehicle],
      "speed preference": [SUB_COEF.static["speed preference"], sSpeed],
    },
    { "time efficiency": [lam, eff], "routine pattern": [1 - lam, routine] },
    {
      "weather/flood exposure": [SUB_COEF.environmental["weather/flood exposure"], weather],
      "night-time visibility": [SUB_COEF.environmental["night-time visibility"], night],
    },
    {
      "fewer turns and intersections": [SUB_COEF.cognitive["fewer turns and intersections"], calmTurns],
      "less high-speed merging": [SUB_COEF.cognitive["less high-speed merging"], calmSpeed],
    },
  ];
  void cog; // the cognitive *state* acts through the fusion weights, see fusion.ts
  const F = routes.map((_, i) =>
    sub.map((layer) => clip(Object.values(layer).reduce((s, [c, v]) => s + c * v[i], 0), 0, 1)),
  );
  return { F, sub, frac, styleCoef: SUB_COEF.static["route style preference"] };
}
