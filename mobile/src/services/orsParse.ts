/**
 * Turns OpenRouteService directions (GeoJSON) into engine Routes (207).
 * Pure: no React Native imports, unit-tested under node.
 *
 * Road classes from ORS `extra_info`:
 *   waycategory bit 1 (motorway)            -> highway
 *   waytype 1 (state road: trunk/primary)   -> highway
 *   waytype 2 (secondary/tertiary/unclass.) -> arterial
 *   everything else (streets, paths, ...)   -> local
 * floodExposure = 0: no flood data source is used in the pilot.
 */
import type { RoadClass } from "../engine/config";
import { routeTypeOf, type Route, type RouteStep } from "../engine/types";
import { cumulative, overlap, type LonLat } from "./geo";

export interface OrsFeature {
  geometry: { coordinates: number[][] };
  properties: {
    summary?: { distance?: number; duration?: number };
    segments?: { steps?: { distance: number; duration: number; type: number; instruction: string; way_points: number[] }[] }[];
    extras?: Record<string, { values: number[][] }>;
  };
}

const CLASS_BASE: Record<RoadClass, number> = { highway: 0.1, arterial: 0.45, local: 0.8 };
/** ORS step types that count as a turn: left/right/sharp/slight, roundabout entry, U-turn, keep left/right. */
const TURN_TYPES = new Set([0, 1, 2, 3, 4, 5, 7, 9, 12, 13]);

function classOf(waytype: number, motorway: boolean): RoadClass {
  if (motorway || waytype === 1) return "highway";
  if (waytype === 2) return "arterial";
  return "local";
}

/** Length (m) between two vertex indices. */
const spanLen = (cum: number[], a: number, b: number) => cum[Math.min(b, cum.length - 1)] - cum[Math.min(a, cum.length - 1)];

export function routeFromOrs(f: OrsFeature, id: number, source: string): Route {
  const coords = f.geometry.coordinates.map((c) => [c[0], c[1]] as LonLat);
  const cum = cumulative(coords);
  const total = cum[cum.length - 1] || 1;

  // per-vertex-span class: start from waytype, then overlay motorway spans from waycategory
  const spanClass: RoadClass[] = new Array(Math.max(1, coords.length - 1)).fill("local");
  const waytype = f.properties.extras?.waytype?.values ?? [];
  for (const [s, e, v] of waytype) for (let i = s; i < e && i < spanClass.length; i++) spanClass[i] = classOf(v, false);
  const wayCat = f.properties.extras?.waycategory?.values ?? [];
  for (const [s, e, v] of wayCat) if (v & 1) for (let i = s; i < e && i < spanClass.length; i++) spanClass[i] = "highway";

  const len: Record<RoadClass, number> = { highway: 0, arterial: 0, local: 0 };
  spanClass.forEach((c, i) => (len[c] += spanLen(cum, i, i + 1)));
  const sum = len.highway + len.arterial + len.local || 1;
  const frac = { highway: len.highway / sum, arterial: len.arterial / sum, local: len.local / sum };

  const steps: RouteStep[] = (f.properties.segments ?? []).flatMap((seg) => seg.steps ?? []).map((s) => ({
    instruction: s.instruction, type: s.type, distance: s.distance, duration: s.duration,
    wayPointStart: s.way_points[0], wayPointEnd: s.way_points[1],
  }));
  const turns = steps.filter((s) => TURN_TYPES.has(s.type)).length;
  const km = (f.properties.summary?.distance ?? total) / 1000;
  const classLoad = frac.highway * CLASS_BASE.highway + frac.arterial * CLASS_BASE.arterial + frac.local * CLASS_BASE.local;
  const complexity = 0.75 * classLoad + 0.25 * Math.min(1, turns / Math.max(km, 0.1) / 3);

  return {
    id, source, coords, steps, turns,
    timeMin: (f.properties.summary?.duration ?? 0) / 60,
    distanceKm: km,
    frac,
    complexity: Math.min(1, Math.max(0, complexity)),
    floodExposure: 0,
    routeType: routeTypeOf(frac),
  };
}

/** Drop near-duplicates (symmetric overlap > maxOverlap), keep order, cap at maxRoutes, re-index ids. */
export function dedupe(routes: Route[], maxOverlap = 0.85, maxRoutes = 5): Route[] {
  const kept: Route[] = [];
  for (const r of routes) {
    if (kept.length >= maxRoutes) break;
    if (kept.some((k) => overlap(k.coords!, r.coords!) > maxOverlap)) continue;
    kept.push(r);
  }
  return kept.map((r, i) => ({ ...r, id: i }));
}
