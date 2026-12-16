import type { RoadClass } from "./config";

/** A candidate route (207) with the attributes the context layers consume. */
export interface Route {
  id: number;
  timeMin: number;
  distanceKm: number;
  frac: Record<RoadClass, number>; // length share per road class
  complexity: number; // [0, 1], turns/intersections load
  turns: number;
  floodExposure: number; // [0, 1]; 0 when no flood data is available
  routeType: RoadClass;
  /** [lon, lat] geometry -- used by the app, not by the engine */
  coords?: [number, number][];
  /** ORS turn-by-turn steps -- used by the app */
  steps?: RouteStep[];
  /** label of the request that produced it (fastest, alternative, shortest, no-highway) */
  source?: string;
}

export interface RouteStep {
  instruction: string;
  type: number;
  distance: number;
  duration: number;
  wayPointStart: number;
  wayPointEnd: number;
}

export function fracVec(r: Route): number[] {
  return [r.frac.highway, r.frac.arterial, r.frac.local];
}

export function routeTypeOf(frac: Record<RoadClass, number>): RoadClass {
  // ties resolve in ROAD_CLASSES order, as Python's max() does
  let best: RoadClass = "highway";
  for (const c of ["arterial", "local"] as RoadClass[]) if (frac[c] > frac[best]) best = c;
  return best;
}

export type TimeBucket = "morning_peak" | "midday" | "evening_peak" | "night";

export function timeBucket(hour: number): TimeBucket {
  if (hour >= 7 && hour < 10) return "morning_peak";
  if (hour >= 10 && hour < 16) return "midday";
  if (hour >= 16 && hour < 20) return "evening_peak";
  return "night";
}

/** Temporal (202) and environmental (203) context of one request. */
export interface TripContext {
  hour: number;
  urgency: number; // 0 leisure .. 1 ASAP
  rain: number; // 0 dry .. 1 heavy
  night: boolean;
}

export type EventType =
  | "auto_reroute"
  | "manual_reroute"
  | "off_route_fix"
  | "on_route_fix"
  | "harsh_brake"
  | "harsh_accel";

export interface TelemetryEvent {
  t: number; // seconds
  kind: EventType;
  value?: number; // e.g. off-route distance in metres
}

export interface UserProfile {
  vehicle: "car" | "two_wheeler" | "truck" | "ev";
  statedStyle: Record<RoadClass, number>;
  speedPref: number;
}
