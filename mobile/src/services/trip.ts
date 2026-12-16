/**
 * Trip recorder: turns raw GPS fixes into the implicit-feedback signals of
 * the patent (302 monitoring, 303 adherence) and the telemetry the inferred
 * cognitive layer (204) consumes. Pure logic, no React Native imports.
 *
 * Episodes. A trip starts with one recommendation (episode 0). Every automatic
 * reroute (driver left the active route) requests fresh candidates from the
 * current position and starts a new episode; that is the moment where the
 * stress layer can change the advice. At trip end each episode is labelled:
 *   driven trace = fixes from the episode start up to its end; for an episode
 *                  that ended in a deviation, the trace continues up to 2 km
 *                  past the deviation point, so we see where the driver went.
 *   chosen       = candidate of that episode covering >= 60% of the trace
 *                  (ties: active route, then the top recommendation), else none.
 *   outcome      = full if chosen is the top recommendation, partial if chosen
 *                  overlaps it >= 50%, otherwise abandonment (as cognav.drift).
 */
import type { Recommendation } from "../engine/core";
import type { Outcome } from "../engine/drift";
import type { TelemetryEvent } from "../engine/types";
import { coverage, cumulative, haversine, overlap, project, type LonLat } from "./geo";

export const NAV = {
  offRouteM: 50, // distance that counts as off-route
  offRouteHoldS: 8, // off-route this long -> automatic reroute
  rerouteDebounceS: 30,
  goodAccuracyM: 30, // fixes worse than this are not used for decisions
  fixEventEveryS: 15, // telemetry fix events for the cognitive detector
  harshBrake: -3.0, // m/s^2 from GPS speed
  harshAccel: 2.5,
  harshDebounceS: 3,
  arrivalM: 60,
  matchTolM: 40, // trace-to-route matching tolerance
  chosenMinCoverage: 0.6,
  partialOverlap: 0.5,
  postDeviationM: 2000,
  announceFarM: 400,
  announceNearM: 60,
};

export interface Fix {
  t: number; // seconds (epoch)
  p: LonLat;
  acc: number; // metres
  speed: number | null; // m/s, null if unknown
}

export type EpisodeReason = "start" | "auto_reroute";

export interface Episode {
  rec: Recommendation;
  reason: EpisodeReason;
  startT: number;
  startFix: number; // index into fixes
  selectedId: number; // what the user (or auto-select) picked to follow first
  activeId: number; // route currently followed (changes on manual "Change route")
  manualChanges: number;
  deviationFix: number | null; // first off-route fix of the deviation that ended this episode
}

export interface Progress {
  distanceToRoute: number;
  offRoute: boolean;
  remainingM: number;
  nextInstruction: string | null;
  distToNextM: number | null;
}

export interface FixResult {
  progress: Progress | null;
  needReroute: boolean;
  arrived: boolean;
  speak: string | null;
}

export interface EpisodeLabel {
  chosenId: number | null;
  outcome: Outcome;
  coverageByRoute: number[];
  traceKm: number;
  skipped: string | null; // reason when no feedback is given
}

export class TripRecorder {
  readonly fixes: Fix[] = [];
  readonly episodes: Episode[] = [];
  readonly tripEvents: TelemetryEvent[] = [];
  counts = { autoReroutes: 0, manualReroutes: 0, harshBrake: 0, harshAccel: 0, lowAccuracyFixes: 0 };

  private lastSeg = 0;
  private offSince: number | null = null;
  private offSinceFix: number | null = null;
  private lastRerouteT = -Infinity;
  private lastFixEventT = -Infinity;
  private lastHarshT = -Infinity;
  private prevSpeed: { t: number; v: number } | null = null;
  private announced = new Set<string>();
  private cum: number[] = [];

  /** `telemetry` is the app-wide rolling buffer the detector reads; this trip's events are appended to it. */
  constructor(readonly dest: LonLat, readonly telemetry: TelemetryEvent[], readonly startedAt: number) {}

  get current(): Episode {
    return this.episodes[this.episodes.length - 1];
  }

  activeCoords(): LonLat[] {
    const e = this.current;
    return (e.rec.routes[e.activeId].coords ?? []) as LonLat[];
  }

  private emit(ev: TelemetryEvent) {
    this.telemetry.push(ev);
    this.tripEvents.push(ev);
  }

  /** Share of good-accuracy fixes in the last 2 minutes (1 when there are none yet). */
  quality(now: number): number {
    const recent = this.fixes.filter((f) => now - f.t <= 120);
    if (!recent.length) return 1;
    return recent.filter((f) => f.acc <= NAV.goodAccuracyM).length / recent.length;
  }

  startEpisode(rec: Recommendation, reason: EpisodeReason, t: number, selectedId?: number) {
    if (reason === "auto_reroute") {
      this.emit({ t, kind: "auto_reroute" });
      this.counts.autoReroutes++;
      this.lastRerouteT = t;
      if (this.episodes.length) this.current.deviationFix = this.offSinceFix ?? Math.max(0, this.fixes.length - 1);
    }
    const sel = selectedId ?? rec.presented[0].route.id;
    this.episodes.push({ rec, reason, startT: t, startFix: this.fixes.length, selectedId: sel, activeId: sel,
      manualChanges: 0, deviationFix: null });
    this.resetRoute();
  }

  /** Driver/passenger picked another presented route mid-trip ("Change route"). */
  changeRoute(routeId: number, t: number) {
    if (routeId === this.current.activeId) return;
    this.emit({ t, kind: "manual_reroute" });
    this.counts.manualReroutes++;
    this.current.activeId = routeId;
    this.current.manualChanges++;
    this.resetRoute();
  }

  /** A reroute request failed (no network): stay on the route, try again after the debounce. */
  rerouteFailed(t: number) {
    this.lastRerouteT = t;
  }

  private resetRoute() {
    this.cum = cumulative(this.activeCoords());
    this.lastSeg = 0;
    this.offSince = null;
    this.offSinceFix = null;
    this.announced.clear();
  }

  onFix(f: Fix): FixResult {
    this.fixes.push(f);
    const out: FixResult = { progress: null, needReroute: false, arrived: false, speak: null };
    this.harsh(f);
    const good = f.acc <= NAV.goodAccuracyM;
    if (!good) this.counts.lowAccuracyFixes++;
    if (!this.episodes.length) return out;

    const line = this.activeCoords();
    let pr = project(f.p, line, this.cum, this.lastSeg - 5, this.lastSeg + 300);
    if (pr.distance > NAV.offRouteM) pr = project(f.p, line, this.cum); // full scan before calling it off-route
    const off = pr.distance > NAV.offRouteM;
    if (good && !off) this.lastSeg = pr.segment;

    if (f.t - this.lastFixEventT >= NAV.fixEventEveryS && good) {
      this.emit(off ? { t: f.t, kind: "off_route_fix", value: pr.distance } : { t: f.t, kind: "on_route_fix", value: pr.distance });
      this.lastFixEventT = f.t;
    }

    if (good && off) {
      if (this.offSince === null) {
        this.offSince = f.t;
        this.offSinceFix = this.fixes.length - 1;
      }
      if (f.t - this.offSince >= NAV.offRouteHoldS && f.t - this.lastRerouteT >= NAV.rerouteDebounceS) out.needReroute = true;
    } else if (good) {
      this.offSince = null;
      this.offSinceFix = null;
    }

    if (haversine(f.p, this.dest) <= NAV.arrivalM) out.arrived = true;

    const total = this.cum[this.cum.length - 1] ?? 0;
    const steps = this.current.rec.routes[this.current.activeId].steps ?? [];
    let next: string | null = null;
    let dist: number | null = null;
    const si = steps.findIndex((s) => s.wayPointEnd > pr.segment);
    if (si >= 0 && si + 1 < steps.length) {
      next = steps[si + 1].instruction;
      dist = Math.max(0, this.cum[Math.min(steps[si].wayPointEnd, this.cum.length - 1)] - pr.along);
      if (!off) {
        const key = (k: string) => `${si + 1}-${k}`;
        if (dist <= NAV.announceNearM && !this.announced.has(key("near"))) {
          this.announced.add(key("near"));
          this.announced.add(key("far"));
          out.speak = next;
        } else if (dist <= NAV.announceFarM && dist > NAV.announceNearM * 2 && !this.announced.has(key("far"))) {
          this.announced.add(key("far"));
          out.speak = `In ${Math.round(dist / 50) * 50} metres, ${next}`;
        }
      }
    }
    out.progress = { distanceToRoute: pr.distance, offRoute: off, remainingM: Math.max(0, total - pr.along),
      nextInstruction: next, distToNextM: dist };
    return out;
  }

  private harsh(f: Fix) {
    if (f.speed === null || f.speed < 0 || f.acc > NAV.goodAccuracyM) {
      this.prevSpeed = null;
      return;
    }
    const prev = this.prevSpeed;
    this.prevSpeed = { t: f.t, v: f.speed };
    if (!prev) return;
    const dt = f.t - prev.t;
    if (dt < 0.5 || dt > 3) return;
    const a = (f.speed - prev.v) / dt;
    if (f.t - this.lastHarshT < NAV.harshDebounceS) return;
    if (a <= NAV.harshBrake) {
      this.emit({ t: f.t, kind: "harsh_brake", value: a });
      this.counts.harshBrake++;
      this.lastHarshT = f.t;
    } else if (a >= NAV.harshAccel) {
      this.emit({ t: f.t, kind: "harsh_accel", value: a });
      this.counts.harshAccel++;
      this.lastHarshT = f.t;
    }
  }

  drivenKm(): number {
    const good = this.fixes.filter((f) => f.acc <= NAV.goodAccuracyM).map((f) => f.p);
    return good.length > 1 ? cumulative(good)[good.length - 1] / 1000 : 0;
  }

  /** Driven points of episode i (good fixes, thinned to one per ~20 m). */
  trace(i: number): LonLat[] {
    const e = this.episodes[i];
    const isLast = i === this.episodes.length - 1;
    const end = isLast ? this.fixes.length : this.episodes[i + 1].startFix;
    const pts: LonLat[] = [];
    let pastDev = 0;
    const devAt = e.deviationFix;
    const stop = devAt !== null ? this.fixes.length : end;
    for (let k = e.startFix; k < stop; k++) {
      const f = this.fixes[k];
      if (f.acc > NAV.goodAccuracyM) continue;
      const last = pts[pts.length - 1];
      if (last) {
        const d = haversine(last, f.p);
        if (d < 20) continue;
        if (devAt !== null && k > devAt) {
          pastDev += d;
          if (pastDev > NAV.postDeviationM) break;
        }
      }
      pts.push(f.p);
    }
    return pts;
  }

  /** 303: label every episode once the trip is over. */
  label(arrived: boolean): EpisodeLabel[] {
    return this.episodes.map((e, i) => {
      const routes = e.rec.routes;
      const top = e.rec.presented[0].route.id;
      const pts = this.trace(i);
      const km = pts.length > 1 ? cumulative(pts)[pts.length - 1] / 1000 : 0;
      const cov = routes.map((r) => coverage(pts, (r.coords ?? []) as LonLat[], NAV.matchTolM));
      const isLast = i === this.episodes.length - 1;
      const active = routes[e.activeId];
      // the last episode of an unfinished trip says little unless most of it was driven
      if (isLast && !arrived && km < 0.3 * active.distanceKm)
        return { chosenId: null, outcome: "complete_abandonment", coverageByRoute: cov, traceKm: km, skipped: "trip ended early" };
      if (pts.length < 5) return { chosenId: null, outcome: "complete_abandonment", coverageByRoute: cov, traceKm: km, skipped: "too few GPS fixes" };

      const order = routes.map((r) => r.id).sort((a, b) =>
        cov[b] - cov[a] || Number(b === e.activeId) - Number(a === e.activeId) || Number(b === top) - Number(a === top) || a - b);
      const best = order[0];
      const chosenId = cov[best] >= NAV.chosenMinCoverage ? best : null;
      let outcome: Outcome;
      if (chosenId === null) outcome = "complete_abandonment";
      else if (chosenId === top) outcome = "full_adherence";
      else outcome = overlap((routes[top].coords ?? []) as LonLat[], (routes[chosenId].coords ?? []) as LonLat[]) >= NAV.partialOverlap
        ? "partial_deviation" : "complete_abandonment";
      return { chosenId, outcome, coverageByRoute: cov, traceKm: km, skipped: null };
    });
  }
}
