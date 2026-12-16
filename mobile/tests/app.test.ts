/// <reference types="node" />
/** Unit tests of the app logic that runs without a phone: geometry, ORS parsing, trip labelling. */
import assert from "node:assert/strict";
import { test } from "node:test";
import { CognitiveNavigator } from "../src/engine/core";
import { cumulative, coverage, haversine, overlap, project, resample, type LonLat } from "../src/services/geo";
import { dedupe, routeFromOrs, type OrsFeature } from "../src/services/orsParse";
import { TripRecorder } from "../src/services/trip";

// a small Bangalore-sized grid: ~111 m per 0.001 deg latitude
const line = (pts: [number, number][]): LonLat[] => pts.map(([x, y]) => [77.6 + x * 0.001, 12.9 + y * 0.001]);

test("haversine and projection are metric", () => {
  const d = haversine([77.6, 12.9], [77.6, 12.901]);
  assert.ok(Math.abs(d - 110.6) < 1, `got ${d}`);
  const l = line([[0, 0], [0, 10]]);
  const pr = project([77.6005, 12.905], l);
  assert.ok(Math.abs(pr.distance - 54.3) < 2, `got ${pr.distance}`);
  assert.ok(Math.abs(pr.along - 553) < 3);
  const pts = resample(l, 50);
  assert.ok(pts.length >= 23 && pts.length <= 24);
});

test("coverage and symmetric overlap", () => {
  const a = line([[0, 0], [0, 10]]);
  const b = line([[0, 0], [0, 5], [5, 5], [5, 10]]);
  assert.equal(coverage(resample(a), a), 1);
  const o = overlap(a, b);
  assert.ok(o > 0.3 && o < 0.6, `got ${o}`);
  assert.ok(overlap(a, line([[0, 0], [0, 10.05]])) > 0.95);
});

function orsFeature(pts: LonLat[], waytype: number, motorway = false): OrsFeature {
  const n = pts.length - 1;
  const len = cumulative(pts)[n];
  return {
    geometry: { coordinates: pts },
    properties: {
      summary: { distance: len, duration: len / 10 },
      segments: [{ steps: [
        { distance: len / 2, duration: 1, type: 11, instruction: "Head north", way_points: [0, 1] },
        { distance: len / 2, duration: 1, type: 1, instruction: "Turn right", way_points: [1, n] },
        { distance: 0, duration: 0, type: 10, instruction: "Arrive", way_points: [n, n] },
      ] }],
      extras: { waytype: { values: [[0, n, waytype]] }, waycategory: { values: [[0, n, motorway ? 1 : 0]] } },
    },
  };
}

test("ORS features map to road classes, turns and complexity", () => {
  const pts = line([[0, 0], [0, 10], [10, 10]]);
  const hw = routeFromOrs(orsFeature(pts, 2, true), 0, "fastest");
  assert.equal(hw.routeType, "highway");
  assert.equal(hw.turns, 1);
  const art = routeFromOrs(orsFeature(pts, 2), 1, "x");
  assert.equal(art.routeType, "arterial");
  const loc = routeFromOrs(orsFeature(pts, 3), 2, "x");
  assert.equal(loc.routeType, "local");
  assert.ok(hw.complexity < art.complexity && art.complexity < loc.complexity);
  assert.ok(Math.abs(hw.distanceKm - 2.2) < 0.05);
  const d = dedupe([hw, art, routeFromOrs(orsFeature(line([[0, 0], [10, 0], [10, 10]]), 3), 3, "y")]);
  assert.deepEqual(d.map((r) => r.id), [0, 1]);
});

/** Three candidate routes from (0,0) to (10,10): west-then-north, north-then-east, diagonal staircase. */
function candidates() {
  const geo = [
    line([[0, 0], [0, 10], [10, 10]]),
    line([[0, 0], [10, 0], [10, 10]]),
    line([[0, 0], [5, 0], [5, 10], [10, 10]]),
  ];
  return geo.map((g, i) => routeFromOrs(orsFeature(g, [1, 2, 3][i], i === 0), i, "test"));
}

function drive(rec: TripRecorder, path: LonLat[], t0: number, speed = 10) {
  const pts = resample(path, speed); // one fix per second at `speed` m/s
  let t = t0;
  const results = [];
  for (const p of pts) results.push(rec.onFix({ t: t++, p, acc: 5, speed }));
  return { t, results };
}

const profile = { vehicle: "car" as const, statedStyle: { highway: 0.34, arterial: 0.33, local: 0.33 }, speedPref: 0.6 };
const ctx = { hour: 9, urgency: 0.5, rain: 0, night: false };

test("following the recommended route is full adherence and arrival is detected", () => {
  const nav = new CognitiveNavigator(profile, undefined, undefined, 3);
  const routes = candidates();
  const r = nav.recommend(routes, ctx, [], 1000);
  const top = r.presented[0].route.id;
  const tr = new TripRecorder(routes[0].coords![2] as LonLat, [], 1000);
  tr.startEpisode(r, "start", 1000);
  const { results } = drive(tr, routes[top].coords as LonLat[], 1000);
  assert.ok(results.at(-1)!.arrived);
  assert.ok(results.some((x) => x.speak), "turn announcements are spoken");
  assert.ok(!results.some((x) => x.needReroute));
  const [L] = tr.label(true);
  assert.equal(L.chosenId, top);
  assert.equal(L.outcome, "full_adherence");
});

test("leaving the route triggers a reroute; the deviation is labelled by where the driver went", () => {
  const nav = new CognitiveNavigator(profile, undefined, undefined, 3);
  const routes = candidates();
  const r = nav.recommend(routes, ctx, [], 1000);
  const top = r.presented[0].route.id;
  const other = routes.find((x) => x.id !== top && overlap(x.coords as LonLat[], routes[top].coords as LonLat[]) < 0.3)!;
  const telemetry: any[] = [];
  const tr = new TripRecorder([77.61, 12.91], telemetry, 1000);
  tr.startEpisode(r, "start", 1000, top);
  const { t, results } = drive(tr, other.coords as LonLat[], 1000);
  const i = results.findIndex((x) => x.needReroute);
  assert.ok(i > 0, "reroute requested");
  // the app would now fetch fresh candidates from here and start a new episode
  const r2 = nav.recommend(routes, ctx, telemetry, t);
  tr.startEpisode(r2, "auto_reroute", t, other.id);
  assert.equal(telemetry.filter((e) => e.kind === "auto_reroute").length, 1);
  assert.ok(telemetry.some((e) => e.kind === "off_route_fix"));
  const labels = tr.label(true);
  assert.equal(labels[0].chosenId, other.id);
  assert.equal(labels[0].outcome, "complete_abandonment");
});

test("harsh braking is detected from GPS speed; noisy fixes are ignored", () => {
  const tr = new TripRecorder([0, 0], [], 0);
  tr.onFix({ t: 0, p: [77.6, 12.9], acc: 5, speed: 15 });
  tr.onFix({ t: 1, p: [77.6, 12.9001], acc: 5, speed: 10 });
  tr.onFix({ t: 2, p: [77.6, 12.9002], acc: 80, speed: 0 });
  assert.equal(tr.counts.harshBrake, 1);
  assert.equal(tr.counts.lowAccuracyFixes, 1);
});

test("an unfinished, barely driven trip gives no feedback", () => {
  const nav = new CognitiveNavigator(profile, undefined, undefined, 3);
  const routes = candidates();
  const r = nav.recommend(routes, ctx, [], 1000);
  const tr = new TripRecorder([77.61, 12.91], [], 1000);
  tr.startEpisode(r, "start", 1000);
  drive(tr, line([[0, 0], [0, 1]]), 1000);
  assert.equal(tr.label(false)[0].skipped, "trip ended early");
});
