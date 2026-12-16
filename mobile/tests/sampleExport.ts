/// <reference types="node" />
/**
 * Writes a SYNTHETIC export (simulated driving through the app's own trip code)
 * so experiments/analyze_pilot.py can be tried before real data exists.
 *   npx tsx tests/sampleExport.ts out.json [participants] [trips]
 * Never mix this file with real pilot data.
 */
import { writeFileSync } from "node:fs";
import { CognitiveNavigator } from "../src/engine/core";
import type { Route } from "../src/engine/types";
import { cumulative, resample, type LonLat } from "../src/services/geo";
import { routeFromOrs, type OrsFeature } from "../src/services/orsParse";
import { buildRecord } from "../src/services/study";
import { TripRecorder } from "../src/services/trip";

let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
const P = (x: number, y: number): LonLat => [77.6 + x * 0.001, 12.9 + y * 0.001];

function feat(pts: LonLat[], waytype: number): OrsFeature {
  const n = pts.length - 1;
  const len = cumulative(pts)[n];
  const steps = pts.slice(1).map((_, i) => ({ distance: 0, duration: 0, type: i === 0 ? 11 : 1, instruction: `Turn ${i}`, way_points: [i, i + 1] }));
  return { geometry: { coordinates: pts }, properties: { summary: { distance: len, duration: len / (6 + 4 * (2 - waytype)) },
    segments: [{ steps }], extras: { waytype: { values: [[0, n, waytype]] }, waycategory: { values: [[0, n, 0]] } } } };
}

function candidates(): Route[] {
  const g: [LonLat[], number][] = [
    [[P(0, 0), P(0, 20), P(20, 20)], 1],
    [[P(0, 0), P(20, 0), P(20, 20)], 2],
    [[P(0, 0), P(10, 0), P(10, 10), P(20, 10), P(20, 20)], 3],
  ];
  return g.map(([pts, wt], i) => routeFromOrs(feat(pts, wt), i, "synthetic"));
}

const [out = "sample-export.json", nP = "2", nT = "20"] = process.argv.slice(2);
const files = [];
for (let p = 0; p < Number(nP); p++) {
  const profile = { vehicle: "car" as const, statedStyle: { highway: 0.34, arterial: 0.33, local: 0.33 }, speedPref: 0.6 };
  const nav = new CognitiveNavigator(profile, undefined, undefined, 11 + p);
  const telemetry: any[] = [];
  const trips = [];
  const likes = p % 2 ? 2 : 1; // simulated driver's favourite route
  let t = 1_750_000_000 + p * 1e6;
  for (let k = 0; k < Number(nT); k++) {
    t += 86_400;
    const routes = candidates();
    const stressed = rnd() < 0.3;
    if (stressed) for (let j = 0; j < 4; j++) telemetry.push({ t: t - 200 + j * 40, kind: "auto_reroute" });
    const rec = nav.recommend(routes, { hour: 8.5, urgency: 0.5, rain: 0, night: false }, telemetry, t);
    const tr = new TripRecorder(routes[0].coords!.at(-1) as LonLat, telemetry, t);
    tr.startEpisode(rec, "start", t);
    const drive = stressed ? 2 : rnd() < 0.8 ? likes : rec.presented[0].route.id;
    let tt = t;
    for (const q of resample(routes[drive].coords as LonLat[], 12)) tr.onFix({ t: tt++, p: q, acc: 6, speed: 12 });
    const labels = tr.label(true);
    const decisions = tr.episodes.map((e, i) => labels[i].skipped ? null : nav.feedback(e.rec, labels[i].chosenId, labels[i].outcome));
    const r = buildRecord({ tripId: `S${p}${k}`, participantId: `SYN-${p}`, appVersion: "synthetic", rec: tr, endedAt: tt,
      arrived: true, labels, decisions, model: nav.model, weatherSource: "fallback" });
    const top = tr.episodes[0].rec.presented[0].route.id;
    r.survey = { stress: stressed ? 4 + Math.round(rnd()) : 1 + Math.round(rnd() * 2), explanationHelpful: 2 + Math.round(rnd() * 3),
      followed: drive === top ? "yes" : "no", comment: "" };
    trips.push(r);
  }
  files.push({ format: "cognav-pilot-export", version: 1, exportedAt: new Date(t * 1000).toISOString(), synthetic: true,
    participantId: `SYN-${p}`, consentAt: null, profile, trips, model: null });
}
writeFileSync(out, JSON.stringify(files.length === 1 ? files[0] : files[0]));
files.slice(1).forEach((f, i) => writeFileSync(out.replace(/\.json$/, `-${i + 2}.json`), JSON.stringify(f)));
console.log(`wrote ${files.length} synthetic export file(s) starting at ${out}`);
