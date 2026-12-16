/// <reference types="node" />
/**
 * Replays the Python reference fixture through the TypeScript engine.
 * Run: npm run test:engine
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { CognitiveNavigator } from "../src/engine/core";
import type { Outcome } from "../src/engine/drift";
import type { TelemetryEvent } from "../src/engine/types";

const fx = JSON.parse(readFileSync(new URL("./fixtures/parity.json", import.meta.url), "utf8"));
const close = (a: number, b: number, tol = 1e-9, what = "") =>
  assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

for (const [ci, c] of fx.cases.entries()) {
  test(`parity case ${ci}: ${c.steps.length} trips replay identically`, () => {
    const nav = new CognitiveNavigator(c.profile, undefined, undefined, 1);
    let elevated = 0;
    let recal = 0;
    for (const [si, s] of c.steps.entries()) {
      const tag = `case ${ci} step ${si}`;
      const rec = nav.recommend(s.routes, s.ctx, s.telemetry as TelemetryEvent[], s.now, 1, s.certainty);
      assert.equal(rec.cognitive.elevated, s.expect.elevated, `${tag} elevated`);
      close(rec.cognitive.stress, s.expect.stress, 1e-9, `${tag} stress`);
      rec.fusion.weights.forEach((w, i) => close(w, s.expect.weights[i], 1e-9, `${tag} w${i}`));
      rec.fusion.S.forEach((v, i) => close(v, s.expect.S[i], 1e-9, `${tag} S${i}`));
      const byId = new Map(rec.ranked.map((r) => [r.route.id, r]));
      s.expect.A.forEach((a: number, i: number) => close(byId.get(i)!.A, a, 1e-9, `${tag} A${i}`));
      s.expect.C.forEach((cc: number, i: number) => close(byId.get(i)!.C, cc, 1e-9, `${tag} C${i}`));
      assert.deepEqual(rec.ranked.map((r) => r.route.id), s.expect.ranked, `${tag} ranking`);
      assert.deepEqual(rec.presented.map((r) => r.route.id), s.expect.presented, `${tag} presented`);
      assert.equal(rec.explanation.baselineRouteId, s.expect.baseline, `${tag} baseline`);
      const got = new Map(rec.explanation.contributions.map((x) => [x.factor, x.value]));
      for (const [f, v] of s.expect.contributions) close(got.get(f)!, v, 1e-9, `${tag} contribution ${f}`);

      const dec = nav.feedback(rec, s.chosen, s.outcome as Outcome);
      assert.equal(dec.recalibrated, s.after.recalibrated, `${tag} recalibrated`);
      s.after.layerLogits.forEach((v: number, i: number) => close(nav.model.layerLogits[i], v, 1e-7, `${tag} theta${i}`));
      s.after.styleLogits.forEach((v: number, i: number) => close(nav.model.styleLogits[i], v, 1e-7, `${tag} phi${i}`));
      assert.equal(nav.model.tripCount, s.after.tripCount);
      assert.equal(nav.model.nRecalibrations, s.after.nRecalibrations);
      elevated += Number(rec.cognitive.elevated);
      recal += Number(dec.recalibrated);
    }
    assert.ok(elevated > 0, "fixture should exercise the stress path");
    assert.ok(recal > 0, "fixture should exercise recalibration");
  });
}
