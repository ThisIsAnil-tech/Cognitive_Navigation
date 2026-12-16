/** Behavior Drift Learning Engine (300) -- port of cognav/drift.py (default "error" gate mode). */
import type { CognitiveState } from "./cognitive";
import type { DriftConfig } from "./config";
import { gradSStyle, gradSTheta, type FusionResult } from "./fusion";
import { clip, mean, softmax } from "./math";
import type { Route } from "./types";
import {
  pushBounded, recentAcceptance, recordPresented, recordRoutine, rollback, saveCheckpoint, STRESS_BUCKET, styleOf,
  type LocalUserModel,
} from "./userModel";
import { fracVec } from "./types";

export type Outcome = "full_adherence" | "partial_deviation" | "complete_abandonment";
export const OUTCOME_VALUE: Record<Outcome, number> = {
  full_adherence: 1, partial_deviation: 0.5, complete_abandonment: 0,
};

export interface DriftDecision {
  outcome: Outcome;
  residual: number;
  nll: number;
  driftDetected: boolean;
  recalibrated: boolean;
  reason: string;
  rolledBack: boolean;
}

function zScore(m: LocalUserModel, c: DriftConfig): number {
  const r = m.residuals;
  const w = c.window;
  const k = Math.max(5, Math.floor(w / 3));
  if (r.length < w + k) return 0;
  const recent = r.slice(-k);
  const ref = r.slice(-(w + k), -k);
  const p = clip(mean(ref), 0.05, 0.95);
  return (mean(recent) - mean(ref)) / Math.sqrt((p * (1 - p)) / k);
}

export function driftStatistic(m: LocalUserModel, c: DriftConfig): [boolean, string] {
  if (m.tripCount < c.minObservations) return [false, "cold-start"];
  const gap = m.devFast - m.devSlow;
  if (gap > c.ewmaDelta) return [true, `deviation-rate EWMA gap ${gap.toFixed(2)} > ${c.ewmaDelta}`];
  const z = zScore(m, c);
  if (z > c.zThreshold) return [true, `deviation-rate z-score ${z.toFixed(2)} > ${c.zThreshold}`];
  return [false, "no persistent drift"];
}

function rateLimited(m: LocalUserModel, now: number, c: DriftConfig) {
  return m.recalibrationTimes.filter((t) => now - t <= c.rateLimitWindowS).length >= c.rateLimitUpdates;
}

function recalibrate(m: LocalUserModel, fr: FusionResult, chosen: number, boost: number, c: DriftConfig, stressOnly = false) {
  const p = softmax(fr.S.map((s) => c.choiceTemperature * s));
  const dth = gradSTheta(fr);
  const dph = gradSStyle(fr, styleOf(m));
  const expect = (g: number[][]) => g[0].map((_, j) => g.reduce((s, row, i) => s + p[i] * row[j], 0));
  const eth = expect(dth);
  const eph = expect(dph);
  const step = dth[chosen].map((v, j) => clip(boost * c.learningRate * c.choiceTemperature * (v - eth[j]), -c.maxStep, c.maxStep));
  if (stressOnly) {
    m.layerLogits[3] += step[3];
    m.layerLogits = m.layerLogits.map((v) => clip(v, -4, 4));
    return;
  }
  m.layerLogits = m.layerLogits.map((v, j) => v + step[j]);
  m.styleLogits = m.styleLogits.map(
    (v, j) => v + clip(boost * c.styleLearningRate * c.choiceTemperature * (dph[chosen][j] - eph[j]), -c.maxStep, c.maxStep),
  );
  const ml = mean(m.layerLogits);
  const ms = mean(m.styleLogits);
  m.layerLogits = m.layerLogits.map((v) => clip(v - ml, -4, 4));
  m.styleLogits = m.styleLogits.map((v) => clip(v - ms, -4, 4));
}

function rollbackCheck(m: LocalUserModel, c: DriftConfig): boolean {
  const cp = m.checkpoint;
  if (!cp) {
    saveCheckpoint(m);
    return false;
  }
  if (m.tripCount - cp.trip < c.rollbackWindow) return false;
  let rolled = false;
  const after = recentAcceptance(m, c.rollbackWindow);
  if (cp.acceptanceBefore !== null && after !== null && cp.acceptanceBefore - after > c.rollbackDrop) rolled = rollback(m);
  saveCheckpoint(m);
  return rolled;
}

/** 302-307: one implicit-feedback observation. */
export function observe(
  m: LocalUserModel, fr: FusionResult, presented: number[], chosen: number | null, outcome: Outcome,
  cog: CognitiveState, now: number, bucket: string, routes: Route[], c: DriftConfig,
): DriftDecision {
  const p = softmax(fr.S.map((s) => c.choiceTemperature * s));
  const y = OUTCOME_VALUE[outcome];
  const residual = y - p[presented[0]];
  const nll = chosen !== null ? -Math.log(p[chosen] + 1e-12) : NaN;

  m.tripCount += 1;
  pushBounded(m.stressHistory, [now, cog.elevated, cog.stress], 500);
  const stressed = cog.elevated && c.stressGuard !== "off";

  if (!stressed) {
    const dev = 1 - y;
    pushBounded(m.residuals, dev);
    pushBounded(m.outcomes, y);
    m.devFast = c.fastLambda * dev + (1 - c.fastLambda) * m.devFast;
    m.devSlow = c.slowLambda * dev + (1 - c.slowLambda) * m.devSlow;
    const ch = chosen !== null ? routes[chosen] : null;
    recordPresented(m, presented.map((i) => routes[i]), ch, bucket);
    if (ch) recordRoutine(m, bucket, fracVec(ch));
    m.driftActive = driftStatistic(m, c)[0];
  } else if (c.stressGuard === "partitioned" && chosen !== null) {
    recordPresented(m, presented.map((i) => routes[i]), routes[chosen], STRESS_BUCKET, false);
  }

  let needsUpdate: boolean;
  let reason: string;
  if (!c.gated) [needsUpdate, reason] = [true, "ungated: update on every trip"];
  else if (m.tripCount < c.minObservations) [needsUpdate, reason] = [false, "cold-start: drift detection suppressed"];
  else if (outcome === "full_adherence") [needsUpdate, reason] = [false, "305 validation: prediction matches behaviour"];
  else [needsUpdate, reason] = [true, "304 deviation detected" + (m.driftActive ? "; persistent drift" : "")];

  let recal = false;
  if (needsUpdate && chosen !== null) {
    if (rateLimited(m, now, c)) reason = "rate limit reached: recalibration deferred";
    else if (stressed && c.stressGuard === "partitioned") {
      m.nSuppressedStress += 1;
      recalibrate(m, fr, chosen, 1, c, true);
      pushBounded(m.recalibrationTimes, now, 1000);
      recal = true;
      reason = "deviation attributed to transient stress state: long-term preferences unchanged, stress sensitivity updated";
    } else if (stressed) {
      m.nSuppressedStress += 1;
      reason = "deviation attributed to transient stress state: recalibration withheld";
    } else {
      recalibrate(m, fr, chosen, m.driftActive && c.gated ? c.driftBoost : 1, c);
      pushBounded(m.recalibrationTimes, now, 1000);
      m.nRecalibrations += 1;
      recal = true;
    }
  }
  const rolled = c.gated ? rollbackCheck(m, c) : false;
  return { outcome, residual, nll, driftDetected: m.driftActive, recalibrated: recal, reason, rolledBack: rolled };
}
