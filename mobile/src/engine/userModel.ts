/**
 * Local User Model (307) -- port of cognav/user_model.py.
 * A plain JSON-serialisable object so it can be encrypted and stored on-device.
 */
import { ROAD_CLASSES } from "./config";
import { mean, softmax } from "./math";
import type { Route, UserProfile } from "./types";

export const SCHEMA_VERSION = 2;
export const STRESS_BUCKET = "stress";
const MAXLEN = 200;

export interface Checkpoint {
  layerLogits: number[];
  styleLogits: number[];
  trip: number;
  acceptanceBefore: number | null;
}

export interface LocalUserModel {
  version: number;
  profile: UserProfile;
  layerLogits: number[];
  styleLogits: number[];
  acceptance: Record<string, [number, number]>; // key -> [chosen, shown]
  routine: Record<string, [number[], number]>; // bucket -> [mix, count]
  residuals: number[];
  outcomes: number[];
  stressHistory: [number, boolean, number][];
  recalibrationTimes: number[];
  devFast: number;
  devSlow: number;
  driftActive: boolean;
  tripCount: number;
  nRecalibrations: number;
  nSuppressedStress: number;
  nRollbacks: number;
  checkpoint: Checkpoint | null;
}

export function coldStart(profile: UserProfile, priorLogits: number[]): LocalUserModel {
  const s = ROAD_CLASSES.map((c) => profile.statedStyle[c] ?? 1e-3);
  const sum = s.reduce((a, b) => a + b, 0);
  return {
    version: SCHEMA_VERSION,
    profile,
    layerLogits: [...priorLogits],
    styleLogits: s.map((v) => Math.log(Math.max(v / sum, 1e-3))),
    acceptance: { highway: [0, 0], arterial: [0, 0], local: [0, 0] },
    routine: {},
    residuals: [],
    outcomes: [],
    stressHistory: [],
    recalibrationTimes: [],
    devFast: 0,
    devSlow: 0,
    driftActive: false,
    tripCount: 0,
    nRecalibrations: 0,
    nSuppressedStress: 0,
    nRollbacks: 0,
    checkpoint: null,
  };
}

export const weightsOf = (m: LocalUserModel) => softmax(m.layerLogits);
export const styleOf = (m: LocalUserModel) => softmax(m.styleLogits);

export function pushBounded<T>(arr: T[], v: T, maxlen = MAXLEN) {
  arr.push(v);
  if (arr.length > maxlen) arr.splice(0, arr.length - maxlen);
}

export function acceptanceRate(m: LocalUserModel, routeType: string, laplace = 1, bucket?: string): number {
  const [chosen, shown] = m.acceptance[routeType] ?? [0, 0];
  let base = (chosen + laplace) / (shown + 2 * laplace);
  if (bucket === undefined) return base;
  if (bucket === STRESS_BUCKET) base = 0.5;
  const [cb, sb] = m.acceptance[`${routeType}@${bucket}`] ?? [0, 0];
  const k = 2 * laplace;
  return (cb + k * base) / (sb + k);
}

export function routineMix(m: LocalUserModel, bucket: string): number[] | null {
  const r = m.routine[bucket];
  return r ? r[0] : null;
}

export function recentAcceptance(m: LocalUserModel, n: number): number | null {
  return m.outcomes.length < n ? null : mean(m.outcomes.slice(-n));
}

export function recordPresented(
  m: LocalUserModel, routes: Route[], chosen: Route | null, bucket?: string, includeBase = true,
) {
  const keys = (r: Route) => [...(includeBase ? [r.routeType] : []), ...(bucket ? [`${r.routeType}@${bucket}`] : [])];
  for (const r of routes) for (const k of keys(r)) (m.acceptance[k] ??= [0, 0])[1] += 1;
  if (chosen) for (const k of keys(chosen)) (m.acceptance[k] ??= [0, 0])[0] += 1;
}

export function recordRoutine(m: LocalUserModel, bucket: string, fracVec: number[], rate = 0.2) {
  const r = m.routine[bucket];
  if (!r) {
    m.routine[bucket] = [[...fracVec], 1];
    return;
  }
  m.routine[bucket] = [r[0].map((v, i) => (1 - rate) * v + rate * fracVec[i]), r[1] + 1];
}

export function saveCheckpoint(m: LocalUserModel) {
  m.checkpoint = {
    layerLogits: [...m.layerLogits], styleLogits: [...m.styleLogits], trip: m.tripCount,
    acceptanceBefore: recentAcceptance(m, 20),
  };
}

export function rollback(m: LocalUserModel): boolean {
  if (!m.checkpoint) return false;
  m.layerLogits = [...m.checkpoint.layerLogits];
  m.styleLogits = [...m.checkpoint.styleLogits];
  m.nRollbacks += 1;
  return true;
}

/** Versioned migration so app updates keep the user's personalisation. */
export function migrate(raw: any): LocalUserModel {
  if (!raw || raw.version !== SCHEMA_VERSION) throw new Error(`unsupported model version ${raw?.version}`);
  return raw as LocalUserModel;
}
