/** Study log records: derived data only (no raw GPS trace), one per trip. Pure. */
import type { Recommendation } from "../engine/core";
import type { DriftDecision } from "../engine/drift";
import { weightsOf, styleOf, type LocalUserModel } from "../engine/userModel";
import type { EpisodeLabel, TripRecorder } from "./trip";

export const RECORD_VERSION = 1;

export interface Survey {
  stress: number; // 1-5 self-reported during this trip (ground truth, never fed to the model)
  explanationHelpful: number | null; // 1-5, null = did not read it
  followed: "yes" | "partly" | "no"; // self-reported adherence, validates the outcome labels
  comment: string;
}

const r3 = (x: number) => Math.round(x * 1000) / 1000;

function routeSummary(r: Recommendation["routes"][number]) {
  return { id: r.id, source: r.source, timeMin: r3(r.timeMin), distanceKm: r3(r.distanceKm), routeType: r.routeType,
    frac: { highway: r3(r.frac.highway), arterial: r3(r.frac.arterial), local: r3(r.frac.local) },
    complexity: r3(r.complexity), turns: r.turns };
}

export function buildRecord(args: {
  tripId: string; participantId: string; appVersion: string; rec: TripRecorder; endedAt: number; arrived: boolean;
  labels: EpisodeLabel[]; decisions: (DriftDecision | null)[]; model: LocalUserModel; weatherSource: string;
}) {
  const { rec } = args;
  return {
    v: RECORD_VERSION,
    tripId: args.tripId,
    participantId: args.participantId,
    appVersion: args.appVersion,
    startedAt: new Date(rec.startedAt * 1000).toISOString(),
    endedAt: new Date(args.endedAt * 1000).toISOString(),
    durationMin: r3((args.endedAt - rec.startedAt) / 60),
    drivenKm: r3(rec.drivenKm()),
    arrived: args.arrived,
    weatherSource: args.weatherSource,
    counts: { ...rec.counts, fixes: rec.fixes.length },
    context: rec.episodes[0]?.rec.context ?? null,
    episodes: rec.episodes.map((e, i) => {
      const L = args.labels[i];
      const d = args.decisions[i];
      return {
        index: i,
        reason: e.reason,
        t: r3(e.startT - rec.startedAt),
        cognitive: e.rec.cognitive,
        weights: e.rec.fusion.weights.map(r3),
        latencyMs: e.rec.latencyMs,
        candidates: e.rec.routes.map(routeSummary),
        ranked: e.rec.ranked.map((s) => ({ id: s.route.id, S: r3(s.S), A: r3(s.A), M: r3(s.M), C: r3(s.C) })),
        presented: e.rec.presented.map((s) => s.route.id),
        top: e.rec.presented[0].route.id,
        selected: e.selectedId,
        finalActive: e.activeId,
        manualChanges: e.manualChanges,
        explanation: { short: e.rec.explanation.short, baseline: e.rec.explanation.baselineRouteId,
          contributions: e.rec.explanation.contributions.map((c) => ({ ...c, value: r3(c.value) })) },
        label: { chosen: L.chosenId, outcome: L.outcome, coverage: L.coverageByRoute.map(r3), traceKm: r3(L.traceKm),
          skipped: L.skipped },
        decision: d ? { recalibrated: d.recalibrated, driftDetected: d.driftDetected, rolledBack: d.rolledBack,
          reason: d.reason, residual: r3(d.residual) } : null,
      };
    }),
    modelAfter: {
      weights: weightsOf(args.model).map(r3), style: styleOf(args.model).map(r3), tripCount: args.model.tripCount,
      nRecalibrations: args.model.nRecalibrations, nSuppressedStress: args.model.nSuppressedStress,
      nRollbacks: args.model.nRollbacks, driftActive: args.model.driftActive,
    },
    survey: null as Survey | null,
  };
}

export type StudyRecord = ReturnType<typeof buildRecord>;
