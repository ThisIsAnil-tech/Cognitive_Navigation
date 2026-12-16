/**
 * Localized Intelligence Core (105) -- port of cognav/core.py.
 * Pure computation: no network, no storage. The app persists `model`.
 */
import { estimateCognitiveState, neutralState, type CognitiveState } from "./cognitive";
import { defaultConfig, type Config } from "./config";
import { present, score, type ScoredRoute } from "./confidence";
import { encode } from "./context";
import { observe, type DriftDecision, type Outcome } from "./drift";
import { explain, type Explanation } from "./explain";
import { effectiveLogits, fuse, type FusionResult } from "./fusion";
import { Rng } from "./math";
import { timeBucket, type Route, type TelemetryEvent, type TripContext, type UserProfile } from "./types";
import { coldStart, STRESS_BUCKET, type LocalUserModel } from "./userModel";

export interface Recommendation {
  routes: Route[]; // indexed by route.id
  ranked: ScoredRoute[];
  presented: ScoredRoute[];
  fusion: FusionResult;
  cognitive: CognitiveState;
  context: TripContext;
  explanation: Explanation;
  now: number;
  latencyMs: number;
}

export class CognitiveNavigator {
  cfg: Config;
  model: LocalUserModel;
  rng: Rng;

  constructor(profile: UserProfile, model?: LocalUserModel, cfg: Config = defaultConfig(), seed = Date.now() & 0xffffffff) {
    this.cfg = cfg;
    this.model = model ?? coldStart(profile, cfg.fusion.priorLogits);
    this.rng = new Rng(seed);
  }

  /** 301: rank candidates (route.id must equal its index) and explain the top one. */
  recommend(routes: Route[], ctx: TripContext, telemetry: TelemetryEvent[], now: number, quality = 1,
            certainty?: number[]): Recommendation {
    const t0 = Date.now();
    routes.forEach((r, i) => {
      if (r.id !== i) throw new Error("route.id must equal its index");
    });
    const useCog = this.cfg.useCognitiveLayer;
    const cog = useCog ? estimateCognitiveState(telemetry, now, this.cfg.cognitive, quality) : neutralState();
    const feats = encode(routes, ctx, this.model, cog);
    const fr = fuse(feats, effectiveLogits(this.model, cog, this.cfg.fusion, useCog));
    const bucket = useCog && cog.elevated ? STRESS_BUCKET : timeBucket(ctx.hour);
    const ranked = score(routes, fr, this.model, this.cfg.confidence, this.rng, bucket, certainty);
    const shown = present(ranked, this.cfg.confidence.topK);
    const expl = explain(shown[0].route.id, ranked, fr, ctx, this.model, cog, this.cfg.confidence);
    return { routes, ranked, presented: shown, fusion: fr, cognitive: cog, context: ctx, explanation: expl, now,
      latencyMs: Date.now() - t0 };
  }

  /** 302-307: implicit feedback. `chosenId` = candidate actually driven, or null if unknown. */
  feedback(rec: Recommendation, chosenId: number | null, outcome: Outcome): DriftDecision {
    return observe(this.model, rec.fusion, rec.presented.map((s) => s.route.id), chosenId, outcome, rec.cognitive,
      rec.now, timeBucket(rec.context.hour), rec.routes, this.cfg.drift);
  }
}
