/** Dynamic Weighting Logic (205) -- port of cognav/fusion.py. */
import type { CognitiveState } from "./cognitive";
import type { FusionConfig } from "./config";
import type { LayerFeatures } from "./context";
import { dot, softmax } from "./math";
import type { LocalUserModel } from "./userModel";

export const MASKED = -50;

export interface FusionResult {
  S: number[];
  weights: number[];
  logits: number[];
  features: LayerFeatures;
}

export function effectiveLogits(m: LocalUserModel, cog: CognitiveState, cfg: FusionConfig, useCognitive = true) {
  const theta = [...m.layerLogits];
  if (useCognitive && cog.elevated) theta[3] += Math.min(cfg.maxStressBoost, cfg.stressLogitBoost * (0.5 + cog.stress));
  else theta[3] = MASKED;
  return theta;
}

export function fuse(features: LayerFeatures, theta: number[]): FusionResult {
  const w = softmax(theta);
  return { S: features.F.map((f) => dot(f, w)), weights: w, logits: theta, features };
}

/** dS/dtheta per route: w_j (f_j - S) */
export function gradSTheta(fr: FusionResult): number[][] {
  return fr.features.F.map((f, i) => f.map((fj, j) => fr.weights[j] * (fj - fr.S[i])));
}

/** dS/dphi (route-style logits) per route */
export function gradSStyle(fr: FusionResult, style: number[]): number[][] {
  return fr.features.frac.map((f) => {
    const m = dot(f, style);
    return f.map((fc, c) => fr.weights[0] * fr.features.styleCoef * style[c] * (fc - m));
  });
}
