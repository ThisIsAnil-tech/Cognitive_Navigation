/** Suitability Confidence Score (206) -- port of cognav/confidence.py (weighted form). */
import type { ConfidenceConfig } from "./config";
import type { FusionResult } from "./fusion";
import { argmax, dot, Rng } from "./math";
import type { Route } from "./types";
import { acceptanceRate, type LocalUserModel } from "./userModel";

export interface ScoredRoute {
  route: Route;
  S: number;
  A: number;
  M: number;
  C: number;
  rank: number;
}

/** Share of a Dirichlet weight ensemble around w that votes each route best. */
export function modelCertainty(fr: FusionResult, cfg: ConfidenceConfig, rng: Rng): number[] {
  const n = fr.features.F.length;
  if (n === 1) return [1];
  const active = fr.weights.map((w, j) => (w > 1e-6 ? j : -1)).filter((j) => j >= 0);
  const alpha = active.map((j) => Math.max(cfg.ensembleConcentration * fr.weights[j], 1e-3));
  const votes = new Array(n).fill(0);
  for (let k = 0; k < cfg.ensembleSize; k++) {
    const w = rng.dirichlet(alpha);
    const s = fr.features.F.map((f) => dot(active.map((j) => f[j]), w));
    votes[argmax(s)] += 1;
  }
  return votes.map((v) => v / cfg.ensembleSize);
}

export function score(
  routes: Route[], fr: FusionResult, m: LocalUserModel, cfg: ConfidenceConfig, rng: Rng, bucket?: string,
  certainty?: number[],
): ScoredRoute[] {
  const A = routes.map((r) => acceptanceRate(m, r.routeType, cfg.laplace, bucket));
  const M = certainty ?? modelCertainty(fr, cfg, rng);
  const out = routes.map((r, i) => ({
    route: r, S: fr.S[i], A: A[i], M: M[i], C: cfg.alpha * fr.S[i] + cfg.beta * A[i] + cfg.gamma * M[i], rank: -1,
  }));
  return rank(out, cfg.tieTolerance);
}

export function rank(scored: ScoredRoute[], tol: number): ScoredRoute[] {
  const s = [...scored].sort((a, b) => b.C - a.C);
  let i = 0;
  while (i < s.length) {
    let j = i + 1;
    while (j < s.length && s[i].C - s[j].C <= tol) j++;
    const block = s.slice(i, j).sort((a, b) => b.A - a.A || b.C - a.C);
    s.splice(i, j - i, ...block);
    i = j;
  }
  s.forEach((x, k) => (x.rank = k));
  return s;
}

export function present(ranked: ScoredRoute[], topK: number): ScoredRoute[] {
  return ranked.length > 1 ? ranked.slice(0, Math.max(2, topK)) : ranked.slice(0, 1);
}
