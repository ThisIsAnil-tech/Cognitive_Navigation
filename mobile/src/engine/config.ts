/**
 * Configurable parameters -- identical defaults to cognav/config.py so the
 * on-device engine behaves exactly like the evaluated Python reference.
 */
export const LAYERS = ["static", "temporal", "environmental", "cognitive"] as const; // 201-204
export const ROAD_CLASSES = ["highway", "arterial", "local"] as const;
export type RoadClass = (typeof ROAD_CLASSES)[number];

export interface CognitiveConfig {
  windowS: number;
  rerouteWindowS: number;
  rerouteThreshold: number;
  offrouteMinConsecutive: number;
  offrouteDistanceM: number;
  harshEventWeight: number;
  ewmaAlpha: number;
  ewmaThreshold: number;
  minTelemetryQuality: number;
}

export interface FusionConfig {
  priorLogits: number[];
  stressLogitBoost: number;
  maxStressBoost: number;
}

export interface ConfidenceConfig {
  alpha: number;
  beta: number;
  gamma: number;
  topK: number;
  tieTolerance: number;
  ensembleSize: number;
  ensembleConcentration: number;
  laplace: number;
}

export type StressGuard = "partitioned" | "strict" | "off";

export interface DriftConfig {
  choiceTemperature: number;
  learningRate: number;
  styleLearningRate: number;
  driftBoost: number;
  maxStep: number;
  fastLambda: number;
  slowLambda: number;
  ewmaDelta: number;
  zThreshold: number;
  window: number;
  minObservations: number;
  rateLimitUpdates: number;
  rateLimitWindowS: number;
  stressGuard: StressGuard;
  gated: boolean;
  rollbackWindow: number;
  rollbackDrop: number;
}

export interface Config {
  cognitive: CognitiveConfig;
  fusion: FusionConfig;
  confidence: ConfidenceConfig;
  drift: DriftConfig;
  useCognitiveLayer: boolean;
}

export function defaultConfig(): Config {
  return {
    cognitive: {
      windowS: 600, rerouteWindowS: 300, rerouteThreshold: 3, offrouteMinConsecutive: 6,
      offrouteDistanceM: 50, harshEventWeight: 0.5, ewmaAlpha: 0.3, ewmaThreshold: 0.6,
      minTelemetryQuality: 0.5,
    },
    fusion: { priorLogits: [0.6, 0.4, 0.2, 0.0], stressLogitBoost: 1.2, maxStressBoost: 2.0 },
    confidence: {
      alpha: 0.7, beta: 0.2, gamma: 0.1, topK: 3, tieTolerance: 0.01, ensembleSize: 16,
      ensembleConcentration: 40, laplace: 1,
    },
    drift: {
      choiceTemperature: 10, learningRate: 0.5, styleLearningRate: 1.0, driftBoost: 1.0, maxStep: 0.5,
      fastLambda: 0.15, slowLambda: 0.02, ewmaDelta: 0.15, zThreshold: 2.0, window: 30, minObservations: 8,
      rateLimitUpdates: 12, rateLimitWindowS: 86400, stressGuard: "partitioned", gated: true,
      rollbackWindow: 20, rollbackDrop: 0.25,
    },
    useCognitiveLayer: true,
  };
}
