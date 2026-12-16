"""Behavior Drift Learning Engine (300).

301 Route recommendation -> 302 Monitor implicit feedback -> 303 Adherence check
  -> 305 Validation (prediction matches behaviour)          -> 307 update stats
  -> 304 Drift detection (prediction != behaviour)
        -> [stress active?  -> no recalibration (Claim 2 safeguard)]
        -> 306 Automatic recalibration (single-sample gradient step) -> 307

Implicit feedback is categorical: FULL adherence, PARTIAL deviation, or
complete ABANDONMENT, read from map-matched GNSS -- no explicit rating.
Drift detection compares predicted suitability (the choice-model probability
of the top route) with the observed outcome using an EWMA of the signed
residual, an EWMA of the choice negative log-likelihood and a z-score of the
recent residual window against a reference window.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .cognitive import CognitiveState
from .config import DriftConfig
from .fusion import FusionResult, grad_S_style, grad_S_theta
from .user_model import STRESS_BUCKET, LocalUserModel, softmax


class Outcome(str, Enum):
    FULL = "full_adherence"
    PARTIAL = "partial_deviation"
    ABANDON = "complete_abandonment"


OUTCOME_VALUE = {Outcome.FULL: 1.0, Outcome.PARTIAL: 0.5, Outcome.ABANDON: 0.0}


def classify_outcome(recommended, driven, partial_overlap: float = 0.5) -> Outcome:
    """Map the driven trajectory onto one of the three categorical outcomes."""
    if driven is None:
        return Outcome.ABANDON
    if driven.route_id == recommended.route_id:
        return Outcome.FULL
    if recommended.overlap(driven) >= partial_overlap:
        return Outcome.PARTIAL
    return Outcome.ABANDON


@dataclass
class DriftDecision:
    outcome: Outcome
    residual: float
    nll: float
    drift_detected: bool
    recalibrated: bool
    reason: str
    rolled_back: bool = False


class BehaviorDriftEngine:
    def __init__(self, cfg: DriftConfig | None = None):
        self.cfg = cfg or DriftConfig()

    # ------------------------------------------------------------------ 304
    def _z_score(self, model: LocalUserModel) -> float:
        """z-score of the recent deviation rate against a reference window."""
        r = np.array(model.residuals)
        w = self.cfg.window
        k = max(5, w // 3)
        if len(r) < w + k:
            return 0.0
        recent, ref = r[-k:], r[-(w + k):-k]
        p = np.clip(ref.mean(), 0.05, 0.95)
        return float((recent.mean() - ref.mean()) / np.sqrt(p * (1 - p) / k))

    def drift_statistic(self, model: LocalUserModel) -> tuple[bool, str]:
        """Persistent shift in behaviour (as opposed to an isolated deviation)."""
        c = self.cfg
        if model.trip_count < c.min_observations:
            return False, "cold-start"
        gap = model.dev_fast - model.dev_slow
        if gap > c.ewma_delta:
            return True, f"deviation-rate EWMA gap {gap:.2f} > {c.ewma_delta}"
        z = self._z_score(model)
        if z > c.z_threshold:
            return True, f"deviation-rate z-score {z:.2f} > {c.z_threshold}"
        return False, "no persistent drift"

    def _rate_limited(self, model: LocalUserModel, now: float) -> bool:
        c = self.cfg
        recent = [t for t in model.recalibration_times if now - t <= c.rate_limit_window_s]
        return len(recent) >= c.rate_limit_updates

    # ------------------------------------------------------------------ 306
    def _recalibrate(self, model: LocalUserModel, fr: FusionResult, chosen_idx: int, boost: float,
                     stress_only: bool = False) -> None:
        c = self.cfg
        p = softmax(c.choice_temperature * fr.S)
        dth = grad_S_theta(fr)
        dph = grad_S_style(fr, model.style)
        # single-sample gradient ascent on log P(chosen) = tau*S_c - logsumexp(tau*S)
        g_theta = c.choice_temperature * (dth[chosen_idx] - p @ dth)
        g_style = c.choice_temperature * (dph[chosen_idx] - p @ dph)
        step = np.clip(boost * c.learning_rate * g_theta, -c.max_step, c.max_step)
        if stress_only:
            # Claim 2 (partitioned): only the stress-sensitivity weight may move.
            # Because softmax is shift-invariant and layer 204 is masked on
            # nominal trips, w1:w2:w3 -- the long-term preferences -- are untouched.
            model.layer_logits[3] += step[3]
            model.layer_logits = np.clip(model.layer_logits, -4, 4)
            return
        model.layer_logits += step
        model.style_logits += np.clip(boost * c.style_learning_rate * g_style, -c.max_step, c.max_step)
        # keep logits bounded (softmax is shift-invariant)
        model.layer_logits = np.clip(model.layer_logits - model.layer_logits.mean(), -4, 4)
        model.style_logits = np.clip(model.style_logits - model.style_logits.mean(), -4, 4)

    # --------------------------------------------------------------- rollback
    def _rollback_check(self, model: LocalUserModel) -> bool:
        c = self.cfg
        cp = model.checkpoint
        if cp is None:
            model.save_checkpoint()
            return False
        if model.trip_count - cp["trip"] < c.rollback_window:
            return False
        rolled = False
        before = cp.get("acceptance_before")
        after = model.recent_acceptance(c.rollback_window)
        if before is not None and after is not None and before - after > c.rollback_drop:
            rolled = model.rollback()
        model.save_checkpoint()
        return rolled

    # ---------------------------------------------------------------- 302-307
    def observe(self, model: LocalUserModel, fr: FusionResult, presented_idx: list[int],
                chosen_idx: int | None, outcome: Outcome, cog: CognitiveState, now: float,
                bucket: str, routes) -> DriftDecision:
        c = self.cfg
        top = presented_idx[0]
        p = softmax(c.choice_temperature * fr.S)
        y = OUTCOME_VALUE[outcome]
        residual = y - float(p[top])          # predicted suitability vs observed outcome
        nll = float(-np.log(p[chosen_idx] + 1e-12)) if chosen_idx is not None else float("nan")

        model.trip_count += 1
        model.stress_history.append((now, bool(cog.elevated), float(cog.stress)))
        stressed = cog.elevated and c.stress_guard != "off"

        if not stressed:
            # 302 monitoring statistics (long-term stats learn from nominal trips only)
            dev = 1.0 - y
            model.residuals.append(dev)
            model.outcomes.append(y)
            model.dev_fast = c.fast_lambda * dev + (1 - c.fast_lambda) * model.dev_fast
            model.dev_slow = c.slow_lambda * dev + (1 - c.slow_lambda) * model.dev_slow
            chosen = routes[chosen_idx] if chosen_idx is not None else None
            model.record_presented([routes[i] for i in presented_idx], chosen, bucket)
            if chosen is not None:
                model.record_routine(bucket, chosen.frac_vec)
            model.drift_active, drift_reason = self.drift_statistic(model)
        elif c.stress_guard == "partitioned" and chosen_idx is not None:
            # stress-state acceptance statistics are separate from long-term ones
            model.record_presented([routes[i] for i in presented_idx], routes[chosen_idx],
                                   STRESS_BUCKET, include_base=False)

        # 303 adherence check
        if not c.gated:
            needs_update, reason = True, "ungated: update on every trip"
        elif model.trip_count < c.min_observations:
            needs_update, reason = False, "cold-start: drift detection suppressed"
        elif c.gate_mode == "adaptive":
            needs_update = True
            reason = ("304 persistent drift: boosted recalibration" if model.drift_active
                      else ("305 validation: base-rate refinement" if outcome == Outcome.FULL
                            else "304 isolated deviation: base-rate refinement"))
        elif outcome == Outcome.FULL:
            needs_update = c.validation_rate > 0
            reason = "305 validation: prediction matches behaviour" + \
                (" (reinforcing step)" if needs_update else "")
        elif model.trip_count < c.min_observations:
            needs_update, reason = False, "cold-start: drift detection suppressed"
        else:
            needs_update = True
            reason = "304 deviation detected" + ("; persistent drift" if model.drift_active else "")

        recal = False
        if needs_update and chosen_idx is not None:
            if self._rate_limited(model, now):
                reason = "rate limit reached: recalibration deferred"
            elif stressed and c.stress_guard == "partitioned":
                model.n_suppressed_stress += 1
                self._recalibrate(model, fr, chosen_idx, 1.0, stress_only=True)
                model.recalibration_times.append(now)
                recal = True
                reason = ("deviation attributed to transient stress state: long-term preferences "
                          "unchanged, stress sensitivity updated")
            elif stressed:
                model.n_suppressed_stress += 1
                reason = "deviation attributed to transient stress state: recalibration withheld"
            else:
                boost = c.drift_boost if (model.drift_active and c.gated) else 1.0
                if c.gated and c.gate_mode == "error" and outcome == Outcome.FULL:
                    boost = c.validation_rate
                self._recalibrate(model, fr, chosen_idx, boost)
                model.recalibration_times.append(now)
                model.n_recalibrations += 1
                recal = outcome != Outcome.FULL or not c.gated or c.gate_mode != "error"
        rolled = self._rollback_check(model) if c.gated else False
        return DriftDecision(outcome, residual, nll, bool(model.drift_active), recal, reason, rolled)
