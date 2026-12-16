# Architecture and specification mapping

This document maps every numbered element and claim of the specification
*"Self-Adaptive Cognitive Navigation via a Localized Framework for
Behavior-Evolving, Explainable and Context-Aware Route Intelligence"* to the
code that implements it.

## 1. Element-to-code map (Figures 1-4)

| Ref. | Element | Implementation |
|------|---------|----------------|
| 100 | Overall system | `cognav.core.CognitiveNavigator` |
| 101 | Input data layer | `TripContext`, telemetry events, `UserProfile`, road graph |
| 102 | Static user attributes | `cognav.user_model.UserProfile` (vehicle, stated style, speed preference) |
| 103 | Real-time telemetry | `cognav.telemetry` (`EventType`, `TelemetryEvent`, `TelemetryStatus`) |
| 104 | Local map data | `cognav.map_data.build_city` (or any networkx graph with the same edge attributes) |
| 105 | Localized intelligence core | `CognitiveNavigator`: no network I/O (tested by `test_core_makes_no_network_calls`) |
| 106 / 200 | Multi-layer contextual fusion | `cognav.context.encode` + `cognav.fusion` |
| 201 | Static context layer | `context.encode`: style preference, vehicle suitability, speed preference |
| 202 | Temporal context layer | `context.encode`: urgency-weighted time efficiency, routine pattern |
| 203 | Environmental context layer | `context.encode`: rain × flood exposure, night-time visibility |
| 204 | Inferred cognitive context | `cognav.cognitive.CognitiveStateEstimator` + workload sub-factors in `context.encode` |
| 205 | Dynamic weighting logic | `fusion.effective_logits`, `fusion.fuse` |
| 206 | Suitability confidence score | `cognav.confidence.score` |
| 207 | Candidate routes | `map_data.CandidateRouteGenerator` |
| 107 / 300 | Behavior drift learning engine | `cognav.drift.BehaviorDriftEngine` |
| 301 | Route recommendation | `CognitiveNavigator.recommend` |
| 302 | Monitor implicit feedback | `drift.classify_outcome`: full / partial / abandonment from the driven route |
| 303 | Adherence check | `BehaviorDriftEngine.observe` |
| 304 | Drift detection | deviation gate + `drift_statistic` (fast/slow EWMA gap, z-score) |
| 305 | Validation | full-adherence branch of `observe` |
| 306 | Automatic recalibration | `BehaviorDriftEngine._recalibrate` (single-sample gradient step) |
| 307 | Local user model | `cognav.user_model.LocalUserModel`, encrypted by `cognav.secure_store` |
| 108 / 400 | Explainable routing module | `cognav.explain.explain` |
| 401 | Selected candidate | top of the confidence ranking |
| 402 | Feature contribution vectors | `explain.feature_contributions` (exact Shapley values) |
| 403 | Dominant factors | top positive user-meaningful contributions |
| 404 | Natural-language generation | template phrases in `explain._phrase` |
| 405 / 111 | Displayed justification | `Explanation.short` (glance), `.detailed` (audit), `.bars()` (cluster/watch), `.audit` (JSON) |
| 109 / 110 | UI, ranked route options | `Recommendation.presented` (top-k, always at least one alternative) |

## 2. Mathematical formulation

**Layer contributions.** For candidate route $r$ and layer $i\in\{201,\dots,204\}$,
$f_i(r)=\sum_k a_{ik}\,g_{ik}(r)\in[0,1]$ is a fixed convex combination of named
sub-factors $g_{ik}$ (e.g. vehicle suitability, routine similarity, flood exposure).

**Fusion (205).**
$S(r)=\sum_{i=1}^{4} w_i f_i(r)$ with $w=\mathrm{softmax}(\theta)$.
When layer 204 reports an elevated state with stress level $s$, the request uses
$\theta_4 \leftarrow \theta_4+\min(b_{\max},\,b\,(0.5+s))$ (bounded upward adjustment;
the others fall through re-normalisation). When the state is nominal or telemetry
is degraded, layer 204 is masked ($w_4=0$) and the fusion runs on layers 201-203.

**Cognitive state (204).** From a rolling telemetry window (default 10 min):
elevated if (i) $\ge 3$ manual/automatic reroutes in 5 min, or (ii) $\ge 6$ consecutive
off-route GNSS fixes beyond 50 m, or (iii) the EWMA of per-minute deviation events
exceeds 0.6. Telemetry quality below 0.5 gives a neutral state. No biometric,
camera or self-report input. Workload sub-factors: $1-\text{complexity}(r)$ (turns,
intersections) and $1-\text{highway share}(r)$ (high-speed merging).

**Confidence (206).** $C(r)=\alpha S(r)+\beta A(r)+\gamma M(r)$, defaults
$\alpha=0.7,\ \beta=0.2,\ \gamma=0.1$ (chosen on tuning seeds, see `docs/PAPER_GUIDE.md`).
$A$ is the Laplace-smoothed acceptance rate of the route's type, in the same time
bucket, shrunk towards the type-level rate. In a stress state, $A$ uses stress-state
statistics only, shrunk towards 0.5. $M(r)$ is the share of a 16-member Dirichlet
weight ensemble around $w$ that votes $r$ the most suitable route. A Bayesian
alternative (`confidence.mode="bayesian"`) is also implemented. Ties within 0.01
go to the route type with the higher acceptance rate.

**Drift learning (300).** Choice model $P(r)=\mathrm{softmax}(\tau S(r))$, $\tau=10$.
After each trip the outcome $y\in\{1,0.5,0\}$ (full, partial, abandonment) is
recorded. A partial or abandoned recommendation after the cold-start period
(8 trips) triggers recalibration: one gradient-ascent step on $\log P(\text{driven route})$
with respect to the layer logits $\theta$ and the style logits $\phi$, clipped to
$\pm0.5$ per step, with learning rates 0.5 and 1.0. A persistent shift in the deviation rate
(fast EWMA $\lambda=0.15$ minus slow EWMA $\lambda=0.02$ above 0.15, or z-score above 2) is
flagged as *drift* and can boost the learning rate (`drift_boost`, default 1.0:
the tuning runs showed no benefit from boosting).

**Claim 2 safeguard.** `stress_guard="partitioned"` (default): in an elevated state,
only $\theta_4$ may change. Softmax is shift-invariant and layer 204 is masked on
nominal trips, so the long-term ratios $w_1:w_2:w_3$, the style vector, the
acceptance statistics and the routine model are provably unchanged.
`"strict"` freezes everything; `"off"` is the ablation.

**Explanations (400).** $C$ is additive in its factors, so the exact Shapley value
of factor $k$ with respect to a baseline route $b$ (the runner-up by default) is
$\phi_k=c_k\,(x_k(r)-x_k(b))$ and $\sum_k\phi_k=C(r)-C(b)$ to machine precision.

## 3. Security and robustness safeguards

* AES-256-GCM encryption of the local user model, with the key derived by HKDF from a
  device key (stand-in for a hardware keystore). The authentication tag binds a SHA-256
  digest of the base-model code, so tampering, a different device or a different
  base-model build are all rejected.
* Rate limit: at most 12 recalibrations per 24 h, to resist spoofed telemetry.
* Rollback checkpoint: if acceptance over the next 20 trips drops by more than 0.25,
  the personalisation layer is reverted.
* Versioned schema migration (v1 to v2) keeps the user's personalisation across app updates.
* Graceful degradation: degraded telemetry gives a 3-layer fusion; too little history
  suppresses drift detection.
* Optional opt-in federated priors: only clipped (L2 ≤ 1), Gaussian-noised logit deltas
  are shared.

## 4. Claims coverage

| Claim | Where it is realised | Test |
|-------|----------------------|------|
| 1(a) stress inferred from telemetry, used in routing | `cognitive.py`, `fusion.effective_logits` | `test_aggressive_rerouting_is_detected`, `test_stress_surfaces_lower_workload_route` |
| 1(b) implicit-feedback recalibration | `drift.py` | `test_behavior_drift_is_learned_without_explicit_feedback` |
| 1(c) natural-language explanation | `explain.py` | `test_explanations_are_exactly_additive` |
| 2 stress does not alter long-term preferences | `drift.observe` (partitioned/strict guard) | `test_claim2_stress_does_not_alter_long_term_preferences` |
| 3 everything on-device | `core.py` (no I/O), `secure_store.py` | `test_core_makes_no_network_calls`, `test_encrypted_store_roundtrip_and_tamper_detection` |
| 4 objective signals with configurable thresholds | `CognitiveConfig` | `test_thresholds_are_configurable`, `test_consecutive_offroute_fixes_are_detected` |
| 5 multiple candidates ranked by confidence | `confidence.score/rank/present` | `test_ranking_by_confidence_and_at_least_one_alternative` |
| 6 confidence = f(context incl. stress, acceptance, certainty) | `confidence.score` | same |
