# Writing the IEEE paper from this repository

## 1. Suggested structure (IEEE conference, 6–8 pages, `IEEEtran`)

| Section | Content | Assets |
|---|---|---|
| I. Introduction | Static, cloud-heavy, black-box routing; behaviour drift; contributions list (below) | — |
| II. Related work | personalised routing, concept-drift learning, driver-stress inference, XAI for recommendation, on-device / federated learning | — |
| III. System architecture | Figure 1 of the specification; modules 105–108 | spec Fig. 1 |
| IV. Method | A. context layers & fusion (Eq. S); B. cognitive inference; C. confidence C; D. drift learning & partitioned guard; E. exact Shapley explanations | spec Figs. 2–4, `ARCHITECTURE.md` §2 |
| V. Experimental setup | simulator, scenarios, baselines/ablations, metrics, seeds, statistics | §3 below |
| VI. Results | Table `table_main.tex`; Figs. adaptation, scenarios, stress, weights, confidence; ablation table; detection; on-device cost | `results/` |
| VII. Case study | Illustrative Operation, map and contribution figures, generated explanation | `fig_demo_*`, `demo_output.txt` |
| VIII. Discussion & limitations | §4 below | — |
| IX. Conclusion | — | — |

**Contributions you can claim, backed by the code and results:**
1. A four-layer contextual fusion with a telemetry-only cognitive-stress layer that is
   masked when inactive, so it costs nothing on calm trips.
2. Error-driven implicit-feedback drift learning. It recovers from preference drift faster
   than every-trip online updating (p < 0.02 in all drift scenarios), with ≈ 70 % fewer updates.
3. A *partitioned* stress safeguard that provably leaves long-term preferences unchanged
   under stress, and beats a strict freeze (p < 0.01 in all scenarios).
4. Exact, O(#factors) Shapley attributions with natural-language, glance and audit views.
5. A fully local implementation (0.3 ms per request, 28 KB encrypted model, tamper detection).

## 2. Key equations (copy into Section IV)

```latex
S(r) = \sum_{i=1}^{4} w_i f_i(r), \qquad w = \operatorname{softmax}(\theta)
\theta_4' = \theta_4 + \min\!\big(b_{\max},\, b\,(0.5 + s)\big) \ \text{if stress elevated, else } w_4 = 0
C(r) = \alpha S(r) + \beta A(r) + \gamma M(r)
P(r) = \frac{\exp(\tau S(r))}{\sum_{r'} \exp(\tau S(r'))}, \qquad
\theta \leftarrow \theta + \eta\, \mathrm{clip}\big(\nabla_\theta \log P(r^{\text{driven}})\big)
\ \text{if outcome} \in \{\text{partial},\text{abandon}\}
\phi_k = c_k\,\big(x_k(r) - x_k(b)\big), \qquad \sum_k \phi_k = C(r) - C(b)
```

## 3. Experimental protocol (report exactly this)

* **World.** 12×12 grid city (400 m blocks), an arterial every 4 blocks, a peripheral highway
  ring, 15 % flood-prone local segments, and rush-hour slow-down factors. 30 origin–destination
  pairs ≥ 8 blocks apart. 3–6 diverse candidates per request.
* **Drivers.** Random-utility (multinomial-logit, Gumbel noise) agents. Their utility is
  over *raw route attributes*: road-class shares, travel-time ratio × urgency, complexity,
  rain × flood exposure, vehicle suitability and night. This differs from the system's
  features, so the system faces model mismatch. Drivers trust the top suggestion with a bonus
  of 0.2–0.6. Stated preferences are noisy versions of the true ones.
* **Stress.** 15 % of trips (35 % in *high stress*), raised in the evening peak. A stressed
  driver dislikes complex and high-speed roads more (heterogeneous strength). 25 % of stress
  episodes leave no telemetry trace, and 4 % of calm trips have detour reroutes, so detection
  is imperfect: precision 0.70, recall 0.73, false-positive rate 0.06.
* **Scenarios.** Stationary; abrupt drift at trip 150; gradual drift over trips 100–220;
  high stress (35 %) with abrupt drift; degraded telemetry (50 % of trips below the quality
  threshold) with abrupt drift. 300 trips per driver.
* **Methods.** Oracle (upper bound), fastest route, static attribute personalisation
  (stated preferences, fixed weights, no learning, no cognitive layer), CogNav and 5 ablations.
* **Pairing.** Every method faces the same drivers, trips, stress episodes and telemetry:
  independent, identically-seeded random streams.
* **Seeds.** Hyper-parameters (learning rate, gate mode, validation step, drift boost, α/β/γ)
  were chosen on **tuning seeds 100–114**. All reported results use **evaluation seeds 0–49**.
  Disclose this: after a first evaluation pass, two design corrections were made. (i) Layer
  204 uses a workload index (turns + high-speed merging) and is masked when inactive.
  (ii) Under stress, the acceptance term uses stress-state statistics. Both came from
  analysing failure cases (stressed drivers being sent to highways; the demo scenario), not
  from searching for better metric values. The main-table numbers are from the final code.
* **Metrics.** Regret = max_r U(r) − U(top-1) in true utility, also split into calm/stressed
  trips and the 50 trips after drift; top-1 acceptance; fraction of trips with a model
  update; stress-detection precision/recall; latency.
* **Statistics.** Per-driver means; 95 % CI = 1.96·SD/√50; two-sided paired sign-flip
  permutation test (20,000 permutations) against CogNav.

## 4. Limitations you must state (reviewers will ask)

1. **Synthetic evaluation.** The simulator encodes the specification's hypotheses: stressed
   drivers prefer low-workload routes, and preferences drift. The results show the mechanisms
   *exploit* these effects if they exist. They do not show that the effects exist in real drivers.
2. **Cognitive inference is a proxy.** Reroutes, off-route fixes and harsh events are
   correlates of stress, not measurements. Validation needs ground truth, e.g. physiological
   sensors or self-reports in a study, used only for labelling.
3. **Stress-guard trade-off.** In simulation the guard costs a little accuracy, because the
   cognitive layer already absorbs most stress-driven behaviour. Its benefit is the
   guarantee, not accuracy. Report it this way.
4. **Map.** A synthetic grid, not a real road network. `map_data` accepts any networkx graph
   with the same edge attributes, e.g. converted from OpenStreetMap.
5. **No user study** of explanation usefulness or trust. Only faithfulness (exact additivity)
   is shown.

## 5. Recommended next steps to strengthen the paper

* **Real road network.** Run the same experiments on an OpenStreetMap extract of your
  campus/city region converted to the edge schema in `map_data.py`.
* **Real trajectories.** Public GPS trajectory datasets (e.g. Microsoft GeoLife, T-Drive)
  can test the drift-learning component: infer the chosen route by map matching and treat
  the alternatives as unchosen. They contain no stress labels.
* **Small field pilot.** Even 10–20 drivers over 2–4 weeks with an app prototype gives real
  acceptance and drift data, plus a questionnaire on the explanations. Get ethics approval
  before collecting location data. The app is in `mobile/` and its protocol is in
  `mobile/README.md`. Report, from `experiments/analyze_pilot.py`:
  * **Top-1 match:** CogNav's first choice against the driven route, compared with the
    fastest and shortest candidates (McNemar test), with 95% Wilson intervals.
  * **Stress detector:** precision, recall and F1 against self-reported stress. This is
    the first real validation of layer 204.
  * **Labels:** agreement of the automatic adherence labels with self-report.
  * **Learning:** adherence across trips.
  * **Explanations:** helpfulness ratings.

  Keep it honest: with ~10 drivers the intervals are wide, and travel times from
  OpenRouteService are free-flow, with no live traffic.
* **Sensitivity analysis.** Sweep the stress prevalence, detector thresholds, trust bonus
  and noise using the `Config` and `SimDriver` parameters.

## 6. Practical notes

* Figures are vector PDFs sized for one IEEE column (3.5 in); `fig_weights` spans two columns.
  Colours are colour-vision-deficiency safe and also differ in line style or hatching, so
  they print in greyscale.
* `results/table_main.tex` and `table_ablation.tex` need `\usepackage{booktabs}`.
* **Patent and disclosure.** A paper, preprint, public repository or conference talk is a
  public disclosure. Make sure the patent application was filed before anything is made
  public, and check your institution's IP policy on publishing the code.
