"""Export a replay fixture so the TypeScript port (mobile/src/engine) can be
checked number-for-number against this reference implementation.

    python experiments/export_parity_fixture.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognav import CognitiveNavigator, Config  # noqa: E402
from cognav.config import LAYERS  # noqa: E402
from cognav.sim.driver import DriftSchedule, SimDriver  # noqa: E402
from cognav.sim.world import World  # noqa: E402

OUT = ROOT / "mobile" / "tests" / "fixtures" / "parity.json"


def route_json(r):
    return {"id": r.route_id, "timeMin": r.time_min, "distanceKm": r.distance_km, "frac": r.frac,
            "complexity": r.complexity, "turns": r.turns, "floodExposure": r.flood_exposure, "routeType": r.route_type}


def main(n_steps: int = 60):
    world = World()
    cases = []
    for seed, drift in ((11, DriftSchedule("abrupt", start=25)), (12, DriftSchedule())):
        rng = np.random.default_rng(seed)
        drv = SimDriver.random(rng, drift, p_stress=0.3)
        nav = CognitiveNavigator(drv.profile, Config())
        prof = drv.profile
        steps = []
        home, work = world.driver_anchors(rng)
        for trip in world.trips(rng, n_steps, home, work):
            routes = world.generator.generate(trip.origin, trip.dest, trip.ctx.hour)
            stressed = bool(rng.random() < 0.3)
            tele = drv.telemetry(trip.now, stressed)
            rec = nav.recommend_routes(routes, trip.ctx, tele, trip.now)
            driven, _ = drv.choose(routes, [s.route.route_id for s in rec.presented], trip.ctx, stressed, trip.index)
            dec = nav.feedback(rec, driven)
            by_id = {s.route.route_id: s for s in rec.ranked}
            steps.append({
                "routes": [route_json(r) for r in routes],
                "ctx": {"hour": trip.ctx.hour, "urgency": trip.ctx.urgency, "rain": trip.ctx.rain, "night": trip.ctx.night},
                "telemetry": [{"t": e.t, "kind": e.kind.value, "value": e.value} for e in tele],
                "now": trip.now,
                "certainty": [by_id[i].M for i in range(len(routes))],
                "expect": {
                    "elevated": rec.cognitive.elevated, "stress": rec.cognitive.stress,
                    "S": [float(x) for x in rec.fusion.S], "weights": [float(x) for x in rec.fusion.weights],
                    "A": [by_id[i].A for i in range(len(routes))], "C": [by_id[i].C for i in range(len(routes))],
                    "ranked": [s.route.route_id for s in rec.ranked],
                    "presented": [s.route.route_id for s in rec.presented],
                    "contributions": [[c.factor, c.value] for c in rec.explanation.contributions],
                    "baseline": rec.explanation.audit["baseline_route"],
                },
                "chosen": driven.route_id, "outcome": dec.outcome.value,
                "after": {"layerLogits": nav.model.layer_logits.tolist(), "styleLogits": nav.model.style_logits.tolist(),
                          "recalibrated": dec.recalibrated, "tripCount": nav.model.trip_count,
                          "nRecalibrations": nav.model.n_recalibrations},
            })
        cases.append({"profile": {"vehicle": prof.vehicle, "statedStyle": prof.stated_style, "speedPref": prof.speed_pref},
                      "steps": steps})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"layers": list(LAYERS), "cases": cases}))
    print(f"wrote {OUT} ({sum(len(c['steps']) for c in cases)} steps)")


if __name__ == "__main__":
    main()
