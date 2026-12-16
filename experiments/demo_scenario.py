"""The specification's "Illustrative Operation", end to end.

A driver with an established highway preference registers three rapid
reroutes within five minutes during an evening commute. Layer 204 classifies
the driver as stress-elevated, the Dynamic Weighting Logic raises w4, an
alternate lower-workload route is surfaced with its confidence score, the
driver accepts it, and the drift engine withholds any change to the long-term
highway preference (Claim 2). Also renders the map and contribution figures.

    python experiments/demo_scenario.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognav import (CognitiveNavigator, EventType, TelemetryEvent, TripContext,  # noqa: E402
                    UserProfile, build_city, CandidateRouteGenerator)
from cognav.config import LAYERS  # noqa: E402

OUT = ROOT / "results"


def stressed_telemetry(now: float):
    ev = [TelemetryEvent(now - 240, EventType.MANUAL_REROUTE), TelemetryEvent(now - 150, EventType.AUTO_REROUTE),
          TelemetryEvent(now - 60, EventType.MANUAL_REROUTE), TelemetryEvent(now - 100, EventType.HARSH_BRAKE)]
    ev += [TelemetryEvent(now - 600 + 15 * k, EventType.ON_ROUTE_FIX, 5.0) for k in range(40)]
    return ev


def calm_telemetry(now: float):
    return [TelemetryEvent(now - 600 + 15 * k, EventType.ON_ROUTE_FIX, 5.0) for k in range(40)]


def show(rec, title):
    print(f"\n=== {title} ===")
    print(f"cognitive state: {'ELEVATED' if rec.cognitive.elevated else 'nominal'} "
          f"(stress={rec.cognitive.stress:.2f}) {rec.cognitive.triggers}")
    print("weights: " + ", ".join(f"{l}={w:.2f}" for l, w in zip(LAYERS, rec.fusion.weights)))
    for s in rec.presented:
        r = s.route
        print(f"  #{s.rank + 1} route {r.route_id} [{r.route_type:<8}] {r.time_min:5.1f} min "
              f"hwy={r.frac['highway']:.2f} cplx={r.complexity:.2f}  C={s.C:.3f} (S={s.S:.3f} A={s.A:.2f} M={s.M:.2f})")
    print("justification:", rec.explanation.short)


def main():
    g = build_city(seed=7)
    nav = CognitiveNavigator(UserProfile(vehicle="car", stated_style={"highway": 0.7, "arterial": 0.2, "local": 0.1},
                                         speed_pref=0.7), generator=CandidateRouteGenerator(g))
    origin, dest = (2, 1), (9, 10)
    ctx = TripContext(hour=18.0, urgency=0.4)
    now = 5 * 86400 + 18 * 3600

    # build up a short history: the driver takes the highway route on calm evenings
    for day in range(12):
        t = day * 86400 + 18 * 3600
        rec = nav.recommend(origin, dest, ctx, calm_telemetry(t), t)
        hwy = max(rec.routes, key=lambda r: r.frac["highway"])
        nav.feedback(rec, hwy)
    style_before = nav.model.style.copy()
    logits_before = nav.model.layer_logits.copy()

    rec_calm = nav.recommend(origin, dest, ctx, calm_telemetry(now), now)
    show(rec_calm, "Calm evening commute")

    rec = nav.recommend(origin, dest, ctx, stressed_telemetry(now), now)
    show(rec, "Evening commute with 3 reroutes in 5 minutes")
    alt = rec.top.route
    dec = nav.feedback(rec, alt)
    print(f"\nfeedback: {dec.outcome.value}; {dec.reason}")
    print("highway preference before/after:", f"{style_before[0]:.3f} -> {nav.model.style[0]:.3f}")
    print("long-term layer ratios unchanged:",
          np.allclose(np.exp(logits_before[:3]) / np.exp(logits_before[:3]).sum(),
                      np.exp(nav.model.layer_logits[:3]) / np.exp(nav.model.layer_logits[:3]).sum()))
    print("\ndetailed (audit) view:\n" + rec.explanation.detailed)
    print("\nglance view:\n" + rec.explanation.bars())

    OUT.mkdir(exist_ok=True)
    try:
        figures(g, rec_calm, rec)
    except ImportError:
        pass


def figures(g, rec_calm, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))
    from plots import INK2, SERIES, _save

    pos = {n: (d["pos"][0] / 1000, d["pos"][1] / 1000) for n, d in g.nodes(data=True)}
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    width = {"highway": 2.2, "arterial": 1.2, "local": 0.4}
    shade = {"highway": "#9c9c9c", "arterial": "#b8b8b8", "local": "#dcdcdc"}
    for u, v, d in g.edges(data=True):
        ax.plot(*zip(pos[u], pos[v]), color=shade[d["road_class"]], lw=width[d["road_class"]], zorder=1)
        if d["flood_prone"]:
            ax.plot(*zip(pos[u], pos[v]), color="#7fb3ea", lw=width[d["road_class"]] + 1.5, zorder=0)
    for k, (r, lab, ls) in enumerate(((rec_calm.top.route, "Calm: top route", "-"),
                                      (rec.top.route, "Stressed: top route", "--"))):
        xs, ys = zip(*[pos[n] for n in r.nodes])
        off = 0.04 * (1 if k else -1)
        ax.plot(np.array(xs) + off, np.array(ys) + off, color=SERIES[k], lw=2.2, ls=ls, zorder=3,
                label=f"{lab} ({r.route_type}, {r.time_min:.0f} min)")
    o, d = rec.routes[0].nodes[0], rec.routes[0].nodes[-1]
    ax.scatter(*pos[o], s=40, color="#191919", zorder=4, marker="o")
    ax.scatter(*pos[d], s=50, color="#191919", zorder=4, marker="s")
    ax.annotate("origin", pos[o], xytext=(4, -9), textcoords="offset points", fontsize=7)
    ax.annotate("destination", pos[d], xytext=(-20, 6), textcoords="offset points", fontsize=7)
    ax.set_aspect("equal"); ax.set_xlabel("km"); ax.set_ylabel("km"); ax.grid(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=6.5)
    _save(fig, OUT, "fig_demo_map")

    c = [x for x in rec.explanation.contributions if abs(x.value) > 1e-4][:7][::-1]
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.barh(range(len(c)), [x.value for x in c], color=[SERIES[0] if x.value > 0 else SERIES[1] for x in c],
            hatch=None, height=0.6)
    ax.set_yticks(range(len(c)), [f"{x.factor} ({x.layer})" for x in c])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel(f"Contribution to C vs. best {rec.ranked[[x.route.route_id for x in rec.ranked].index(rec.explanation.audit['baseline_route'])].route.route_type} alternative")
    ax.grid(axis="y", visible=False)
    _save(fig, OUT, "fig_demo_contributions")


if __name__ == "__main__":
    main()
