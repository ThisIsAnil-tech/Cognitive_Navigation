"""Publication figures (IEEE single-column width 3.5 in, vector PDF + PNG).

Colours follow a fixed, colour-vision-deficiency-validated categorical order and
every series also carries a distinct line style / marker, so figures stay
readable in greyscale print.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
# colour follows the entity, never its rank
STYLE = {
    "cognav": (SERIES[0], "-", "o"),
    "static_attr": (SERIES[1], "--", "s"),
    "fastest": (SERIES[3], ":", "^"),
    "ungated": (SERIES[6], "-.", "D"),
    "no_cognitive": (SERIES[2], "--", "v"),
    "no_stress_guard": (SERIES[4], "-.", "P"),
    "strict_guard": (SERIES[5], ":", "X"),
    "no_confidence": (SERIES[7], "--", "*"),
    "oracle": (INK2, (0, (1, 1)), ""),
}
LABELS = {
    "oracle": "Oracle", "fastest": "Fastest route", "static_attr": "Static attribute",
    "cognav": "CogNav (proposed)", "no_cognitive": "w/o cognitive layer", "no_stress_guard": "w/o stress guard",
    "strict_guard": "Strict guard", "ungated": "w/o drift gating", "no_confidence": "w/o A,M terms",
}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})
W1 = 3.5


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def fig_adaptation(df: pd.DataFrame, out: Path, scenario: str = "abrupt_drift", win: int = 15) -> None:
    pols = ["cognav", "ungated", "static_attr", "fastest", "oracle"]
    d = df[(df.scenario == scenario) & df.policy.isin(pols)]
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for p in pols:
        m = d[d.policy == p].groupby("trip").regret_nominal.mean()
        sm = m.rolling(win, center=True, min_periods=1).mean()
        c, ls, _ = STYLE[p]
        ax.plot(sm.index, sm.values, color=c, ls=ls, label=LABELS[p], lw=1.8 if p == "cognav" else 1.2)
    ax.set_xlabel("Trip index")
    ax.set_ylabel("Regret (true utility)")
    ax.set_xlim(0, d.trip.max())
    ax.set_ylim(bottom=0)
    start = 150 if scenario == "abrupt_drift" else 100
    ax.axvline(start, color=INK2, lw=0.8)
    ax.annotate("drift onset", (start, ax.get_ylim()[1]), xytext=(-3, -2), textcoords="offset points",
                ha="right", va="top", color=INK2, fontsize=6.5)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, out, f"fig_adaptation_{scenario}")


def fig_scenarios(summary: pd.DataFrame, out: Path) -> None:
    scen = ["stationary", "abrupt_drift", "gradual_drift", "high_stress", "degraded_telemetry"]
    names = ["Stationary", "Abrupt\ndrift", "Gradual\ndrift", "High\nstress", "Degraded\ntelemetry"]
    pols = ["fastest", "static_attr", "ungated", "no_cognitive", "cognav"]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    bw = 0.8 / len(pols)
    x = np.arange(len(scen))
    for k, p in enumerate(pols):
        s = summary[summary.policy == p].set_index("scenario").loc[scen]
        c, _, _ = STYLE[p]
        ax.bar(x + (k - (len(pols) - 1) / 2) * bw, s.regret, bw * 0.9, yerr=s.regret_ci, color=c,
               label=LABELS[p], error_kw=dict(lw=0.6, capsize=1, ecolor=INK2),
               hatch="////" if p == "cognav" else None, edgecolor="white", linewidth=0.4)
    o = summary[summary.policy == "oracle"].set_index("scenario").loc[scen]
    ax.set_xticks(x, names)
    ax.set_ylabel("Mean regret")
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=6)
    ax.set_ylim(0, summary[summary.policy.isin(pols)].regret.max() * 1.45)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "fig_scenarios")


def fig_stress(summary: pd.DataFrame, out: Path, scenario: str = "high_stress") -> None:
    pols = ["static_attr", "no_cognitive", "strict_guard", "no_stress_guard", "cognav"]
    s = summary[summary.scenario == scenario].set_index("policy").loc[pols]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    y = np.arange(len(pols))
    ax.barh(y + 0.2, s.regret_calm, 0.38, xerr=s.regret_calm_ci, color=SERIES[0], label="Calm trips",
            error_kw=dict(lw=0.6, capsize=1, ecolor=INK2))
    ax.barh(y - 0.2, s.regret_stressed, 0.38, xerr=s.regret_stressed_ci, color=SERIES[1], hatch="////",
            edgecolor="white", linewidth=0.4, label="Stressed trips", error_kw=dict(lw=0.6, capsize=1, ecolor=INK2))
    ax.set_yticks(y, [LABELS[p] for p in pols])
    ax.set_xlabel("Mean regret")
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.4, 1.0))
    ax.grid(axis="y", visible=False)
    _save(fig, out, "fig_stress")


def fig_weights(out: Path, driver_seed: int = 3) -> None:
    from cognav.sim.runner import SCENARIOS, run_episode
    from cognav.sim.world import World
    rows = pd.DataFrame(run_episode(World(), "cognav", SCENARIOS["abrupt_drift"], driver_seed, keep_trace=True))
    fig, axes = plt.subplots(1, 2, figsize=(W1 * 2, 2.0), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    for k, c in enumerate(("highway", "arterial", "local")):
        ax.plot(rows.trip, rows[f"style_{c}"], color=SERIES[k], label=f"learned {c}")
        ax.plot(rows.trip, rows[f"true_{c}"], color=SERIES[k], ls=":", lw=1.0)
    ax.axvline(150, color=INK2, lw=0.8)
    ax.set_title("(a) Style preference: learned (solid), true (dotted)", loc="left")
    ax.set_xlabel("Trip index"); ax.set_ylabel("Share")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax = axes[1]
    for k, (l, name) in enumerate((("static", "w1 static"), ("temporal", "w2 temporal"),
                                   ("environmental", "w3 environ."))):
        w = rows[f"w_{l}"] / rows[["w_static", "w_temporal", "w_environmental"]].sum(axis=1)
        ax.plot(rows.trip, w, color=SERIES[k + 3], ls=["-", "--", "-."][k], label=name)
    ax.axvline(150, color=INK2, lw=0.8)
    ax.set_title("(b) Layer weights w1-w3 (calm trips)", loc="left")
    ax.set_xlabel("Trip index")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    _save(fig, out, "fig_weights")


def fig_calibration(df: pd.DataFrame, out: Path) -> None:
    d = df[(df.policy == "cognav")]
    bins = np.quantile(d.conf_top, np.linspace(0, 1, 9))
    d = d.assign(b=np.digitize(d.conf_top, bins[1:-1]))
    g = d.groupby("b").agg(c=("conf_top", "mean"), acc=("full", "mean"), n=("full", "size"))
    fig, ax = plt.subplots(figsize=(W1 * 0.62, 1.9))
    se = 1.96 * np.sqrt(g.acc * (1 - g.acc) / g.n)
    ax.errorbar(g.c, g.acc, yerr=se, color=SERIES[0], marker="o", ms=4, lw=1.4, capsize=1.5)
    ax.set_xlabel("Confidence score C of top route")
    ax.set_ylabel("Observed acceptance")
    r = np.corrcoef(d.conf_top, d.full.astype(float))[0, 1]
    ax.set_title(f"Point-biserial r = {r:.2f}", loc="left")
    _save(fig, out, "fig_confidence")


def make_all(df: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    out = Path(out)
    for sc in ("abrupt_drift", "gradual_drift"):
        fig_adaptation(df, out, sc)
    fig_scenarios(summary, out)
    fig_stress(summary, out)
    fig_weights(out)
    fig_calibration(df, out)
    print(f"figures written to {out}")
