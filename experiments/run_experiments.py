"""Reproduce every table and figure of the paper.

    python experiments/run_experiments.py               # full run (50 drivers)
    python experiments/run_experiments.py --drivers 10  # quick run

Evaluation seeds (0..N-1) are disjoint from the tuning seeds (100..114) that
were used to choose the default hyper-parameters in cognav/config.py.
Outputs go to results/: summary CSVs, LaTeX tables and PDF/PNG figures.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognav.sim.runner import SCENARIOS, run_episode  # noqa: E402
from cognav.sim.world import World  # noqa: E402

POLICIES = ["oracle", "fastest", "static_attr", "cognav", "no_cognitive", "no_stress_guard",
            "strict_guard", "ungated", "no_confidence"]
LABELS = {
    "oracle": "Oracle (upper bound)", "fastest": "Fastest route", "static_attr": "Static attribute",
    "cognav": "CogNav (proposed)", "no_cognitive": "w/o cognitive layer", "no_stress_guard": "w/o stress guard",
    "strict_guard": "strict stress guard", "ungated": "w/o drift gating", "no_confidence": "w/o A,M terms",
}
_WORLD = None


def _job(args):
    global _WORLD
    if _WORLD is None:
        _WORLD = World()
    policy, scen, seed = args
    return run_episode(_WORLD, policy, SCENARIOS[scen], seed)


def paired_test(a: np.ndarray, b: np.ndarray, n_perm: int = 20000, seed: int = 0):
    """Two-sided paired sign-flip permutation test on per-driver means."""
    d = a - b
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    p = (np.abs((flips * d).mean(axis=1)) >= obs - 1e-12).mean()
    return float(d.mean()), float(max(p, 1.0 / n_perm))


def ci95(x: np.ndarray):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def summarise(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    df = df.copy()
    df["post_drift"] = df.trip >= 150
    per_driver = df.groupby(["scenario", "policy", "driver"]).agg(
        acceptance=("full", "mean"), topk=("hit_topk", "mean"), regret=("regret", "mean"),
        regret_nominal=("regret_nominal", "mean"), updates=("recalibrated", "mean"),
        latency=("latency_ms", "mean")).reset_index()
    post = df[df.trip.between(150, 199)].groupby(["scenario", "policy", "driver"]).regret_nominal.mean()
    per_driver = per_driver.join(post.rename("regret_adapt"), on=["scenario", "policy", "driver"])
    stress = df[df.stressed].groupby(["scenario", "policy", "driver"]).regret.mean()
    per_driver = per_driver.join(stress.rename("regret_stressed"), on=["scenario", "policy", "driver"])
    nominal = df[~df.stressed].groupby(["scenario", "policy", "driver"]).regret.mean()
    per_driver = per_driver.join(nominal.rename("regret_calm"), on=["scenario", "policy", "driver"])
    per_driver.to_csv(out / "per_driver.csv", index=False)

    rows = []
    for (sc, pol), g in per_driver.groupby(["scenario", "policy"]):
        r = {"scenario": sc, "policy": pol}
        for m in ("acceptance", "topk", "regret", "regret_nominal", "regret_adapt", "regret_stressed",
                  "regret_calm", "updates", "latency"):
            r[m], r[m + "_ci"] = ci95(g[m].dropna())
        ref = per_driver[(per_driver.scenario == sc) & (per_driver.policy == "cognav")].set_index("driver")
        if pol != "cognav":
            mine = g.set_index("driver").loc[ref.index]
            r["d_regret"], r["p_regret"] = paired_test(ref.regret.values, mine.regret.values)
            r["d_acc"], r["p_acc"] = paired_test(ref.acceptance.values, mine.acceptance.values)
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def latex_tables(summary: pd.DataFrame, out: Path) -> None:
    order = [p for p in POLICIES]
    scen = ["stationary", "abrupt_drift", "gradual_drift", "high_stress", "degraded_telemetry"]
    head = {"stationary": "Stationary", "abrupt_drift": "Abrupt drift", "gradual_drift": "Gradual drift",
            "high_stress": "High stress", "degraded_telemetry": "Degraded tel."}

    def cell(r, m, fmt="{:.3f}", pcol=None):
        s = fmt.format(r[m])
        if pcol and pcol in r and not pd.isna(r[pcol]) and r[pcol] < 0.05:
            s += "$^\\dagger$"
        return s

    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Mean per-trip regret in true driver utility (lower is better) and top-1 acceptance "
             "(higher is better), 50 simulated drivers $\\times$ 300 trips per scenario. "
             "$^\\dagger$: difference to CogNav significant at $p<0.05$ (paired permutation test).}",
             "\\label{tab:main}", "\\small",
             "\\begin{tabular}{l" + "cc" * len(scen) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{head[s]}}}" for s in scen) + " \\\\",
             "Method & " + " & ".join(["Regret & Acc."] * len(scen)) + " \\\\", "\\midrule"]
    for p in order:
        cells = []
        for s in scen:
            r = summary[(summary.scenario == s) & (summary.policy == p)].iloc[0]
            cells += [cell(r, "regret", pcol="p_regret"), cell(r, "acceptance", pcol="p_acc")]
        name = f"\\textbf{{{LABELS[p]}}}" if p == "cognav" else LABELS[p]
        lines.append(name + " & " + " & ".join(cells) + " \\\\")
        if p in ("oracle", "static_attr"):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (out / "table_main.tex").write_text("\n".join(lines))

    s2 = summary[summary.scenario == "abrupt_drift"].set_index("policy")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Abrupt-drift scenario: regret in the 50 trips after the drift point, regret on "
             "stressed and calm trips, and fraction of trips triggering a recalibration.}",
             "\\label{tab:ablation}", "\\small", "\\begin{tabular}{lcccc}", "\\toprule",
             "Method & Adapt. & Stressed & Calm & Updates \\\\", "\\midrule"]
    for p in order:
        r = s2.loc[p]
        lines.append(f"{LABELS[p]} & {r.regret_adapt:.3f} & {r.regret_stressed:.3f} & {r.regret_calm:.3f} & "
                     f"{r.updates:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / "table_ablation.tex").write_text("\n".join(lines))


def detection_metrics(df: pd.DataFrame, out: Path) -> dict:
    d = df[(df.policy == "cognav")]
    res = {}
    for sc, g in d.groupby("scenario"):
        tp = int((g.stressed & g.detected).sum()); fp = int((~g.stressed & g.detected).sum())
        fn = int((g.stressed & ~g.detected).sum()); tn = int((~g.stressed & ~g.detected).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        res[sc] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                   "false_positive_rate": fp / max(fp + tn, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    (out / "stress_detection.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drivers", type=int, default=50)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(p, s, d) for s in SCENARIOS for p in POLICIES for d in range(args.drivers)]
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = [r for ep in pool.imap_unordered(_job, jobs, chunksize=4) for r in ep]
    df = pd.DataFrame(rows)
    print(f"simulated {len(jobs)} episodes / {len(df)} trips in {time.time() - t0:.0f}s")
    df.to_csv(out / "trips.csv.gz", index=False, compression="gzip")

    summary = summarise(df, out)
    latex_tables(summary, out)
    det = detection_metrics(df, out)
    pd.set_option("display.width", 220)
    print(summary.pivot(index="policy", columns="scenario", values="regret").round(3))
    print(summary.pivot(index="policy", columns="scenario", values="acceptance").round(3))
    print(json.dumps({k: {m: round(v[m], 3) for m in ("precision", "recall", "false_positive_rate")}
                      for k, v in det.items()}, indent=1))

    from plots import make_all  # noqa: E402
    make_all(df, summary, out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
