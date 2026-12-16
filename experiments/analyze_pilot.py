"""Analyse real-world pilot exports from the CogNav Pilot Android app.

    python experiments/analyze_pilot.py path/to/exports/*.json [--out results/pilot]

Each participant exports one JSON file (Settings -> Export data). This script
pools them and reports:

  1. Top-1 match: how often the route actually driven was the app's top
     recommendation, compared with the offline baselines "fastest candidate"
     and "shortest candidate" on the same episodes (paired, McNemar exact test).
  2. Stress detector vs self-report: precision/recall/F1 of the detector
     (any elevated episode in a trip) against self-reported stress >= 4
     (and >= 3), plus Spearman correlation of peak stress score vs report.
  3. Outcome labels vs self-report: agreement of the automatic adherence label
     (303) with "Did you follow the recommended route?".
  4. Learning over time: full-adherence rate by trip index.
  5. Explanation ratings (1-5), overall and for stress vs non-stress trips.
  6. On-device latency.

Small pilots have wide confidence intervals: report n and the intervals.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

FOLLOW_MAP = {"yes": "full_adherence", "partly": "partial_deviation", "no": "complete_abandonment"}


def load(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    trips, eps = [], []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if data.get("format") != "cognav-pilot-export":
            raise SystemExit(f"{p}: not a CogNav Pilot export")
        pid = data["participantId"]
        ordered = sorted(data["trips"], key=lambda t: t["startedAt"])
        for k, t in enumerate(ordered):
            s = t.get("survey") or {}
            peak = max((e["cognitive"]["stress"] for e in t["episodes"]), default=0.0)
            first = t["episodes"][0] if t["episodes"] else None
            trips.append({
                "participant": pid, "trip": t["tripId"], "k": k, "startedAt": t["startedAt"],
                "drivenKm": t["drivenKm"], "durationMin": t["durationMin"], "arrived": t["arrived"],
                "episodes": len(t["episodes"]), "autoReroutes": t["counts"]["autoReroutes"],
                "manualReroutes": t["counts"]["manualReroutes"], "harsh": t["counts"]["harshBrake"] + t["counts"]["harshAccel"],
                "detected": any(e["cognitive"]["elevated"] for e in t["episodes"]), "peakStress": peak,
                "selfStress": s.get("stress"), "followed": s.get("followed"),
                "explHelpful": s.get("explanationHelpful"),
                "firstOutcome": first["label"]["outcome"] if first and not first["label"]["skipped"] else None,
            })
            for e in t["episodes"]:
                if e["label"]["skipped"] or e["label"]["chosen"] is None:
                    chosen = None
                else:
                    chosen = e["label"]["chosen"]
                cands = e["candidates"]
                fastest = min(cands, key=lambda c: c["timeMin"])["id"]
                shortest = min(cands, key=lambda c: c["distanceKm"])["id"]
                eps.append({
                    "participant": pid, "trip": t["tripId"], "k": k, "episode": e["index"], "reason": e["reason"],
                    "nCand": len(cands), "elevated": e["cognitive"]["elevated"], "latencyMs": e["latencyMs"],
                    "top": e["top"], "chosen": chosen, "outcome": e["label"]["outcome"], "skipped": e["label"]["skipped"],
                    "fastest": fastest, "shortest": shortest,
                    "recalibrated": (e["decision"] or {}).get("recalibrated"),
                })
    return pd.DataFrame(trips), pd.DataFrame(eps)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def prf(pred: pd.Series, truth: pd.Series) -> dict:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec and not math.isnan(prec + rec) else float("nan")
    return {"n": int(len(pred)), "positives": int(truth.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1}


def analyse(trips: pd.DataFrame, eps: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    trips.to_csv(out / "pilot_trips.csv", index=False)
    eps.to_csv(out / "pilot_episodes.csv", index=False)
    rep: dict = {"participants": int(trips.participant.nunique()), "trips": int(len(trips)),
                 "trips_with_survey": int(trips.selfStress.notna().sum()), "episodes": int(len(eps)),
                 "driven_km": float(trips.drivenKm.sum())}

    # 1. top-1 match vs offline baselines, on episodes with a matched driven route and >= 2 candidates
    m = eps[eps.chosen.notna() & (eps.nCand >= 2)].copy()
    m["chosen"] = m.chosen.astype(int)
    top1 = {}
    for name in ("top", "fastest", "shortest"):
        hit = (m[name] == m.chosen)
        lo, hi = wilson(int(hit.sum()), len(m))
        top1[name] = {"rate": float(hit.mean()) if len(m) else float("nan"), "ci95": [lo, hi]}
    for base in ("fastest", "shortest"):
        a = m.top == m.chosen
        b_ = m[base] == m.chosen
        top1[f"mcnemar_p_vs_{base}"] = mcnemar_exact(int((a & ~b_).sum()), int((~a & b_).sum()))
    top1["n_episodes"] = int(len(m))
    rep["top1_match"] = top1

    # 2. stress detector vs self-report
    sv = trips[trips.selfStress.notna()]
    rep["stress_detection"] = {
        f"self>={thr}": prf(sv.detected.astype(bool), sv.selfStress >= thr) for thr in (4, 3)}
    rep["stress_detection"]["spearman_peak_vs_self"] = spearman(sv.peakStress.to_numpy(), sv.selfStress.to_numpy())

    # 3. automatic adherence label vs self-report
    lab = trips[trips.followed.notna() & trips.firstOutcome.notna()]
    if len(lab):
        truth = lab.followed.map(FOLLOW_MAP)
        agree = (truth == lab.firstOutcome)
        rep["label_agreement"] = {"n": int(len(lab)), "exact": float(agree.mean()),
                                  "followed_vs_not": float(((truth == "full_adherence") == (lab.firstOutcome == "full_adherence")).mean()),
                                  "confusion_self_report_to_label": {r: {c: int(v) for c, v in row.items() if v}
                                                                    for r, row in pd.crosstab(truth, lab.firstOutcome).iterrows()}}

    # 4. adherence over trip index
    first_eps = eps[(eps.episode == 0) & eps.skipped.isna()]
    if len(first_eps):
        first_eps = first_eps.assign(block=(first_eps.k // 5) * 5)
        curve = first_eps.groupby("block").outcome.apply(lambda s: float((s == "full_adherence").mean()))
        rep["adherence_by_trip_block"] = {f"trips {b}-{b + 4}": v for b, v in curve.items()}

    # 5. explanation ratings
    ex = trips[trips.explHelpful.notna()]
    if len(ex):
        rep["explanation_helpful"] = {"n": int(len(ex)), "mean": float(ex.explHelpful.mean()),
                                      "share_4_or_5": float((ex.explHelpful >= 4).mean()),
                                      "mean_stress_trips": float(ex[ex.detected].explHelpful.mean()) if ex.detected.any() else None,
                                      "mean_calm_trips": float(ex[~ex.detected].explHelpful.mean()) if (~ex.detected).any() else None}

    # 6. latency
    if len(eps):
        rep["latency_ms"] = {"median": float(eps.latencyMs.median()), "p95": float(eps.latencyMs.quantile(0.95))}

    (out / "pilot_report.json").write_text(json.dumps(rep, indent=2, default=lambda o: None if isinstance(o, float) and math.isnan(o) else o))
    _plots(first_eps if len(eps) else eps, top1, out)
    return rep


def _plots(first_eps: pd.DataFrame, top1: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    names = ["top", "fastest", "shortest"]
    labels = ["CogNav top-1", "Fastest", "Shortest"]
    rates = [top1[n]["rate"] for n in names]
    err = np.array([[r - top1[n]["ci95"][0], top1[n]["ci95"][1] - r] for n, r in zip(names, rates)]).T
    ax[0].bar(labels, rates, yerr=err, capsize=4, color=["#1B5FD1", "#8A96A3", "#B9C2CC"])
    ax[0].set_ylabel("Match with driven route")
    ax[0].set_ylim(0, 1)
    ax[0].set_title(f"(a) Top-1 match, n={top1['n_episodes']}", fontsize=9)
    if len(first_eps) and "block" in first_eps:
        g = first_eps.groupby("block").outcome.apply(lambda s: (s == "full_adherence").mean())
        ax[1].plot(g.index + 2, g.values, marker="o", color="#1B5FD1")
    ax[1].set_xlabel("Trip number")
    ax[1].set_ylabel("Full adherence")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("(b) Adherence over time", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_pilot.pdf")
    fig.savefig(out / "fig_pilot.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/pilot"))
    a = ap.parse_args()
    trips, eps = load(a.exports)
    if trips.empty:
        raise SystemExit("No trips in the exports.")
    rep = analyse(trips, eps, a.out)
    print(json.dumps(rep, indent=2, default=lambda o: None if isinstance(o, float) and math.isnan(o) else o))
    print(f"\nwrote {a.out}/pilot_report.json, pilot_trips.csv, pilot_episodes.csv, fig_pilot.pdf")


if __name__ == "__main__":
    main()
