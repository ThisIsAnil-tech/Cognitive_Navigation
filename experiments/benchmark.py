"""On-device cost and integrity benchmarks.

* per-request latency of each stage (candidate generation, 204 inference,
  fusion + confidence, explanation) and of a feedback/recalibration step
* size of the Local User Model (personalisation layer) on disk, encrypted
* explanation faithfulness: additivity error and a deletion test
* tamper detection of the encrypted model store
* federated cold-start prior (optional, opt-in mode)

    python experiments/benchmark.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cognav import CognitiveNavigator, Config, TripContext  # noqa: E402
from cognav.cognitive import CognitiveStateEstimator  # noqa: E402
from cognav.confidence import present, score  # noqa: E402
from cognav.context import encode  # noqa: E402
from cognav.explain import explain, feature_contributions  # noqa: E402
from cognav.federated import aggregate, client_update  # noqa: E402
from cognav.fusion import effective_logits, fuse  # noqa: E402
from cognav.secure_store import DeviceKeystore, IntegrityError, load_model, save_model  # noqa: E402
from cognav.sim.driver import DriftSchedule, SimDriver  # noqa: E402
from cognav.sim.runner import SCENARIOS, run_episode  # noqa: E402
from cognav.sim.world import World  # noqa: E402
from cognav.user_model import LocalUserModel  # noqa: E402


def pct(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95))}


def latency(world: World, n: int = 2000) -> dict:
    rng = np.random.default_rng(0)
    drv = SimDriver.random(rng, DriftSchedule())
    nav = CognitiveNavigator(drv.profile, Config(), generator=world.generator)
    est = CognitiveStateEstimator()
    stages = {k: [] for k in ("candidate_generation_uncached", "cognitive_204", "fusion_confidence_205_206",
                              "explanation_400", "feedback_300", "total_cached")}
    for i in range(n):
        o, d = world.od_pool[i % len(world.od_pool)]
        ctx = TripContext(hour=float(rng.uniform(0, 24)), urgency=float(rng.random()), rain=float(rng.random() < 0.3))
        now = i * 3600.0
        tele = drv.telemetry(now, bool(rng.random() < 0.2))
        if i < 60:
            world.generator._cache.clear()
            t = time.perf_counter(); routes = world.generator.generate(o, d, ctx.hour)
            stages["candidate_generation_uncached"].append((time.perf_counter() - t) * 1e3)
        routes = world.generator.generate(o, d, ctx.hour)
        t0 = time.perf_counter()
        cog = est.estimate(tele, now)
        t1 = time.perf_counter()
        feats = encode(routes, ctx, nav.model, cog)
        fr = fuse(feats, effective_logits(nav.model, cog, nav.cfg.fusion))
        ranked = score(routes, fr, nav.model, nav.cfg.confidence, nav.rng, bucket=ctx.bucket)
        shown = present(ranked, 3)
        t2 = time.perf_counter()
        explain(shown[0].route.route_id, ranked, fr, ctx, nav.model, cog, nav.cfg.confidence)
        t3 = time.perf_counter()
        stages["cognitive_204"].append((t1 - t0) * 1e3)
        stages["fusion_confidence_205_206"].append((t2 - t1) * 1e3)
        stages["explanation_400"].append((t3 - t2) * 1e3)
        stages["total_cached"].append((t3 - t0) * 1e3)
        rec = nav.recommend_routes(routes, ctx, tele, now)
        driven, _ = drv.choose(routes, [s.route.route_id for s in rec.presented], ctx, False, i)
        t4 = time.perf_counter(); nav.feedback(rec, driven)
        stages["feedback_300"].append((time.perf_counter() - t4) * 1e3)
    return {k: pct(v) for k, v in stages.items()}, nav


def storage(nav: CognitiveNavigator) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ks = DeviceKeystore(Path(tmp) / "device.key")
        path = Path(tmp) / "model.enc"
        tracemalloc.start()
        t = time.perf_counter(); save_model(nav.model, path, ks); t_save = (time.perf_counter() - t) * 1e3
        t = time.perf_counter(); m2 = load_model(path, ks); t_load = (time.perf_counter() - t) * 1e3
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        size = path.stat().st_size
        ok = np.allclose(m2.layer_logits, nav.model.layer_logits) and np.allclose(m2.style_logits, nav.model.style_logits)
        raw = bytearray(path.read_bytes()); raw[-5] ^= 0x01; path.write_bytes(bytes(raw))
        try:
            load_model(path, ks); tamper = False
        except IntegrityError:
            tamper = True
    return {"encrypted_model_bytes": size, "save_ms": t_save, "load_ms": t_load, "roundtrip_ok": bool(ok),
            "tamper_detected": tamper, "peak_python_alloc_kb_save_load": peak / 1024,
            "trainable_parameters": int(nav.model.layer_logits.size + nav.model.style_logits.size)}


def faithfulness(world: World, n: int = 500) -> dict:
    """Additivity error and deletion test of the Feature Contribution Vectors."""
    rng = np.random.default_rng(1)
    drv = SimDriver.random(rng, DriftSchedule())
    nav = CognitiveNavigator(drv.profile, Config())
    add_err, flips_top, flips_rand = [], 0, 0
    total = 0
    for i in range(n):
        o, d = world.od_pool[i % len(world.od_pool)]
        ctx = TripContext(hour=float(rng.uniform(0, 24)), urgency=float(rng.random()), rain=float(rng.random() < 0.4))
        tele = drv.telemetry(i * 3600.0, bool(rng.random() < 0.3))
        rec = nav.recommend_routes(world.generator.generate(o, d, ctx.hour), ctx, tele, i * 3600.0)
        by_id = {s.route.route_id: s for s in rec.ranked}
        top, runner = rec.ranked[0], rec.ranked[1]
        contribs = feature_contributions(top.route.route_id, rec.fusion, by_id, nav.cfg.confidence,
                                         runner.route.route_id)
        add_err.append(abs(sum(c.value for c in contribs) - (top.C - runner.C)))
        # deletion test: remove the top-attributed factor's advantage -> does the decision flip?
        margin = top.C - runner.C
        pos = [c.value for c in contribs if c.value > 0]
        if pos:
            total += 1
            flips_top += max(pos) > margin
            flips_rand += rng.choice(pos) > margin
    return {"max_additivity_error": float(np.max(add_err)),
            "deletion_flip_rate_top_factor": flips_top / max(total, 1),
            "deletion_flip_rate_random_positive_factor": flips_rand / max(total, 1), "n": total}


def federated_cold_start(world: World, n_clients: int = 30, n_new: int = 30, horizon: int = 40) -> dict:
    """Do opt-in, clipped+noised federated priors help brand-new users?"""
    sc = SCENARIOS["stationary"]
    cfg = Config()
    prior_l = np.array(cfg.fusion.prior_logits)
    ups = []
    rng = np.random.default_rng(5)
    for s in range(200, 200 + n_clients):
        r_driver = np.random.default_rng(np.random.SeedSequence([s, 1234]).spawn(5)[0])
        drv = SimDriver.random(r_driver, sc.drift, sc.p_stress)
        nav = CognitiveNavigator(drv.profile, cfg)
        prior_s = nav.model.style_logits.copy()
        _train(world, nav, drv, s, 150)
        u = client_update(nav.model, prior_l, prior_s, clip=1.0, noise_multiplier=0.5, rng=rng)
        ups.append(u)
    new_l, _ = aggregate(prior_l, np.zeros(3), ups)
    res = {}
    for label, pl in (("default_prior", prior_l), ("federated_prior", new_l)):
        c = Config(); c.fusion.prior_logits = tuple(float(x) for x in pl)
        regrets = []
        for s in range(300, 300 + n_new):
            rows = run_episode(world, "cognav", sc, s, config=c)
            regrets.append(np.mean([r["regret_nominal"] for r in rows[:horizon]]))
        res[label] = {"mean_regret_first_trips": float(np.mean(regrets)),
                      "ci95": float(1.96 * np.std(regrets, ddof=1) / np.sqrt(len(regrets)))}
    res["federated_prior_logits"] = [float(x) for x in new_l]
    res["note"] = "only clipped, noised logit deltas are shared; style deltas are not used for the prior"
    return res


def _train(world, nav, drv, seed, n):
    rng = np.random.default_rng(seed)
    home, work = world.driver_anchors(rng)
    for trip in world.trips(rng, n, home, work):
        routes = world.generator.generate(trip.origin, trip.dest, trip.ctx.hour)
        rec = nav.recommend_routes(routes, trip.ctx, drv.telemetry(trip.now, False), trip.now)
        driven, _ = drv.choose(routes, [s.route.route_id for s in rec.presented], trip.ctx, False, trip.index)
        nav.feedback(rec, driven)


def main():
    world = World()
    lat, nav = latency(world)
    res = {"latency_ms": lat, "storage": storage(nav), "explanation_faithfulness": faithfulness(world),
           "federated_cold_start": federated_cold_start(world)}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
