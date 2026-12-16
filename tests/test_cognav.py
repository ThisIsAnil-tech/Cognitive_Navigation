import json
from pathlib import Path

import numpy as np
import pytest

from cognav import (CandidateRouteGenerator, CognitiveNavigator, Config, EventType, TelemetryEvent,
                    TelemetryStatus, TripContext, UserProfile, build_city)
from cognav.cognitive import CognitiveStateEstimator
from cognav.drift import Outcome, classify_outcome
from cognav.explain import feature_contributions
from cognav.federated import aggregate, client_update
from cognav.secure_store import DeviceKeystore, IntegrityError, load_model, save_model
from cognav.user_model import LocalUserModel, migrate


@pytest.fixture(scope="module")
def city():
    g = build_city(seed=7)
    return g, CandidateRouteGenerator(g)


def calm(now):
    return [TelemetryEvent(now - 600 + 15 * k, EventType.ON_ROUTE_FIX, 5.0) for k in range(40)]


def stressed(now):
    return calm(now) + [TelemetryEvent(now - t, EventType.MANUAL_REROUTE) for t in (250, 150, 40)]


def nav_for(gen, **kw):
    prof = UserProfile(vehicle="car", stated_style={"highway": 0.7, "arterial": 0.2, "local": 0.1})
    return CognitiveNavigator(prof, Config(), generator=gen, **kw)


# ---------------------------------------------------------------- 104 / 207
def test_candidates_are_diverse_and_valid(city):
    g, gen = city
    routes = gen.generate((2, 1), (9, 10), 18.0)
    assert 2 <= len(routes) <= 6
    for r in routes:
        assert r.nodes[0] == (2, 1) and r.nodes[-1] == (9, 10)
        assert abs(sum(r.frac.values()) - 1) < 1e-9
        assert 0 <= r.complexity <= 1
        assert all(g.has_edge(u, v) for u, v in zip(r.nodes, r.nodes[1:]))
    for i, a in enumerate(routes):
        for b in routes[i + 1:]:
            assert a.overlap(b) < 0.85


# --------------------------------------------------------------------- 204
def test_aggressive_rerouting_is_detected():
    est = CognitiveStateEstimator()
    assert est.estimate(stressed(1000.0), 1000.0).elevated
    assert not est.estimate(calm(1000.0), 1000.0).elevated


def test_reroutes_outside_window_do_not_count():
    est = CognitiveStateEstimator()
    ev = calm(5000.0) + [TelemetryEvent(5000.0 - t, EventType.MANUAL_REROUTE) for t in (900, 950, 1000)]
    assert not est.estimate(ev, 5000.0).elevated


def test_consecutive_offroute_fixes_are_detected():
    est = CognitiveStateEstimator()
    now = 1000.0
    ev = [TelemetryEvent(now - 300 + 15 * k, EventType.OFF_ROUTE_FIX, 120.0) for k in range(7)]
    st = est.estimate(ev, now)
    assert st.elevated and st.max_consecutive_offroute == 7


def test_degraded_telemetry_falls_back_to_neutral():
    st = CognitiveStateEstimator().estimate(stressed(1000.0), 1000.0, TelemetryStatus(quality=0.1))
    assert not st.elevated and st.degraded and st.stress == 0.0


def test_thresholds_are_configurable():
    cfg = Config().cognitive
    cfg.reroute_threshold, cfg.ewma_threshold = 10, 99.0
    assert not CognitiveStateEstimator(cfg).estimate(stressed(1000.0), 1000.0).elevated


# ------------------------------------------------------------------ 205/206
def test_weights_sum_to_one_and_layer_204_masked_when_calm(city):
    _, gen = city
    nav = nav_for(gen)
    rec = nav.recommend((2, 1), (9, 10), TripContext(hour=18), calm(1e5), 1e5)
    assert abs(rec.fusion.weights.sum() - 1) < 1e-9
    assert rec.fusion.weights[3] < 1e-9
    rec_s = nav.recommend((2, 1), (9, 10), TripContext(hour=18), stressed(1e5), 1e5)
    assert rec_s.fusion.weights[3] > 0.3


def test_ranking_by_confidence_and_at_least_one_alternative(city):
    _, gen = city
    rec = nav_for(gen).recommend((2, 1), (9, 10), TripContext(hour=9), calm(1e5), 1e5)
    cs = [s.C for s in rec.ranked]
    assert all(a >= b - Config().confidence.tie_tolerance for a, b in zip(cs, cs[1:]))
    assert len(rec.presented) >= 2
    for s in rec.ranked:
        assert 0 <= s.M <= 1 and 0 < s.A < 1


def test_stress_surfaces_lower_workload_route(city):
    _, gen = city
    nav = nav_for(gen)
    ctx = TripContext(hour=18)
    calm_top = nav.recommend((2, 1), (9, 10), ctx, calm(1e5), 1e5).top.route
    stress_top = nav.recommend((2, 1), (9, 10), ctx, stressed(1e5), 1e5).top.route
    workload = lambda r: 0.6 * r.complexity + 0.4 * r.frac["highway"]
    assert workload(stress_top) <= workload(calm_top)


# --------------------------------------------------------------------- 300
def test_outcome_classification(city):
    _, gen = city
    r = gen.generate((2, 1), (9, 10), 9.0)
    assert classify_outcome(r[0], r[0]) == Outcome.FULL
    assert classify_outcome(r[0], None) == Outcome.ABANDON
    other = max(r[1:], key=lambda x: -x.overlap(r[0]))
    assert classify_outcome(r[0], other) in (Outcome.PARTIAL, Outcome.ABANDON)


def _drive(nav, gen, pick, n, tele=calm, start=0):
    for i in range(start, start + n):
        now = i * 86400.0 + 18 * 3600
        rec = nav.recommend((2, 1), (9, 10), TripContext(hour=18), tele(now), now)
        nav.feedback(rec, pick(rec))


def test_behavior_drift_is_learned_without_explicit_feedback(city):
    _, gen = city
    nav = nav_for(gen)
    arterial = lambda rec: max(rec.routes, key=lambda r: r.frac["arterial"])
    before = nav.model.style[1]
    _drive(nav, gen, arterial, 40)
    assert nav.model.style[1] > before + 0.1
    assert nav.model.n_recalibrations > 0
    rec = nav.recommend((2, 1), (9, 10), TripContext(hour=18), calm(1e8), 1e8)
    assert rec.top.route.route_type == "arterial"


def test_claim2_stress_does_not_alter_long_term_preferences(city):
    _, gen = city
    for mode in ("partitioned", "strict"):
        cfg = Config(); cfg.drift.stress_guard = mode
        nav = CognitiveNavigator(UserProfile(stated_style={"highway": 0.7, "arterial": 0.2, "local": 0.1}),
                                 cfg, generator=gen)
        hwy = lambda rec: max(rec.routes, key=lambda r: r.frac["highway"])
        _drive(nav, gen, hwy, 15)
        style, th = nav.model.style.copy(), nav.model.layer_logits.copy()
        longterm = lambda m: json.dumps({k: v for k, v in m.acceptance.items() if "@stress" not in k}, sort_keys=True)
        acc = longterm(nav.model)
        local = lambda rec: max(rec.routes, key=lambda r: r.frac["local"])
        _drive(nav, gen, local, 15, tele=stressed, start=15)
        assert np.allclose(nav.model.style, style)
        w = lambda t: np.exp(t[:3]) / np.exp(t[:3]).sum()
        assert np.allclose(w(nav.model.layer_logits), w(th))
        assert longterm(nav.model) == acc
        assert nav.model.n_suppressed_stress > 0


def test_without_guard_stress_contaminates_preferences(city):
    _, gen = city
    cfg = Config(); cfg.drift.stress_guard = "off"
    nav = CognitiveNavigator(UserProfile(stated_style={"highway": 0.7, "arterial": 0.2, "local": 0.1}), cfg,
                             generator=gen)
    style = nav.model.style.copy()
    deviate = lambda rec: rec.ranked[-1].route          # driver ignores the suggestion
    _drive(nav, gen, deviate, 20, tele=stressed, start=15)
    assert not np.allclose(nav.model.style, style)


def test_cold_start_suppresses_recalibration(city):
    _, gen = city
    nav = nav_for(gen)
    local = lambda rec: max(rec.routes, key=lambda r: r.frac["local"])
    _drive(nav, gen, local, Config().drift.min_observations - 1)
    assert nav.model.n_recalibrations == 0


def test_rate_limit_bounds_recalibrations(city):
    _, gen = city
    cfg = Config(); cfg.drift.rate_limit_updates = 3; cfg.drift.rate_limit_window_s = 1e9
    nav = CognitiveNavigator(UserProfile(), cfg, generator=gen)
    local = lambda rec: max(rec.routes, key=lambda r: r.frac["local"])
    _drive(nav, gen, local, 40)
    assert nav.model.n_recalibrations <= 3


# --------------------------------------------------------------------- 400
def test_explanations_are_exactly_additive(city):
    _, gen = city
    nav = nav_for(gen)
    for tele in (calm, stressed):
        rec = nav.recommend((2, 1), (9, 10), TripContext(hour=18, rain=0.8), tele(1e5), 1e5)
        by_id = {s.route.route_id: s for s in rec.ranked}
        a, b = rec.ranked[0], rec.ranked[1]
        c = feature_contributions(a.route.route_id, rec.fusion, by_id, nav.cfg.confidence, b.route.route_id)
        assert abs(sum(x.value for x in c) - (a.C - b.C)) < 1e-9
        assert rec.explanation.short and rec.explanation.detailed and rec.explanation.bars()


def test_stress_explanation_mentions_preference_unchanged(city):
    _, gen = city
    rec = nav_for(gen).recommend((2, 1), (9, 10), TripContext(hour=18), stressed(1e5), 1e5)
    assert "stress" in rec.explanation.short and "remains unchanged" in rec.explanation.short


# --------------------------------------------------------------------- 307
def test_encrypted_store_roundtrip_and_tamper_detection(city, tmp_path):
    _, gen = city
    nav = nav_for(gen)
    _drive(nav, gen, lambda rec: rec.routes[0], 12)
    ks = DeviceKeystore(tmp_path / "device.key")
    p = tmp_path / "model.enc"
    save_model(nav.model, p, ks)
    assert b"layer_logits" not in p.read_bytes()            # encrypted at rest
    m = load_model(p, ks)
    assert np.allclose(m.layer_logits, nav.model.layer_logits)
    assert m.trip_count == nav.model.trip_count
    raw = bytearray(p.read_bytes()); raw[-1] ^= 1; p.write_bytes(bytes(raw))
    with pytest.raises(IntegrityError):
        load_model(p, ks)
    save_model(nav.model, p, ks)
    with pytest.raises(IntegrityError):
        load_model(p, DeviceKeystore(tmp_path / "other.key"))   # other device


def test_schema_migration_from_v1():
    v1 = {"version": 1, "profile": {"vehicle": "car", "stated_style": {"highway": 0.5, "arterial": 0.3, "local": 0.2},
                                    "speed_pref": 0.5},
          "weights": [0.4, 0.3, 0.2, 0.1], "acceptance": {"highway": [1, 2], "arterial": [0, 1], "local": [0, 0]},
          "routine": {}, "trip_count": 3}
    m = LocalUserModel.from_dict(migrate(v1))
    assert np.allclose(m.weights, [0.4, 0.3, 0.2, 0.1])
    assert m.version == 2


def test_rollback_restores_checkpoint():
    m = LocalUserModel.cold_start(UserProfile(), (0.6, 0.4, 0.2, 0.0))
    m.save_checkpoint()
    m.layer_logits += 1.7
    assert m.rollback() and np.allclose(m.layer_logits, [0.6, 0.4, 0.2, 0.0])


# --------------------------------------------------------------- privacy
def test_federated_update_is_opt_in_clipped_and_noised():
    m = LocalUserModel.cold_start(UserProfile(), (0.6, 0.4, 0.2, 0.0))
    m.layer_logits = m.layer_logits + 5.0
    assert client_update(m, (0.6, 0.4, 0.2, 0.0), m.style_logits, opted_in=False) is None
    u = client_update(m, (0.6, 0.4, 0.2, 0.0), m.style_logits, clip=1.0, noise_multiplier=0.0)
    assert np.linalg.norm(np.concatenate([u.layer_delta, u.style_delta])) <= 1.0 + 1e-9
    pl, _ = aggregate((0.6, 0.4, 0.2, 0.0), np.zeros(3), [u, None])
    assert pl.shape == (4,)


def test_core_makes_no_network_calls(city, monkeypatch):
    import socket
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    _, gen = city
    nav = nav_for(gen)
    _drive(nav, gen, lambda rec: rec.routes[-1], 15)


def test_pilot_analysis_on_minimal_export(tmp_path):
    """experiments/analyze_pilot.py accepts the app's export format."""
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import analyze_pilot as ap

    def ep(elevated, chosen, outcome):
        return {"index": 0, "reason": "start", "cognitive": {"elevated": elevated, "stress": 0.8 if elevated else 0.0},
                "latencyMs": 2, "candidates": [{"id": 0, "timeMin": 10, "distanceKm": 5}, {"id": 1, "timeMin": 12, "distanceKm": 4}],
                "top": 1, "label": {"chosen": chosen, "outcome": outcome, "skipped": None},
                "decision": {"recalibrated": False}}

    trips = [{"tripId": f"t{i}", "startedAt": f"2026-01-0{i + 1}T08:00:00Z", "drivenKm": 5, "durationMin": 12,
              "arrived": True, "counts": {"autoReroutes": 0, "manualReroutes": 0, "harshBrake": 0, "harshAccel": 0},
              "episodes": [ep(i % 2 == 0, 1 if i < 3 else 0, "full_adherence" if i < 3 else "complete_abandonment")],
              "survey": {"stress": 4 if i % 2 == 0 else 1, "followed": "yes" if i < 3 else "no", "explanationHelpful": 4}}
             for i in range(6)]
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"format": "cognav-pilot-export", "participantId": "P-1", "trips": trips}))
    t, e = ap.load([f])
    rep = ap.analyse(t, e, tmp_path / "out")
    assert rep["trips"] == 6
    assert rep["top1_match"]["top"]["rate"] == 0.5 and rep["top1_match"]["fastest"]["rate"] == 0.5
    assert rep["stress_detection"]["self>=4"]["f1"] == 1.0
    assert rep["label_agreement"]["exact"] == 1.0
    assert (tmp_path / "out" / "fig_pilot.pdf").exists()
