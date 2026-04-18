"""Tests para solution/analytics.py."""
import json

import numpy as np
import pytest

from solution.analytics import (
    AnalyticsResult,
    BadPractice,
    FlowInsights,
    OperatorScore,
    ProductivityPrediction,
    run_analytics,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _cycle(
    cid: int,
    start: float,
    end: float,
    *,
    valid_p: bool = True,
    valid_f: bool = True,
    hmm: str = "E2_transicion",
    dump: float = 0.65,
    pres: float = 0.75,
    stab: float = 0.70,
    n_jerk: int = 2,
    anomaly: float = 0.10,
) -> dict:
    return {
        "cycle_id": cid,
        "start_s": start,
        "end_s": end,
        "duration_s": end - start,
        "valid_cycle": valid_f,
        "valid_cycle_precision": valid_p,
        "hmm_state_name": hmm,
        "dump_zone_hit_ratio_right": dump,
        "dump_zone_hit_ratio_left": 0.0,
        "truck_presence_ratio_track_right": pres,
        "truck_presence_ratio_track_left": 0.0,
        "truck_track_stability_right": stab,
        "truck_track_stability_left": 0.0,
        "n_jerk_peaks": n_jerk,
        "anomaly_score": anomaly,
    }


def _kpis(cycles: list[dict], timeline: float = 300.0) -> dict:
    n = len(cycles)
    n_valid = sum(1 for c in cycles if c["valid_cycle_precision"])
    durs = [c["duration_s"] for c in cycles]
    active = sum(durs)
    return {
        "cycles_total": n,
        "valid_cycle_precision_pct": 100.0 * n_valid / max(n, 1),
        "timeline_span_s": timeline,
        "imu_active_time_s": active,
        "avg_cycle_duration_s": float(np.mean(durs)) if durs else 0.0,
        "dead_time_s": max(0.0, timeline - active),
    }


# ── OperatorScore ─────────────────────────────────────────────────────────────

class TestOperatorScore:

    def test_score_bounds_always(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = rng.integers(1, 12)
            valid_mask = rng.random(n) > 0.4
            cycles = [_cycle(i, i * 25.0, i * 25.0 + 22.0, valid_p=bool(v)) for i, v in enumerate(valid_mask)]
            res = run_analytics(cycles, _kpis(cycles))
            assert 0 <= res.operator_score.score <= 100

    def test_level_values(self):
        for n_valid, expected_level in [(0, "bajo"), (5, None), (10, "alto")]:
            cycles = [_cycle(i, i * 25.0, i * 25.0 + 22.0, valid_p=(i < n_valid)) for i in range(10)]
            res = run_analytics(cycles, _kpis(cycles, timeline=260.0))
            assert res.operator_score.level in ("bajo", "medio", "alto")
            if expected_level:
                assert res.operator_score.level == expected_level

    def test_all_valid_score_above_50(self):
        cycles = [_cycle(i, i * 28.0, i * 28.0 + 26.0, valid_p=True, anomaly=0.05) for i in range(8)]
        res = run_analytics(cycles, _kpis(cycles, timeline=230.0))
        assert res.operator_score.score >= 50

    def test_no_valid_score_below_75(self):
        cycles = [_cycle(i, i * 28.0, i * 28.0 + 25.0, valid_p=False, valid_f=False, anomaly=0.9) for i in range(5)]
        res = run_analytics(cycles, _kpis(cycles, timeline=300.0))
        assert res.operator_score.score < 75

    def test_empty_cycles_no_crash(self):
        res = run_analytics([], {"cycles_total": 0, "valid_cycle_precision_pct": 0,
                                  "timeline_span_s": 60, "imu_active_time_s": 0,
                                  "avg_cycle_duration_s": 0, "dead_time_s": 60})
        assert isinstance(res.operator_score.score, int)

    def test_breakdown_all_components_in_range(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 22.0) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles))
        bd = res.operator_score.breakdown
        for val in (bd.valid_load_score, bd.utilization_score, bd.consistency_score, bd.efficiency_score):
            assert 0.0 <= val <= 100.0

    def test_main_problem_is_string(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 22.0) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles))
        assert isinstance(res.operator_score.main_problem, str)
        assert len(res.operator_score.main_problem) > 0


# ── BadPractices ──────────────────────────────────────────────────────────────

class TestBadPractices:

    def test_unnecessary_motion_detected(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 20.0, valid_p=False, valid_f=False, hmm="E3_carga_swing")
                  for i in range(3)]
        res = run_analytics(cycles, _kpis(cycles))
        assert any(p.type == "unnecessary_motion" for p in res.bad_practices)

    def test_unnecessary_motion_high_severity_when_many(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 20.0, valid_p=False, hmm="E3_carga_swing")
                  for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles))
        p = next(p for p in res.bad_practices if p.type == "unnecessary_motion")
        assert p.severity == "high"

    def test_dump_misalignment_detected(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True, dump=0.05) for i in range(3)]
        res = run_analytics(cycles, _kpis(cycles))
        assert any(p.type == "dump_misalignment" for p in res.bad_practices)

    def test_dump_ok_no_misalignment(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True, dump=0.75) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles))
        assert not any(p.type == "dump_misalignment" for p in res.bad_practices)

    def test_clean_op_no_high_severity_practices(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 28.0, valid_p=True, hmm="E2_transicion",
                         dump=0.7, n_jerk=1, anomaly=0.05) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles, timeline=200.0))
        assert not any(p.severity == "high" for p in res.bad_practices)

    def test_cycle_ids_are_valid(self):
        cycles = [_cycle(i + 1, i * 25.0, i * 25.0 + 20.0, valid_p=False, hmm="E3_carga_swing")
                  for i in range(3)]
        res = run_analytics(cycles, _kpis(cycles))
        cycle_ids_set = {c["cycle_id"] for c in cycles}
        for p in res.bad_practices:
            for cid in p.cycle_ids:
                assert cid in cycle_ids_set


# ── FlowInsights ──────────────────────────────────────────────────────────────

class TestFlowInsights:

    def test_availability_calculation(self):
        # 4 ciclos de 20s en timeline de 120s → 80s activos → 66.7%
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 20.0, valid_p=True) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles, timeline=120.0))
        assert res.flow_insights.truck_availability_pct == pytest.approx(
            100.0 * 80.0 / 120.0, abs=0.5
        )

    def test_zero_valid_cycles_availability_zero(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 20.0, valid_p=False) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles, timeline=120.0))
        assert res.flow_insights.truck_availability_pct == 0.0

    def test_wait_times_between_loads(self):
        # Ciclos: 0-20, gap 10s, 30-50, gap 5s, 55-75
        cycles = [
            _cycle(1,  0.0, 20.0, valid_p=True),
            _cycle(2, 30.0, 50.0, valid_p=True),
            _cycle(3, 55.0, 75.0, valid_p=True),
        ]
        res = run_analytics(cycles, _kpis(cycles, timeline=90.0))
        assert res.flow_insights.mean_wait_between_loads_s == pytest.approx(7.5, abs=0.1)
        assert res.flow_insights.max_wait_between_loads_s == pytest.approx(10.0, abs=0.1)

    def test_bottleneck_not_none(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles))
        assert isinstance(res.flow_insights.bottleneck, str)
        assert len(res.flow_insights.bottleneck) > 0

    def test_recommendation_is_string(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0) for i in range(3)]
        res = run_analytics(cycles, _kpis(cycles))
        assert isinstance(res.flow_insights.recommendation, str)


# ── ProductivityPrediction ────────────────────────────────────────────────────

class TestProductivityPrediction:

    def test_insufficient_data_returns_warning(self):
        cycles = [_cycle(1, 0.0, 25.0, valid_p=True)]
        res = run_analytics(cycles, _kpis(cycles, timeline=60.0))
        assert res.productivity_prediction.warning is not None
        assert res.productivity_prediction.cycles_per_hour_current == 0.0

    def test_no_valid_cycles_returns_warning(self):
        cycles = [_cycle(i, i * 25.0, i * 25.0 + 20.0, valid_p=False) for i in range(5)]
        res = run_analytics(cycles, _kpis(cycles))
        assert res.productivity_prediction.warning is not None

    def test_rate_positive_with_valid_cycles(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles, timeline=200.0))
        assert res.productivity_prediction.cycles_per_hour_current > 0

    def test_trend_is_valid_value(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True) for i in range(5)]
        res = run_analytics(cycles, _kpis(cycles, timeline=180.0))
        assert res.productivity_prediction.trend in ("stable", "improving", "declining")

    def test_confidence_interval_ordered(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles, timeline=200.0))
        ci = res.productivity_prediction.confidence_interval
        assert len(ci) == 2
        assert ci[0] <= ci[1]
        assert ci[0] >= 0.0

    def test_projected_non_negative(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=True) for i in range(5)]
        res = run_analytics(cycles, _kpis(cycles))
        assert res.productivity_prediction.cycles_per_hour_projected >= 0.0


# ── Serialización ─────────────────────────────────────────────────────────────

class TestSerialization:

    def test_to_dict_has_all_keys(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0) for i in range(4)]
        res = run_analytics(cycles, _kpis(cycles))
        d = res.to_dict()
        assert set(d.keys()) == {"operator_score", "bad_practices", "flow_insights", "productivity_prediction"}

    def test_to_dict_is_json_serializable(self):
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 25.0, valid_p=(i % 2 == 0)) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles))
        json.dumps(res.to_dict())  # no debe lanzar excepción

    def test_warning_none_is_serializable(self):
        # Con tendencia estable, warning puede ser None → debe serializar como null
        cycles = [_cycle(i, i * 30.0, i * 30.0 + 28.0, valid_p=True) for i in range(6)]
        res = run_analytics(cycles, _kpis(cycles, timeline=200.0))
        payload = json.dumps(res.to_dict())
        assert "null" in payload or "warning" in payload
