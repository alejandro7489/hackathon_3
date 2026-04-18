"""Tests para solution/alerts.py."""
import json

import pytest

from solution.alerts import Alert, generate_alerts


# ── Helpers ───────────────────────────────────────────────────────────────────

def _c(
    cid: int,
    start: float,
    end: float,
    *,
    valid_p: bool = True,
    valid_f: bool = True,
    hmm: str = "E2_transicion",
    pres: float = 0.70,
) -> dict:
    return {
        "cycle_id": cid,
        "start_s": start,
        "end_s": end,
        "duration_s": end - start,
        "valid_cycle": valid_f,
        "valid_cycle_precision": valid_p,
        "hmm_state_name": hmm,
        "truck_presence_ratio_track_right": pres,
        "truck_presence_ratio_track_left": 0.0,
    }


def _kpis(avg_dur: float = 25.0) -> dict:
    return {"avg_cycle_duration_s": avg_dur}


# ── Sin alertas ───────────────────────────────────────────────────────────────

class TestNoAlerts:

    def test_empty_cycles(self):
        assert generate_alerts([], {}) == []

    def test_consecutive_cycles_no_dead_time(self):
        cycles = [_c(1, 0.0, 25.0), _c(2, 26.0, 51.0), _c(3, 52.0, 77.0)]
        alerts = generate_alerts(cycles, _kpis())
        ids = [a.alert_id for a in alerts]
        assert "dead_time_high" not in ids
        assert "dead_time_critical" not in ids

    def test_all_valid_no_streak_alert(self):
        cycles = [_c(i, i * 25.0, i * 25.0 + 23.0, valid_p=True) for i in range(5)]
        alerts = generate_alerts(cycles, _kpis())
        assert not any(a.alert_id == "no_truck_streak" for a in alerts)

    def test_normal_duration_no_long_cycle_alert(self):
        cycles = [_c(1, 0.0, 30.0)]
        alerts = generate_alerts(cycles, _kpis(avg_dur=25.0))
        assert not any(a.alert_id == "cycle_too_long" for a in alerts)


# ── Dead time ─────────────────────────────────────────────────────────────────

class TestDeadTimeAlerts:

    def test_warning_at_40s_gap(self):
        cycles = [_c(1, 0.0, 10.0), _c(2, 50.0, 70.0)]  # gap = 40s
        alerts = generate_alerts(cycles, _kpis())
        assert any(a.alert_id == "dead_time_high" for a in alerts)

    def test_critical_at_70s_gap(self):
        cycles = [_c(1, 0.0, 10.0), _c(2, 80.0, 100.0)]  # gap = 70s
        alerts = generate_alerts(cycles, _kpis())
        assert any(a.alert_id == "dead_time_critical" for a in alerts)

    def test_critical_not_also_warning(self):
        # Un gap crítico no debe generar también warning para el mismo gap
        cycles = [_c(1, 0.0, 5.0), _c(2, 80.0, 100.0)]
        alerts = generate_alerts(cycles, _kpis())
        crit_ts = {a.timestamp_s for a in alerts if a.alert_id == "dead_time_critical"}
        warn_ts = {a.timestamp_s for a in alerts if a.alert_id == "dead_time_high"}
        # No debe haber warning y critical en el mismo timestamp
        assert len(crit_ts & warn_ts) == 0

    def test_gap_10s_no_alert(self):
        cycles = [_c(1, 0.0, 10.0), _c(2, 20.0, 35.0)]  # gap = 10s
        alerts = generate_alerts(cycles, _kpis())
        ids = [a.alert_id for a in alerts]
        assert "dead_time_high" not in ids

    def test_value_matches_gap(self):
        cycles = [_c(1, 0.0, 5.0), _c(2, 45.0, 65.0)]  # gap = 40s
        alerts = generate_alerts(cycles, _kpis())
        dead_alerts = [a for a in alerts if "dead_time" in a.alert_id]
        assert any(abs(a.value - 40.0) < 0.5 for a in dead_alerts)


# ── Racha sin camión ──────────────────────────────────────────────────────────

class TestNoTruckStreak:

    def test_streak_3_generates_alert(self):
        cycles = [_c(i, i * 20.0, i * 20.0 + 18.0, valid_p=False) for i in range(4)]
        alerts = generate_alerts(cycles, _kpis(), no_truck_streak=3)
        assert any(a.alert_id == "no_truck_streak" for a in alerts)

    def test_streak_reset_by_valid_cycle(self):
        # 2 sin validar, 1 válido, 2 sin validar → no llega a 3 seguidos
        cycles = [
            _c(1, 0.0,  20.0, valid_p=False),
            _c(2, 20.0, 40.0, valid_p=False),
            _c(3, 40.0, 60.0, valid_p=True),
            _c(4, 60.0, 80.0, valid_p=False),
            _c(5, 80.0, 100.0, valid_p=False),
        ]
        alerts = generate_alerts(cycles, _kpis(), no_truck_streak=3)
        assert not any(a.alert_id == "no_truck_streak" for a in alerts)

    def test_streak_value_is_count(self):
        cycles = [_c(i, i * 20.0, i * 20.0 + 18.0, valid_p=False) for i in range(5)]
        alerts = generate_alerts(cycles, _kpis(), no_truck_streak=3)
        streak_alerts = [a for a in alerts if a.alert_id == "no_truck_streak"]
        assert len(streak_alerts) >= 1
        assert streak_alerts[0].value >= 3.0


# ── Ciclos largos ─────────────────────────────────────────────────────────────

class TestLongCycleAlert:

    def test_cycle_at_2x_avg_generates_alert(self):
        avg = 20.0
        cycles = [_c(1, 0.0, avg * 2.5)]  # 2.5x → supera factor 2.0
        alerts = generate_alerts(cycles, {"avg_cycle_duration_s": avg})
        assert any(a.alert_id == "cycle_too_long" for a in alerts)

    def test_cycle_at_1p5x_no_alert(self):
        avg = 20.0
        cycles = [_c(1, 0.0, avg * 1.5)]  # 1.5x < factor 2.0
        alerts = generate_alerts(cycles, {"avg_cycle_duration_s": avg})
        assert not any(a.alert_id == "cycle_too_long" for a in alerts)

    def test_threshold_in_alert(self):
        avg = 20.0
        cycles = [_c(1, 0.0, 55.0)]
        alerts = generate_alerts(cycles, {"avg_cycle_duration_s": avg}, long_cycle_factor=2.0)
        long = [a for a in alerts if a.alert_id == "cycle_too_long"]
        assert any(abs(a.threshold - avg * 2.0) < 0.5 for a in long)


# ── Movimiento sin carga ──────────────────────────────────────────────────────

class TestMotionWithoutLoad:

    def test_two_e3_e4_no_valid_generates_alert(self):
        cycles = [
            _c(1, 0.0, 25.0, valid_p=False, hmm="E3_carga_swing"),
            _c(2, 30.0, 55.0, valid_p=False, hmm="E4_impulso"),
        ]
        alerts = generate_alerts(cycles, _kpis())
        assert any(a.alert_id == "motion_without_load" for a in alerts)

    def test_single_e4_no_alert(self):
        cycles = [_c(1, 0.0, 25.0, valid_p=False, hmm="E4_impulso")]
        alerts = generate_alerts(cycles, _kpis())
        assert not any(a.alert_id == "motion_without_load" for a in alerts)

    def test_e3_with_valid_no_alert(self):
        cycles = [
            _c(1, 0.0, 25.0, valid_p=True, hmm="E3_carga_swing"),
            _c(2, 30.0, 55.0, valid_p=True, hmm="E3_carga_swing"),
        ]
        alerts = generate_alerts(cycles, _kpis())
        assert not any(a.alert_id == "motion_without_load" for a in alerts)


# ── Presencia baja ────────────────────────────────────────────────────────────

class TestLowTruckPresence:

    def test_low_pres_valid_cycle_generates_alert(self):
        cycles = [
            _c(i, i * 25.0, i * 25.0 + 20.0, valid_p=False, valid_f=True, pres=0.05)
            for i in range(3)
        ]
        alerts = generate_alerts(cycles, _kpis(), low_pres_thresh=0.15)
        assert any(a.alert_id == "low_truck_presence" for a in alerts)

    def test_high_pres_no_alert(self):
        cycles = [_c(i, i * 25.0, i * 25.0 + 20.0, valid_f=True, pres=0.85) for i in range(3)]
        alerts = generate_alerts(cycles, _kpis())
        assert not any(a.alert_id == "low_truck_presence" for a in alerts)


# ── Propiedades de las alertas ────────────────────────────────────────────────

class TestAlertProperties:

    def test_sorted_by_timestamp_ascending(self):
        cycles = [
            _c(1, 0.0, 8.0),
            _c(2, 80.0, 100.0),   # gap crítico
            _c(3, 160.0, 180.0),  # otro gap crítico
            _c(4, 185.0, 205.0, valid_p=False, hmm="E3_carga_swing"),
            _c(5, 210.0, 230.0, valid_p=False, hmm="E4_impulso"),
        ]
        alerts = generate_alerts(cycles, _kpis(avg_dur=15.0))
        ts = [a.timestamp_s for a in alerts]
        assert ts == sorted(ts)

    def test_severity_values_valid(self):
        cycles = [_c(1, 0.0, 10.0), _c(2, 80.0, 100.0), _c(3, 150.0, 170.0)]
        alerts = generate_alerts(cycles, _kpis())
        for a in alerts:
            assert a.severity in ("info", "warning", "critical")

    def test_all_alerts_json_serializable(self):
        cycles = [
            _c(1, 0.0, 10.0),
            _c(2, 80.0, 100.0),
            _c(3, 105.0, 170.0),  # long cycle
            _c(4, 175.0, 195.0, valid_p=False, hmm="E3_carga_swing"),
            _c(5, 200.0, 220.0, valid_p=False, hmm="E4_impulso"),
        ]
        alerts = generate_alerts(cycles, _kpis(avg_dur=12.0))
        for a in alerts:
            json.dumps(a.to_dict())

    def test_threshold_matches_configured_value(self):
        cycles = [_c(1, 0.0, 5.0), _c(2, 50.0, 70.0)]  # gap = 45s
        alerts = generate_alerts(cycles, _kpis(), dead_warn_s=35.0)
        dead = [a for a in alerts if a.alert_id == "dead_time_high"]
        assert all(a.threshold == 35.0 for a in dead)

    def test_alert_id_is_string(self):
        cycles = [_c(1, 0.0, 5.0), _c(2, 80.0, 100.0)]
        alerts = generate_alerts(cycles, _kpis())
        for a in alerts:
            assert isinstance(a.alert_id, str)
            assert len(a.alert_id) > 0
