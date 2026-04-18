"""Tests para solution/imu_features.py."""
import numpy as np
import pytest

from solution.imu_features import CycleFeatures, extract_cycle_features, score_cycles


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_imu(n: int = 300, duration: float = 30.0, seed: int = 0):
    """Señal IMU sintética: seno + ruido, similar a movimiento de pala."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration, n)
    acc = np.column_stack([
        5.0 + 2.0 * np.sin(0.5 * t) + rng.standard_normal(n) * 0.5,
        rng.standard_normal(n) * 0.3,
        9.8 + rng.standard_normal(n) * 0.2,
    ])
    gyro = np.column_stack([rng.standard_normal(n) * 0.1 for _ in range(3)])
    return t, acc, gyro


# ── extract_cycle_features ────────────────────────────────────────────────────

class TestExtractCycleFeatures:

    def test_returns_cycle_features_instance(self):
        t, acc, gyro = _make_imu()
        result = extract_cycle_features(t, acc, gyro, 0.0, 30.0)
        assert isinstance(result, CycleFeatures)

    def test_duration_matches(self):
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 5.0, 20.0)
        assert f.duration_s == pytest.approx(15.0, abs=0.01)

    def test_all_values_in_valid_range(self):
        t, acc, gyro = _make_imu(n=500, duration=60.0)
        f = extract_cycle_features(t, acc, gyro, 5.0, 55.0)
        assert 0.0 <= f.imu_confidence <= 1.0
        assert 0.0 <= f.active_fraction <= 1.0
        assert f.acc_mean > 0.0
        assert f.acc_std >= 0.0
        assert f.acc_max >= f.acc_mean
        assert f.jerk_max >= 0.0
        assert f.n_jerk_peaks >= 0

    def test_empty_segment_returns_safe_defaults(self):
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 1000.0, 1030.0)
        assert f.imu_confidence == 0.0
        assert f.acc_mean == 0.0
        assert f.anomaly_score == 1.0  # worst-case por defecto

    def test_no_gyro_none(self):
        t, acc, _ = _make_imu()
        f = extract_cycle_features(t, acc, None, 0.0, 30.0)
        assert f.gyro_mean == 0.0
        assert f.gyro_max == 0.0
        assert f.acc_mean > 0.0  # acc sigue funcionando

    def test_no_gyro_wrong_length(self):
        t, acc, _ = _make_imu()
        gyro_bad = np.ones((10, 3))  # longitud distinta a acc
        f = extract_cycle_features(t, acc, gyro_bad, 0.0, 30.0)
        assert f.gyro_mean == 0.0

    def test_single_sample(self):
        t = np.array([5.0])
        acc = np.array([[1.0, 2.0, 9.8]])
        gyro = np.array([[0.0, 0.0, 0.1]])
        f = extract_cycle_features(t, acc, gyro, 0.0, 10.0)
        assert 0.0 <= f.imu_confidence <= 1.0

    def test_high_energy_cycle_has_higher_confidence(self):
        rng = np.random.default_rng(7)
        t = np.linspace(0, 30, 300)
        acc_low = np.column_stack([0.5 + rng.standard_normal(300) * 0.1, np.zeros(300), np.zeros(300)])
        acc_high = np.column_stack([20.0 + rng.standard_normal(300) * 0.5, np.zeros(300), np.zeros(300)])
        f_low = extract_cycle_features(t, acc_low, None, 0.0, 30.0)
        f_high = extract_cycle_features(t, acc_high, None, 0.0, 30.0)
        assert f_high.imu_confidence >= f_low.imu_confidence

    def test_to_dict_contains_all_fields(self):
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 0.0, 30.0)
        d = f.to_dict()
        expected = {
            "duration_s", "acc_mean", "acc_std", "acc_max",
            "jerk_mean", "jerk_max", "n_jerk_peaks",
            "gyro_mean", "gyro_max", "active_fraction",
            "state_consistency", "anomaly_score", "imu_confidence",
        }
        assert expected.issubset(set(d.keys()))

    def test_to_dict_values_are_numeric(self):
        import json
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 0.0, 30.0)
        json.dumps(f.to_dict())  # debe ser serializable a JSON


# ── score_cycles ──────────────────────────────────────────────────────────────

class TestScoreCycles:

    def test_empty_list_returns_empty(self):
        assert score_cycles([]) == []

    def test_single_item_anomaly_zero_consistency_one(self):
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 0.0, 30.0)
        result = score_cycles([f])
        assert len(result) == 1
        assert result[0].anomaly_score == pytest.approx(0.0)
        assert result[0].state_consistency == pytest.approx(1.0)

    def test_all_values_in_range(self):
        t, acc, gyro = _make_imu(n=600, duration=60.0)
        feats = [extract_cycle_features(t, acc, gyro, i * 10.0, i * 10.0 + 8.0) for i in range(6)]
        scored = score_cycles(feats)
        assert len(scored) == 6
        for s in scored:
            assert 0.0 <= s.anomaly_score <= 1.0
            assert 0.0 <= s.state_consistency <= 1.0

    def test_outlier_has_higher_anomaly(self):
        rng = np.random.default_rng(42)
        t = np.linspace(0, 100, 1000)
        acc_normal = np.column_stack([5.0 + rng.standard_normal(1000) * 0.3, np.zeros(1000), np.zeros(1000)])
        acc_outlier = np.column_stack([60.0 + rng.standard_normal(1000) * 0.3, np.zeros(1000), np.zeros(1000)])

        normal_feats = [extract_cycle_features(t, acc_normal, None, i * 15.0, i * 15.0 + 10.0) for i in range(5)]
        outlier_feat = extract_cycle_features(np.linspace(0, 10, 100), acc_outlier[:100], None, 0.0, 10.0)

        scored = score_cycles(normal_feats + [outlier_feat])
        mean_normal = float(np.mean([scored[i].anomaly_score for i in range(5)]))
        assert scored[5].anomaly_score >= mean_normal

    def test_returns_new_instances(self):
        t, acc, gyro = _make_imu()
        f = extract_cycle_features(t, acc, gyro, 0.0, 30.0)
        original_anomaly = f.anomaly_score
        scored = score_cycles([f, f])
        # El original no debe ser modificado
        assert f.anomaly_score == original_anomaly

    def test_imu_confidence_preserved(self):
        t, acc, gyro = _make_imu()
        feats = [extract_cycle_features(t, acc, gyro, i * 5.0, i * 5.0 + 4.0) for i in range(4)]
        scored = score_cycles(feats)
        for orig, sc in zip(feats, scored):
            assert sc.imu_confidence == pytest.approx(orig.imu_confidence)
