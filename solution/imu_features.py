"""
IMU feature extraction and cycle scoring.
IMU is the PRIMARY source of truth; video is secondary confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imu_refined import RefinedSegment


@dataclass
class CycleFeatures:
    """All IMU-derived features for a single detected cycle."""

    cycle_id: int
    start_s: float
    end_s: float
    duration_s: float
    # Acceleration
    acc_mag_mean: float
    acc_mag_std: float
    acc_mag_max: float
    acc_mag_min: float
    acc_mag_rms: float
    acc_energy: float           # integral of mag^2 over time
    # Jerk (d(acc_mag)/dt)
    jerk_mean: float
    jerk_max: float
    n_jerk_peaks: int           # count of significant mechanical events
    # Gyroscope
    gyro_mag_mean: float
    gyro_mag_max: float
    # Activity
    active_fraction: float      # fraction of cycle with acc_mag > adaptive threshold
    # HMM state
    hmm_state: int
    hmm_state_entropy: float    # 0=fully consistent, 1=uniform (bad)


@dataclass
class ImuCycleScore:
    """
    IMU-based quality assessment for a cycle.
    imu_valid_cycle is the PRIMARY validation — independent of video.
    """

    imu_confidence: float       # 0-1: how likely this is a real operational cycle
    cycle_completeness: float   # 0-1: how complete the activity pattern looks
    state_consistency: float    # 0-1: uniformity of HMM state within cycle
    anomaly_score: float        # 0-1: 0=normal cycle, 1=strong anomaly
    imu_valid_cycle: bool       # True = IMU alone validates this cycle


def compute_global_stats(t: np.ndarray, acc: np.ndarray) -> dict:
    """Global IMU statistics used for per-cycle normalization and thresholding."""
    mag = np.linalg.norm(acc, axis=1)
    p25, p50, p75, p90 = np.percentile(mag, [25, 50, 75, 90])
    return {
        "acc_mean": float(np.mean(mag)),
        "acc_std": float(np.std(mag)),
        "acc_p50": float(p50),
        "acc_p90": float(p90),
        "acc_iqr": float(p75 - p25),
        # adaptive activity threshold: median + 15% of upper spread
        "activity_threshold": float(p50 + 0.15 * (p90 - p50)),
    }


def extract_cycle_features(
    t: np.ndarray,
    acc: np.ndarray,
    gyro: np.ndarray,
    seg: RefinedSegment,
    cycle_id: int,
    global_stats: dict,
) -> CycleFeatures:
    """Extract all IMU features for one cycle/segment."""
    mask = (t >= float(seg.start_s)) & (t <= float(seg.end_s))
    n = int(np.sum(mask))

    if n < 2:
        return _empty_features(cycle_id, seg)

    t_s = t[mask]
    acc_s = acc[mask]
    gyro_s = gyro[mask]

    mag = np.linalg.norm(acc_s, axis=1)
    gyro_mag = np.linalg.norm(gyro_s, axis=1)

    # Jerk via forward differences
    if n > 2:
        dt_arr = np.diff(t_s)
        dt_arr = np.where(dt_arr > 0, dt_arr, 1e-3)
        jerk = np.abs(np.diff(mag)) / dt_arr
        jerk = np.concatenate([[jerk[0]], jerk])
    else:
        jerk = np.zeros(n)

    threshold = float(global_stats["activity_threshold"])
    active_fraction = float(np.mean(mag > threshold))

    # Count jerk peaks (significant mechanical loading events)
    n_peaks = _count_jerk_peaks(jerk)

    # HMM state entropy (lower = more homogeneous state within cycle)
    state_entropy = _hmm_entropy(seg.hmm_state_histogram)

    rms = float(np.sqrt(np.mean(mag**2)))
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    energy = float(_trapz(mag**2, t_s)) if n > 1 else 0.0

    return CycleFeatures(
        cycle_id=cycle_id,
        start_s=float(seg.start_s),
        end_s=float(seg.end_s),
        duration_s=float(seg.end_s - seg.start_s),
        acc_mag_mean=float(np.mean(mag)),
        acc_mag_std=float(np.std(mag)),
        acc_mag_max=float(np.max(mag)),
        acc_mag_min=float(np.min(mag)),
        acc_mag_rms=rms,
        acc_energy=energy,
        jerk_mean=float(np.mean(jerk)),
        jerk_max=float(np.max(jerk)),
        n_jerk_peaks=n_peaks,
        gyro_mag_mean=float(np.mean(gyro_mag)),
        gyro_mag_max=float(np.max(gyro_mag)),
        active_fraction=active_fraction,
        hmm_state=int(seg.dominant_hmm_state),
        hmm_state_entropy=state_entropy,
    )


def score_cycle(
    feat: CycleFeatures,
    global_stats: dict,
    all_durations: list[float],
    min_duration_s: float = 5.0,
    max_duration_s: float = 90.0,
) -> ImuCycleScore:
    """
    Compute IMU quality scores for a cycle.
    Weights: duration 25%, activity 30%, energy 20%, jerk 15%, consistency 10%.
    """
    dur_score = _duration_score(feat.duration_s, all_durations, min_duration_s, max_duration_s)
    activity_score = float(min(1.0, feat.active_fraction / 0.40))

    acc_iqr = max(float(global_stats["acc_iqr"]), 1e-3)
    energy_z = (feat.acc_mag_mean - float(global_stats["acc_mean"])) / acc_iqr
    energy_score = float(min(1.0, max(0.0, 0.5 + energy_z * 0.25)))

    state_consistency = max(0.0, 1.0 - feat.hmm_state_entropy)
    jerk_score = float(min(1.0, feat.n_jerk_peaks / 2.0))

    imu_confidence = float(
        0.25 * dur_score
        + 0.30 * activity_score
        + 0.20 * energy_score
        + 0.15 * jerk_score
        + 0.10 * state_consistency
    )

    cycle_completeness = float(
        0.40 * activity_score + 0.35 * jerk_score + 0.25 * dur_score
    )

    anomaly_score = float(
        0.45 * (1.0 - dur_score)
        + 0.35 * (1.0 - activity_score)
        + 0.20 * (1.0 - energy_score)
    )

    imu_valid_cycle = bool(
        imu_confidence >= 0.38
        and activity_score >= 0.30
        and feat.duration_s >= min_duration_s
        and feat.duration_s <= max_duration_s
    )

    return ImuCycleScore(
        imu_confidence=round(imu_confidence, 4),
        cycle_completeness=round(cycle_completeness, 4),
        state_consistency=round(state_consistency, 4),
        anomaly_score=round(anomaly_score, 4),
        imu_valid_cycle=imu_valid_cycle,
    )


# ── helpers ──────────────────────────────────────────────────────────────────


def _duration_score(
    duration: float,
    all_durations: list[float],
    min_s: float,
    max_s: float,
) -> float:
    if len(all_durations) >= 3:
        med = float(np.median(all_durations))
        std = float(np.std(all_durations)) or 1.0
        z = abs(duration - med) / std
        return float(np.exp(-0.5 * min(z, 3.0) ** 2))
    d_range = max(max_s - min_s, 1.0)
    excess = max(duration - max_s, min_s - duration, 0.0)
    return max(0.0, 1.0 - excess / d_range)


def _count_jerk_peaks(jerk: np.ndarray) -> int:
    if len(jerk) < 6:
        return 0
    try:
        from scipy.signal import find_peaks

        threshold = float(np.percentile(jerk, 80))
        peaks, _ = find_peaks(jerk, height=threshold, distance=max(2, len(jerk) // 8))
        return len(peaks)
    except Exception:
        threshold = float(np.percentile(jerk, 80))
        return int(np.sum(jerk > threshold))


def _hmm_entropy(hist: dict) -> float:
    if not hist:
        return 1.0
    probs = np.array(list(hist.values()), dtype=float)
    probs /= probs.sum() + 1e-9
    ent = float(-np.sum(probs * np.log2(probs + 1e-9)))
    return float(min(1.0, ent / (np.log2(max(len(probs), 2)) + 1e-9)))


def _empty_features(cycle_id: int, seg: RefinedSegment) -> CycleFeatures:
    return CycleFeatures(
        cycle_id=cycle_id,
        start_s=float(seg.start_s),
        end_s=float(seg.end_s),
        duration_s=float(seg.end_s - seg.start_s),
        acc_mag_mean=0.0,
        acc_mag_std=0.0,
        acc_mag_max=0.0,
        acc_mag_min=0.0,
        acc_mag_rms=0.0,
        acc_energy=0.0,
        jerk_mean=0.0,
        jerk_max=0.0,
        n_jerk_peaks=0,
        gyro_mag_mean=0.0,
        gyro_mag_max=0.0,
        active_fraction=0.0,
        hmm_state=int(seg.dominant_hmm_state),
        hmm_state_entropy=1.0,
    )
