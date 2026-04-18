from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal

from .video_ops import VideoInfo


@dataclass(frozen=True)
class AlignmentResult:
    """Offset en segundos a sumar al tiempo IMU para mapear al reloj del video."""

    offset_s: float
    correlation_peak: float
    video_motion_times: np.ndarray
    video_motion_values: np.ndarray
    imu_binned_times: np.ndarray
    imu_binned_values: np.ndarray
    n_bins: int


def _resize_gray(frame: np.ndarray, width: int = 256) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return np.zeros((1, 1), dtype=np.float32)
    scale = width / float(w)
    nh = max(1, int(round(h * scale)))
    small = cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) / 255.0


def sample_video_motion(path: Path, info: VideoInfo, *, n_samples: int = 220) -> tuple[np.ndarray, np.ndarray]:
    """
    Energía de cambio entre frames muestreados uniformemente en el tiempo.
    Retorna (t_centers_s, motion) con motion >= 0.
    """
    p = Path(path)
    dur = max(info.duration_s, 1e-3)
    n_samples = int(max(32, min(n_samples, int(info.frame_count // 2) or 32)))
    times = np.linspace(0.0, min(dur, info.duration_s - 1.0 / max(info.fps, 1e-3)), n_samples)
    motions: list[float] = []
    t_centers: list[float] = []
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return np.array([0.0]), np.array([0.0])
    prev: np.ndarray | None = None
    for i, t in enumerate(times):
        idx = int(np.clip(round(t * info.fps), 0, info.frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        g = _resize_gray(fr)
        if prev is not None:
            motions.append(float(np.mean(np.abs(g - prev))))
            t_centers.append(float(t))
        prev = g
    cap.release()
    if not motions:
        return np.array([0.0]), np.array([0.0])
    return np.asarray(t_centers, dtype=np.float64), np.asarray(motions, dtype=np.float64)


def _bin_imu_energy(
    t_imu: np.ndarray,
    acc: np.ndarray,
    grid_times: np.ndarray,
) -> np.ndarray:
    mag = np.linalg.norm(acc, axis=1)
    out = np.zeros(len(grid_times), dtype=np.float64)
    for i, tg in enumerate(grid_times):
        w = (t_imu >= tg - 0.25) & (t_imu <= tg + 0.25)
        if not np.any(w):
            j = int(np.clip(np.searchsorted(t_imu, tg), 0, len(t_imu) - 1))
            out[i] = mag[j]
        else:
            out[i] = float(np.mean(mag[w]))
    return out


def estimate_imu_video_offset(
    video_path: Path,
    info: VideoInfo,
    t_imu: np.ndarray,
    acc: np.ndarray,
    *,
    n_bins: int = 256,
    max_lag_bins: int = 40,
) -> AlignmentResult:
    """
    Correlación cruzada entre energía de video e IMU en rejilla común sobre la ventana común de duración.
    offset_s: tiempo a **sumar** al timestamp IMU para obtener el instante en el eje del video
    (empírico: maximiza correlación de perfiles normalizados).
    """
    tv, mv = sample_video_motion(video_path, info, n_samples=min(240, max(64, int(info.duration_s))))
    t_end = float(min(info.duration_s, float(t_imu.max()) if len(t_imu) else info.duration_s))
    t_end = max(t_end, 1.0)
    grid = np.linspace(0.0, t_end, int(min(n_bins, max(48, len(tv)))))
    mv_i = np.interp(grid, tv, mv, left=mv[0], right=mv[-1])
    imu_e = _bin_imu_energy(t_imu, acc, grid)
    a = (mv_i - np.mean(mv_i)) / (np.std(mv_i) + 1e-6)
    b = (imu_e - np.mean(imu_e)) / (np.std(imu_e) + 1e-6)
    lag_bins = int(min(max_lag_bins, len(grid) // 4))
    corr = signal.correlate(a, b, mode="full", method="fft")
    mid = len(a) - 1
    lo = mid - lag_bins
    hi = mid + lag_bins + 1
    seg = corr[lo:hi]
    rel = int(np.argmax(seg))
    lag = rel - lag_bins
    dt = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
    offset_s = float(lag * dt)
    peak = float(np.max(seg) / (len(a) + 1e-6))
    return AlignmentResult(
        offset_s=offset_s,
        correlation_peak=peak,
        video_motion_times=tv,
        video_motion_values=mv,
        imu_binned_times=grid,
        imu_binned_values=imu_e,
        n_bins=len(grid),
    )


# ── Windowed (robust) alignment ───────────────────────────────────────────────


@dataclass
class WindowedAlignmentResult:
    """
    IMU-video alignment computed ONLY over active IMU windows.
    Robust when global activity < 50% (global cross-corr is unreliable there).
    """

    camera_label: str
    # Global baseline (may be weak)
    global_offset_s: float
    global_correlation: float
    # Windowed (recommended)
    windowed_offset_s: float
    windowed_correlation_mean: float
    # Event-based (peak matching, most explainable)
    event_offset_s: float | None
    event_n_pairs: int
    # Best combined estimate
    best_offset_s: float
    best_method: str            # 'windowed' | 'event' | 'global_fallback'
    # Per-window details (one entry per active segment)
    per_window_offsets: list[float]
    per_window_correlations: list[float]
    n_windows_used: int


def estimate_windowed_alignment(
    video_path: Path,
    video_info: VideoInfo,
    t_imu: np.ndarray,
    acc: np.ndarray,
    active_segments: list[Any],          # list of RefinedSegment (start_s, end_s)
    *,
    camera_label: str = "right",
    global_result: AlignmentResult | None = None,
    max_lag_s: float = 8.0,
    n_frames_per_window: int = 18,
    min_window_s: float = 3.0,
    min_corr_include: float = 0.08,
) -> WindowedAlignmentResult:
    """
    Windowed cross-correlation between IMU energy and video motion.
    Only correlates within active IMU segments — ignores idle stretches.

    Why: global correlation is diluted by inactive periods.
           Focusing on active windows extracts the true signal.
    """
    global_offset = float(global_result.offset_s) if global_result else 0.0
    global_corr = float(global_result.correlation_peak) if global_result else 0.0

    mag_full = np.linalg.norm(acc, axis=1)
    dur = float(video_info.duration_s)
    fps = float(video_info.fps)
    fc = int(video_info.frame_count)

    per_offsets: list[float] = []
    per_corrs: list[float] = []

    cap = cv2.VideoCapture(str(video_path))
    opened = cap.isOpened()

    if opened:
        for seg in active_segments:
            t0, t1 = float(seg.start_s), float(seg.end_s)
            if t1 - t0 < min_window_s:
                continue

            # IMU energy within segment
            mask = (t_imu >= t0) & (t_imu <= t1)
            if not np.any(mask):
                continue
            t_imu_w = t_imu[mask]
            mag_w = mag_full[mask]

            # Extended video window: add lag margin on both sides
            margin = min(max_lag_s, (t1 - t0) * 0.5)
            v0 = float(np.clip(t0 + global_offset - margin, 0, dur - 0.1))
            v1 = float(np.clip(t1 + global_offset + margin, v0 + 0.5, dur))

            tv_w, mv_w = _sample_motion_window(cap, fps, fc, v0, v1, n_frames_per_window)
            if len(tv_w) < 4:
                continue

            # Cross-correlate in this window
            off, corr_peak = _window_xcorr(t_imu_w, mag_w, tv_w, mv_w, max_lag_s=margin)
            if corr_peak >= min_corr_include:
                per_offsets.append(float(off))
                per_corrs.append(float(corr_peak))

    if opened:
        cap.release()

    # Aggregate windowed offsets (weighted by correlation)
    if len(per_offsets) >= 2:
        weights = np.array(per_corrs, dtype=float)
        weights /= weights.sum() + 1e-9
        windowed_offset = float(np.dot(weights, per_offsets))
        windowed_corr_mean = float(np.mean(per_corrs))
    elif len(per_offsets) == 1:
        windowed_offset = per_offsets[0]
        windowed_corr_mean = per_corrs[0]
    else:
        windowed_offset = global_offset
        windowed_corr_mean = 0.0

    # Event-based offset (peak matching)
    event_offset, n_pairs = _event_based_offset(
        t_imu, mag_full,
        global_result.video_motion_times if global_result else np.array([]),
        global_result.video_motion_values if global_result else np.array([]),
        max_lag_s=max_lag_s,
    )

    # Choose best method
    if event_offset is not None and n_pairs >= 3:
        best_offset = event_offset
        best_method = "event"
    elif windowed_corr_mean >= 0.12 and len(per_offsets) >= 2:
        best_offset = windowed_offset
        best_method = "windowed"
    else:
        best_offset = global_offset
        best_method = "global_fallback"

    return WindowedAlignmentResult(
        camera_label=camera_label,
        global_offset_s=round(global_offset, 4),
        global_correlation=round(global_corr, 4),
        windowed_offset_s=round(windowed_offset, 4),
        windowed_correlation_mean=round(windowed_corr_mean, 4),
        event_offset_s=round(event_offset, 4) if event_offset is not None else None,
        event_n_pairs=n_pairs,
        best_offset_s=round(best_offset, 4),
        best_method=best_method,
        per_window_offsets=[round(x, 4) for x in per_offsets],
        per_window_correlations=[round(x, 4) for x in per_corrs],
        n_windows_used=len(per_offsets),
    )


def _sample_motion_window(
    cap: cv2.VideoCapture,
    fps: float,
    frame_count: int,
    t0: float,
    t1: float,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample frame-difference motion energy in video window [t0, t1]."""
    n = max(4, min(n, max(4, int((t1 - t0) * fps))))
    times = np.linspace(t0, t1, n)
    motions: list[float] = []
    t_centers: list[float] = []
    prev = None
    for t in times:
        idx = int(np.clip(round(t * fps), 0, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok or fr is None:
            prev = None
            continue
        g = _resize_gray(fr, width=128)
        if prev is not None:
            motions.append(float(np.mean(np.abs(g - prev))))
            t_centers.append(float(t))
        prev = g
    if not motions:
        return np.array([]), np.array([])
    return np.array(t_centers, dtype=np.float64), np.array(motions, dtype=np.float64)


def _window_xcorr(
    t_imu: np.ndarray,
    mag: np.ndarray,
    t_vid: np.ndarray,
    mot: np.ndarray,
    max_lag_s: float,
) -> tuple[float, float]:
    """
    Cross-correlate IMU energy with video motion within a short window.
    Returns (offset_s, correlation_peak). offset_s is absolute (not relative to global).
    """
    if len(t_imu) < 3 or len(t_vid) < 3:
        return 0.0, 0.0

    # Common grid over intersection
    t_lo = max(t_imu[0], t_vid[0])
    t_hi = min(t_imu[-1], t_vid[-1])
    if t_hi - t_lo < 0.5:
        return 0.0, 0.0

    n_pts = max(8, min(int((t_hi - t_lo) * 5), 64))
    grid = np.linspace(t_lo, t_hi, n_pts)
    dt = float(grid[1] - grid[0]) if n_pts > 1 else 1.0

    imu_g = np.interp(grid, t_imu, mag)
    vid_g = np.interp(grid, t_vid, mot)

    # Z-score normalize
    imu_n = (imu_g - np.mean(imu_g)) / (np.std(imu_g) + 1e-6)
    vid_n = (vid_g - np.mean(vid_g)) / (np.std(vid_g) + 1e-6)

    lag_bins = max(1, min(int(max_lag_s / dt), n_pts // 2))
    corr = np.correlate(vid_n, imu_n, mode="full")
    mid = len(imu_n) - 1
    lo = max(0, mid - lag_bins)
    hi = min(len(corr), mid + lag_bins + 1)
    seg_c = corr[lo:hi]

    rel = int(np.argmax(seg_c))
    lag = rel - (mid - lo)
    offset = float(lag * dt) + float(t_lo)  # absolute time
    # Make offset relative to segment midpoint of video window
    offset = float(lag * dt)
    peak = float(np.max(seg_c) / (n_pts + 1e-6))
    return offset, peak


def _event_based_offset(
    t_imu: np.ndarray,
    mag: np.ndarray,
    t_vid: np.ndarray,
    mot: np.ndarray,
    max_lag_s: float = 8.0,
    n_peaks: int = 12,
) -> tuple[float | None, int]:
    """
    Estimate offset by matching jerk peaks in IMU to motion peaks in video.
    Most explainable method: a physical loading event causes both signals to spike.
    """
    if len(t_imu) < 10 or len(t_vid) < 4:
        return None, 0

    # IMU peaks: find in jerk (rate of change of acceleration magnitude)
    if len(mag) > 4:
        jerk = np.abs(np.gradient(mag, t_imu))
    else:
        return None, 0

    try:
        from scipy.signal import find_peaks

        imu_pks, imu_props = find_peaks(jerk, height=np.percentile(jerk, 80), distance=10)
        vid_pks, vid_props = find_peaks(mot, height=np.percentile(mot, 75), distance=3)
    except Exception:
        return None, 0

    if len(imu_pks) < 2 or len(vid_pks) < 2:
        return None, 0

    # Sort by peak height (use most prominent peaks)
    imu_heights = jerk[imu_pks]
    vid_heights = mot[vid_pks]
    top_imu = imu_pks[np.argsort(imu_heights)[::-1][:n_peaks]]
    top_vid = vid_pks[np.argsort(vid_heights)[::-1][:n_peaks]]

    t_imu_peaks = t_imu[top_imu]
    t_vid_peaks = t_vid[top_vid]

    # Greedy nearest-neighbor matching within max_lag_s
    offsets: list[float] = []
    for ti in t_imu_peaks:
        diffs = t_vid_peaks - ti
        within = np.abs(diffs) <= max_lag_s
        if np.any(within):
            closest_idx = int(np.argmin(np.abs(diffs[within])))
            offset_val = float(diffs[within][closest_idx])
            offsets.append(offset_val)

    if len(offsets) < 2:
        return None, 0

    # Robust estimate: median
    return float(np.median(offsets)), len(offsets)
