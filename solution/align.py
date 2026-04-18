from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
