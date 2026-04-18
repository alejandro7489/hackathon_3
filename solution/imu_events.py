from __future__ import annotations

import numpy as np
from scipy.signal import medfilt


def _rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    c = np.cumsum(xp, dtype=np.float64)
    out = (c[win:] - c[:-win]) / win
    return out.astype(np.float64)


def _dilate_1d(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.astype(bool)
    m = mask.astype(bool)
    out = np.zeros_like(m, dtype=bool)
    n = m.size
    for i in range(n):
        lo = max(0, i - r)
        hi = min(n, i + r + 1)
        out[i] = bool(np.any(m[lo:hi]))
    return out


def _erode_1d(mask: np.ndarray, r: int) -> np.ndarray:
    return ~_dilate_1d(~mask.astype(bool), r)


def _opening_1d(mask: np.ndarray, r: int) -> np.ndarray:
    return _dilate_1d(_erode_1d(mask, r), r)


def _closing_1d(mask: np.ndarray, r: int) -> np.ndarray:
    return _erode_1d(_dilate_1d(mask, r), r)


def _connected_true_segments(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    segments: list[tuple[float, float]] = []
    n = int(mask.size)
    i = 0
    while i < n:
        if not bool(mask[i]):
            i += 1
            continue
        j = i
        while j < n and bool(mask[j]):
            j += 1
        segments.append((float(t[i]), float(t[j - 1])))
        i = j
    return segments


def segment_activity_cycles(
    t: np.ndarray,
    acc: np.ndarray,
    *,
    min_cycle_s: float = 6.0,
    merge_gap_s: float = 2.5,
    open_s: float = 0.4,
    close_s: float = 1.0,
) -> list[tuple[float, float]]:
    """
    Segmenta ventanas de actividad a partir de la magnitud de aceleración.
    Pensado como proxy de micro-ciclos sin entrenamiento supervisado.
    """
    if len(t) < 8:
        return []

    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.02

    mag = np.linalg.norm(acc, axis=1)
    if mag.size < 3:
        return []

    desired = int(max(3, round(0.5 / dt)))
    if desired % 2 == 0:
        desired += 1
    max_odd = mag.size if (mag.size % 2 == 1) else mag.size - 1
    ksize = min(desired, max_odd)
    if ksize < 3:
        smooth = mag.astype(np.float64, copy=True)
    else:
        if ksize % 2 == 0:
            ksize -= 1
        smooth = medfilt(mag, kernel_size=max(3, ksize)).astype(np.float64, copy=False)

    win = max(3, int(round(0.25 / dt)))
    if win % 2 == 0:
        win += 1
    win = min(win, max(3, smooth.size))
    smooth = _rolling_mean(smooth, win)

    med = float(np.median(smooth))
    p90 = float(np.percentile(smooth, 90))
    thresh = med + max(0.15 * (p90 - med), 0.05 * med + 1e-6)
    active = smooth > thresh

    o = max(1, int(round(open_s / dt)))
    c = max(1, int(round(close_s / dt)))
    active = _opening_1d(active, o)
    active = _closing_1d(active, c)

    raw = _connected_true_segments(active, t)
    segments = [(a, b) for (a, b) in raw if (b - a) >= min_cycle_s]
    segments.sort(key=lambda s: s[0])

    merged: list[tuple[float, float]] = []
    for s in segments:
        if not merged:
            merged.append(s)
            continue
        p0, p1 = merged[-1]
        if s[0] - p1 <= merge_gap_s:
            merged[-1] = (p0, max(p1, s[1]))
        else:
            merged.append(s)
    return merged
