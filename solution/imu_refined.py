from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imu_events import segment_activity_cycles


def _interp_matrix(t_src: np.ndarray, mat: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    out = np.zeros((len(t_dst), mat.shape[1]), dtype=np.float64)
    for j in range(mat.shape[1]):
        out[:, j] = np.interp(t_dst, t_src, mat[:, j])
    return out


def downsample_series(
    t: np.ndarray,
    acc: np.ndarray,
    gyro: np.ndarray,
    *,
    hz: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = float(t[0])
    t1 = float(t[-1])
    if t1 <= t0:
        return t[:1], acc[:1], gyro[:1]
    step = 1.0 / max(hz, 0.5)
    t_ds = np.arange(t0, t1, step, dtype=np.float64)
    if t_ds.size == 0:
        t_ds = np.array([t0, t1], dtype=np.float64)
    acc_ds = _interp_matrix(t, acc, t_ds)
    gyro_ds = _interp_matrix(t, gyro, t_ds)
    return t_ds, acc_ds, gyro_ds


def _feature_matrix(acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    acc_mag = np.linalg.norm(acc, axis=1)
    jerk = np.abs(np.diff(acc_mag, prepend=acc_mag[0]))
    gyro_mag = np.linalg.norm(gyro, axis=1)
    return np.column_stack([acc_mag, jerk, gyro_mag])


@dataclass(frozen=True)
class RefinedSegment:
    start_s: float
    end_s: float
    dominant_hmm_state: int
    hmm_state_name: str
    hmm_state_histogram: dict[int, float]
    changepoint_refined: bool


def build_refined_segments(
    t: np.ndarray,
    acc: np.ndarray,
    gyro: np.ndarray,
    *,
    duration_hint_s: float,
) -> tuple[list[RefinedSegment], dict]:
    """
    Kernel changepoint (ruptures) + HMM gaussiano (hmmlearn) en serie reducida.
    Si falla, cae a segment_activity_cycles (sin HMM).
    """
    meta: dict = {"method": "ruptures+hmmlearn", "fallback": False}
    t_ds, acc_ds, gyro_ds = downsample_series(t, acc, gyro, hz=5.0)
    X = _feature_matrix(acc_ds, gyro_ds)
    sig = X[:, 0]

    n_bkps = int(np.clip(duration_hint_s / 22.0, 12, 72))
    bkps: list[int] = []
    try:
        import ruptures as rpt

        min_size = max(8, int(2.5 * 5))
        algo = rpt.KernelCPD(kernel="rbf", min_size=min_size).fit(sig.reshape(-1, 1))
        bkps = list(algo.predict(n_bkps=n_bkps))
    except Exception as e:
        meta["method"] = "activity_threshold_fallback"
        meta["fallback"] = True
        meta["error"] = str(e)
        raw = segment_activity_cycles(t, acc)
        return [
            RefinedSegment(s0, s1, -1, "unknown", {}, False) for (s0, s1) in raw
        ], meta

    boundaries: list[tuple[int, int]] = []
    prev = 0
    for b in bkps:
        end_idx = int(b) - 1
        end_idx = max(prev, min(end_idx, len(t_ds) - 1))
        if end_idx >= prev:
            boundaries.append((prev, end_idx))
        prev = int(b)

    states: np.ndarray | None = None
    label_by_state: dict[int, str] = {}
    n_states_fit = 0
    try:
        from hmmlearn.hmm import GaussianHMM

        n_states_fit = min(5, max(2, X.shape[0] // 80))
        hmm = GaussianHMM(
            n_components=n_states_fit,
            covariance_type="diag",
            random_state=0,
            n_iter=120,
            tol=1e-2,
        )
        hmm.fit(X)
        states = hmm.predict(X)
        means = []
        for k in range(n_states_fit):
            m = X[states == k, 0]
            means.append(float(np.mean(m)) if m.size else 0.0)
        order = np.argsort(means)
        tier = ["E0_reposo_bajo", "E1_ligera", "E2_transicion", "E3_carga_swing", "E4_impulso"]
        for rank_idx, st_id in enumerate(order):
            label_by_state[int(st_id)] = tier[min(rank_idx, len(tier) - 1)]
    except Exception as e:
        meta["hmm_error"] = str(e)
        states = None

    segments: list[RefinedSegment] = []
    for a, b in boundaries:
        s0 = float(t_ds[a])
        s1 = float(t_ds[b])
        if s1 - s0 < 1.0:
            continue
        hist: dict[int, float] = {}
        dom = -1
        name = "unknown"
        if states is not None:
            st = states[a : b + 1]
            ids, counts = np.unique(st, return_counts=True)
            hist = {int(i): float(c) / float(st.size) for i, c in zip(ids, counts)}
            dom = int(ids[int(np.argmax(counts))])
            name = label_by_state.get(dom, f"S{dom}")
        segments.append(
            RefinedSegment(
                start_s=s0,
                end_s=s1,
                dominant_hmm_state=dom,
                hmm_state_name=name,
                hmm_state_histogram=hist,
                changepoint_refined=True,
            )
        )

    if not segments:
        meta["empty_segments_fallback"] = True
        raw = segment_activity_cycles(t, acc)
        segments = [
            RefinedSegment(s0, s1, -1, "unknown", {}, False) for (s0, s1) in raw
        ]

    meta["n_changepoints"] = len(bkps)
    meta["n_segments"] = len(segments)
    meta["hmm_states"] = n_states_fit
    return segments, meta
