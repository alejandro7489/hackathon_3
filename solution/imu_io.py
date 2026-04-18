from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .imu_bundle import ImuBundle


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "", str(name).strip().lower())


def load_imu_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Carga IMU desde CSV con detección flexible de columnas.
    Retorna (t_rel_s, acc_xyz, gyro_xyz) con gyro en ceros si no hay columnas.
    """
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError("imu_data.csv debe tener al menos 2 columnas (tiempo + señales).")

    norm_map = {_normalize_header(c): c for c in df.columns}

    time_col = None
    for key in ("timestamp", "time", "t", "unix", "epoch", "datetime"):
        if key in norm_map:
            time_col = norm_map[key]
            break
    if time_col is None:
        first = df.iloc[:, 0]
        if np.issubdtype(first.dtype, np.number):
            time_col = df.columns[0]
        else:
            raise ValueError("No se pudo inferir la columna de tiempo en imu_data.csv.")

    t_raw = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
    if np.any(np.isnan(t_raw)):
        t_raw = np.nan_to_num(t_raw, nan=np.nanmedian(t_raw))

    dt = float(np.nanmedian(np.diff(t_raw)))
    if not np.isfinite(dt) or dt <= 0:
        t = np.arange(len(df), dtype=np.float64) / 50.0
    else:
        span = float(t_raw.max() - t_raw.min())
        if span <= 0:
            t = np.arange(len(df), dtype=np.float64) / 50.0
        else:
            if dt > 1e6:
                t_raw = (t_raw - t_raw[0]) / 1e6
            elif dt > 1e3:
                t_raw = (t_raw - t_raw[0]) / 1e3
            elif dt < 1e-4:
                t_raw = (t_raw - t_raw[0]) * 1e6
            t = t_raw - t_raw[0]

    ax = ay = az = None
    pairs = [
        (("ax", "ay", "az"), ("acc_x", "acc_y", "acc_z")),
        (("accel_x", "accel_y", "accel_z"),),
        (("accx", "accy", "accz"),),
        (("x", "y", "z"),),
    ]
    for names in pairs:
        flat = names[0]
        if all(n in norm_map for n in flat):
            ax = pd.to_numeric(df[norm_map[flat[0]]], errors="coerce")
            ay = pd.to_numeric(df[norm_map[flat[1]]], errors="coerce")
            az = pd.to_numeric(df[norm_map[flat[2]]], errors="coerce")
            break

    if ax is None:
        numeric = df.select_dtypes(include=[np.number])
        if time_col in numeric.columns:
            numeric = numeric.drop(columns=[time_col])
        if numeric.shape[1] < 3:
            raise ValueError(
                "No se encontraron columnas de aceleración (ax,ay,az). "
                "Agregue columnas numéricas acc_x/acc_y/acc_z o similares."
            )
        cols = list(numeric.columns)[:3]
        ax = pd.to_numeric(df[cols[0]], errors="coerce")
        ay = pd.to_numeric(df[cols[1]], errors="coerce")
        az = pd.to_numeric(df[cols[2]], errors="coerce")

    acc = np.column_stack(
        [
            np.nan_to_num(ax.to_numpy(dtype=np.float64), nan=0.0),
            np.nan_to_num(ay.to_numpy(dtype=np.float64), nan=0.0),
            np.nan_to_num(az.to_numpy(dtype=np.float64), nan=0.0),
        ]
    )
    gx = gy = gz = None
    for names in (("gx", "gy", "gz"), ("gyro_x", "gyro_y", "gyro_z"), ("wx", "wy", "wz")):
        if all(n in norm_map for n in names):
            gx = pd.to_numeric(df[norm_map[names[0]]], errors="coerce")
            gy = pd.to_numeric(df[norm_map[names[1]]], errors="coerce")
            gz = pd.to_numeric(df[norm_map[names[2]]], errors="coerce")
            break
    if gx is None:
        gyro = np.zeros_like(acc)
    else:
        gyro = np.column_stack(
            [
                np.nan_to_num(gx.to_numpy(dtype=np.float64), nan=0.0),
                np.nan_to_num(gy.to_numpy(dtype=np.float64), nan=0.0),
                np.nan_to_num(gz.to_numpy(dtype=np.float64), nan=0.0),
            ]
        )
    return t.astype(np.float64), acc, gyro


def load_imu_npy(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Carga IMU desde .npy (array 2D).

    Formatos soportados:
    - (N, 11): [timestamp_ns, ax, ay, az, gx, gy, gz, q0, q1, q2, q3] (dataset Archive del grupo).
    - (N, 4): [t, ax, ay, az] con t en s, ms, us o ns (se infiere por magnitud del paso).
    - (N, 3): solo aceleración; tiempo uniforme con paso mediano ~50 Hz si no hay otra pista.
    """
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError:
        arr = np.load(path, allow_pickle=True)
        if not isinstance(arr, np.ndarray):
            raise ValueError("imu_data.npy debe ser un ndarray numérico 2D.") from None

    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("imu_data.npy debe ser 2D con al menos 2 filas.")
    arr = np.asarray(arr, dtype=np.float64)

    n, m = arr.shape

    if m >= 11:
        t_raw = arr[:, 0]
        acc = arr[:, 1:4]
    elif m == 4:
        t_raw = arr[:, 0]
        acc = arr[:, 1:4]
    elif m == 3:
        acc = arr[:, :3]
        t_raw = None
    else:
        raise ValueError(f"imu_data.npy: forma {arr.shape} no soportada (se esperan >=3 columnas).")

    gyro = np.zeros((n, 3), dtype=np.float64)
    if m >= 11:
        gyro = np.nan_to_num(arr[:, 4:7], nan=0.0)

    if t_raw is None:
        dt = 0.02
        t = (np.arange(n, dtype=np.float64) * dt) - (np.arange(n, dtype=np.float64) * dt)[0]
        return t, acc, gyro

    dt = float(np.nanmedian(np.diff(t_raw)))
    if not np.isfinite(dt) or dt <= 0:
        t = np.arange(n, dtype=np.float64) / 50.0
        return t, np.nan_to_num(acc, nan=0.0), gyro

    t0 = float(np.nanmin(t_raw))
    # Epoch Unix en ns (p.ej. ~1.7e18) vs s (~1.7e9): usar magnitud del origen + paso.
    if abs(t0) > 1e15:
        t = (t_raw - t_raw[0]) / 1e9
    elif abs(t0) > 1e12:
        t = (t_raw - t_raw[0]) / 1e6
    elif abs(t0) > 1e11 and dt > 1.0:
        t = (t_raw - t_raw[0]) / 1e3
    else:
        t = t_raw - t_raw[0]

    acc = np.nan_to_num(acc, nan=0.0)
    return t.astype(np.float64), acc, gyro


def resolve_imu_path(inputs_dir: Path) -> tuple[Path, str]:
    """
    Prioridad: imu_data.csv (contrato Jebi) luego imu_data.npy (desarrollo / Archive copiado).
    Retorna (ruta, etiqueta 'csv' | 'npy').
    """
    csv_p = inputs_dir / "imu_data.csv"
    npy_p = inputs_dir / "imu_data.npy"
    if csv_p.exists():
        return csv_p, "csv"
    if npy_p.exists():
        return npy_p, "npy"
    raise FileNotFoundError(
        "No se encontró IMU en inputs/: se requiere imu_data.csv o imu_data.npy"
    )


def load_imu(inputs_dir: Path) -> ImuBundle:
    path, kind = resolve_imu_path(inputs_dir)
    if kind == "csv":
        t, acc, gyro = load_imu_csv(path)
    else:
        t, acc, gyro = load_imu_npy(path)
    return ImuBundle(t=t, acc=acc, gyro=gyro, source_name=path.name)


def load_imu_legacy_tuple(inputs_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Compatibilidad: (t, acc, nombre)."""
    b = load_imu(inputs_dir)
    return b.t, b.acc, b.source_name
