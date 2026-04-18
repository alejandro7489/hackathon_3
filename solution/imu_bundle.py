from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImuBundle:
    """IMU alineado a tiempo relativo en segundos."""

    t: np.ndarray
    acc: np.ndarray
    gyro: np.ndarray
    source_name: str

    @property
    def has_gyro(self) -> bool:
        return bool(np.any(np.abs(self.gyro) > 1e-9))
