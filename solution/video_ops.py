from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        if self.fps <= 0:
            return 0.0
        return float(self.frame_count) / float(self.fps)


def probe_video(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or n <= 0:
        raise ValueError(f"Metadatos invalidos para {path} (fps={fps}, frames={n}).")
    return VideoInfo(path=path, fps=fps, frame_count=n, width=w, height=h)


def read_frame_at_time(path: Path, t_s: float, info: VideoInfo | None = None) -> np.ndarray | None:
    meta = info or probe_video(path)
    if t_s < 0:
        t_s = 0.0
    idx = int(round(t_s * meta.fps))
    idx = max(0, min(meta.frame_count - 1, idx))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return frame
