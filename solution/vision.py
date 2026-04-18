from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class TruckDetection:
    truck_detected: bool
    max_confidence: float
    num_boxes: int


@dataclass(frozen=True)
class TruckWindowVision:
    """Estadísticas multi-frame (tracking ByteTrack vía Ultralytics)."""

    truck_presence_ratio: float
    mean_confidence: float
    track_id_stability: float
    dump_zone_hits_ratio: float
    any_truck: bool


# CLAHE reutilizable (no recrear por frame)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


@lru_cache(maxsize=4)
def _load_model(model_name: str = "yolov8s.pt"):
    from ultralytics import YOLO

    return YOLO(model_name)


def _clahe(frame_bgr: np.ndarray) -> np.ndarray:
    """Mejora contraste en canal L (LAB) para condiciones con polvo o brillo intenso."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _CLAHE.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _valid_box_indices(boxes, frame_h: int, frame_w: int, min_area_frac: float) -> list[int]:
    """Devuelve índices de boxes cuya área >= min_area_frac del frame. Filtra FP pequeños."""
    frame_area = float(frame_h * frame_w) or 1.0
    xyxy = boxes.xyxy.cpu().numpy()
    return [
        j
        for j, (x1, y1, x2, y2) in enumerate(xyxy)
        if ((x2 - x1) * (y2 - y1) / frame_area) >= min_area_frac
    ]


def detect_truck(
    frame_bgr: np.ndarray,
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    model_name: str = "yolov8s.pt",
    preprocess: bool = True,
    min_box_area_frac: float = 0.01,
) -> TruckDetection:
    """
    COCO class 7 = truck. Filtra otras clases y detecciones pequeñas (falsos positivos).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return TruckDetection(False, 0.0, 0)
    if preprocess:
        frame_bgr = _clahe(frame_bgr)
    model = _load_model(model_name)
    res = model.predict(
        source=frame_bgr,
        imgsz=imgsz,
        conf=conf,
        classes=[7],
        verbose=False,
        device="cpu",
    )[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return TruckDetection(False, 0.0, 0)
    h, w = frame_bgr.shape[:2]
    valid_idx = _valid_box_indices(boxes, h, w, min_box_area_frac)
    if not valid_idx:
        return TruckDetection(False, 0.0, 0)
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.array([])
    valid_confs = confs[valid_idx] if confs.size else np.array([])
    mx = float(np.max(valid_confs)) if valid_confs.size else 0.0
    return TruckDetection(True, mx, len(valid_idx))


def analyze_truck_window_track(
    frames_bgr: list,
    *,
    imgsz: int = 640,
    conf: float = 0.22,
    model_name: str = "yolov8s.pt",
    dump_zone_y0_frac: float = 0.52,
    preprocess: bool = True,
    min_box_area_frac: float = 0.01,
) -> TruckWindowVision:
    """
    Procesa frames **en orden temporal** con `track` para IDs estables.
    ROI de descarga heurística: centro vertical del bbox del camión en la mitad inferior.
    """
    if not frames_bgr:
        return TruckWindowVision(0.0, 0.0, 0.0, 0.0, False)
    if preprocess:
        frames_bgr = [_clahe(f) for f in frames_bgr]
    model = _load_model(model_name)
    results = model.track(
        source=frames_bgr,
        imgsz=imgsz,
        conf=conf,
        classes=[7],
        persist=True,
        stream=False,
        verbose=False,
        device="cpu",
    )
    if not isinstance(results, list):
        results = list(results)

    pres = []
    confs: list[float] = []
    ids: list[int | None] = []
    dump_hits: list[int] = []

    for frame, res in zip(frames_bgr, results):
        boxes = getattr(res, "boxes", None)
        h, w = int(frame.shape[0]) or 1, int(frame.shape[1]) or 1
        if boxes is None or len(boxes) == 0:
            pres.append(0)
            continue
        valid_idx = _valid_box_indices(boxes, h, w, min_box_area_frac)
        if not valid_idx:
            pres.append(0)
            continue
        pres.append(1)
        conf_np = boxes.conf.cpu().numpy() if boxes.conf is not None else np.array([])
        valid_confs = conf_np[valid_idx] if conf_np.size else np.array([])
        j_local = int(np.argmax(valid_confs)) if valid_confs.size else 0
        j = valid_idx[j_local]
        c = float(np.max(valid_confs)) if valid_confs.size else 0.0
        confs.append(c)
        tid = None
        if boxes.id is not None and len(boxes.id):
            tid_arr = boxes.id.cpu().numpy()
            if j < len(tid_arr):
                tid = int(tid_arr[j])
        ids.append(tid)
        xyxy = boxes.xyxy.cpu().numpy()
        x1, y1, x2, y2 = xyxy[j]
        cy = 0.5 * (float(y1) + float(y2)) / float(max(h, 1))
        dump_hits.append(1 if cy >= dump_zone_y0_frac else 0)

    pr = float(np.mean(pres)) if pres else 0.0
    mc = float(np.mean(confs)) if confs else 0.0
    nonempty = [i for i in ids if i is not None]
    stab = 0.0
    if nonempty:
        vals, counts = np.unique(nonempty, return_counts=True)
        stab = float(np.max(counts) / max(len(nonempty), 1))
    dz = float(np.mean(dump_hits)) if dump_hits else 0.0
    any_t = pr > 0.01
    return TruckWindowVision(pr, mc, stab, dz, any_t)
