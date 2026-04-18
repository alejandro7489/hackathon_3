from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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


@lru_cache(maxsize=1)
def _load_model(model_name: str = "yolov8n.pt"):
    from ultralytics import YOLO

    return YOLO(model_name)


def detect_truck(
    frame_bgr: np.ndarray,
    *,
    imgsz: int = 416,
    conf: float = 0.25,
    model_name: str = "yolov8n.pt",
) -> TruckDetection:
    """
    COCO class 7 = truck. Filtra otras clases para velocidad en CPU.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return TruckDetection(False, 0.0, 0)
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
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.array([])
    mx = float(np.max(confs)) if confs.size else 0.0
    return TruckDetection(True, mx, int(len(boxes)))


def analyze_truck_window_track(
    frames_bgr: list,
    *,
    imgsz: int = 416,
    conf: float = 0.22,
    model_name: str = "yolov8n.pt",
    dump_zone_y0_frac: float = 0.52,
) -> TruckWindowVision:
    """
    Procesa frames **en orden temporal** con `track` para IDs estables.
    ROI de descarga heurística: centro vertical del bbox del camión en la mitad inferior.
    """
    if not frames_bgr:
        return TruckWindowVision(0.0, 0.0, 0.0, 0.0, False)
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
        h = int(frame.shape[0]) or 1
        if boxes is None or len(boxes) == 0:
            pres.append(0)
            continue
        pres.append(1)
        conf_np = boxes.conf.cpu().numpy() if boxes.conf is not None else np.array([])
        j = int(np.argmax(conf_np)) if conf_np.size else 0
        c = float(np.max(conf_np)) if conf_np.size else 0.0
        confs.append(c)
        tid = None
        if boxes.id is not None and len(boxes.id):
            tid = int(boxes.id.cpu().numpy()[j])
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
