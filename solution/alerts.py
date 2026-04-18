"""
Motor de alertas: genera eventos desde ciclos + KPIs del pipeline.
Diseñado para uso post-hoc (batch) y preparado para ventana deslizante (live).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

# Umbrales por defecto (tunables vía parámetros)
_DEAD_WARN_S = 30.0
_DEAD_CRIT_S = 60.0
_NO_TRUCK_STREAK = 3
_LONG_CYCLE_FACTOR = 2.0     # múltiplo de la media para ciclo "largo"
_LOW_PRES_THRESH = 0.15      # presence_ratio mínima para considerar detección real


@dataclass
class Alert:
    alert_id: str
    severity: str        # info | warning | critical
    message: str
    timestamp_s: float
    value: float
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def generate_alerts(
    cycles: list[dict],
    kpis: dict,
    *,
    dead_warn_s: float = _DEAD_WARN_S,
    dead_crit_s: float = _DEAD_CRIT_S,
    no_truck_streak: int = _NO_TRUCK_STREAK,
    long_cycle_factor: float = _LONG_CYCLE_FACTOR,
    low_pres_thresh: float = _LOW_PRES_THRESH,
) -> list[Alert]:
    """
    Genera alertas sobre el conjunto completo de ciclos.
    Retorna lista ordenada por timestamp_s ascendente.
    """
    if not cycles:
        return []

    alerts: list[Alert] = []
    avg_dur = float(kpis.get("avg_cycle_duration_s", 30.0)) or 30.0
    sorted_c = sorted(cycles, key=lambda c: float(c.get("start_s", 0)))

    # ── 1. Dead time entre ciclos consecutivos ──────────────────────────────
    for i in range(1, len(sorted_c)):
        gap = float(sorted_c[i]["start_s"]) - float(sorted_c[i - 1]["end_s"])
        if gap >= dead_crit_s:
            alerts.append(Alert(
                alert_id="dead_time_critical",
                severity="critical",
                message=f"Inactividad prolongada: {gap:.0f}s sin segmento IMU activo",
                timestamp_s=round(float(sorted_c[i - 1]["end_s"]), 2),
                value=round(gap, 1),
                threshold=dead_crit_s,
            ))
        elif gap >= dead_warn_s:
            alerts.append(Alert(
                alert_id="dead_time_high",
                severity="warning",
                message=f"Espera sin actividad IMU: {gap:.0f}s",
                timestamp_s=round(float(sorted_c[i - 1]["end_s"]), 2),
                value=round(gap, 1),
                threshold=dead_warn_s,
            ))

    # ── 2. Racha de ciclos sin camión validado ──────────────────────────────
    streak = 0
    streak_start = 0.0
    for c in sorted_c:
        if not c.get("valid_cycle_precision"):
            if streak == 0:
                streak_start = float(c.get("start_s", 0))
            streak += 1
        else:
            streak = 0
        if streak >= no_truck_streak:
            alerts.append(Alert(
                alert_id="no_truck_streak",
                severity="warning",
                message=f"{streak} ciclos seguidos sin camión validado (desde t={streak_start:.0f}s)",
                timestamp_s=round(float(c.get("end_s", 0)), 2),
                value=float(streak),
                threshold=float(no_truck_streak),
            ))
            streak = 0  # reset para no repetir alerta

    # ── 3. Ciclo anormalmente largo ─────────────────────────────────────────
    long_thr = avg_dur * long_cycle_factor
    for c in sorted_c:
        dur = float(c.get("duration_s", 0))
        if dur > long_thr:
            alerts.append(Alert(
                alert_id="cycle_too_long",
                severity="info",
                message=f"Ciclo #{c['cycle_id']} largo: {dur:.0f}s (media {avg_dur:.0f}s)",
                timestamp_s=round(float(c.get("start_s", 0)), 2),
                value=round(dur, 1),
                threshold=round(long_thr, 1),
            ))

    # ── 4. Movimiento de alta energía sin carga ─────────────────────────────
    high_no_load = [
        c for c in sorted_c
        if str(c.get("hmm_state_name", "")).startswith(("E3", "E4"))
        and not c.get("valid_cycle_precision")
    ]
    if len(high_no_load) >= 2:
        alerts.append(Alert(
            alert_id="motion_without_load",
            severity="warning",
            message=f"{len(high_no_load)} movimientos de alta energía (E3/E4) sin carga validada",
            timestamp_s=round(float(high_no_load[0].get("start_s", 0)), 2),
            value=float(len(high_no_load)),
            threshold=2.0,
        ))

    # ── 5. Presencia de camión muy baja en ciclos activos ───────────────────
    def _pres(c: dict) -> float:
        return max(
            float(c.get("truck_presence_ratio_track_right", 0) or 0),
            float(c.get("truck_presence_ratio_track_left", 0) or 0),
        )

    low_pres = [c for c in sorted_c if c.get("valid_cycle") and _pres(c) < low_pres_thresh]
    if len(low_pres) >= 2:
        alerts.append(Alert(
            alert_id="low_truck_presence",
            severity="info",
            message=(
                f"{len(low_pres)} ciclos con presencia tracking < {low_pres_thresh:.0%}: "
                "revisar oclusión o polvo"
            ),
            timestamp_s=round(float(low_pres[0].get("start_s", 0)), 2),
            value=float(len(low_pres)),
            threshold=float(low_pres_thresh),
        ))

    alerts.sort(key=lambda a: a.timestamp_s)
    return alerts
