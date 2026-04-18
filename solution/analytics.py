"""
Post-hoc analytics: score operador, malas prácticas, logística y predicción.
Entrada: cycles[] y kpis{} del pipeline batch (report.json compatible).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np


# ── Dataclasses de resultado ──────────────────────────────────────────────────

@dataclass
class ScoreBreakdown:
    valid_load_score: float      # % ciclos con carga válida (precisión)
    utilization_score: float     # % tiempo activo IMU vs timeline
    consistency_score: float     # 1 - anomaly_score medio × 100
    efficiency_score: float      # duración media vs benchmark 30 s


@dataclass
class OperatorScore:
    score: int                   # 0-100
    level: str                   # bajo | medio | alto
    main_problem: str
    breakdown: ScoreBreakdown


@dataclass
class BadPractice:
    type: str
    count: int
    cycle_ids: list[int]
    recommendation: str
    severity: str                # low | medium | high


@dataclass
class FlowInsights:
    truck_availability_pct: float
    mean_wait_between_loads_s: float
    max_wait_between_loads_s: float
    bottleneck: str
    recommendation: str


@dataclass
class ProductivityPrediction:
    cycles_per_hour_current: float
    cycles_per_hour_projected: float
    confidence_interval: list[float]
    trend: str                   # stable | improving | declining
    warning: str | None


@dataclass
class AnalyticsResult:
    operator_score: OperatorScore
    bad_practices: list[BadPractice]
    flow_insights: FlowInsights
    productivity_prediction: ProductivityPrediction

    def to_dict(self) -> dict:
        return {
            "operator_score": asdict(self.operator_score),
            "bad_practices": [asdict(b) for b in self.bad_practices],
            "flow_insights": asdict(self.flow_insights),
            "productivity_prediction": asdict(self.productivity_prediction),
        }


# ── Score operador ────────────────────────────────────────────────────────────

def _operator_score(kpis: dict, cycles: list[dict]) -> OperatorScore:
    n = max(int(kpis.get("cycles_total", len(cycles))), 1)
    timeline = max(float(kpis.get("timeline_span_s", 1.0)), 1.0)
    active = float(kpis.get("imu_active_time_s", 0.0))

    # Componente 1: % ciclos con carga válida (0-100)
    valid_load_score = float(kpis.get("valid_cycle_precision_pct", 0.0))

    # Componente 2: utilización del tiempo IMU (0-100)
    utilization_score = float(np.clip(100.0 * active / timeline, 0.0, 100.0))

    # Componente 3: consistencia — inversa del anomaly_score medio (0-100)
    anomaly_scores = [float(c.get("anomaly_score", 0.5) or 0.5) for c in cycles]
    mean_anomaly = float(np.mean(anomaly_scores)) if anomaly_scores else 0.5
    consistency_score = float(np.clip((1.0 - mean_anomaly) * 100.0, 0.0, 100.0))

    # Componente 4: eficiencia de duración (benchmark 30 s)
    loads = [c for c in cycles if c.get("valid_cycle_precision")]
    if loads:
        mean_dur = float(np.mean([float(c["duration_s"]) for c in loads]))
        dev = abs(mean_dur - 30.0) / 30.0
        efficiency_score = float(np.clip((1.0 - dev) * 100.0, 0.0, 100.0))
    else:
        efficiency_score = 0.0

    score = int(round(float(np.clip(
        valid_load_score * 0.35 + utilization_score * 0.25
        + consistency_score * 0.20 + efficiency_score * 0.20,
        0.0, 100.0,
    ))))

    level = "alto" if score >= 75 else ("medio" if score >= 50 else "bajo")

    components = {
        "Carga válida baja": valid_load_score,
        "Baja utilización del tiempo": utilization_score,
        "Movimientos inconsistentes": consistency_score,
        "Duración de ciclos irregular": efficiency_score,
    }
    worst_key = min(components, key=lambda k: components[k])
    main_problem = f"{worst_key} ({components[worst_key]:.0f}/100)"

    return OperatorScore(
        score=score,
        level=level,
        main_problem=main_problem,
        breakdown=ScoreBreakdown(
            valid_load_score=round(valid_load_score, 1),
            utilization_score=round(utilization_score, 1),
            consistency_score=round(consistency_score, 1),
            efficiency_score=round(efficiency_score, 1),
        ),
    )


# ── Detección de malas prácticas ──────────────────────────────────────────────

def _detect_bad_practices(cycles: list[dict], kpis: dict) -> list[BadPractice]:
    practices: list[BadPractice] = []

    # 1. Movimiento de alta energía sin carga validada
    high_no_load = [
        c for c in cycles
        if str(c.get("hmm_state_name", "")).startswith(("E3", "E4"))
        and not c.get("valid_cycle_precision")
    ]
    if high_no_load:
        practices.append(BadPractice(
            type="unnecessary_motion",
            count=len(high_no_load),
            cycle_ids=[int(c["cycle_id"]) for c in high_no_load],
            recommendation="Reducir giro o movimiento de alta energía sin camión posicionado",
            severity="high" if len(high_no_load) >= 3 else "medium",
        ))

    # 2. Descarga fuera de tolva (ciclo válido pero dump_zone bajo)
    def _dump(c: dict) -> float:
        return max(
            float(c.get("dump_zone_hit_ratio_right", 0) or 0),
            float(c.get("dump_zone_hit_ratio_left", 0) or 0),
        )

    misaligned = [c for c in cycles if c.get("valid_cycle_precision") and _dump(c) < 0.20]
    if misaligned:
        practices.append(BadPractice(
            type="dump_misalignment",
            count=len(misaligned),
            cycle_ids=[int(c["cycle_id"]) for c in misaligned],
            recommendation="Mejorar alineación sobre tolva del camión al descargar",
            severity="medium",
        ))

    # 3. Jerk excesivo repetitivo
    jerk_vals = [int(c.get("n_jerk_peaks", 0) or 0) for c in cycles]
    if len(jerk_vals) >= 3:
        j_mean = float(np.mean(jerk_vals))
        j_std = float(np.std(jerk_vals))
        thresh = j_mean + 1.5 * j_std
        rough = [c for c, jp in zip(cycles, jerk_vals) if jp > thresh and thresh > 0]
        if len(rough) >= 2:
            practices.append(BadPractice(
                type="high_jerk_motion",
                count=len(rough),
                cycle_ids=[int(c["cycle_id"]) for c in rough],
                recommendation="Suavizar maniobras de giro y elevación para reducir desgaste mecánico",
                severity="low",
            ))

    # 4. Detecciones débiles: valid_cycle pero no valid_cycle_precision en exceso
    weak = [c for c in cycles if c.get("valid_cycle") and not c.get("valid_cycle_precision")]
    if len(weak) > max(1, len(cycles) * 0.25):
        practices.append(BadPractice(
            type="weak_truck_detections",
            count=len(weak),
            cycle_ids=[int(c["cycle_id"]) for c in weak],
            recommendation="Revisar ángulo de cámara o polvo/oclusión: detecciones inconsistentes entre frame y ventana",
            severity="medium",
        ))

    return practices


# ── Insights logísticos ───────────────────────────────────────────────────────

def _flow_insights(cycles: list[dict], kpis: dict) -> FlowInsights:
    timeline = max(float(kpis.get("timeline_span_s", 1.0)), 1.0)
    active = float(kpis.get("imu_active_time_s", 0.0))

    valid_loads = sorted(
        [c for c in cycles if c.get("valid_cycle_precision")],
        key=lambda c: float(c.get("start_s", 0)),
    )
    valid_active_s = sum(float(c["duration_s"]) for c in valid_loads)
    truck_pct = round(100.0 * valid_active_s / timeline, 1)

    wait_times: list[float] = []
    for i in range(1, len(valid_loads)):
        gap = float(valid_loads[i]["start_s"]) - float(valid_loads[i - 1]["end_s"])
        if gap > 0:
            wait_times.append(gap)

    mean_wait = round(float(np.mean(wait_times)), 1) if wait_times else 0.0
    max_wait = round(float(np.max(wait_times)), 1) if wait_times else 0.0
    utilization = 100.0 * active / timeline
    valid_pct = float(kpis.get("valid_cycle_precision_pct", 0.0))

    if truck_pct < 50:
        bottleneck = "truck_availability"
        rec = (
            f"Camión disponible solo {truck_pct:.0f}% del tiempo activo. "
            "Considerar aumentar flota o reducir tiempos de posicionamiento."
        )
    elif utilization < 60:
        bottleneck = "shovel_idle_time"
        rec = (
            f"Pala inactiva {100 - utilization:.0f}% del tiempo. "
            "Revisar tiempos de espera entre ciclos."
        )
    elif valid_pct < 50:
        bottleneck = "detection_alignment"
        rec = (
            f"Solo {valid_pct:.0f}% de ciclos con carga validada. "
            "Revisar alineación IMU-video y posición de cámara."
        )
    else:
        bottleneck = "none_detected"
        rec = "Flujo pala-camión dentro de rangos normales."

    return FlowInsights(
        truck_availability_pct=truck_pct,
        mean_wait_between_loads_s=mean_wait,
        max_wait_between_loads_s=max_wait,
        bottleneck=bottleneck,
        recommendation=rec,
    )


# ── Predicción de productividad ───────────────────────────────────────────────

def _predict_productivity(cycles: list[dict], kpis: dict) -> ProductivityPrediction:
    valid_loads = sorted(
        [c for c in cycles if c.get("valid_cycle_precision")],
        key=lambda c: float(c.get("start_s", 0)),
    )

    if len(valid_loads) < 2:
        return ProductivityPrediction(
            cycles_per_hour_current=0.0,
            cycles_per_hour_projected=0.0,
            confidence_interval=[0.0, 0.0],
            trend="stable",
            warning="Datos insuficientes para proyección (< 2 ciclos válidos).",
        )

    window = max(2, min(5, len(valid_loads) // 2))
    rates: list[float] = []
    for i in range(len(valid_loads) - window + 1):
        w = valid_loads[i : i + window]
        span = float(w[-1]["end_s"]) - float(w[0]["start_s"])
        if span > 0:
            rates.append(window / span * 3600.0)

    if not rates:
        return ProductivityPrediction(
            cycles_per_hour_current=0.0,
            cycles_per_hour_projected=0.0,
            confidence_interval=[0.0, 0.0],
            trend="stable",
            warning="No se pudo calcular tasa de productividad.",
        )

    current = round(rates[-1], 2)
    mean_r = float(np.mean(rates))
    std_r = float(np.std(rates)) if len(rates) > 1 else 0.0
    ci = [round(max(0.0, mean_r - 1.5 * std_r), 2), round(mean_r + 1.5 * std_r, 2)]

    if len(rates) >= 3:
        slope = float(np.polyfit(np.arange(len(rates), dtype=float), rates, 1)[0])
        projected = round(max(0.0, current + slope * (len(rates) / 2.0)), 2)
        trend = (
            "improving" if slope > 0.1 * mean_r
            else ("declining" if slope < -0.1 * mean_r else "stable")
        )
    else:
        projected = round(current, 2)
        trend = "stable"

    warning: str | None = None
    if trend == "declining":
        warning = f"Ritmo en descenso: {current:.1f} -> {projected:.1f} ciclos/h proyectados."
    elif current < 2.0 and len(valid_loads) >= 3:
        warning = f"Ritmo bajo: {current:.1f} ciclos/h en ultima ventana."

    # Limitacion: IC amplio indica pocos datos o alta variabilidad (estacionariedad no garantizada)
    ci_span = ci[1] - ci[0]
    if ci_span > max(current * 1.5, 5.0):
        ci_note = (
            f"IC amplio ({ci[0]:.1f}-{ci[1]:.1f} c/h): pocas cargas para proyeccion confiable. "
            "Aumentar ventana de datos o esperar mas ciclos."
        )
        warning = f"{warning} | {ci_note}" if warning else ci_note

    return ProductivityPrediction(
        cycles_per_hour_current=current,
        cycles_per_hour_projected=projected,
        confidence_interval=ci,
        trend=trend,
        warning=warning,
    )


# ── Punto de entrada ──────────────────────────────────────────────────────────

def run_analytics(cycles: list[dict], kpis: dict) -> AnalyticsResult:
    """Ejecuta todos los módulos y retorna AnalyticsResult serializable."""
    return AnalyticsResult(
        operator_score=_operator_score(kpis, cycles),
        bad_practices=_detect_bad_practices(cycles, kpis),
        flow_insights=_flow_insights(cycles, kpis),
        productivity_prediction=_predict_productivity(cycles, kpis),
    )
