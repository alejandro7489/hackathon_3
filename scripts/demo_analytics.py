"""
Demo de analytics: genera datos sintéticos de una sesión de pala minera y ejecuta
el pipeline completo de imu_features + analytics + alerts, mostrando resultados
en consola y guardando en outputs/demo_analytics.json.

Uso:
    python scripts/demo_analytics.py
    python scripts/demo_analytics.py --seed 42 --n-cycles 12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Asegura imports desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solution.alerts import generate_alerts
from solution.analytics import run_analytics
from solution.imu_features import extract_cycle_features, score_cycles


# ── Generación de datos sintéticos ────────────────────────────────────────────

def _make_imu_session(
    duration_s: float = 900.0,
    hz: float = 50.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    IMU sintético de 15 min a 50 Hz que simula fases de una pala:
      reposo → swing de carga → descarga → reposo → ...
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * hz)
    t = np.linspace(0.0, duration_s, n)

    # Señal base: gravedad + ruido
    acc_base = rng.standard_normal((n, 3)) * 0.3
    acc_base[:, 2] += 9.81  # gravedad en eje Z

    # Patrón cíclico de actividad: seno para simular picos de movimiento
    activity = np.abs(np.sin(2 * np.pi * t / 55.0)) * 6.0
    activity += rng.standard_normal(n) * 0.8
    acc_base[:, 0] += activity

    gyro = rng.standard_normal((n, 3)) * 0.05
    gyro[:, 2] += np.sin(2 * np.pi * t / 55.0) * 0.3  # giro cíclico

    return t, acc_base, gyro


def _make_synthetic_cycles(
    t: np.ndarray,
    n_cycles: int = 10,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """
    Genera ciclos sintéticos con variedad de estados y validaciones.
    Incluye intencionalmente algunos ciclos 'malos' para ejercitar analytics.
    """
    rng = np.random.default_rng(seed)
    timeline = float(t[-1])
    slot = timeline / (n_cycles + 2)  # espacio por ciclo

    hmm_states = ["E0_reposo_bajo", "E1_ligera", "E2_transicion", "E3_carga_swing", "E4_impulso"]
    cycles: list[dict] = []
    t_cursor = slot * 0.3

    for i in range(n_cycles):
        # Duración y gap variables
        dur = rng.uniform(18.0, 45.0)
        gap_after = rng.uniform(5.0, slot * 0.6)

        start = round(t_cursor, 2)
        end = round(t_cursor + dur, 2)
        t_cursor = end + gap_after

        # Estado HMM: ciclos impares suelen tener más energía
        hmm = hmm_states[min(i % 5, 4)]

        # ~70% válidos con precisión, algunos escenarios degradados
        valid_p = rng.random() < 0.70
        valid_f = valid_p or rng.random() < 0.5

        dump = rng.uniform(0.55, 0.95) if valid_p else rng.uniform(0.0, 0.25)
        pres = rng.uniform(0.50, 0.95) if valid_p else rng.uniform(0.05, 0.35)
        stab = rng.uniform(0.45, 0.90) if valid_p else rng.uniform(0.1, 0.45)
        n_jerk = int(rng.integers(1, 5 if valid_p else 12))
        conf = rng.uniform(0.35, 0.85) if valid_p else rng.uniform(0.10, 0.38)
        anomaly = rng.uniform(0.0, 0.3) if valid_p else rng.uniform(0.5, 0.9)
        active_frac = rng.uniform(0.45, 0.85) if valid_p else rng.uniform(0.1, 0.45)

        cycles.append({
            "cycle_id": i + 1,
            "start_s": start,
            "end_s": end,
            "duration_s": round(dur, 3),
            "valid_cycle": bool(valid_f),
            "valid_cycle_precision": bool(valid_p),
            "hmm_state_name": hmm,
            "dominant_hmm_state": hmm_states.index(hmm),
            "dump_zone_hit_ratio_right": round(dump, 4),
            "dump_zone_hit_ratio_left": 0.0,
            "truck_presence_ratio_track_right": round(pres, 4),
            "truck_presence_ratio_track_left": 0.0,
            "truck_track_stability_right": round(stab, 4),
            "truck_track_stability_left": 0.0,
            "truck_conf_right": round(conf, 4),
            "truck_conf_left": 0.0,
            "n_jerk_peaks": n_jerk,
            "anomaly_score": round(anomaly, 4),
            "active_fraction": round(active_frac, 4),
            "imu_confidence": round(rng.uniform(0.3, 0.8), 4),
            "combined_cycle_score": round(rng.uniform(0.3, 0.8), 4),
            "imu_valid_cycle": bool(active_frac >= 0.3),
            "visual_supported_cycle": bool(valid_f),
            "track_camera": "right",
            "video_mid_track_s": round(start + dur / 2, 2),
            "video_mid_right_s": round(start + dur / 2, 2),
            "changepoint_refined": True,
        })

    n_valid = sum(1 for c in cycles if c["valid_cycle_precision"])
    n_valid_f = sum(1 for c in cycles if c["valid_cycle"])
    durs = [c["duration_s"] for c in cycles]
    active = sum(durs)
    avg_dur = float(np.mean(durs))

    kpis = {
        "cycles_total": n_cycles,
        "valid_cycle_precision_pct": round(100.0 * n_valid / n_cycles, 2),
        "valid_cycle_pct": round(100.0 * n_valid_f / n_cycles, 2),
        "timeline_span_s": round(timeline, 2),
        "imu_active_time_s": round(active, 2),
        "dead_time_s": round(max(0.0, timeline - active), 2),
        "avg_cycle_duration_s": round(avg_dur, 3),
        "truck_load_cycles_count_precision": n_valid,
        "mean_duration_per_truck_load_s": round(
            float(np.mean([c["duration_s"] for c in cycles if c["valid_cycle_precision"]])) if n_valid else 0.0, 3
        ),
        "mean_imu_confidence": round(float(np.mean([c["imu_confidence"] for c in cycles])), 4),
        "mean_combined_score": round(float(np.mean([c["combined_cycle_score"] for c in cycles])), 4),
        "anomaly_cycles": int(sum(1 for c in cycles if c["anomaly_score"] > 0.6)),
        "proxy_unnecessary_motion_segments": int(sum(
            1 for c in cycles if c["hmm_state_name"].startswith(("E3", "E4")) and not c["valid_cycle_precision"]
        )),
        "vision_model": "yolov8s.pt",
        "vision_imgsz": 640,
        "vision_window_frames": 9,
    }

    return cycles, kpis


# ── Formateo de resultados ────────────────────────────────────────────────────

_RESET = "\033[0m"
_BOLD  = "\033[1m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED   = "\033[91m"
_CYAN  = "\033[96m"
_GRAY  = "\033[90m"


def _color_score(score: int) -> str:
    c = _GREEN if score >= 75 else (_YELLOW if score >= 50 else _RED)
    return f"{c}{_BOLD}{score}{_RESET}"


def _color_sev(sev: str) -> str:
    c = {"critical": _RED, "warning": _YELLOW, "info": _CYAN}.get(sev, _GRAY)
    return f"{c}{sev.upper()}{_RESET}"


def _bar(val: float, width: int = 30) -> str:
    filled = int(round(val / 100.0 * width))
    c = _GREEN if val >= 75 else (_YELLOW if val >= 50 else _RED)
    return f"{c}{'#' * filled}{'.' * (width - filled)}{_RESET} {val:.0f}"


def _print_section(title: str) -> None:
    print(f"\n{_BOLD}{_CYAN}{'-' * 60}{_RESET}")
    print(f"{_BOLD}  {title}{_RESET}")
    print(f"{_BOLD}{_CYAN}{'-' * 60}{_RESET}")


def print_results(cycles: list[dict], kpis: dict, analytics: dict, alerts: list[dict]) -> None:
    op = analytics["operator_score"]
    bd = op["breakdown"]
    flow = analytics["flow_insights"]
    pred = analytics["productivity_prediction"]
    practices = analytics["bad_practices"]

    # ── Resumen de sesión
    _print_section("SESIÓN IMU")
    print(f"  Ciclos detectados : {kpis['cycles_total']}")
    print(f"  Válidos precisión : {kpis['truck_load_cycles_count_precision']} "
          f"({kpis['valid_cycle_precision_pct']:.1f}%)")
    print(f"  Tiempo activo IMU : {kpis['imu_active_time_s']:.0f}s  |  "
          f"Tiempo muerto: {kpis['dead_time_s']:.0f}s")
    print(f"  Duración media    : {kpis['avg_cycle_duration_s']:.1f}s/ciclo")
    print(f"  Confianza IMU med.: {kpis['mean_imu_confidence']:.3f}  |  "
          f"Score combinado: {kpis['mean_combined_score']:.3f}")

    # ── Score operador
    _print_section("SCORE OPERADOR")
    print(f"  Puntuacion global : {_color_score(op['score'])}/100  ->  nivel {_BOLD}{op['level'].upper()}{_RESET}")
    print(f"  Problema principal: {_YELLOW}{op['main_problem']}{_RESET}\n")
    print(f"  {'Carga válida':20s}  {_bar(bd['valid_load_score'])}")
    print(f"  {'Utilización':20s}  {_bar(bd['utilization_score'])}")
    print(f"  {'Consistencia':20s}  {_bar(bd['consistency_score'])}")
    print(f"  {'Eficiencia':20s}  {_bar(bd['efficiency_score'])}")

    # ── Prácticas detectadas
    _print_section(f"PRÁCTICAS DETECTADAS  ({len(practices)})")
    if not practices:
        print(f"  {_GREEN}[OK] No se detectaron malas practicas.{_RESET}")
    for p in practices:
        ids_str = ", ".join(str(i) for i in p["cycle_ids"][:8])
        if len(p["cycle_ids"]) > 8:
            ids_str += f" +{len(p['cycle_ids'])-8}"
        sev_c = _RED if p["severity"] == "high" else (_YELLOW if p["severity"] == "medium" else _GREEN)
        print(f"  {sev_c}[{p['severity'].upper()}]{_RESET} {p['type'].replace('_',' ').title()}"
              f"  -- {p['count']} ciclos (IDs: {ids_str})")
        print(f"         {_GRAY}-> {p['recommendation']}{_RESET}")

    # ── Logística
    _print_section("LOGÍSTICA PALA–CAMIÓN")
    bt = flow["bottleneck"].replace("_", " ")
    print(f"  Disponibilidad camión  : {flow['truck_availability_pct']:.1f}%")
    print(f"  Espera media / carga   : {flow['mean_wait_between_loads_s']:.1f}s")
    print(f"  Espera máxima          : {flow['max_wait_between_loads_s']:.1f}s")
    print(f"  Cuello de botella      : {_YELLOW}{bt}{_RESET}")
    print(f"  {_GRAY}-> {flow['recommendation']}{_RESET}")

    # ── Predicción
    _print_section("PREDICCIÓN DE PRODUCTIVIDAD")
    trend = pred["trend"]
    arrow = "^" if trend == "improving" else ("v" if trend == "declining" else "->")
    tc = _GREEN if trend == "improving" else (_RED if trend == "declining" else _YELLOW)
    print(f"  Ritmo actual    : {pred['cycles_per_hour_current']:.2f} cargas/h")
    print(f"  Proyeccion      : {tc}{arrow} {pred['cycles_per_hour_projected']:.2f} cargas/h{_RESET}  "
          f"({tc}{trend}{_RESET})")
    print(f"  IC 90%          : [{pred['confidence_interval'][0]:.2f} - {pred['confidence_interval'][1]:.2f}] c/h")
    if pred.get("warning"):
        print(f"  {_YELLOW}[!] {pred['warning']}{_RESET}")
    else:
        print(f"  {_GREEN}[OK] Ritmo estable o en mejora.{_RESET}")

    # ── Alertas
    _print_section(f"ALERTAS  ({len(alerts)})")
    if not alerts:
        print(f"  {_GREEN}[OK] Sin alertas generadas.{_RESET}")
    for a in alerts:
        print(f"  {_color_sev(a['severity'])} [{a['timestamp_s']:>6.0f}s]  "
              f"{a['alert_id']:30s}  {a['message']}")

    print(f"\n{_BOLD}{_CYAN}{'-' * 60}{_RESET}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # Forzar UTF-8 en consolas Windows que usan cp1252 por defecto
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Demo del pipeline de analytics (datos sinteticos).")
    parser.add_argument("--seed", type=int, default=2026, help="Semilla aleatoria (reproducibilidad)")
    parser.add_argument("--n-cycles", type=int, default=10, help="Número de ciclos sintéticos")
    parser.add_argument("--duration", type=float, default=900.0, help="Duración de sesión en segundos")
    parser.add_argument("--no-color", action="store_true", help="Deshabilitar colores ANSI")
    parser.add_argument("--output", type=Path, default=None, help="Ruta JSON de salida (default: outputs/demo_analytics.json)")
    args = parser.parse_args()

    if args.no_color:
        # Deshabilitar colores globalmente
        for name in ["_RESET","_BOLD","_GREEN","_YELLOW","_RED","_CYAN","_GRAY"]:
            globals()[name] = ""

    print(f"\n{_BOLD}{'='*60}")
    print("  JEBI HACKATHON 2026 -- Demo Analytics Pipeline")
    print(f"  seed={args.seed}  ciclos={args.n_cycles}  duracion={args.duration:.0f}s")
    print(f"{'='*60}{_RESET}")

    # 1. IMU sintético
    print("\n[1/4] Generando sesión IMU sintética...")
    t, acc, gyro = _make_imu_session(duration_s=args.duration, seed=args.seed)
    print(f"      {len(t):,} muestras @ {len(t)/args.duration:.0f} Hz")

    # 2. Ciclos y KPIs sintéticos
    print("[2/4] Creando ciclos sintéticos...")
    cycles, kpis = _make_synthetic_cycles(t, n_cycles=args.n_cycles, seed=args.seed)
    print(f"      {len(cycles)} ciclos  |  {kpis['truck_load_cycles_count_precision']} válidos con precisión")

    # 3. Features IMU reales sobre datos sintéticos
    print("[3/4] Extrayendo features IMU por ciclo...")
    raw_feats = [extract_cycle_features(t, acc, gyro, c["start_s"], c["end_s"]) for c in cycles]
    scored_feats = score_cycles(raw_feats)
    for c, f in zip(cycles, scored_feats):
        c["anomaly_score"] = round(f.anomaly_score, 4)
        c["state_consistency"] = round(f.state_consistency, 4)
        c["imu_confidence"] = round(f.imu_confidence, 4)
        c["active_fraction"] = round(f.active_fraction, 4)
        c["n_jerk_peaks"] = f.n_jerk_peaks
        c["combined_cycle_score"] = round(
            0.5 * f.imu_confidence + 0.5 * (1.0 - f.anomaly_score), 4
        )
    kpis["mean_imu_confidence"] = round(float(np.mean([c["imu_confidence"] for c in cycles])), 4)
    kpis["mean_combined_score"] = round(float(np.mean([c["combined_cycle_score"] for c in cycles])), 4)
    kpis["anomaly_cycles"] = int(sum(1 for c in cycles if c["anomaly_score"] > 0.6))

    # 4. Analytics + alertas
    print("[4/4] Ejecutando analytics y motor de alertas...")
    analytics_result = run_analytics(cycles, kpis)
    alert_list = generate_alerts(cycles, kpis)

    analytics_dict = {
        **analytics_result.to_dict(),
        "alerts": [a.to_dict() for a in alert_list],
    }
    kpis["operator_score"] = analytics_result.operator_score.score
    kpis["operator_level"] = analytics_result.operator_score.level
    kpis["n_alerts"] = len(alert_list)

    # Imprimir resultados
    print_results(cycles, kpis, analytics_dict, analytics_dict["alerts"])

    # Guardar JSON
    out_path = args.output or (Path(__file__).resolve().parents[1] / "outputs" / "demo_analytics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "demo_config": {"seed": args.seed, "n_cycles": args.n_cycles, "duration_s": args.duration},
        "kpis": kpis,
        "analytics": analytics_dict,
        "cycles_summary": [
            {k: c[k] for k in (
                "cycle_id","start_s","end_s","duration_s","valid_cycle_precision",
                "hmm_state_name","imu_confidence","anomaly_score","combined_cycle_score",
            )}
            for c in cycles
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Resultados guardados en: {out_path}\n")


if __name__ == "__main__":
    main()
