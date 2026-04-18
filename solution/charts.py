"""Genera gráficos matplotlib para el reporte de productividad minera."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np

_C_VALID_P = "#27ae60"
_C_VALID_L = "#f39c12"
_C_INVALID = "#e74c3c"
_C_DEAD = "#95a5a6"
_C_IMU = "#2c3e50"
_C_VIDEO = "#3498db"
_C_CORR = "#9b59b6"

CHART_TITLES = {
    "imu_timeline": "1. Serie temporal IMU con ciclos detectados",
    "duration_hist": "2. Distribución de duración de ciclos",
    "timeline_gantt": "3. Timeline operativo: actividad vs tiempo muerto",
    "validation_bars": "4. Estado de validación de ciclos",
    "sync_chart": "5. Sincronización IMU ↔ Video",
    "tracking_quality": "6. Métricas de tracking por ciclo",
    "analytics_overview": "7. Desempeño del operador y productividad",
}

CHART_NOTES = {
    "imu_timeline": (
        "Verde = ciclo con camión validado (precisión). Naranja = camión detectado en frame central. "
        "Rojo = segmento IMU sin validación visual. "
        "Los picos de aceleración corresponden a eventos de movimiento de la pala."
    ),
    "duration_hist": (
        "Distribución de duración de los ciclos detectados por IMU. "
        "Ciclos muy cortos pueden ser ruido; ciclos muy largos pueden ser repositionamiento. "
        "La media y mediana indican el tiempo típico del ciclo de carguío."
    ),
    "timeline_gantt": (
        "Vista temporal completa. La fila 'Ciclos' muestra cada segmento IMU coloreado por validación. "
        "La fila 'Actividad' muestra el balance total entre tiempo activo IMU y tiempo muerto. "
        "El tiempo muerto es el tiempo fuera de todos los segmentos detectados."
    ),
    "validation_bars": (
        "Resumen de validación en dos niveles: "
        "'frame' = camión detectado en el frame central del segmento; "
        "'precisión' = validación más estricta con tracking multi-frame + ROI de tolva. "
        "La diferencia entre ambos niveles indica ciclos con detección débil que requieren revisión."
    ),
    "sync_chart": (
        "Panel superior: señal IMU (desplazada por el offset estimado) vs movimiento del video. "
        "La alineación correcta muestra los picos superpuestos. "
        "Panel inferior: función de correlación cruzada; el pico máximo determina el offset óptimo IMU→video."
    ),
    "tracking_quality": (
        "Métricas de tracking multi-frame por ciclo. "
        "Presencia: fracción de frames con camión detectado (umbral 0.34). "
        "Estabilidad: consistencia del ID de track entre frames (umbral 0.45). "
        "Zona descarga: fracción de detecciones en ROI inferior (tolva) (umbral 0.28). "
        "Fondo verde = validado precisión, naranja = validado frame, rojo = sin validación."
    ),
    "analytics_overview": (
        "Panel izquierdo: desglose del score de desempeño del operador (0-100) por componente. "
        "Verde ≥ 75, naranja 50-74, rojo < 50. "
        "Panel derecho: ritmo de productividad (cargas válidas/hora) en ventana móvil "
        "con línea de proyección basada en tendencia reciente."
    ),
}


def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _save_and_close(fig, charts: dict, name: str, outputs_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    b64 = _to_b64(fig)
    charts[name] = b64
    (outputs_dir / f"chart_{name}.png").write_bytes(base64.b64decode(b64))
    plt.close(fig)


def generate_charts(
    outputs_dir: Path,
    t_imu: np.ndarray,
    acc: np.ndarray,
    cycles: list[dict],
    kpis: dict,
    align,
    offset_s: float,
) -> dict[str, str]:
    """Genera hasta 5 gráficos PNG. Retorna {nombre: base64_str}. Falla silenciosamente."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception:
        return {}

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8f9fa",
            "axes.grid": True,
            "grid.color": "#dee2e6",
            "grid.alpha": 0.55,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    charts: dict[str, str] = {}
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. IMU TIMELINE WITH CYCLES ──────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(14, 4))
        mag = np.linalg.norm(acc, axis=1)
        ax.plot(t_imu, mag, color=_C_IMU, linewidth=0.65, alpha=0.9, zorder=3)

        for c in cycles:
            s0, s1 = float(c["start_s"]), float(c["end_s"])
            if c.get("valid_cycle_precision"):
                color, alpha = _C_VALID_P, 0.28
            elif c.get("valid_cycle"):
                color, alpha = _C_VALID_L, 0.26
            else:
                color, alpha = _C_INVALID, 0.16
            ax.axvspan(s0, s1, color=color, alpha=alpha, zorder=1)

        handles = [
            mpatches.Patch(facecolor=_C_VALID_P, alpha=0.7, label="Válido (precisión)"),
            mpatches.Patch(facecolor=_C_VALID_L, alpha=0.7, label="Válido (frame)"),
            mpatches.Patch(facecolor=_C_INVALID, alpha=0.5, label="Sin camión"),
            plt.Line2D([0], [0], color=_C_IMU, linewidth=1.5, label="Magnitud acc."),
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)
        ax.set_xlabel("Tiempo IMU (s)")
        ax.set_ylabel("m/s²")
        ax.set_title(
            f"Serie temporal IMU — {len(cycles)} ciclos detectados",
            fontsize=14,
            fontweight="bold",
        )
        _save_and_close(fig, charts, "imu_timeline", outputs_dir)
    except Exception:
        pass

    # ── 2. CYCLE DURATION HISTOGRAM ──────────────────────────────────────────
    try:
        durs = [float(c["duration_s"]) for c in cycles] if cycles else []
        fig, ax = plt.subplots(figsize=(8, 5))
        if durs:
            n_bins = min(20, max(5, len(durs) // 2 + 1))
            ax.hist(
                durs,
                bins=n_bins,
                color=_C_VIDEO,
                edgecolor="white",
                linewidth=0.8,
                alpha=0.85,
            )
            mu = float(np.mean(durs))
            med = float(np.median(durs))
            std = float(np.std(durs))
            ax.axvline(mu, color=_C_INVALID, linewidth=2, linestyle="--", label=f"Media: {mu:.1f}s")
            ax.axvline(
                med, color=_C_VALID_P, linewidth=2, linestyle="-.", label=f"Mediana: {med:.1f}s"
            )
            ax.legend(fontsize=11)
            ax.set_title(
                f"Distribución de duración de ciclos  (n={len(durs)},  σ={std:.1f}s,  "
                f"rango [{min(durs):.0f}–{max(durs):.0f}]s)",
                fontsize=12,
                fontweight="bold",
            )
        else:
            ax.set_title("Sin ciclos", fontsize=12)
        ax.set_xlabel("Duración (s)")
        ax.set_ylabel("Cantidad de ciclos")
        _save_and_close(fig, charts, "duration_hist", outputs_dir)
    except Exception:
        pass

    # ── 3. TIMELINE GANTT ────────────────────────────────────────────────────
    try:
        timeline_end = float(
            kpis.get("timeline_span_s", float(t_imu[-1]) if len(t_imu) else 1.0)
        )
        active_s = float(
            kpis.get("imu_active_time_s", sum(float(c["duration_s"]) for c in cycles))
        )
        dead_s = max(0.0, timeline_end - active_s)
        pct_util = 100.0 * active_s / max(timeline_end, 1.0)

        fig, ax = plt.subplots(figsize=(14, 3.5))
        row_h = 0.55

        # Ciclos row
        ax.barh(
            0, timeline_end, height=row_h, color="#ecf0f1", edgecolor="#bdc3c7", linewidth=0.4, zorder=1
        )
        for c in cycles:
            s0 = float(c["start_s"])
            dur = float(c["duration_s"])
            if c.get("valid_cycle_precision"):
                color = _C_VALID_P
            elif c.get("valid_cycle"):
                color = _C_VALID_L
            else:
                color = _C_INVALID
            ax.barh(0, dur, left=s0, height=row_h, color=color, alpha=0.85, zorder=2)

        # Resumen row
        ax.barh(
            1,
            active_s,
            height=row_h,
            color=_C_VIDEO,
            alpha=0.75,
            label=f"Activo IMU: {active_s:.0f}s ({pct_util:.0f}%)",
            zorder=2,
        )
        ax.barh(
            1,
            dead_s,
            left=active_s,
            height=row_h,
            color=_C_DEAD,
            alpha=0.55,
            label=f"Tiempo muerto: {dead_s:.0f}s ({100-pct_util:.0f}%)",
            zorder=2,
        )

        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Ciclos", "Actividad"], fontsize=11)
        ax.set_xlim(0, timeline_end * 1.005)
        ax.set_ylim(-0.6, 1.7)
        ax.set_xlabel("Tiempo (s)")
        ax.legend(loc="upper right", fontsize=10, framealpha=0.92)
        ax.set_title(
            f"Timeline operativo — {len(cycles)} ciclos | Utilización IMU {pct_util:.1f}%",
            fontsize=13,
            fontweight="bold",
        )
        _save_and_close(fig, charts, "timeline_gantt", outputs_dir)
    except Exception:
        pass

    # ── 4. VALIDATION BAR CHART ──────────────────────────────────────────────
    try:
        n_total = int(kpis.get("cycles_total", len(cycles)))
        n_valid_l = sum(1 for c in cycles if c.get("valid_cycle"))
        n_valid_p = int(
            kpis.get(
                "truck_load_cycles_count_precision",
                sum(1 for c in cycles if c.get("valid_cycle_precision")),
            )
        )
        n_invalid = n_total - n_valid_l

        fig, ax = plt.subplots(figsize=(8, 5))
        labels = ["Total\nciclos", "Válidos\nframe", "Válidos\nprecisión", "Sin\ncamión"]
        values = [n_total, n_valid_l, n_valid_p, n_invalid]
        colors = [_C_VIDEO, _C_VALID_L, _C_VALID_P, _C_INVALID]

        bars = ax.bar(
            labels, values, color=colors, edgecolor="white", linewidth=0.8, width=0.55, zorder=3
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(max(values) * 0.012, 0.2),
                str(val),
                ha="center",
                va="bottom",
                fontsize=15,
                fontweight="bold",
                color="#2c3e50",
            )
        if n_total > 0:
            for bar, val in zip(bars, values):
                pct = 100.0 * val / n_total
                if pct > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() / 2,
                        f"{pct:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white",
                        fontweight="bold",
                    )

        ax.set_ylabel("Cantidad de ciclos")
        ax.set_ylim(0, max(max(values) * 1.22, 1))
        ax.set_title("Estado de validación de ciclos de carguío", fontsize=14, fontweight="bold")
        _save_and_close(fig, charts, "validation_bars", outputs_dir)
    except Exception:
        pass

    # ── 5. IMU-VIDEO SYNC CHART ──────────────────────────────────────────────
    try:
        from scipy import signal as sp_signal

        fig, (ax_sig, ax_corr) = plt.subplots(2, 1, figsize=(12, 7))
        grid = align.imu_binned_times
        tv = align.video_motion_times

        # IMU energy on grid (normalized)
        mag_full = np.linalg.norm(acc, axis=1)
        imu_e = getattr(align, "imu_binned_values", None)
        if imu_e is None or len(imu_e) != len(grid):
            imu_e = np.interp(grid, t_imu, mag_full)
        imu_norm = (imu_e - np.mean(imu_e)) / (np.std(imu_e) + 1e-6)

        # Video motion on grid (normalized)
        vm_raw = getattr(align, "video_motion_values", None)
        if vm_raw is not None and len(vm_raw) == len(tv) and len(tv) > 1:
            vm_grid = np.interp(grid, tv, vm_raw)
        else:
            vm_grid = np.zeros_like(grid)
        vm_norm = (vm_grid - np.mean(vm_grid)) / (np.std(vm_grid) + 1e-6)

        # Aligned signals
        ax_sig.plot(
            grid + offset_s,
            imu_norm,
            color=_C_INVALID,
            linewidth=1.5,
            alpha=0.9,
            label=f"IMU (desplazado {offset_s:+.3f}s)",
        )
        ax_sig.plot(
            grid, vm_norm, color=_C_VIDEO, linewidth=1.5, alpha=0.85, label="Movimiento video"
        )
        ax_sig.set_xlabel("Tiempo (s)")
        ax_sig.set_ylabel("Energía (normalizada)")
        ax_sig.set_title(
            f"Señales alineadas  |  offset = {offset_s:.3f}s  |  corr = {align.correlation_peak:.3f}",
            fontsize=12,
            fontweight="bold",
        )
        ax_sig.legend(fontsize=10)

        # Cross-correlation
        lag_bins = min(40, len(grid) // 4)
        corr_full = sp_signal.correlate(vm_norm, imu_norm, mode="full", method="fft")
        mid = len(imu_norm) - 1
        lo = max(0, mid - lag_bins)
        hi = min(len(corr_full), mid + lag_bins + 1)
        seg = corr_full[lo:hi]
        dt = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
        n_left = mid - lo
        lags_s = np.arange(-n_left, len(seg) - n_left) * dt
        seg_norm = seg / (len(imu_norm) + 1e-6)

        ax_corr.plot(lags_s, seg_norm, color=_C_CORR, linewidth=1.8)
        ax_corr.fill_between(lags_s, 0, seg_norm, alpha=0.15, color=_C_CORR)
        ax_corr.axvline(
            offset_s,
            color=_C_INVALID,
            linewidth=2,
            linestyle="--",
            label=f"Offset óptimo = {offset_s:.3f}s",
        )
        ax_corr.axvline(0, color=_C_IMU, linewidth=1, linestyle=":", alpha=0.4, label="Lag = 0")
        ax_corr.set_xlabel("Lag (s)")
        ax_corr.set_ylabel("Correlación")
        ax_corr.set_title(
            f"Correlación cruzada IMU–Video  |  pico = {align.correlation_peak:.3f}",
            fontsize=12,
            fontweight="bold",
        )
        ax_corr.legend(fontsize=10)

        fig.suptitle("Sincronización IMU ↔ Video", fontsize=14, fontweight="bold", y=1.01)
        _save_and_close(fig, charts, "sync_chart", outputs_dir)
    except Exception:
        pass

    # ── 6. TRACKING QUALITY PER CYCLE ────────────────────────────────────────
    try:
        if cycles:
            def _tv(c: dict, kr: str, kl: str) -> float:
                return max(float(c.get(kr, 0) or 0), float(c.get(kl, 0) or 0))

            ids = [c["cycle_id"] for c in cycles]
            pres = [_tv(c, "truck_presence_ratio_track_right", "truck_presence_ratio_track_left") for c in cycles]
            stab = [_tv(c, "truck_track_stability_right", "truck_track_stability_left") for c in cycles]
            dump = [_tv(c, "dump_zone_hit_ratio_right", "dump_zone_hit_ratio_left") for c in cycles]

            fig, (ax_main, ax_conf) = plt.subplots(
                2, 1, figsize=(14, 6), gridspec_kw={"height_ratios": [3, 1]}
            )

            x = np.arange(len(ids))

            # Fondo por estado de validación
            for i, c in enumerate(cycles):
                if c.get("valid_cycle_precision"):
                    bg = _C_VALID_P
                elif c.get("valid_cycle"):
                    bg = _C_VALID_L
                else:
                    bg = _C_INVALID
                for a in (ax_main, ax_conf):
                    a.axvspan(i - 0.5, i + 0.5, alpha=0.10, color=bg, zorder=0)

            # Líneas de métricas
            ax_main.plot(x, pres, "o-", color="#3498db", linewidth=1.8, markersize=5, label="Presencia")
            ax_main.plot(x, stab, "s-", color="#9b59b6", linewidth=1.8, markersize=5, label="Estabilidad track")
            ax_main.plot(x, dump, "^-", color="#e67e22", linewidth=1.8, markersize=5, label="Zona descarga")

            # Umbrales de validación
            ax_main.axhline(0.34, color="#3498db", linewidth=1, linestyle="--", alpha=0.55, label="Umbral presencia (0.34)")
            ax_main.axhline(0.45, color="#9b59b6", linewidth=1, linestyle="--", alpha=0.55, label="Umbral estabilidad (0.45)")
            ax_main.axhline(0.28, color="#e67e22", linewidth=1, linestyle="--", alpha=0.55, label="Umbral zona desc. (0.28)")

            ax_main.set_ylabel("Ratio  [0 – 1]")
            ax_main.set_ylim(-0.05, 1.10)
            n_window = kpis.get("vision_window_frames", "?")
            model_lbl = kpis.get("vision_model", "")
            ax_main.set_title(
                f"Métricas de tracking por ciclo  |  ventana={n_window} frames  |  modelo={model_lbl}",
                fontsize=13,
                fontweight="bold",
            )
            ax_main.legend(loc="upper right", fontsize=9, ncol=3, framealpha=0.92)
            ax_main.set_xticks(x)
            ax_main.set_xticklabels([])

            # Sub-panel: confianza media por ciclo (barras)
            conf_r = [float(c.get("truck_conf_right", 0) or 0) for c in cycles]
            conf_l = [float(c.get("truck_conf_left", 0) or 0) for c in cycles]
            conf_max = [max(r, l) for r, l in zip(conf_r, conf_l)]
            bar_colors = [
                _C_VALID_P if c.get("valid_cycle_precision") else
                (_C_VALID_L if c.get("valid_cycle") else _C_INVALID)
                for c in cycles
            ]
            ax_conf.bar(x, conf_max, color=bar_colors, alpha=0.75, width=0.6, zorder=2)
            ax_conf.axhline(0.25, color="#555", linewidth=1, linestyle=":", alpha=0.6, label="Conf. mín. (0.25)")
            ax_conf.set_ylabel("Conf.", fontsize=9)
            ax_conf.set_ylim(0, 1.0)
            ax_conf.set_xticks(x)
            ax_conf.set_xticklabels([str(i) for i in ids], fontsize=8, rotation=45 if len(ids) > 20 else 0)
            ax_conf.set_xlabel("ID de ciclo")
            ax_conf.legend(fontsize=8, loc="upper right")

            fig.suptitle("Calidad de detección visual por ciclo", fontsize=14, fontweight="bold", y=1.01)
            _save_and_close(fig, charts, "tracking_quality", outputs_dir)
    except Exception:
        pass

    # ── 7. ANALYTICS OVERVIEW ─────────────────────────────────────────────────
    try:
        breakdown = kpis.get("operator_score_breakdown") or {}
        score = int(kpis.get("operator_score", 0))
        level = str(kpis.get("operator_level", ""))

        fig, (ax_score, ax_prod) = plt.subplots(1, 2, figsize=(14, 5))

        # Panel izquierdo: desglose del score
        bd_labels = ["Carga válida", "Utilización", "Consistencia", "Eficiencia"]
        bd_vals = [
            float(breakdown.get("valid_load_score", 0)),
            float(breakdown.get("utilization_score", 0)),
            float(breakdown.get("consistency_score", 0)),
            float(breakdown.get("efficiency_score", 0)),
        ]
        bd_colors = [
            _C_VALID_P if v >= 75 else (_C_VALID_L if v >= 50 else _C_INVALID)
            for v in bd_vals
        ]
        bars = ax_score.barh(bd_labels, bd_vals, color=bd_colors, height=0.45, zorder=2)
        for bar, val in zip(bars, bd_vals):
            ax_score.text(
                min(val + 1.5, 96), bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}", va="center", fontsize=12, fontweight="bold", color="#2c3e50",
            )
        ax_score.axvline(75, color="#aaa", linewidth=1, linestyle="--", alpha=0.5, label="Meta alta (75)")
        ax_score.axvline(50, color="#ccc", linewidth=1, linestyle=":",  alpha=0.5, label="Meta media (50)")
        ax_score.set_xlim(0, 115)
        ax_score.legend(fontsize=8, loc="lower right")
        score_color = _C_VALID_P if score >= 75 else (_C_VALID_L if score >= 50 else _C_INVALID)
        ax_score.set_title(
            f"Score operador: {score}/100  |  Nivel: {level}",
            fontsize=13, fontweight="bold", color=score_color,
        )
        ax_score.set_xlabel("Puntuación (0-100)")

        # Panel derecho: productividad rolling
        valid_loads = sorted(
            [c for c in cycles if c.get("valid_cycle_precision")],
            key=lambda c: float(c.get("start_s", 0)),
        )
        if len(valid_loads) >= 3:
            win = max(2, min(5, len(valid_loads) // 2))
            rt, rv = [], []
            for i in range(len(valid_loads) - win + 1):
                w = valid_loads[i : i + win]
                span = float(w[-1]["end_s"]) - float(w[0]["start_s"])
                if span > 0:
                    rt.append((float(w[0]["start_s"]) + float(w[-1]["end_s"])) / 2)
                    rv.append(win / span * 3600.0)
            if rt:
                ax_prod.plot(rt, rv, "o-", color=_C_VIDEO, linewidth=2, markersize=5, label="Ritmo actual")
                ax_prod.fill_between(rt, 0, rv, alpha=0.12, color=_C_VIDEO)
                proj = float(kpis.get("cycles_per_hour_projected", rv[-1]))
                trend = str(kpis.get("productivity_trend", "stable"))
                proj_color = _C_VALID_P if trend == "improving" else (_C_INVALID if trend == "declining" else _C_VIDEO)
                ax_prod.axhline(
                    proj, color=proj_color, linewidth=1.8, linestyle="--",
                    label=f"Proyección: {proj:.1f} c/h ({trend})",
                )
                ax_prod.legend(fontsize=9, loc="upper right")
        else:
            ax_prod.text(0.5, 0.5, "Datos insuficientes\n(< 3 cargas válidas)",
                        ha="center", va="center", transform=ax_prod.transAxes, fontsize=11, color="#888")

        ax_prod.set_xlabel("Tiempo (s)")
        ax_prod.set_ylabel("Cargas/hora")
        ax_prod.set_title("Productividad en ventana móvil", fontsize=13, fontweight="bold")
        ax_prod.set_ylim(bottom=0)

        fig.suptitle("Análisis de desempeño del operador", fontsize=14, fontweight="bold", y=1.01)
        _save_and_close(fig, charts, "analytics_overview", outputs_dir)
    except Exception:
        pass

    return charts
