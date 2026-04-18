from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

try:
    from .charts import CHART_TITLES, CHART_NOTES
except Exception:
    CHART_TITLES: dict = {}
    CHART_NOTES: dict = {}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_cycles_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame(
            columns=[
                "cycle_id",
                "start_s",
                "end_s",
                "duration_s",
                "truck_right",
                "truck_left",
                "valid_cycle",
            ]
        ).to_csv(path, index=False)
    else:
        pd.DataFrame(rows).to_csv(path, index=False)


def write_html_report(
    path: Path,
    summary: dict,
    cycles: list[dict],
    charts: dict[str, str] | None = None,
) -> None:
    kpi = summary.get("kpis", {})
    vg = summary.get("verification_guide") or {}
    recs = summary.get("operator_recommendations", [])
    charts_data = charts or {}

    rows_html = _build_rows_html(cycles)
    rec_html = "".join("<li>" + _html_escape(str(x)) + "</li>" for x in recs)
    title = _html_escape(str(summary.get("title", "Reporte de productividad")))
    charts_html = _build_charts_html(charts_data)

    kpi_html = _build_kpi_html(kpi)
    pasos_html = "".join(
        "<li>" + _html_escape(str(x)) + "</li>" for x in vg.get("pasos_recomendados", [])
    )

    body = (
        "<!doctype html>\n"
        '<html lang="es">\n'
        "<head>\n"
        '  <meta charset="utf-8"/>\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        "  <title>" + title + "</title>\n"
        "  <style>\n"
        "    body { font-family: system-ui, sans-serif; margin: 24px; color: #111; background: #fff; }\n"
        "    h1 { font-size: 22px; color: #2c3e50; margin-bottom: 6px; }\n"
        "    h2 { font-size: 17px; color: #2c3e50; border-bottom: 2px solid #3498db;"
        " padding-bottom: 4px; margin-top: 32px; }\n"
        "    h3 { font-size: 14px; color: #34495e; margin-top: 16px; }\n"
        "    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px,1fr));"
        " gap: 12px; margin: 16px 0; }\n"
        "    .card { border: 1px solid #dde1e7; border-radius: 10px; padding: 14px 12px; background: #f8f9fa; }\n"
        "    .card b { font-size: 12px; color: #7f8c8d; display: block; margin-bottom: 4px; }\n"
        "    .card .val { font-size: 22px; font-weight: 700; color: #2c3e50; }\n"
        "    table { border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 12px; }\n"
        "    th, td { border-bottom: 1px solid #eee; padding: 7px 10px; text-align: left; }\n"
        "    th { background: #f0f3f6; font-weight: 600; }\n"
        "    tr:hover td { background: #f8f9fa; }\n"
        "    .chart-section { margin: 16px 0 32px 0; }\n"
        "    .chart-box { margin-bottom: 28px; padding: 16px; border: 1px solid #e9ecef;"
        " border-radius: 10px; background: #fff; }\n"
        "    .chart-box h3 { margin: 0 0 10px 0; font-size: 15px; color: #2c3e50; }\n"
        "    .chart-box img { max-width: 100%; border-radius: 6px; display: block; }\n"
        "    .chart-note { margin: 10px 0 0 0; font-size: 12px; color: #555; background: #f8f9fa;"
        " border-left: 3px solid #3498db; padding: 8px 12px; border-radius: 0 6px 6px 0; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>" + title + "</h1>\n"
        '  <p style="color:#555; margin-top:4px">'
        + _html_escape(str(summary.get("what_we_measured", "")))
        + "</p>\n\n"
        "  <h2>KPIs del ciclo de cargu\u00edo</h2>\n"
        '  <div class="grid">\n' + kpi_html + "  </div>\n\n"
        "  <h2>Gr\u00e1ficos de an\u00e1lisis</h2>\n"
        '  <div class="chart-section">\n'
        + charts_html
        + "\n  </div>\n\n"
        "  <h2>Qu\u00e9 dijeron los datos</h2>\n"
        "  <p>" + _html_escape(str(summary.get("what_data_said", ""))) + "</p>\n\n"
        "  <h2>Recomendaciones al operador</h2>\n"
        "  <ul>" + rec_html + "</ul>\n\n"
        "  <h2>Contexto y verificaci\u00f3n</h2>\n"
        "  <p>" + _html_escape(str(summary.get("contexto_datos", ""))) + "</p>\n"
        '  <h3>C\u00f3mo verificar que el modelo "ve" un cami\u00f3n</h3>\n'
        "  <p>" + _html_escape(str(vg.get("como_verificar_que_es_camion", ""))) + "</p>\n"
        "  <ul>" + pasos_html + "</ul>\n\n"
        "  <h2>Ciclos detectados (muestra primeros 200)</h2>\n"
        "  <table>\n"
        "    <thead><tr>\n"
        "      <th>ID</th><th>Inicio (s)</th><th>Fin (s)</th><th>Duraci\u00f3n (s)</th>\n"
        "      <th>Cami\u00f3n der.</th><th>Cami\u00f3n izq.</th><th>V\u00e1lido</th>\n"
        "      <th>Estado HMM</th><th>V\u00e1lido precisi\u00f3n</th><th>C\u00e1m.</th><th>t video (s)</th>\n"
        "    </tr></thead>\n"
        "    <tbody>" + rows_html + "</tbody>\n"
        "  </table>\n\n"
        "  <h2>Si tuvi\u00e9ramos 6h m\u00e1s</h2>\n"
        "  <p>" + _html_escape(str(summary.get("next_6h", ""))) + "</p>\n"
        "</body>\n"
        "</html>"
    )
    path.write_text(body, encoding="utf-8")


def _build_rows_html(cycles: list[dict]) -> str:
    parts = []
    for r in cycles[:200]:
        parts.append(
            "<tr>"
            "<td>" + str(r.get("cycle_id", "")) + "</td>"
            "<td>" + str(round(float(r.get("start_s", 0)), 2)) + "</td>"
            "<td>" + str(round(float(r.get("end_s", 0)), 2)) + "</td>"
            "<td>" + str(round(float(r.get("duration_s", 0)), 2)) + "</td>"
            "<td>" + str(r.get("truck_right", "")) + "</td>"
            "<td>" + str(r.get("truck_left", "")) + "</td>"
            "<td>" + str(r.get("valid_cycle", "")) + "</td>"
            "<td>" + _html_escape(str(r.get("hmm_state_name", ""))) + "</td>"
            "<td>" + str(r.get("valid_cycle_precision", "")) + "</td>"
            "<td>" + _html_escape(str(r.get("track_camera", ""))) + "</td>"
            "<td>" + str(r.get("video_mid_track_s", r.get("video_mid_right_s", ""))) + "</td>"
            "</tr>"
        )
    return "".join(parts)


def _build_kpi_html(kpi: dict) -> str:
    items = [
        # IMU primary
        ("Ciclos IMU detectados", str(kpi.get("cycles_total", 0))),
        ("Ciclos v\u00e1lidos IMU (primario)", str(kpi.get("imu_valid_cycles", "n/a")) + "  (" + str(round(float(kpi.get("imu_valid_pct", 0)), 1)) + "%)"),
        ("Conf. IMU media", str(round(float(kpi.get("mean_imu_confidence", 0)), 3))),
        ("Score combinado medio", str(round(float(kpi.get("mean_combined_score", 0)), 3))),
        ("Ciclos an\u00f3malos", str(kpi.get("anomaly_cycles", 0))),
        # Time
        ("Duraci\u00f3n media ciclo", str(round(float(kpi.get("avg_cycle_duration_s", 0)), 1)) + "s"),
        ("Tiempo activo IMU", str(round(float(kpi.get("imu_active_time_s", 0)))) + "s"),
        ("Tiempo muerto", str(round(float(kpi.get("dead_time_s", 0)))) + "s"),
        # Video secondary
        ("IMU+video confirmados", str(kpi.get("imu_video_combined_cycles", "n/a"))),
        ("Cargas cam. (precisi\u00f3n)", str(kpi.get("truck_load_cycles_count_precision", 0))),
        # Alignment
        ("Offset aplicado", str(round(float(kpi.get("imu_video_offset_s", 0)), 3)) + "s  [" + str(kpi.get("alignment_method", "")) + "]"),
        ("Corr. global | ventanada", str(round(float(kpi.get("alignment_correlation_peak", 0)), 3)) + " | " + str(round(float(kpi.get("windowed_correlation_mean", 0)), 3))),
    ]
    return "".join(
        '    <div class="card"><b>' + label + '</b><div class="val">' + val + "</div></div>\n"
        for label, val in items
    )


def _build_charts_html(charts: dict) -> str:
    if not charts:
        return (
            "<p><em>Gr\u00e1ficos no disponibles "
            "(matplotlib no instalado o sin datos).</em></p>"
        )
    order = ["imu_timeline", "imu_scores", "duration_hist", "timeline_gantt",
             "validation_bars", "alignment_comparison", "sync_chart"]
    parts: list[str] = []
    for name in order:
        b64 = charts.get(name)
        if not b64:
            continue
        title = _html_escape(CHART_TITLES.get(name, name))
        note = _html_escape(CHART_NOTES.get(name, ""))
        parts.append(
            '<div class="chart-box">'
            "<h3>" + title + "</h3>"
            '<img src="data:image/png;base64,' + b64 + '" alt="' + title + '"/>'
            '<p class="chart-note">' + note + "</p>"
            "</div>"
        )
    return "\n".join(parts)


def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
