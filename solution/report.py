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
    analytics: dict | None = None,
) -> None:
    kpi = summary.get("kpis", {})
    vg = summary.get("verification_guide") or {}
    recs = summary.get("operator_recommendations", [])
    charts_data = charts or {}

    rows_html = _build_rows_html(cycles)
    rec_html = "".join("<li>" + _html_escape(str(x)) + "</li>" for x in recs)
    title = _html_escape(str(summary.get("title", "Reporte de productividad")))
    charts_html = _build_charts_html(charts_data)
    analytics_html = _build_analytics_html(analytics or {})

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
        "    .score-hero { text-align:center; padding:16px; border-radius:12px; margin-bottom:12px; }\n"
        "    .score-num { font-size:58px; font-weight:900; line-height:1; }\n"
        "    .score-meta { font-size:13px; color:#555; margin-top:6px; }\n"
        "    .sb-row { display:flex; align-items:center; gap:10px; margin:6px 0; }\n"
        "    .sb-label { width:120px; font-size:12px; color:#555; flex-shrink:0; }\n"
        "    .sb-bar { flex:1; height:10px; background:#e9ecef; border-radius:5px; overflow:hidden; }\n"
        "    .sb-fill { height:100%; border-radius:5px; }\n"
        "    .sb-val { width:46px; font-size:12px; font-weight:700; text-align:right; flex-shrink:0; }\n"
        "    .prac-item { padding:10px 14px; border-radius:8px; margin:8px 0; border-left:4px solid; }\n"
        "    .prac-high { background:#fdecea; border-color:#e74c3c; }\n"
        "    .prac-medium { background:#fef9e7; border-color:#e67e22; }\n"
        "    .prac-low { background:#eafaf1; border-color:#27ae60; }\n"
        "    .prac-tag { display:inline-block; padding:2px 8px; border-radius:10px; font-size:10px; font-weight:700; margin-right:6px; }\n"
        "    .tag-high { background:#e74c3c; color:#fff; }\n"
        "    .tag-medium { background:#e67e22; color:#fff; }\n"
        "    .tag-low { background:#27ae60; color:#fff; }\n"
        "    .alert-row td { padding:6px 10px; font-size:12px; border-bottom:1px solid #eee; }\n"
        "    .sev-critical { background:#fdecea; }\n"
        "    .sev-warning { background:#fef9e7; }\n"
        "    .sev-info { background:#e8f5e9; }\n"
        "    .trend-up { color:#27ae60; font-weight:700; }\n"
        "    .trend-down { color:#e74c3c; font-weight:700; }\n"
        "    .trend-stable { color:#f39c12; font-weight:700; }\n"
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
        + analytics_html
        + "\n\n  <h2>Qu\u00e9 dijeron los datos</h2>\n"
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
        "      <th>Presencia</th><th>Estabilidad</th><th>Zona desc.</th>\n"
        "    </tr></thead>\n"
        "    <tbody>" + rows_html + "</tbody>\n"
        "  </table>\n\n"
        "  <h2>Si tuvi\u00e9ramos 6h m\u00e1s</h2>\n"
        "  <p>" + _html_escape(str(summary.get("next_6h", ""))) + "</p>\n"
        "</body>\n"
        "</html>"
    )
    path.write_text(body, encoding="utf-8")


def _track_cell(r: dict, key_r: str, key_l: str, threshold: float) -> str:
    val = max(float(r.get(key_r, 0) or 0), float(r.get(key_l, 0) or 0))
    if val == 0.0:
        color = "#aaa"
    elif val >= threshold:
        color = "#27ae60"
    else:
        color = "#e74c3c"
    return f'<td style="color:{color};font-weight:600">{val:.2f}</td>'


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
            + _track_cell(r, "truck_presence_ratio_track_right", "truck_presence_ratio_track_left", 0.34)
            + _track_cell(r, "truck_track_stability_right", "truck_track_stability_left", 0.45)
            + _track_cell(r, "dump_zone_hit_ratio_right", "dump_zone_hit_ratio_left", 0.28)
            + "</tr>"
        )
    return "".join(parts)


def _build_kpi_html(kpi: dict) -> str:
    items = [
        ("Ciclos IMU detectados", str(kpi.get("cycles_total", 0))),
        ("Duraci\u00f3n media ciclo", str(round(float(kpi.get("avg_cycle_duration_s", 0)), 1)) + "s"),
        ("Tiempo muerto", str(round(float(kpi.get("dead_time_s", 0)))) + "s"),
        ("Tiempo activo IMU", str(round(float(kpi.get("imu_active_time_s", 0)))) + "s"),
        ("Ciclos v\u00e1lidos (frame)", str(round(float(kpi.get("valid_cycle_pct", 0)), 1)) + "%"),
        ("Ciclos v\u00e1lidos (precisi\u00f3n)", str(round(float(kpi.get("valid_cycle_precision_pct", 0)), 1)) + "%"),
        ("Cargas con cami\u00f3n", str(kpi.get("truck_load_cycles_count_precision", 0))),
        ("Duraci\u00f3n media/carga", str(round(float(kpi.get("mean_duration_per_truck_load_s", 0)), 1)) + "s"),
        ("Offset IMU\u2192video", str(round(float(kpi.get("imu_video_offset_s", 0)), 3)) + "s"),
        ("Correlaci\u00f3n alineaci\u00f3n", str(round(float(kpi.get("alignment_correlation_peak", 0)), 3))),
        ("Mov. innecesario (proxy)", str(kpi.get("proxy_unnecessary_motion_segments", 0))),
        ("Timeline total", str(round(float(kpi.get("timeline_span_s", 0)))) + "s"),
        ("Modelo visi\u00f3n", str(kpi.get("vision_model", "\u2014"))),
        ("Im\u00e1genes (px)", str(kpi.get("vision_imgsz", "\u2014"))),
        ("Frames/ventana", str(kpi.get("vision_window_frames", "\u2014"))),
        ("Score operador", str(kpi.get("operator_score", "\u2014")) + "/100"),
        ("Alertas generadas", str(kpi.get("n_alerts", 0))),
        ("Ritmo actual (c/h)", str(kpi.get("cycles_per_hour_current", "\u2014"))),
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
    order = ["imu_timeline", "duration_hist", "timeline_gantt", "validation_bars", "sync_chart", "tracking_quality", "analytics_overview"]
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


def _build_analytics_html(analytics: dict) -> str:
    if not analytics:
        return ""

    op = analytics.get("operator_score") or {}
    score = int(op.get("score", 0))
    level = str(op.get("level", ""))
    problem = str(op.get("main_problem", ""))
    bd = op.get("breakdown") or {}
    score_color = "#27ae60" if score >= 75 else ("#f39c12" if score >= 50 else "#e74c3c")

    # ── Score hero + breakdown ────────────────────────────────────────────────
    def _bar(label: str, val: float) -> str:
        color = "#27ae60" if val >= 75 else ("#f39c12" if val >= 50 else "#e74c3c")
        return (
            '<div class="sb-row">'
            f'<span class="sb-label">{_html_escape(label)}</span>'
            '<div class="sb-bar">'
            f'<div class="sb-fill" style="width:{min(val,100):.0f}%;background:{color}"></div>'
            "</div>"
            f'<span class="sb-val" style="color:{color}">{val:.0f}</span>'
            "</div>"
        )

    breakdown_html = (
        _bar("Carga v\u00e1lida", float(bd.get("valid_load_score", 0)))
        + _bar("Utilizaci\u00f3n", float(bd.get("utilization_score", 0)))
        + _bar("Consistencia", float(bd.get("consistency_score", 0)))
        + _bar("Eficiencia", float(bd.get("efficiency_score", 0)))
    )

    score_section = (
        '<div class="score-hero" style="background:#f8f9fa;border:1px solid #dde1e7;">'
        f'<div class="score-num" style="color:{score_color}">{score}<small style="font-size:24px">/100</small></div>'
        f'<div class="score-meta">Nivel: <b>{_html_escape(level.upper())}</b>'
        f'&nbsp;&nbsp;|&nbsp;&nbsp;Problema principal: <b>{_html_escape(problem)}</b></div>'
        "</div>"
        + breakdown_html
    )

    # ── Malas prácticas ───────────────────────────────────────────────────────
    practices = analytics.get("bad_practices") or []
    prac_parts = []
    for p in practices:
        sev = str(p.get("severity", "low"))
        ids_str = ", ".join(str(i) for i in (p.get("cycle_ids") or [])[:10])
        if len(p.get("cycle_ids") or []) > 10:
            ids_str += f" … (+{len(p['cycle_ids'])-10} m\u00e1s)"
        prac_parts.append(
            f'<div class="prac-item prac-{sev}">'
            f'<span class="prac-tag tag-{sev}">{sev.upper()}</span>'
            f'<b>{_html_escape(str(p.get("type","")).replace("_"," ").title())}</b>'
            f' — {p.get("count",0)} ciclos (IDs: {_html_escape(ids_str)})<br>'
            f'<em>{_html_escape(str(p.get("recommendation","")))}</em>'
            "</div>"
        )
    prac_html = "".join(prac_parts) if prac_parts else '<p style="color:#888">No se detectaron malas prácticas.</p>'

    # ── Flow insights ─────────────────────────────────────────────────────────
    fl = analytics.get("flow_insights") or {}
    flow_cards = (
        '    <div class="card"><b>Disponibilidad cami\u00f3n</b><div class="val">'
        + str(fl.get("truck_availability_pct", "\u2014")) + "%</div></div>\n"
        '    <div class="card"><b>Espera media entre cargas</b><div class="val">'
        + str(fl.get("mean_wait_between_loads_s", "\u2014")) + "s</div></div>\n"
        '    <div class="card"><b>Espera m\u00e1xima</b><div class="val">'
        + str(fl.get("max_wait_between_loads_s", "\u2014")) + "s</div></div>\n"
        '    <div class="card"><b>Cuello de botella</b><div class="val" style="font-size:14px">'
        + _html_escape(str(fl.get("bottleneck", "\u2014")).replace("_", " ")) + "</div></div>\n"
    )
    flow_rec = _html_escape(str(fl.get("recommendation", "")))
    flow_html = (
        '<div class="grid">\n' + flow_cards + "</div>\n"
        f'<p style="background:#f0f3f6;padding:10px 14px;border-radius:8px;font-size:13px">'
        f'\u26a0\ufe0f {flow_rec}</p>'
    )

    # ── Predicción de productividad ───────────────────────────────────────────
    pp = analytics.get("productivity_prediction") or {}
    trend = str(pp.get("trend", "stable"))
    trend_arrow = "\u2191" if trend == "improving" else ("\u2193" if trend == "declining" else "\u2192")
    trend_cls = "trend-up" if trend == "improving" else ("trend-down" if trend == "declining" else "trend-stable")
    ci = pp.get("confidence_interval") or [0, 0]
    warn_html = ""
    if pp.get("warning"):
        warn_html = (
            f'<p style="background:#fef9e7;padding:10px 14px;border-radius:8px;font-size:13px">'
            f'\u26a0\ufe0f {_html_escape(str(pp["warning"]))}</p>'
        )
    prod_html = (
        '<div class="grid">\n'
        '    <div class="card"><b>Ritmo actual</b><div class="val">'
        + str(pp.get("cycles_per_hour_current", "\u2014")) + " c/h</div></div>\n"
        '    <div class="card"><b>Proyecci\u00f3n</b>'
        f'<div class="val {trend_cls}">{trend_arrow} {pp.get("cycles_per_hour_projected","\u2014")} c/h</div></div>\n'
        '    <div class="card"><b>IC 90%</b><div class="val" style="font-size:15px">'
        + f"[{ci[0]}\u2013{ci[1]}] c/h</div></div>\n"
        '    <div class="card"><b>Tendencia</b>'
        f'<div class="val {trend_cls}">{_html_escape(trend)}</div></div>\n'
        "</div>\n" + warn_html
    )

    # ── Alertas ───────────────────────────────────────────────────────────────
    alerts = analytics.get("alerts") or []
    sev_icon = {"critical": "\U0001f534", "warning": "\u26a0\ufe0f", "info": "\u2139\ufe0f"}
    alert_rows = "".join(
        f'<tr class="alert-row sev-{a.get("severity","info")}">'
        f'<td>{a.get("timestamp_s",""):.0f}s</td>'
        f'<td>{sev_icon.get(str(a.get("severity","")), "")}</td>'
        f'<td><code>{_html_escape(str(a.get("alert_id","")))}</code></td>'
        f'<td>{_html_escape(str(a.get("message","")))}</td>'
        f'<td>{a.get("value",0):.1f} / {a.get("threshold",0):.1f}</td>'
        "</tr>"
        for a in alerts
    )
    if alert_rows:
        alerts_html = (
            "<table>\n<thead><tr>"
            "<th>t (s)</th><th></th><th>ID</th><th>Mensaje</th><th>Valor/Umbral</th>"
            "</tr></thead>\n<tbody>" + alert_rows + "</tbody></table>"
        )
    else:
        alerts_html = '<p style="color:#888">Sin alertas generadas.</p>'

    return (
        "  <h2>An\u00e1lisis de desempe\u00f1o del operador</h2>\n"
        + score_section + "\n\n"
        "  <h3>Pr\u00e1cticas operativas detectadas</h3>\n"
        + prac_html + "\n\n"
        "  <h3>Log\u00edstica pala\u2013cami\u00f3n</h3>\n"
        + flow_html + "\n\n"
        "  <h3>Proyecci\u00f3n de productividad</h3>\n"
        + prod_html + "\n\n"
        "  <h3>Alertas generadas (" + str(len(alerts)) + ")</h3>\n"
        + alerts_html + "\n"
    )


def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
