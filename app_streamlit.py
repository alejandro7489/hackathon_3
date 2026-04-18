"""
Monitor en vivo — Jebi Mining Analytics
Lee outputs/report.json y actualiza el dashboard automáticamente.

Uso:
    streamlit run app_streamlit.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Jebi Mining Analytics",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ─────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Cards de KPI */
.kpi-card {
    background: white;
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #e9ecef;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    margin-bottom: 10px;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    border-radius: 4px 0 0 4px;
}
.kpi-card.green::before  { background: #27ae60; }
.kpi-card.orange::before { background: #f39c12; }
.kpi-card.red::before    { background: #e74c3c; }
.kpi-card.blue::before   { background: #3498db; }
.kpi-card.gray::before   { background: #95a5a6; }
.kpi-label { font-size: 11px; font-weight: 600; color: #7f8c8d;
             text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
.kpi-value { font-size: 26px; font-weight: 800; color: #2c3e50; line-height: 1.1; }
.kpi-sub   { font-size: 12px; color: #95a5a6; margin-top: 3px; }

/* Cards de alerta */
.alert-card {
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
    border-left: 5px solid;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}
.alert-card.critical { background: #fff0f0; border-color: #e74c3c; }
.alert-card.warning  { background: #fffbf0; border-color: #f39c12; }
.alert-card.info     { background: #f0f8ff; border-color: #3498db; }
.alert-icon { font-size: 22px; flex-shrink: 0; margin-top: 1px; }
.alert-title { font-weight: 700; font-size: 14px; color: #2c3e50; }
.alert-msg   { font-size: 13px; color: #555; margin-top: 2px; }
.alert-meta  { font-size: 11px; color: #95a5a6; margin-top: 4px; }

/* Cards de práctica */
.prac-card {
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
    border-left: 5px solid;
}
.prac-card.high   { background: #fff0f0; border-color: #e74c3c; }
.prac-card.medium { background: #fffbf0; border-color: #f39c12; }
.prac-card.low    { background: #f0fff4; border-color: #27ae60; }
.prac-title { font-weight: 700; font-size: 14px; }
.prac-rec   { font-size: 13px; color: #555; margin-top: 6px;
              background: rgba(255,255,255,0.7); border-radius: 6px;
              padding: 8px 12px; }
.prac-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-right: 8px;
}
.badge-high   { background: #e74c3c; color: white; }
.badge-medium { background: #f39c12; color: white; }
.badge-low    { background: #27ae60; color: white; }

/* Status badge */
.status-ok   { background:#eafaf1; color:#1e8449; border:1px solid #a9dfbf;
               border-radius:20px; padding:4px 14px; font-size:13px; font-weight:600; }
.status-warn { background:#fef9e7; color:#d35400; border:1px solid #f9ca24;
               border-radius:20px; padding:4px 14px; font-size:13px; font-weight:600; }
.status-crit { background:#fdecea; color:#c0392b; border:1px solid #f5b7b1;
               border-radius:20px; padding:4px 14px; font-size:13px; font-weight:600; }

/* Cycle timeline */
.cycle-bar {
    height: 28px;
    border-radius: 5px;
    display: inline-block;
    vertical-align: middle;
    margin: 2px 0;
    position: relative;
}

/* Sección header */
.section-header {
    font-size: 13px; font-weight: 700; color: #7f8c8d;
    text-transform: uppercase; letter-spacing: 1px;
    margin: 8px 0 12px 0; padding-bottom: 6px;
    border-bottom: 2px solid #e9ecef;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def kpi_card(label: str, value: str, sub: str = "", color: str = "blue") -> str:
    return f"""
    <div class="kpi-card {color}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {"<div class='kpi-sub'>" + sub + "</div>" if sub else ""}
    </div>"""


def alert_card(a: dict) -> str:
    sev = str(a.get("severity", "info"))
    icons = {"critical": "🔴", "warning": "⚠️", "info": "ℹ️"}
    ts = float(a.get("timestamp_s", 0))
    m, s = int(ts // 60), int(ts % 60)
    return f"""
    <div class="alert-card {sev}">
        <div class="alert-icon">{icons.get(sev,"ℹ️")}</div>
        <div>
            <div class="alert-title">{a.get("alert_id","").replace("_"," ").title()}</div>
            <div class="alert-msg">{a.get("message","")}</div>
            <div class="alert-meta">
                t = {m:02d}:{s:02d} &nbsp;·&nbsp;
                valor: <b>{a.get("value",0):.1f}</b> / umbral: {a.get("threshold",0):.1f}
            </div>
        </div>
    </div>"""


def practice_card(p: dict) -> str:
    sev = str(p.get("severity", "low"))
    ids = p.get("cycle_ids") or []
    ids_str = ", ".join(f"#{i}" for i in ids[:10])
    extra = f" +{len(ids)-10} más" if len(ids) > 10 else ""
    title = p.get("type", "").replace("_", " ").title()
    return f"""
    <div class="prac-card {sev}">
        <div class="prac-title">
            <span class="prac-badge badge-{sev}">{sev}</span>
            {title} &nbsp;·&nbsp; {p.get("count",0)} ciclo(s)
        </div>
        <div style="font-size:12px;color:#777;margin-top:4px">Ciclos: {ids_str}{extra}</div>
        <div class="prac-rec">💡 {p.get("recommendation","")}</div>
    </div>"""


# ── Carga de datos ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⛏️ Mining Analytics")
    st.markdown("**Jebi Hackathon 2026 — Grupo 03**")
    st.divider()

    outputs_input = st.text_input("📁 Carpeta outputs", value="outputs")
    outputs_dir = Path(outputs_input)
    report_path = outputs_dir / "report.json"

    st.divider()
    auto_refresh = st.toggle("🔄 Auto-refresh", value=True)
    interval = st.slider("Intervalo (s)", min_value=3, max_value=60, value=8)
    if st.button("Actualizar ahora", use_container_width=True, type="primary"):
        st.cache_data.clear()
        st.rerun()

    # Estado en sidebar
    st.divider()
    if report_path.exists():
        mtime = report_path.stat().st_mtime
        last = time.strftime("%H:%M:%S", time.localtime(mtime))
        age  = int(time.time() - mtime)
        st.markdown(f"📄 **report.json** encontrado  \n🕐 Última lectura: `{last}`")
        if age < 30:
            st.success(f"Datos recientes ({age}s)")
        elif age < 120:
            st.warning(f"Datos de hace {age}s")
        else:
            st.error(f"Datos de hace {age//60}min")
    else:
        st.error("report.json no encontrado")

    st.divider()
    st.caption("Pipeline: `python -m solution.main`")


# ── Espera si no hay reporte ──────────────────────────────────────────────────

if not report_path.exists():
    st.title("⛏️ Jebi Mining Analytics")
    st.info("⏳ **Esperando reporte...** Ejecuta el pipeline para comenzar.")
    col1, col2 = st.columns(2)
    with col1:
        st.code("python -m solution.main --inputs inputs --outputs outputs", language="bash")
    with col2:
        st.code("python scripts/demo_analytics.py --output outputs/report.json", language="bash")
    if auto_refresh:
        with st.spinner(f"Reintentando en {interval}s..."):
            time.sleep(interval)
        st.rerun()
    st.stop()

mtime      = report_path.stat().st_mtime
data       = _load(str(report_path), mtime)
summary    = data.get("summary", {})
kpis       = summary.get("kpis", {})
cycles     = data.get("cycles", [])
analytics  = data.get("analytics", {})
alerts     = analytics.get("alerts", [])
op         = analytics.get("operator_score", {})
bd         = op.get("breakdown", {})
practices  = analytics.get("bad_practices", [])
flow       = analytics.get("flow_insights", {})
pred       = analytics.get("productivity_prediction", {})

score      = int(op.get("score", 0))
level      = str(op.get("level", "—"))
n_crit     = sum(1 for a in alerts if a.get("severity") == "critical")
n_warn     = sum(1 for a in alerts if a.get("severity") == "warning")
last_str   = time.strftime("%H:%M:%S", time.localtime(mtime))


# ── Header ────────────────────────────────────────────────────────────────────

col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown("# ⛏️ Jebi Mining Analytics")
    st.markdown(
        f"Actualizado: **{last_str}** &nbsp;·&nbsp; "
        f"Ciclos: **{kpis.get('cycles_total',0)}** &nbsp;·&nbsp; "
        f"Cámara: **{kpis.get('camera_mode','—')}** &nbsp;·&nbsp; "
        f"Modelo: **{kpis.get('vision_model','—')}** imgsz={kpis.get('vision_imgsz','—')}"
    )
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    if n_crit:
        st.markdown(f'<span class="status-crit">🔴 {n_crit} crítica(s)</span>', unsafe_allow_html=True)
    elif n_warn:
        st.markdown(f'<span class="status-warn">⚠️ {n_warn} advertencia(s)</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-ok">✅ Sin alertas</span>', unsafe_allow_html=True)

st.divider()


# ── Hero: Score + Breakdown + KPIs ───────────────────────────────────────────

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

col_score, col_break, col_kpis = st.columns([1, 2, 2])

# Score gauge
with col_score:
    score_hex = "#27ae60" if score >= 75 else ("#f39c12" if score >= 50 else "#e74c3c")
    if HAS_PLOTLY:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            number={"suffix": "/100", "font": {"size": 34, "color": score_hex}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ccc"},
                "bar": {"color": score_hex, "thickness": 0.28},
                "bgcolor": "white",
                "bordercolor": "#eee",
                "steps": [
                    {"range": [0,  50], "color": "#fdecea"},
                    {"range": [50, 75], "color": "#fef9e7"},
                    {"range": [75,100], "color": "#eafaf1"},
                ],
                "threshold": {"line": {"color": score_hex, "width": 3}, "thickness": 0.7, "value": score},
            },
            title={"text": f"<b>Operador</b><br><span style='font-size:13px;color:{score_hex}'>{level.upper()}</span>"},
        ))
        fig_gauge.update_layout(height=200, margin=dict(l=10,r=10,t=50,b=5), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})
    else:
        st.metric("Score operador", f"{score}/100", delta=level.upper(), delta_color="off")
    st.markdown(f"<div style='text-align:center;font-size:12px;color:#777'>{op.get('main_problem','')}</div>", unsafe_allow_html=True)

# Desglose del score
with col_break:
    st.markdown('<div class="section-header">Desglose del score</div>', unsafe_allow_html=True)
    if HAS_PLOTLY:
        bd_labels = ["Eficiencia", "Consistencia", "Utilización", "Carga válida"]
        bd_vals   = [
            float(bd.get("efficiency_score",    0)),
            float(bd.get("consistency_score",   0)),
            float(bd.get("utilization_score",   0)),
            float(bd.get("valid_load_score",    0)),
        ]
        bd_colors = ["#27ae60" if v>=75 else ("#f39c12" if v>=50 else "#e74c3c") for v in bd_vals]
        fig_bd = go.Figure(go.Bar(
            y=bd_labels, x=bd_vals, orientation="h",
            marker_color=bd_colors, marker_line_width=0,
            text=[f"{v:.0f}" for v in bd_vals], textposition="outside",
            textfont={"size": 12, "color": "#555"},
        ))
        fig_bd.add_vline(x=75, line_dash="dash", line_color="#bbb", opacity=0.7,
                         annotation_text="75", annotation_font_size=10)
        fig_bd.add_vline(x=50, line_dash="dot",  line_color="#ccc", opacity=0.5,
                         annotation_text="50", annotation_font_size=10)
        fig_bd.update_layout(
            height=190, margin=dict(l=5,r=40,t=5,b=5),
            xaxis=dict(range=[0,120], showgrid=True, gridcolor="rgba(0,0,0,0.07)", zeroline=False),
            yaxis=dict(showgrid=False),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(248,249,250,0.6)",
            showlegend=False,
        )
        st.plotly_chart(fig_bd, use_container_width=True, config={"displayModeBar": False})
    else:
        for lbl, key in [("Carga válida","valid_load_score"),("Utilización","utilization_score"),
                         ("Consistencia","consistency_score"),("Eficiencia","efficiency_score")]:
            st.progress(int(bd.get(key,0)), text=f"{lbl}: {bd.get(key,0):.0f}/100")

# KPI cards
with col_kpis:
    st.markdown('<div class="section-header">KPIs de la sesión</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        n_loads = int(kpis.get("truck_load_cycles_count_precision", 0))
        n_total = int(kpis.get("cycles_total", 1))
        pct_v   = float(kpis.get("valid_cycle_precision_pct", 0))
        st.markdown(kpi_card("Cargas validadas", str(n_loads),
                             f"{pct_v:.0f}% de {n_total} ciclos", "green"), unsafe_allow_html=True)
        active  = float(kpis.get("imu_active_time_s", 0))
        timeline= float(kpis.get("timeline_span_s", 1))
        util    = 100*active/timeline if timeline else 0
        st.markdown(kpi_card("Tiempo activo", f"{active:.0f}s",
                             f"{util:.0f}% del timeline", "blue"), unsafe_allow_html=True)
    with g2:
        avg_dur = float(kpis.get("avg_cycle_duration_s", 0))
        st.markdown(kpi_card("Duración media", f"{avg_dur:.1f}s",
                             "por ciclo", "blue"), unsafe_allow_html=True)
        dead    = float(kpis.get("dead_time_s", 0))
        dead_c  = "red" if dead/max(timeline,1) > 0.5 else ("orange" if dead/max(timeline,1) > 0.3 else "green")
        st.markdown(kpi_card("Tiempo muerto", f"{dead:.0f}s",
                             f"{100*dead/max(timeline,1):.0f}% del timeline", dead_c), unsafe_allow_html=True)

st.divider()


# ── Ritmo de productividad (chart compacto) ───────────────────────────────────

valid_loads = sorted(
    [c for c in cycles if c.get("valid_cycle_precision")],
    key=lambda c: float(c.get("start_s", 0)),
)
current_rate  = float(kpis.get("cycles_per_hour_current",  pred.get("cycles_per_hour_current", 0)))
projected     = float(kpis.get("cycles_per_hour_projected", pred.get("cycles_per_hour_projected", 0)))
trend         = str(kpis.get("productivity_trend", pred.get("trend", "stable")))

if HAS_PLOTLY and len(valid_loads) >= 3:
    win = max(2, min(5, len(valid_loads)//2))
    rt, rv = [], []
    for i in range(len(valid_loads) - win + 1):
        w    = valid_loads[i:i+win]
        span = float(w[-1]["end_s"]) - float(w[0]["start_s"])
        if span > 0:
            rt.append((float(w[0]["start_s"]) + float(w[-1]["end_s"])) / 2)
            rv.append(win / span * 3600)

    if rt:
        proj_color = "#27ae60" if trend == "improving" else ("#e74c3c" if trend == "declining" else "#3498db")
        trend_icon = "📈" if trend == "improving" else ("📉" if trend == "declining" else "➡️")

        fig_prod = go.Figure()
        fig_prod.add_trace(go.Scatter(
            x=rt, y=rv, mode="lines+markers", name="Ritmo actual",
            line=dict(color="#3498db", width=2.5),
            marker=dict(size=7, color="#3498db", line=dict(color="white", width=1.5)),
            fill="tozeroy", fillcolor="rgba(52,152,219,0.08)",
        ))
        if projected > 0:
            fig_prod.add_hline(
                y=projected, line_dash="dash", line_color=proj_color, line_width=2,
                annotation_text=f"{trend_icon} Proyección: {projected:.1f} c/h",
                annotation_font=dict(size=12, color=proj_color),
                annotation_position="right",
            )
        fig_prod.update_layout(
            height=160,
            margin=dict(l=10, r=120, t=15, b=30),
            xaxis=dict(title="Tiempo (s)", showgrid=True, gridcolor="rgba(0,0,0,0.07)"),
            yaxis=dict(title="Cargas/h",   showgrid=True, gridcolor="rgba(0,0,0,0.07)", rangemode="tozero"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(248,249,250,0.5)",
            showlegend=False,
            title=dict(text=f"<b>Ritmo de productividad</b>  <span style='font-size:13px;color:#777'>· actual: {current_rate:.1f} c/h</span>",
                       font=dict(size=14), x=0),
        )
        st.plotly_chart(fig_prod, use_container_width=True, config={"displayModeBar": False})
        warn_prod = pred.get("warning")
        if warn_prod:
            st.warning(f"⚠️ {warn_prod}")


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_alerts, tab_flow, tab_prac, tab_cycles, tab_charts = st.tabs([
    f"🔔 Alertas ({len(alerts)})",
    "🚛 Logística pala–camión",
    f"⚠️ Prácticas detectadas ({len(practices)})",
    f"📋 Ciclos ({len(cycles)})",
    "📊 Gráficos del pipeline",
])


# ── Tab Alertas ───────────────────────────────────────────────────────────────

with tab_alerts:
    if not alerts:
        st.success("✅ No se generaron alertas en esta sesión. Operación dentro de parámetros normales.")
    else:
        # Resumen
        ca, cw, ci_cnt = (
            sum(1 for a in alerts if a.get("severity")=="critical"),
            sum(1 for a in alerts if a.get("severity")=="warning"),
            sum(1 for a in alerts if a.get("severity")=="info"),
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("🔴 Críticas",     ca)
        r2.metric("⚠️ Advertencias", cw)
        r3.metric("ℹ️ Informativas", ci_cnt)
        st.markdown("---")
        for a in sorted(alerts, key=lambda x: x.get("timestamp_s", 0), reverse=True):
            st.markdown(alert_card(a), unsafe_allow_html=True)


# ── Tab Logística ─────────────────────────────────────────────────────────────

with tab_flow:
    avail = float(flow.get("truck_availability_pct", 0))
    mean_w = float(flow.get("mean_wait_between_loads_s", 0))
    max_w  = float(flow.get("max_wait_between_loads_s", 0))
    bottleneck = str(flow.get("bottleneck", "none_detected"))
    rec   = str(flow.get("recommendation", ""))

    fc1, fc2 = st.columns([1, 2])

    with fc1:
        if HAS_PLOTLY:
            avail_c = "#27ae60" if avail >= 60 else ("#f39c12" if avail >= 40 else "#e74c3c")
            fig_donut = go.Figure(go.Pie(
                values=[avail, max(0, 100-avail)],
                labels=["Con camión", "Sin camión"],
                hole=0.65,
                marker_colors=[avail_c, "#ecf0f1"],
                textinfo="none",
                sort=False,
            ))
            fig_donut.add_annotation(
                text=f"<b>{avail:.0f}%</b><br><span style='font-size:11px'>disponible</span>",
                x=0.5, y=0.5, font_size=18, showarrow=False, align="center"
            )
            fig_donut.update_layout(
                height=220, margin=dict(l=10,r=10,t=10,b=10),
                paper_bgcolor="rgba(0,0,0,0)", showlegend=True,
                legend=dict(orientation="h", y=-0.05, font=dict(size=11)),
                title=dict(text="<b>Disponibilidad camión</b>", font=dict(size=13), x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})
        else:
            st.metric("Disponibilidad camión", f"{avail:.1f}%")

    with fc2:
        st.markdown('<div class="section-header">Tiempos de espera</div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        wait_c = "green" if mean_w < 30 else ("orange" if mean_w < 60 else "red")
        m1.markdown(kpi_card("Espera media / carga",  f"{mean_w:.0f}s", "", wait_c), unsafe_allow_html=True)
        m2.markdown(kpi_card("Espera máxima registrada", f"{max_w:.0f}s",  "", "red" if max_w>60 else "orange"), unsafe_allow_html=True)

        bt_clean = bottleneck.replace("_", " ").title()
        bt_color = "#e74c3c" if bottleneck != "none_detected" else "#27ae60"
        st.markdown(
            f"<div style='margin-top:8px;padding:12px 16px;background:#f8f9fa;"
            f"border-radius:10px;border-left:4px solid {bt_color}'>"
            f"<b>Cuello de botella:</b> <span style='color:{bt_color};font-weight:700'>{bt_clean}</span><br>"
            f"<span style='font-size:13px;color:#555;margin-top:4px;display:block'>{rec}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Tab Prácticas ─────────────────────────────────────────────────────────────

with tab_prac:
    if not practices:
        st.success("✅ No se detectaron malas prácticas operativas en esta sesión.")
    else:
        high = [p for p in practices if p.get("severity") == "high"]
        mid  = [p for p in practices if p.get("severity") == "medium"]
        low  = [p for p in practices if p.get("severity") == "low"]
        for group, title in [(high,"🔴 Alta prioridad"),(mid,"🟡 Prioridad media"),(low,"🟢 Bajo impacto")]:
            if group:
                st.markdown(f"**{title}**")
                for p in group:
                    st.markdown(practice_card(p), unsafe_allow_html=True)


# ── Tab Ciclos ────────────────────────────────────────────────────────────────

with tab_cycles:
    if not cycles:
        st.info("Sin ciclos disponibles.")
    else:
        import pandas as pd

        # Mini-timeline de ciclos
        if HAS_PLOTLY and cycles:
            timeline_s = float(kpis.get("timeline_span_s", float(cycles[-1].get("end_s", 100))))
            shapes, annotations = [], []
            colors = {"valid_p": "#27ae60", "valid_f": "#f39c12", "invalid": "#e74c3c"}
            for c in cycles:
                s0  = float(c.get("start_s", 0))
                s1  = float(c.get("end_s", 0))
                col = colors["valid_p"] if c.get("valid_cycle_precision") else \
                      (colors["valid_f"] if c.get("valid_cycle") else colors["invalid"])
                shapes.append(dict(type="rect", x0=s0, x1=s1, y0=0.05, y1=0.95,
                                   fillcolor=col, opacity=0.75, line_width=0))
                annotations.append(dict(x=(s0+s1)/2, y=0.5, text=str(c.get("cycle_id","")),
                                        showarrow=False, font=dict(size=9, color="white")))

            fig_tl = go.Figure()
            fig_tl.add_trace(go.Scatter(
                x=[0, timeline_s], y=[0.5, 0.5], mode="lines",
                line=dict(color="#ecf0f1", width=20), showlegend=False,
            ))
            # Leyenda manual
            for lbl, col in [("Válido precisión","#27ae60"),("Válido frame","#f39c12"),("Sin validar","#e74c3c")]:
                fig_tl.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                    marker=dict(color=col, size=10, symbol="square"),
                    name=lbl, showlegend=True))

            fig_tl.update_layout(
                shapes=shapes, annotations=annotations,
                height=90, margin=dict(l=5,r=5,t=5,b=5),
                xaxis=dict(title="Tiempo (s)", showgrid=False, range=[0, timeline_s]),
                yaxis=dict(visible=False, range=[0,1]),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(248,249,250,0.5)",
                legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0.5, xanchor="center",
                            font=dict(size=11)),
            )
            st.plotly_chart(fig_tl, use_container_width=True, config={"displayModeBar": False})

        # Filtros y tabla
        fc1, fc2, fc3 = st.columns(3)
        only_valid     = fc1.checkbox("Solo válidos (precisión)")
        only_anomalous = fc2.checkbox("Solo anómalos (score > 0.6)")
        only_bad       = fc3.checkbox("Solo E3/E4 sin carga")

        show_cols = ["cycle_id","start_s","end_s","duration_s","valid_cycle","valid_cycle_precision",
                     "hmm_state_name","imu_confidence","anomaly_score","combined_cycle_score",
                     "truck_presence_ratio_track_right","dump_zone_hit_ratio_right","video_mid_track_s"]
        df = pd.DataFrame(cycles)
        avail_cols = [c for c in show_cols if c in df.columns]
        df_show = df[avail_cols].copy()

        if only_valid     and "valid_cycle_precision" in df_show.columns:
            df_show = df_show[df_show["valid_cycle_precision"] == True]
        if only_anomalous and "anomaly_score" in df_show.columns:
            df_show = df_show[df_show["anomaly_score"] > 0.6]
        if only_bad       and "hmm_state_name" in df_show.columns:
            df_show = df_show[
                df_show["hmm_state_name"].str.startswith(("E3","E4")) &
                (df_show.get("valid_cycle_precision", False) == False)
            ]

        rename = {
            "cycle_id":"#","start_s":"Inicio","end_s":"Fin","duration_s":"Duración (s)",
            "valid_cycle":"Vál. frame","valid_cycle_precision":"Vál. prec.",
            "hmm_state_name":"Estado HMM","imu_confidence":"IMU conf.",
            "anomaly_score":"Anomalía","combined_cycle_score":"Score comb.",
            "truck_presence_ratio_track_right":"Presencia","dump_zone_hit_ratio_right":"Zona desc.",
            "video_mid_track_s":"t video (s)",
        }
        df_show = df_show.rename(columns=rename)
        col_cfg = {
            "Vál. frame":  st.column_config.CheckboxColumn(),
            "Vál. prec.":  st.column_config.CheckboxColumn(),
            "IMU conf.":   st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Anomalía":    st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Score comb.": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Presencia":   st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Zona desc.":  st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        }
        st.dataframe(df_show.round(3), use_container_width=True, height=380, column_config=col_cfg)
        st.caption(f"Mostrando {len(df_show)} de {len(cycles)} ciclos")


# ── Tab Gráficos ──────────────────────────────────────────────────────────────

with tab_charts:
    chart_defs = [
        ("chart_imu_timeline.png",      "📉 Serie temporal IMU con ciclos"),
        ("chart_duration_hist.png",     "📊 Distribución de duración de ciclos"),
        ("chart_timeline_gantt.png",    "📅 Timeline operativo"),
        ("chart_validation_bars.png",   "✅ Estado de validación"),
        ("chart_sync_chart.png",        "🔄 Sincronización IMU ↔ Video"),
        ("chart_tracking_quality.png",  "🎯 Calidad de tracking por ciclo"),
        ("chart_analytics_overview.png","🏆 Desempeño del operador"),
    ]
    found = [(f, lbl) for f, lbl in chart_defs if (outputs_dir / f).exists()]
    if not found:
        st.info("📊 Los gráficos PNG se generan al ejecutar el pipeline completo (`python -m solution.main`).")
        st.markdown("Con datos de demo solo se generan los charts de analytics. Ejecuta el pipeline con videos reales para ver todos.")
    else:
        # Mostrar de 2 en 2
        for i in range(0, len(found), 2):
            row = found[i:i+2]
            cols = st.columns(len(row))
            for col, (fname, label) in zip(cols, row):
                with col:
                    st.markdown(f"**{label}**")
                    st.image(str(outputs_dir / fname), use_container_width=True)
            st.markdown("---")


# ── Auto-refresh ──────────────────────────────────────────────────────────────

if auto_refresh:
    time.sleep(interval)
    st.rerun()
