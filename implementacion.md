# Implementación: Dashboard "Mining Productivity 2.0"

Transforma los datos crudos de IMU + YOLO en **insights de negocio reales** con un dashboard dark-mode de calidad industrial, completamente auto-contenido (sin CDN).

---

## Qué se hizo

### `solution/main.py` — Business Intelligence Layer

Después del dict `kpis` (línea ~299), se agrega `kpis.update({...})` con las métricas de negocio.  
Usa las variables ya existentes: `n` (no `n_total`), `n_valid`, `n_valid_p`, `productive_s`, `dead_s`, `timeline_end`.

**Métricas nuevas que se añaden al dict `kpis` existente:**

| Campo | Descripción |
|-------|-------------|
| `operator_score` | 0–100 ponderando precisión (40%) y eficiencia (60%) |
| `operator_level` | "Alto" / "Medio" / "Bajo" |
| `logistic_status` | "Óptimo" / "Cuello de Botella" / "Sobresaturación" |
| `logistic_action` | Texto de recomendación con el % concreto |
| `idle_pct` | Porcentaje de tiempo muerto sobre la sesión |
| `bi_alerts` | Lista de dicts `{type, severity, time, msg}` |
| `bi_alerts_count` | Cantidad de alertas |
| `pred_cycles_hr` | Proyección de ciclos/hora (extrapolación lineal) |
| `pred_tons_hr` | Proyección de toneladas/hora (60 ton/cucharon EX-5600) |
| `productive_min` | Tiempo activo IMU en minutos |
| `idle_min` | Tiempo muerto en minutos |

### `solution/report.py` — Dashboard Premium

`write_html_report(path, summary, cycles, charts=None)` — **firma idéntica a antes**, sin cambios en `main.py:420`.

**Características:**

- CSS completamente inline (cero dependencias externas, funciona offline)
- Dark mode industrial (`#0a0e1a` fondo, `#111827` tarjetas)
- Header sticky con pills de estado
- Hero row: gauge SVG del Operator Score + 3 KPI cards
- Sección Operativa: tarjeta de logística + panel de alertas con scroll
- Análisis técnico: 5 gráficos matplotlib con layout inteligente (anchos/medios)
- Respuestas al Jurado: 4 cards que responden la rúbrica usando el texto real del `summary`
- Tabla de ciclos con tags color-coded (Sí/No)
- Footer técnico: parámetros de alineación, recomendaciones del sistema

---

## Flujo de datos

```
IMU + video
    ↓
run_pipeline() en main.py
    ↓
kpis = {...}          ← KPIs técnicos existentes
kpis.update({...})    ← Business Intelligence (nuevo)
    ↓
summary = {"kpis": kpis, "what_we_measured": ..., ...}
    ↓
write_html_report(path, summary, cycles, charts=charts_b64)
    ↓
report.html (dashboard final)
```

---

## Por qué funciona en demo

1. **Sin instalaciones extras**: CSS inline, sin CDN, sin Node. `bash run.sh` funciona igual.
2. **Responde la rúbrica**: la sección "Respuestas al Jurado" muestra las 4 preguntas del desafío con el texto real generado por el pipeline.
3. **Inteligencia de negocio visible**: el Operator Score, el estado logístico y la proyección de toneladas/hora elevan el proyecto de "medidor de ciclos" a "asistente corporativo de KPI".
4. **Alertas de copiloto**: cada falsa excavación y cada descarga imprecisa aparece con timestamp, lista para proyectarse en la cabina.
