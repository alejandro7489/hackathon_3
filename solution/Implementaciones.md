Contexto del repositorio (NO asumas otra arquitectura):
- Hackathon Jebi 2026, Grupo 03. Pipeline Python offline: IMU + dos videos (izquierda/derecha).
- Entrada estándar: carpeta `inputs/` con `shovel_left.mp4`, `shovel_right.mp4` y `imu_data.csv` O `imu_data.npy` (CSV tiene prioridad si existen ambos).
- Ejecución típica: `bash run.sh` (venv `.venv`, pip `-r requirements.txt`) o directamente `python -m solution.main --inputs inputs --outputs outputs`.
- CLI en `solution/main.py`: flags `--camera {both,left,right}`, `--quiet`, `--video-offset-s`, `--min-segment-s`, `--max-segment-s`, `--min-align-corr`, `--dump-zone-y0`, `--no-precision-coherent`. Variable de entorno `JEBI_QUIET=1` hace que `run.sh` pase `--quiet`.
- Flujo actual: `load_imu` → segmentación refinada IMU (`build_refined_segments`: ruptures + HMM en `imu_refined.py`) → alineación IMU–video (`align.py`) → por segmento: features IMU (`imu_features.py`: `extract_cycle_features`, `score_cycle`) + visión YOLOv8 clase truck + tracking y ROI de descarga (`vision.py`, umbral vertical `--dump-zone-y0`, default 0.52).
- Salidas actuales en `outputs/`: `report.json` (payload `{"summary": {...}, "cycles": [...]}`), `cycles.csv`, `report.html`, `alignment_debug.json`.
- En `summary.kpis` ya existen métricas útiles para lo que quiero: `dead_time_s`, `imu_active_time_s`, `timeline_span_s`, `valid_cycle_precision_pct`, `valid_cycle_pct`, `truck_load_cycles_count_precision`, `mean_duration_per_truck_load_s`, `avg_cycle_duration_s`, `proxy_unnecessary_motion_segments`, `proxy_operator_attention_segments`, `anomaly_cycles`, `mean_imu_confidence`, `mean_combined_score`, modos de alineación, etc.
- Por ciclo en `cycles[]` ya hay: `start_s`, `end_s`, `duration_s`, `imu_valid_cycle`, `valid_cycle`, `valid_cycle_precision`, `visual_supported_cycle`, `combined_cycle_score`, `imu_confidence`, `anomaly_score`, `active_fraction`, `hmm_state_name`, ratios de presencia/track/dump (`truck_presence_ratio_track_*`, `dump_zone_hit_ratio_*`, …), flags `truck_left`/`truck_right`, etc.

Objetivo de producto (nuevas capacidades; puedes proponer diseño e implementación respetando el estilo del código existente):

1) Alertas inteligentes en tiempo real
   - Hoy el pipeline es batch sobre archivo. Quiero evolución hacia asistente en vivo: detectar y avisar mientras opera (tablet/PC): tiempo muerto alto, períodos sin camión, demasiados movimientos sin carga válida, ciclos anormalmente largos.
   - Salida deseada: eventos de alerta con texto tipo: "Espera sin camión detectada (Xs)", "Movimiento sin descarga", etc.; canal UI + opcional sonido/vibración (indica tecnología razonable: p.ej. web local, Streamlit, FastAPI+WS, o app mínima).
   - Debes mapear cada tipo de alerta a señales ya calculables o derivables de IMU + video en ventanas deslizantes (reusa conceptos: `dead_time` entre segmentos, `valid_cycle_precision`, presencia en ROI, `proxy_unnecessary_motion_segments`, duración vs `min_segment_s`/`max_segment_s`, umbrales documentados en el código).

2) Score de desempeño del operador 0–100
   - Componer un score con pesos justificados usando KPIs y por-ciclo: eficiencia de ciclos, % cargas válidas (preferir definición clara: `valid_cycle_precision` vs `imu_valid_cycle`), tiempo muerto, consistencia (`state_consistency` / entropía HMM / `anomaly_score`).
   - Salida: número 0–100, nivel bajo/medio/alto, y "problema principal" en lenguaje operativo (ej. tiempos muertos).

3) Detección de malas prácticas operativas
   - Patrones: giro/movimiento sin carga válida, descarga fuera de tolva (señales de `dump_zone_hit_ratio` bajo con movimiento alto), movimientos repetitivos (picos de jerk / `n_jerk_peaks` / estados HMM de alta dinámica), ciclos incompletos.
   - Generar recomendaciones automáticas cortas ("Reducir giro innecesario", "Alinear mejor con camión") basadas en reglas o scoring ligero, sin inventar datos que el JSON no soporte.

4) Optimización flujo pala–camión (logística)
   - A partir de timeline y presencia de camión por ventanas: estimar fracción de tiempo sin camión, tiempos de espera entre cargas válidas, duración por carga.
   - Proponer insights tipo "faltan camiones X% del tiempo" o cuellos de botella (heurísticos claros, no ML obligatorio).

5) Predicción de productividad
   - Con series existentes (ciclos completados, duraciones, tiempo muerto reciente): modelo simple y explicable (regresión/tasa en ventana móvil, intervalo de confianza rudimentario) para proyectar ciclos en la próxima hora o avisar de caída de ritmo en N minutos.
   - Documentar limitaciones (pocos datos, estacionariedad).

Entregables que quiero de tu trabajo:
- Plan breve en pasos (qué archivos tocarías: probablemente nuevo módulo o paquete para streaming/alertas/score, sin romper `python -m solution.main` para batch).
- Esquema de datos nuevo (JSON o tablas) para alertas, score y predicciones, compatible con leer `report.json` actual como fuente post-hoc y, en fase 2, alimentación en vivo.
- Si implementas código: tests mínimos o script de demo con datos de `inputs/` de ejemplo; no subir API keys; respetar `.gitignore`.

Empieza leyendo `solution/main.py`, `solution/imu_features.py`, `solution/vision.py`, `solution/imu_refined.py` y un `outputs/report.json` de ejemplo para anclar nombres de campos exactos. No cambies el contrato de salida actual (`report.json` / CSV / HTML) sin versionado o campos adicionales claramente opcionales.