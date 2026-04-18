from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .align import estimate_imu_video_offset, estimate_windowed_alignment
from .charts import generate_charts
from .console_log import ConsoleProgress
from .imu_features import compute_global_stats, extract_cycle_features, score_cycle
from .imu_refined import build_refined_segments
from .imu_io import load_imu
from .report import write_cycles_csv, write_html_report, write_json
from .video_ops import probe_video, read_frame_at_time
from .vision import analyze_truck_window_track, detect_truck
from .imu_features import extract_cycle_features, score_cycles
from .analytics import run_analytics
from .alerts import generate_alerts


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


MAX_REFINED_SEGMENTS = 80
N_WINDOW_FRAMES = 9


def _video_time(imu_t: float, offset_s: float, dur: float) -> float:
    return float(np.clip(imu_t + offset_s, 0.0, max(0.0, dur - 1e-3)))


def _sample_window_frames(path: Path, info, t0: float, t1: float, offset_s: float, n: int) -> list:
    t0v = _video_time(t0, offset_s, info.duration_s)
    t1v = _video_time(t1, offset_s, info.duration_s)
    if t1v <= t0v:
        t1v = min(info.duration_s, t0v + 0.25)
    ts = np.linspace(t0v, t1v, int(max(2, n)))
    out = []
    for tv in ts:
        f = read_frame_at_time(path, float(tv), info)
        if f is not None:
            out.append(f)
    return out


def run_pipeline(
    inputs_dir: Path,
    outputs_dir: Path,
    *,
    camera: str = "both",
    quiet: bool = False,
    video_offset_s: float | None = None,
    min_segment_s: float = 5.0,
    max_segment_s: float = 90.0,
    min_align_corr: float = 0.28,
    dump_zone_y0: float = 0.52,
    precision_coherent: bool = True,
    model_name: str = "yolov8s.pt",
    imgsz: int = 640,
    min_box_area_frac: float = 0.01,
) -> int:
    t0 = time.time()
    camera = (camera or "both").lower().strip()
    if camera not in ("both", "left", "right"):
        print(f"ERROR: --camera debe ser both|left|right (recibido: {camera})", file=sys.stderr)
        return 2

    progress = ConsoleProgress(enabled=not quiet)
    left = inputs_dir / "shovel_left.mp4"
    right = inputs_dir / "shovel_right.mp4"
    for p in (left, right):
        if not p.exists():
            print(f"ERROR: Falta archivo requerido: {p}", file=sys.stderr)
            return 2

    outputs_dir.mkdir(parents=True, exist_ok=True)

    try:
        bundle = load_imu(inputs_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    t_imu = bundle.t
    acc = bundle.acc
    gyro = bundle.gyro
    imu_name = bundle.source_name

    v_left = probe_video(left)
    v_right = probe_video(right)
    timeline_end = float(max(t_imu.max(), v_left.duration_s, v_right.duration_s))

    align_path = right if camera in ("both", "right") else left
    align_info = v_right if camera in ("both", "right") else v_left
    align = estimate_imu_video_offset(align_path, align_info, t_imu, acc)
    auto_offset = float(align.offset_s)
    auto_corr = float(align.correlation_peak)
    alignment_mode = "auto"
    if video_offset_s is not None:
        offset_s = float(video_offset_s)
        alignment_mode = "manual_cli"
    elif auto_corr < float(min_align_corr):
        offset_s = 0.0
        alignment_mode = "auto_low_corr_zero"
    else:
        offset_s = auto_offset

    # ── alignment_debug.json ─────────────────────────────────────────────────
    def _samp(arr, n: int = 120) -> list:
        a = np.asarray(arr, dtype=float)
        if len(a) <= n:
            return [round(float(v), 5) for v in a]
        idx = np.linspace(0, len(a) - 1, n).astype(int)
        return [round(float(v), 5) for v in a[idx]]

    write_json(
        outputs_dir / "alignment_debug.json",
        {
            "offset_s_auto": round(auto_offset, 4),
            "offset_s_applied": round(offset_s, 4),
            "correlation_peak": round(auto_corr, 4),
            "alignment_mode": alignment_mode,
            "n_bins": int(align.n_bins),
            "min_align_corr_threshold": float(min_align_corr),
            "imu_binned_times": _samp(align.imu_binned_times),
            "imu_binned_values": _samp(align.imu_binned_values),
            "video_motion_times": _samp(align.video_motion_times),
            "video_motion_values": _samp(align.video_motion_values),
        },
    )

    track_path = right if camera in ("both", "right") else left
    track_info = v_right if camera in ("both", "right") else v_left
    track_cam_label = "right" if camera in ("both", "right") else "left"

    duration_hint = float(
        min(track_info.duration_s, float(t_imu.max()) if len(t_imu) else track_info.duration_s)
    )
    refined, imu_meta = build_refined_segments(t_imu, acc, gyro, duration_hint_s=max(30.0, duration_hint))

    subsampled = False
    if len(refined) > MAX_REFINED_SEGMENTS:
        subsampled = True
        idx = np.linspace(0, len(refined) - 1, MAX_REFINED_SEGMENTS).astype(int)
        refined = [refined[int(i)] for i in sorted(set(idx.tolist()))]

    n_seg_before_dur = len(refined)
    refined = [
        s
        for s in refined
        if (float(s.end_s) - float(s.start_s)) >= float(min_segment_s)
        and (float(s.end_s) - float(s.start_s)) <= float(max_segment_s)
    ]
    segments_dropped_duration = int(n_seg_before_dur - len(refined))

    # ── IMU global stats + windowed alignment ──────────────────────────────
    global_imu_stats = compute_global_stats(t_imu, acc)
    all_durations = [float(s.end_s) - float(s.start_s) for s in refined]

    windowed_left = windowed_right = None
    try:
        if camera in ("both", "right"):
            windowed_right = estimate_windowed_alignment(
                right, v_right, t_imu, acc, refined,
                camera_label="right", global_result=align,
                max_lag_s=8.0, n_frames_per_window=16,
            )
            progress_wa_r = (
                f"Alineacion ventanada (right): metodo={windowed_right.best_method} "
                f"offset={windowed_right.best_offset_s:.3f}s "
                f"n_ventanas={windowed_right.n_windows_used} "
                f"corr_media={windowed_right.windowed_correlation_mean:.3f}"
            )
        if camera in ("both", "left"):
            windowed_left = estimate_windowed_alignment(
                left, v_left, t_imu, acc, refined,
                camera_label="left", global_result=align,
                max_lag_s=8.0, n_frames_per_window=16,
            )
    except Exception as _wa_err:
        windowed_right = windowed_left = None
        progress_wa_r = f"Alineacion ventanada: error ({_wa_err})"

    # Best offset: prefer windowed if available
    best_windowed = windowed_right or windowed_left
    if video_offset_s is not None:
        effective_offset_s = offset_s
        effective_alignment_method = "manual_cli"
    elif best_windowed is not None and best_windowed.best_method != "global_fallback":
        effective_offset_s = best_windowed.best_offset_s
        effective_alignment_method = f"windowed_{best_windowed.best_method}"
    else:
        effective_offset_s = offset_s
        effective_alignment_method = alignment_mode

    progress.header("=== Progreso (consola) ===")
    progress.line(
        f"IMU: {imu_name} | muestras={len(t_imu)} | modo_camara={camera} | tracking_sobre={track_cam_label}"
    )
    progress.line(
        f"Filtro duracion segmentos: [{min_segment_s:g}, {max_segment_s:g}] s | "
        f"descartados={segments_dropped_duration} (antes {n_seg_before_dur})"
    )
    progress.line(
        f"Alineacion ({track_cam_label}): modo={alignment_mode} offset_imu_a_video_s={offset_s:.4f} "
        f"corr_auto={auto_corr:.4f}"
        + (" (offset manual; corr es diagnostico del auto)" if video_offset_s is not None else "")
    )
    cols = ["idx", "id", "t0", "t1", "dur", "hmm", "Vf", "Vp", "pres", "stab", "t_vid"]
    widths = [7, 4, 8, 8, 6, 14, 4, 4, 5, 5, 8]
    progress.table_header(cols, widths)

    n_seg = len(refined)
    acc_valid = 0
    acc_valid_p = 0

    cycles: list[dict] = []
    for i, seg in enumerate(refined, start=1):
        s0, s1 = seg.start_s, seg.end_s
        mid_imu = 0.5 * (s0 + s1)
        mid_vid_r = _video_time(mid_imu, offset_s, v_right.duration_s)
        mid_vid_l = _video_time(mid_imu, offset_s, v_left.duration_s)
        mid_vid_track = mid_vid_r if track_cam_label == "right" else mid_vid_l

        fr = fl = None
        tr = tl = None
        if camera in ("both", "right"):
            fr = read_frame_at_time(right, mid_vid_r, v_right)
            tr = detect_truck(fr, model_name=model_name, imgsz=imgsz, min_box_area_frac=min_box_area_frac) if fr is not None else None
        if camera in ("both", "left"):
            fl = read_frame_at_time(left, mid_vid_l, v_left)
            tl = detect_truck(fl, model_name=model_name, imgsz=imgsz, min_box_area_frac=min_box_area_frac) if fl is not None else None

        truck_r = bool(tr.truck_detected) if tr else False
        truck_l = bool(tl.truck_detected) if tl else False
        if camera == "right":
            truck_l = False
        if camera == "left":
            truck_r = False

        # ── IMU primary scoring ────────────────────────────────────────────
        imu_feat = extract_cycle_features(t_imu, acc, gyro, seg, i, global_imu_stats)
        imu_score = score_cycle(imu_feat, global_imu_stats, all_durations, min_segment_s, max_segment_s)

        # Per-segment windowed offset (use windowed result if available, else global)
        seg_idx = i - 1
        seg_offset_r = seg_offset_l = effective_offset_s
        if windowed_right is not None and seg_idx < len(windowed_right.per_window_offsets):
            seg_offset_r = effective_offset_s + windowed_right.per_window_offsets[seg_idx]
        if windowed_left is not None and seg_idx < len(windowed_left.per_window_offsets):
            seg_offset_l = effective_offset_s + windowed_left.per_window_offsets[seg_idx]
        seg_offset_used = seg_offset_r if track_cam_label == "right" else seg_offset_l

        # ── Video validation (secondary) ──────────────────────────────────
        valid_legacy = truck_r or truck_l

        frames_track = _sample_window_frames(track_path, track_info, s0, s1, effective_offset_s, N_WINDOW_FRAMES)
        tw = (
            analyze_truck_window_track(
                frames_track,
                dump_zone_y0_frac=float(dump_zone_y0),
                model_name=model_name,
                imgsz=imgsz,
                min_box_area_frac=min_box_area_frac,
            )
            if frames_track
            else None
        )

        pres = float(tw.truck_presence_ratio) if tw else 0.0
        stab = float(tw.track_id_stability) if tw else 0.0
        dump_r = float(tw.dump_zone_hits_ratio) if tw else 0.0
        win_ok = bool(
            tw and tw.any_truck and pres >= 0.34 and (dump_r >= 0.28 or stab >= 0.45 or pres >= 0.66)
        )
        if precision_coherent:
            valid_precision = bool(win_ok and (valid_legacy or pres >= 0.48))
        else:
            valid_precision = bool(win_ok)

        # ── Combined validation (IMU primary, video secondary) ────────────
        # visual_score: quality of the video confirmation (0-1)
        visual_score = 0.0
        if tw:
            visual_score = round(
                0.40 * pres + 0.30 * dump_r + 0.30 * stab, 4
            )

        # combined_score: IMU weight 65%, video weight 35%
        combined_score = round(0.65 * imu_score.imu_confidence + 0.35 * visual_score, 4)

        # visual_supported: video provides meaningful confirmation
        visual_supported = bool(win_ok)

        if valid_legacy:
            acc_valid += 1
        if valid_precision:
            acc_valid_p += 1

        hmm_s = str(seg.hmm_state_name)[:12]
        row = (
            f"{i:>3}/{n_seg:<3} | {i:>4} | {s0:>8.2f} | {s1:>8.2f} | {s1-s0:>6.2f} | "
            f"{hmm_s:<14} | {str(imu_score.imu_valid_cycle)[:4]:<4} | {str(valid_precision)[:4]:<4} | "
            f"{pres:>5.2f} | {imu_score.imu_confidence:>5.2f} | {combined_score:>5.2f}"
        )
        progress.line(row)
        progress.line(
            f"     IMU: conf={imu_score.imu_confidence:.2f} anom={imu_score.anomaly_score:.2f} "
            f"active={imu_feat.active_fraction:.2f}  |  "
            f"video: pres={pres:.2f} visual_ok={visual_supported}  |  combined={combined_score:.2f}"
        )

        conf_r = round(float(tr.max_confidence), 4) if tr else 0.0
        conf_l = round(float(tl.max_confidence), 4) if tl else 0.0

        cycles.append(
            {
                "cycle_id": i,
                "start_s": round(s0, 3),
                "end_s": round(s1, 3),
                "duration_s": round(s1 - s0, 3),
                # ── IMU primary scores ────────────────────────────────────
                "imu_confidence": imu_score.imu_confidence,
                "cycle_completeness": imu_score.cycle_completeness,
                "state_consistency": imu_score.state_consistency,
                "anomaly_score": imu_score.anomaly_score,
                "imu_valid_cycle": imu_score.imu_valid_cycle,
                # IMU features summary
                "acc_mag_mean": round(imu_feat.acc_mag_mean, 3),
                "acc_mag_rms": round(imu_feat.acc_mag_rms, 3),
                "acc_energy": round(imu_feat.acc_energy, 2),
                "jerk_max": round(imu_feat.jerk_max, 3),
                "n_jerk_peaks": imu_feat.n_jerk_peaks,
                "active_fraction": round(imu_feat.active_fraction, 3),
                "gyro_mag_mean": round(imu_feat.gyro_mag_mean, 3),
                # ── Video secondary scores ────────────────────────────────
                "visual_score": visual_score,
                "visual_supported_cycle": visual_supported,
                "truck_right": truck_r,
                "truck_left": truck_l,
                "truck_conf_right": conf_r,
                "truck_conf_left": conf_l,
                # backward compat
                "valid_cycle": valid_legacy,
                "valid_cycle_precision": valid_precision,
                # ── Combined ──────────────────────────────────────────────
                "combined_cycle_score": combined_score,
                # ── Alignment ─────────────────────────────────────────────
                "track_camera": track_cam_label,
                "video_mid_track_s": round(mid_vid_track, 3),
                "video_mid_right_s": round(mid_vid_r, 3),
                "imu_to_video_offset_s": round(effective_offset_s, 4),
                "segment_offset_s": round(seg_offset_used, 4),
                "alignment_mode": effective_alignment_method,
                "alignment_corr_auto": round(auto_corr, 4),
                # ── HMM ───────────────────────────────────────────────────
                "dominant_hmm_state": seg.dominant_hmm_state,
                "hmm_state_name": seg.hmm_state_name,
                "hmm_state_entropy": round(imu_feat.hmm_state_entropy, 4),
                "changepoint_refined": seg.changepoint_refined,
                # ── Tracking ──────────────────────────────────────────────
                "truck_presence_ratio_track_right": round(pres, 4) if track_cam_label == "right" else 0.0,
                "truck_track_stability_right": round(stab, 4) if track_cam_label == "right" else 0.0,
                "dump_zone_hit_ratio_right": round(dump_r, 4) if track_cam_label == "right" else 0.0,
                "truck_presence_ratio_track_left": round(pres, 4) if track_cam_label == "left" else 0.0,
                "truck_track_stability_left": round(stab, 4) if track_cam_label == "left" else 0.0,
                "dump_zone_hit_ratio_left": round(dump_r, 4) if track_cam_label == "left" else 0.0,
            }
        )

    # ── Enriquecer ciclos con features IMU ──────────────────────────────────
    _raw_feats = [
        extract_cycle_features(t_imu, acc, gyro, float(c["start_s"]), float(c["end_s"]))
        for c in cycles
    ]
    _scored_feats = score_cycles(_raw_feats)
    for _c, _f in zip(cycles, _scored_feats):
        _c.update({
            "active_fraction": round(_f.active_fraction, 4),
            "state_consistency": round(_f.state_consistency, 4),
            "anomaly_score": round(_f.anomaly_score, 4),
            "imu_confidence": round(_f.imu_confidence, 4),
            "n_jerk_peaks": _f.n_jerk_peaks,
            "imu_valid_cycle": bool(_f.imu_confidence >= 0.3 and _f.active_fraction >= 0.3),
            "visual_supported_cycle": bool(_c.get("valid_cycle") or _c.get("valid_cycle_precision")),
            "combined_cycle_score": round(
                0.5 * _f.imu_confidence + 0.5 * (1.0 - _f.anomaly_score), 4
            ),
        })

    productive_s = sum(c["duration_s"] for c in cycles)
    dead_s = max(0.0, timeline_end - productive_s)
    n = len(cycles)
    n_valid = sum(1 for c in cycles if c["valid_cycle"])
    n_valid_p = sum(1 for c in cycles if c.get("valid_cycle_precision"))
    n_imu_valid = sum(1 for c in cycles if c.get("imu_valid_cycle"))
    n_combined = sum(1 for c in cycles if c.get("imu_valid_cycle") and c.get("visual_supported_cycle"))
    valid_pct = (100.0 * n_valid / n) if n else 0.0
    valid_pct_p = (100.0 * n_valid_p / n) if n else 0.0
    imu_valid_pct = (100.0 * n_imu_valid / n) if n else 0.0
    avg_dur = (sum(c["duration_s"] for c in cycles) / n) if n else 0.0
    mean_imu_conf = float(np.mean([c["imu_confidence"] for c in cycles])) if cycles else 0.0
    mean_combined = float(np.mean([c["combined_cycle_score"] for c in cycles])) if cycles else 0.0
    n_anomalies = sum(1 for c in cycles if c.get("anomaly_score", 0) > 0.65)

    loads_p = [c for c in cycles if c.get("valid_cycle_precision")]
    n_loads_p = len(loads_p)
    mean_per_load_s = float(np.mean([c["duration_s"] for c in loads_p])) if loads_p else 0.0
    high_dyn = [c for c in cycles if str(c.get("hmm_state_name", "")).startswith(("E3", "E4"))]
    high_dyn_no_truck = [c for c in high_dyn if not c.get("valid_cycle_precision")]

    def _fp_conf(c: dict) -> float:
        if camera == "left":
            return float(c.get("truck_conf_left", 0) or 0)
        if camera == "right":
            return float(c.get("truck_conf_right", 0) or 0)
        return max(float(c.get("truck_conf_right", 0) or 0), float(c.get("truck_conf_left", 0) or 0))

    fp_suspects = [
        c for c in cycles
        if c.get("valid_cycle") and not c.get("valid_cycle_precision") and _fp_conf(c) < 0.35
    ]

    kpis = {
        "cycles_total": n,
        "avg_cycle_duration_s": round(avg_dur, 3),
        "dead_time_s": round(dead_s, 3),
        "imu_active_time_s": round(productive_s, 3),
        # IMU-primary metrics
        "imu_valid_cycles": n_imu_valid,
        "imu_valid_pct": round(imu_valid_pct, 2),
        "mean_imu_confidence": round(mean_imu_conf, 3),
        "mean_combined_score": round(mean_combined, 3),
        "anomaly_cycles": n_anomalies,
        "imu_video_combined_cycles": n_combined,
        # Legacy video metrics (backward compat)
        "valid_cycle_pct": round(valid_pct, 2),
        "valid_cycle_precision_pct": round(valid_pct_p, 2),
        "truck_load_cycles_count_precision": n_loads_p,
        "mean_duration_per_truck_load_s": round(mean_per_load_s, 3),
        # Timeline
        "timeline_span_s": round(timeline_end, 3),
        "video_left_duration_s": round(v_left.duration_s, 3),
        "video_right_duration_s": round(v_right.duration_s, 3),
        "imu_samples": int(len(t_imu)),
        "imu_input_file": imu_name,
        # Alignment
        "imu_video_offset_s": round(effective_offset_s, 4),
        "alignment_method": effective_alignment_method,
        "alignment_global_offset_s": round(offset_s, 4),
        "alignment_correlation_peak": round(auto_corr, 4),
        "windowed_offset_s": round(best_windowed.best_offset_s, 4) if best_windowed else round(offset_s, 4),
        "windowed_correlation_mean": round(best_windowed.windowed_correlation_mean, 4) if best_windowed else 0.0,
        "windowed_n_windows": best_windowed.n_windows_used if best_windowed else 0,
        "windowed_method": best_windowed.best_method if best_windowed else "n/a",
        # Filters
        "min_segment_s": float(min_segment_s),
        "max_segment_s": float(max_segment_s),
        "segments_before_duration_filter": int(n_seg_before_dur),
        "segments_dropped_by_duration": int(segments_dropped_duration),
        "dump_zone_y0_frac": float(dump_zone_y0),
        "precision_coherent": bool(precision_coherent),
        "min_align_corr_threshold": float(min_align_corr),
        "vision_model": model_name,
        "vision_imgsz": imgsz,
        "vision_min_box_area_frac": min_box_area_frac,
        "vision_window_frames": N_WINDOW_FRAMES,
        "proxy_unnecessary_motion_segments": len(high_dyn_no_truck),
        "proxy_operator_attention_segments": len(fp_suspects),
        "camera_mode": camera,
    }

    # ── Analytics + Alertas ──────────────────────────────────────────────────
    _mean_imu = float(np.mean([c.get("imu_confidence", 0.0) for c in cycles])) if cycles else 0.0
    _mean_comb = float(np.mean([c.get("combined_cycle_score", 0.0) for c in cycles])) if cycles else 0.0
    _anomaly_ct = int(sum(1 for c in cycles if float(c.get("anomaly_score", 0.0)) > 0.6))
    
    kpis.update({
        "mean_imu_confidence": round(_mean_imu, 4),
        "mean_combined_score": round(_mean_comb, 4),
        "anomaly_cycles": _anomaly_ct,
        "productive_min": round(productive_s / 60.0, 1),
        "idle_min": round(dead_s / 60.0, 1),
        "idle_pct": round((dead_s / timeline_end * 100.0), 1) if timeline_end > 0 else 0.0,
    })

    # Run modular analytics and alerts
    _analytics = run_analytics(cycles, kpis)
    _alerts = generate_alerts(cycles, kpis)

    # Integrated metrics for Dashboard Premium
    kpis.update({
        "operator_score": _analytics.operator_score.score,
        "operator_level": _analytics.operator_score.level,
        "operator_main_problem": _analytics.operator_score.main_problem,
        "operator_score_breakdown": {
            "valid_load_score": _analytics.operator_score.breakdown.valid_load_score,
            "utilization_score": _analytics.operator_score.breakdown.utilization_score,
            "consistency_score": _analytics.operator_score.breakdown.consistency_score,
            "efficiency_score": _analytics.operator_score.breakdown.efficiency_score,
        },
        "logistic_status": _analytics.flow_insights.status,
        "logistic_action": _analytics.flow_insights.action,
        "bi_alerts": [a.to_dict() for a in _alerts],
        "bi_alerts_count": len(_alerts),
        "pred_cycles_hr": _analytics.productivity_prediction.cycles_per_hour_current,
        "pred_tons_hr": _analytics.productivity_prediction.cycles_per_hour_current * 60, # ~60t per cycle base
        "productivity_trend": _analytics.productivity_prediction.trend,
    })

    verification_guide = {
        "como_verificar_que_es_camion": (
            "YOLOv8 COCO clase 'truck' no conoce el modelo exacto del camión minero: puede confundir "
            "estructuras grandes, buses o remolques. La verificación debe ser humana + consistencia temporal."
        ),
        "pasos_recomendados": [
            "Abrir shovel_right.mp4 en el instante `video_mid_right_s` de cada ciclo con `valid_cycle` o `valid_cycle_precision` (reporte CSV/JSON).",
            "Confirmar visualmente silueta de camión de mina, tolva y escala relativa (ruedas grandes, caja alta).",
            "Cruzar cámara izquierda y derecha: un verdadero camión suele aparecer coherente en ambas (ángulos distintos).",
            "Revisar `truck_presence_ratio_track_right` y `truck_track_stability_right`: detecciones esporádicas (<0.35) sugieren falso positivo o oclusión.",
            "Si `valid_cycle` es true pero `valid_cycle_precision` es false, tratar como 'sospechoso' hasta revisar el clip completo del segmento.",
            "Opcional: exportar frames anotados (bbox) para auditoría; subir umbral `conf` o afinar ROI reduce falsos positivos.",
        ],
        "senales_de_falso_positivo": [
            "Confianza baja y detección en un solo frame pero no en la ventana (tracking).",
            "Caja muy pequeña o en zona atípica del encuadre (cielo, estructura fija).",
            "ID de track inestable y presencia intermitente en una misma ventana de carga.",
            "Izquierda y derecha discrepan fuerte sin explicación de oclusión.",
        ],
        "senales_de_verdadero_positivo": [
            "Detecciones repetidas en varios frames del segmento con confianza moderada-alta.",
            "Track ID estable o alta proporción de frames con camión en ROI inferior (tolva).",
            "Coherencia con fase IMU de mayor dinámica (estados E3/E4) durante acercamiento/descarga.",
        ],
    }

    block2 = {
        "1_que_midieron_y_como": (
            "Medimos productividad operativa aproximada de la pala en una ventana de ~15 minutos sincronizada: "
            "(a) segmentación temporal por IMU (changepoints + HMM de estados de energía/jerk/giro), "
            "(b) alineación IMU–video por correlación de movimiento en la cámara activa (izq/der) vs magnitud de aceleración, "
            "(c) detección y tracking de 'truck' (YOLOv8n COCO) en la cámara activa por segmento y heurística de zona inferior (tolva), "
            "(d) KPIs: ciclos/segmentos, duración media, tiempo muerto (fuera de segmentos activos IMU), "
            "ciclos de carga con camión validado (`valid_cycle_precision`), y proxies de atención (segmentos con detección débil)."
        ),
        "2_que_dijeron_los_datos": (
            f"Sobre {timeline_end:.0f}s de línea de tiempo y {n} segmentos IMU detectados: "
            f"{n_valid_p} pasaron validación estricta de camión en ventana (`valid_cycle_precision`), "
            f"tiempo activo IMU acumulado ~{productive_s:.0f}s vs tiempo fuera de esos segmentos ~{dead_s:.0f}s, "
            f"offset IMU->video aplicado {offset_s:.2f}s (modo {alignment_mode}; corr auto {auto_corr:.3f}). "
            f"Filtro duración: se descartaron {segments_dropped_duration} segmentos fuera de "
            f"[{min_segment_s:g},{max_segment_s:g}] s. "
            "Los estados HMM son etiquetas relativas de intensidad (no fases nominales de mina sin calibración)."
        ),
    }

    recs: list[str] = []
    if valid_pct_p > valid_pct + 5:
        recs.append(
            "El modo precisión (tracking + ROI) cambia el conteo de ciclos válidos vs un solo frame: "
            "usar `valid_cycle_precision` como métrica principal cuando haya buena visibilidad lateral."
        )
    if auto_corr < float(min_align_corr) and video_offset_s is None:
        recs.append(
            f"Correlación de alineación baja ({auto_corr:.2f} < {min_align_corr:g}): se forzó offset=0. "
            "Si conoces el desfase real, usa --video-offset-s (p.ej. 2.63)."
        )
    if segments_dropped_duration > 0:
        recs.append(
            f"Se filtraron {segments_dropped_duration} segmentos IMU por duración fuera de "
            f"[{min_segment_s:g},{max_segment_s:g}] s (repos/ruido o segmentación demasiado larga)."
        )
    if valid_pct_p < 45 and n >= 3:
        recs.append(
            "Baja validación precisión: revisar alineación IMU–video, oclusión/polvo, o ajustar ROI de descarga."
        )
    if abs(offset_s) > 3.0:
        recs.append(
            f"Offset IMU–video estimado {offset_s:.2f}s: conviene validar manualmente en un par de ciclos anotados."
        )
    if valid_pct < 55 and n >= 3:
        recs.append(
            "Muchos segmentos IMU sin camión visible en frame central: revisar posición del camión o ventanas."
        )
    if dead_s > productive_s and n >= 2:
        recs.append(
            "El tiempo fuera de segmentos IMU (changepoints) es alto: posible espera o baja utilización de la ventana útil."
        )
    if not recs:
        recs.append(
            "Mantener posición estable del camión en zona de descarga y reducir maniobras laterales innecesarias."
        )

    summary = {
        "title": "Mining Productivity 2.0 — IMU + video (alineación, HMM/changepoints, tracking)",
        "subsampled_imu_segments": subsampled,
        "contexto_datos": (
            "Entrada: shovel_left.mp4 y shovel_right.mp4 (~15 min, sincronizados) + IMU en la misma ventana temporal (CSV). "
            "Equipo: pala minera (carguío). "
            f"Modo de camara para vision/tracking en esta corrida: {camera}."
        ),
        "what_we_measured": block2["1_que_midieron_y_como"],
        "what_data_said": block2["2_que_dijeron_los_datos"],
        "extra_metrics_available": (
            "En `kpis`: `truck_load_cycles_count_precision`, `mean_duration_per_truck_load_s`, `imu_active_time_s`, "
            "`dead_time_s`, `proxy_unnecessary_motion_segments` (alta dinámica IMU sin validación de camión), "
            "`proxy_operator_attention_segments` (detección débil / revisar clip). "
            "Por ciclo: `video_mid_right_s` para saltar en el reproductor a la mitad del segmento (cámara derecha)."
        ),
        "verification_guide": verification_guide,
        "operator_recommendations": recs,
        "next_6h": (
            "Etiquetar pocos ciclos a mano para calibrar offset y umbrales; añadir ROI de tolva por calibración; "
            "modelo de video temporal corto (clip) como cuarto bloque."
        ),
        "kpis": kpis,
        "imu_segmentation_meta": {**imu_meta, "duration_filter": {"min_s": min_segment_s, "max_s": max_segment_s}},
        "definition_of_productivity": (
            "Productividad (refinada): segmentos IMU por changepoint + estado HMM dominante; "
            "validación espacio–temporal con tracking de camión en la cámara activa y ROI de descarga heurística."
        ),
        "runtime_s": round(time.time() - t0, 3),
    }

    # IMU signal subsampled for live JS chart (≤800 puntos)
    _max_pts = 800
    if len(t_imu) > _max_pts:
        _idx = np.linspace(0, len(t_imu) - 1, _max_pts).astype(int)
        _t_sub, _mag_sub = t_imu[_idx], np.linalg.norm(acc[_idx], axis=1)
    else:
        _t_sub, _mag_sub = t_imu, np.linalg.norm(acc, axis=1)
    summary["imu_chart_data"] = {
        "t": [round(float(x), 2) for x in _t_sub],
        "mag": [round(float(x), 3) for x in _mag_sub],
    }

    charts_b64 = generate_charts(
        outputs_dir, t_imu, acc, cycles, kpis, align,
        effective_offset_s,
        windowed_right=windowed_right,
        windowed_left=windowed_left,
    )

    # alignment_debug.json — for Streamlit viewer and post-analysis
    alignment_debug = _build_alignment_debug(
        align, windowed_right, windowed_left, cycles, effective_offset_s, auto_corr
    )
    write_json(outputs_dir / "alignment_debug.json", alignment_debug)

    payload = {
        "summary": summary,
        "cycles": cycles,
        "analytics": {
            **_analytics.to_dict(),
            "alerts": [a.to_dict() for a in _alerts],
        },
    }
    write_json(outputs_dir / "report.json", payload)
    write_cycles_csv(outputs_dir / "cycles.csv", cycles)
    write_html_report(
        outputs_dir / "report.html", summary, cycles,
        charts=charts_b64,
        analytics={**_analytics.to_dict(), "alerts": [a.to_dict() for a in _alerts]},
    )
    progress.line("--- fin de segmentos (log acumulativo arriba) ---")
    print(f"OK: escritos resultados en {outputs_dir} (runtime {summary['runtime_s']}s)")
    return 0


def _build_alignment_debug(
    align,
    windowed_right,
    windowed_left,
    cycles: list[dict],
    effective_offset_s: float,
    global_corr: float,
) -> dict:
    """Build alignment diagnostic payload for Streamlit viewer and HTML."""

    def _wa_to_dict(wa) -> dict:
        if wa is None:
            return {}
        return {
            "camera": wa.camera_label,
            "global_offset_s": wa.global_offset_s,
            "global_correlation": wa.global_correlation,
            "windowed_offset_s": wa.windowed_offset_s,
            "windowed_correlation_mean": wa.windowed_correlation_mean,
            "event_offset_s": wa.event_offset_s,
            "event_n_pairs": wa.event_n_pairs,
            "best_offset_s": wa.best_offset_s,
            "best_method": wa.best_method,
            "n_windows_used": wa.n_windows_used,
            "per_window_offsets": wa.per_window_offsets,
            "per_window_correlations": wa.per_window_correlations,
        }

    per_segment = [
        {
            "cycle_id": c["cycle_id"],
            "start_s": c["start_s"],
            "end_s": c["end_s"],
            "duration_s": c["duration_s"],
            "segment_offset_s": c.get("segment_offset_s", effective_offset_s),
            "imu_confidence": c.get("imu_confidence", 0),
            "imu_valid_cycle": c.get("imu_valid_cycle", False),
            "visual_supported_cycle": c.get("visual_supported_cycle", False),
            "combined_cycle_score": c.get("combined_cycle_score", 0),
            "anomaly_score": c.get("anomaly_score", 0),
            "hmm_state_name": c.get("hmm_state_name", ""),
            "active_fraction": c.get("active_fraction", 0),
        }
        for c in cycles
    ]

    return {
        "effective_offset_s": effective_offset_s,
        "global_corr": global_corr,
        "right": _wa_to_dict(windowed_right),
        "left": _wa_to_dict(windowed_left),
        "per_segment": per_segment,
        "summary": {
            "recommended_offset_s": effective_offset_s,
            "n_cycles": len(cycles),
            "n_imu_valid": sum(1 for c in cycles if c.get("imu_valid_cycle")),
            "n_visual_supported": sum(1 for c in cycles if c.get("visual_supported_cycle")),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline IMU + video (alineación, HMM, tracking).")
    parser.add_argument(
        "--inputs",
        type=Path,
        default=_repo_root() / "inputs",
        help="Directorio con shovel_left.mp4, shovel_right.mp4 e imu_data.csv o imu_data.npy",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=_repo_root() / "outputs",
        help="Directorio de salida (JSON/CSV/HTML)",
    )
    parser.add_argument(
        "--camera",
        choices=("both", "left", "right"),
        default="both",
        help="Vision/tracking: ambas camaras, solo izquierda o solo derecha (mas rapido; un solo video operativo).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Sin log de progreso por consola (solo mensaje final).",
    )
    parser.add_argument(
        "--video-offset-s",
        type=float,
        default=None,
        help="Fija offset IMU->video (s). Si no se pasa, se usa auto; si corr auto < --min-align-corr, offset=0.",
    )
    parser.add_argument(
        "--min-segment-s",
        type=float,
        default=5.0,
        help="Descarta segmentos IMU más cortos que esto (s).",
    )
    parser.add_argument(
        "--max-segment-s",
        type=float,
        default=90.0,
        help="Descarta segmentos IMU más largos que esto (s).",
    )
    parser.add_argument(
        "--min-align-corr",
        type=float,
        default=0.28,
        help="Si correlación auto < este valor y no hay --video-offset-s, se usa offset 0.",
    )
    parser.add_argument(
        "--dump-zone-y0",
        type=float,
        default=0.52,
        help="ROI heuristica: bbox centro_y/H debe ser >= este valor (0=arriba,1=abajo).",
    )
    parser.add_argument(
        "--no-precision-coherent",
        action="store_true",
        help="Desactiva regla extra: precision requiere frame medio O presencia>=0.48 en ventana.",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Modelo YOLOv8: yolov8n.pt (rapido), yolov8s.pt (balanceado), yolov8m.pt (mayor precision). Se descarga automaticamente.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño de imagen para inferencia YOLOv8 (px). 416=rapido, 640=balanceado, 1280=maxima calidad.",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=0.01,
        help="Fraccion minima del area del frame que debe ocupar un bbox para ser valido (filtra falsos positivos pequeños).",
    )
    args = parser.parse_args(argv)
    inputs_dir = args.inputs.resolve()
    outputs_dir = args.outputs.resolve()
    return run_pipeline(
        inputs_dir,
        outputs_dir,
        camera=args.camera,
        quiet=args.quiet,
        video_offset_s=args.video_offset_s,
        min_segment_s=args.min_segment_s,
        max_segment_s=args.max_segment_s,
        min_align_corr=args.min_align_corr,
        dump_zone_y0=args.dump_zone_y0,
        precision_coherent=not args.no_precision_coherent,
        model_name=args.model,
        imgsz=args.imgsz,
        min_box_area_frac=args.min_box_area,
    )


if __name__ == "__main__":
    raise SystemExit(main())
