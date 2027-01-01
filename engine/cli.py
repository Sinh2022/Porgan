import argparse
import json
import math
import os
import sys
from typing import Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine.dsp.gainstage import GainStageConfig, analyze_project_gain_staging
from engine.dsp.silence import SilenceConfig
from engine.dsp.structure import analyze_song_structure, detect_song_structure, structure_ml_scope
from engine.dsp.tempo import detect_bpm_detailed, detect_bpm_from_wavs
from engine.dsp.key_detect import detect_key_from_wavs
from engine.core.classifier import bus_override_scope, get_active_vocal_bus_name, list_bus_definitions
from engine.core.dispatcher import UnsupportedDAWError, apply_gain_staging_project, organize_project
from engine.core.github_reporter import APP_VERSION, check_github_updates, get_github_auth_status, submit_github_issue
from engine.core.multitrack import (
    TARGET_DAWS,
    create_projects_from_multitrack,
    get_default_projects_dir,
)
from engine.core.inspector import inspect_daw_project, inspect_multitrack_inputs
from engine.core.templates import discover_daw_templates


def _emit(payload: dict):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _emit_progress(step: str, pct: int, msg: str):
    _emit({"type": "progress", "step": step, "pct": pct, "msg": msg})


def _require_finite_float(val, default: float, lo: float, hi: float, field_name: str) -> float:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        raise ValueError(f"Invalid numeric value for '{field_name}'.")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{field_name}': {val}") from exc
    if not math.isfinite(num) or num < lo or num > hi:
        raise ValueError(f"'{field_name}' must be between {lo} and {hi} (got {num}).")
    return num


def _require_int_in(val, default: int, allowed: tuple[int, ...], field_name: str) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        raise ValueError(f"Invalid integer value for '{field_name}'.")
    try:
        num = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer value for '{field_name}': {val}") from exc
    if num not in allowed:
        raise ValueError(f"'{field_name}' must be one of {allowed} (got {num}).")
    return num


def _parse_silence_cfg(raw: Optional[dict]) -> SilenceConfig:
    d = raw or {}
    bpm_raw = d.get("bpm_override")
    bpm_ov: Optional[float] = None
    if bpm_raw is not None and str(bpm_raw).strip() != "":
        bpm_ov = _require_finite_float(bpm_raw, 120.0, 20.0, 300.0, "bpm_override")
    grid_snap = str(d.get("grid_snap", "bar")).strip().lower()
    if grid_snap not in ("bar", "half_bar", "beat", "half_beat", "off"):
        raise ValueError(f"Invalid grid_snap '{grid_snap}'.")
    return SilenceConfig(
        enabled=bool(d.get("enabled", True)),
        threshold_db=_require_finite_float(d.get("threshold_db"), -60.0, -96.0, -10.0, "threshold_db"),
        min_silence_sec=_require_finite_float(d.get("min_silence_sec"), 4.0, 0.2, 60.0, "min_silence_sec"),
        pad_pre_sec=_require_finite_float(d.get("pad_pre_sec"), 0.05, 0.0, 1.0, "pad_pre_sec"),
        pad_post_sec=_require_finite_float(d.get("pad_post_sec"), 0.15, 0.0, 2.0, "pad_post_sec"),
        fade_in_ms=_require_finite_float(d.get("fade_in_ms"), 15.0, 0.0, 2000.0, "fade_in_ms"),
        fade_out_ms=_require_finite_float(d.get("fade_out_ms"), 30.0, 0.0, 2000.0, "fade_out_ms"),
        align_window_sec=_require_finite_float(d.get("align_window_sec"), 4.0, 0.0, 30.0, "align_window_sec"),
        grid_snap=grid_snap,
        auto_tempo=bool(d.get("auto_tempo", True)),
        bpm_override=bpm_ov,
    )


def _parse_gainstage_cfg(raw: Optional[dict]) -> GainStageConfig:
    d = raw or {}
    target_lufs = _require_finite_float(d.get("target_lufs"), -18.0, -36.0, -6.0, "target_lufs")
    target_peak_db = _require_finite_float(d.get("target_peak_db"), -8.0, -24.0, 0.0, "target_peak_db")
    peak_ceiling_db = _require_finite_float(d.get("peak_ceiling_db"), -3.0, -12.0, 0.0, "peak_ceiling_db")
    if target_peak_db > peak_ceiling_db:
        raise ValueError(
            f"target_peak_db ({target_peak_db} dBFS) cannot exceed peak_ceiling_db ({peak_ceiling_db} dBFS)."
        )
    return GainStageConfig(
        enabled=bool(d.get("enabled", True)),
        target_lufs=target_lufs,
        target_peak_db=target_peak_db,
        peak_ceiling_db=peak_ceiling_db,
        window_bars=_require_int_in(d.get("window_bars"), 8, (0, 4, 8), "window_bars"),
        min_gain_diff_db=_require_finite_float(d.get("min_gain_diff_db"), 1.5, 0.0, 12.0, "min_gain_diff_db"),
        phrase_hold_diff_db=_require_finite_float(d.get("phrase_hold_diff_db"), 4.0, 0.0, 18.0, "phrase_hold_diff_db"),
        fade_ms=_require_finite_float(d.get("fade_ms"), 10.0, 0.0, 200.0, "fade_ms"),
        phrase_safe=bool(d.get("phrase_safe", True)),
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "command",
        choices=[
            "default-paths",
            "github-status",
            "submit-github-issue",
            "check-updates",
            "inspect-project",
            "inspect-multitrack",
            "detect-bpm",
            "analyze-audio",
            "detect-structure",
            "resolve-section-edits",
            "analyze-gainstage",
            "run-gainstage",
            "organize",
            "create-multitrack",
            "list-templates",
            "vault-status",
            "vault-request-otp",
            "vault-verify-otp",
            "vault-deactivate",
        ],
    )
    parser.add_argument("--request", default=None)
    args = parser.parse_args()

    req: dict = {}
    if args.request:
        with open(args.request, "r", encoding="utf-8-sig") as f:
            req = json.load(f)

    try:
        if args.command == "default-paths":
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": {
                        "default_projects_dir": get_default_projects_dir(),
                        "buses": list_bus_definitions(),
                        "target_daws": TARGET_DAWS,
                        "engine_version": APP_VERSION,
                    },
                }
            )
            return

        if args.command == "github-status":
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": get_github_auth_status(token=req.get("token")),
                }
            )
            return

        if args.command == "submit-github-issue":
            data = submit_github_issue(
                kind=str(req.get("kind") or "bug"),
                title=str(req.get("title") or ""),
                description=str(req.get("description") or ""),
                logs=req.get("logs"),
                app_version=str(req.get("app_version") or APP_VERSION),
                system_info=req.get("system_info"),
                token=req.get("token"),
                proxy=req.get("proxy"),
                prefer_browser=bool(req.get("prefer_browser", False)),
                dry_run=bool(req.get("dry_run", False)),
            )
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "check-updates":
            data = check_github_updates(
                current_version=str(req.get("current_version") or APP_VERSION),
                beta_channel=bool(req.get("beta_channel", False)),
                proxy=req.get("proxy"),
            )
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "inspect-project":
            with bus_override_scope(None, custom_buses=req.get("custom_buses")):
                data = inspect_daw_project(
                    req["path"],
                    group_vocals=bool(req.get("group_vocals", False)),
                )
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "inspect-multitrack":
            with bus_override_scope(None, custom_buses=req.get("custom_buses")):
                data = inspect_multitrack_inputs(
                    req["inputs"],
                    group_vocals=bool(req.get("group_vocals", False)),
                )
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "detect-bpm":
            wav_paths = [p for p in req.get("wav_paths", []) if p]
            bpm, score = detect_bpm_from_wavs(wav_paths) if wav_paths else (120.0, 0.0)
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": {"bpm": round(float(bpm), 2), "score": round(float(score), 4)},
                }
            )
            return

        if args.command == "analyze-audio":
            wav_paths = [p for p in req.get("wav_paths", []) if p]
            bpm_info = detect_bpm_detailed(wav_paths)
            key_info = detect_key_from_wavs(wav_paths)
            sections_out = None
            struct_warnings: list[str] = []
            arrangement_mode = "aligned_stems"
            tempo_map_summary: dict = {}
            tempo_map_compact = None
            struct_meta: dict = {
                "analysis_engine": "dsp",
                "ml_requested": False,
                "ml_status": "disabled",
                "ml_model_version": None,
                "ml_model_sha256": None,
                "ml_license_tier": None,
                "fusion_profile": None,
                "calibration_version": None,
                "fallback_reason": None,
                "tempo_map_hash": "",
            }
            if req.get("include_structure") and wav_paths:
                from engine.dsp.structure import StructureConfig

                track_meta = req.get("track_meta")
                struct_inputs = track_meta if track_meta else wav_paths
                bpm_for_struct = float(req.get("bpm_override") or bpm_info["bpm"] or 120.0)
                ml_mode_req = str(req.get("ml_mode") or "off").strip().lower()
                st_cfg = StructureConfig(
                    ml_mode=ml_mode_req if ml_mode_req in ("off", "shadow", "hybrid") else "off",
                    ml_model_dir=req.get("ml_model_dir"),
                    allow_research_models=bool(req.get("allow_research_models", False)),
                )
                st_res = analyze_song_structure(struct_inputs, bpm_for_struct, arrangement_mode="aligned_stems", config=st_cfg)
                sections_out = [s.to_dict() for s in st_res.sections]
                struct_warnings = list(st_res.warnings)
                arrangement_mode = st_res.arrangement_mode
                tempo_map_summary = dict(st_res.tempo_map_summary or {})
                tempo_map_compact = st_res.tempo_map.to_compact_dict() if st_res.tempo_map is not None else None
                struct_meta = {
                    "analysis_engine": st_res.analysis_engine,
                    "ml_requested": bool(st_res.ml_requested),
                    "ml_status": st_res.ml_status,
                    "ml_model_version": st_res.ml_model_version,
                    "ml_model_sha256": st_res.ml_model_sha256,
                    "ml_license_tier": st_res.ml_license_tier,
                    "fusion_profile": st_res.fusion_profile,
                    "calibration_version": st_res.calibration_version,
                    "fallback_reason": st_res.fallback_reason,
                    "tempo_map_hash": st_res.tempo_map_hash,
                }
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": {
                        **bpm_info,
                        "key": key_info["key"],
                        "key_short": key_info["short"],
                        "camelot": key_info["camelot"],
                        "key_confidence": key_info["confidence"],
                        "a4_hz": key_info["a4_hz"],
                        "alt_key": key_info["alt_key"],
                        "alt_short": key_info["alt_short"],
                        "alt_camelot": key_info["alt_camelot"],
                        "sections": sections_out,
                        "arrangement_mode": arrangement_mode,
                        "structure_warnings": struct_warnings,
                        "tempo_map_summary": tempo_map_summary,
                        "tempo_map": tempo_map_compact,
                        **struct_meta,
                    },
                }
            )
            return

        if args.command == "detect-structure":
            from engine.dsp.structure import StructureConfig

            bpm_val = float(req.get("bpm") or 120.0)
            ts_num = int(req.get("time_sig_num") or 4)
            ts_den = int(req.get("time_sig_den") or 4)
            items = req.get("tracks") or req.get("wav_paths") or []
            arrangement_mode = "aligned_stems"
            warnings_out: list[str] = []
            if req.get("project_path"):
                from engine.dsp.timeline import extract_project_timeline

                with bus_override_scope(None, custom_buses=req.get("custom_buses")):
                    tl_info = extract_project_timeline(req["project_path"], group_vocals=True)
                bpm_val = float(tl_info.get("bpm") or bpm_val)
                ts_num = int(tl_info.get("time_sig_num") or ts_num)
                ts_den = int(tl_info.get("time_sig_den") or ts_den)
                items = tl_info.get("stems") or []
                arrangement_mode = str(tl_info.get("arrangement_mode") or "source_audio_only")
                warnings_out = list(tl_info.get("warnings") or [])
            snap_mode = str(req.get("snap_mode") or "auto").strip().lower()
            ml_mode_req = str(req.get("ml_mode") or "off").strip().lower()
            st_cfg = StructureConfig(
                snap_mode=snap_mode if snap_mode in ("auto", "off", "beat", "bar") else "auto",
                ml_mode=ml_mode_req if ml_mode_req in ("off", "shadow", "hybrid") else "off",
                ml_model_dir=req.get("ml_model_dir"),
                allow_research_models=bool(req.get("allow_research_models", False)),
            )
            st_res = analyze_song_structure(
                items,
                bpm_val,
                ts_num,
                ts_den,
                arrangement_mode=arrangement_mode,
                extra_warnings=warnings_out,
                config=st_cfg,
            )
            sections = [s.to_dict() for s in st_res.sections]
            if req.get("project_path") and sections:
                try:
                    from engine.dsp.feedback_tracker import register_tracked_project

                    fb = getattr(st_res, "_feedback_payload", {}) or {}
                    register_tracked_project(
                        str(req["project_path"]),
                        daw_type=Path(str(req["project_path"])).suffix.lower().lstrip("."),
                        context=str(fb.get("context") or "multitrack"),
                        bpm=float(fb.get("bpm") or bpm_val),
                        time_sig_num=int(fb.get("time_sig_num") or ts_num),
                        time_sig_den=int(fb.get("time_sig_den") or ts_den),
                        written_markers=[{"label": s["label"], "start_sec": s["start_sec"]} for s in sections],
                        a3_snapshot=fb.get("a3_snapshot"),
                        dsp_snapshot=fb.get("dsp_snapshot"),
                        z_full=fb.get("z_full"),
                        metrical_feats=fb.get("metrical_feats"),
                        beat_times_sec=fb.get("beat_times_sec"),
                        is_downbeat=fb.get("is_downbeat"),
                    )
                except Exception:
                    pass
            _emit({
                "type": "result",
                "ok": True,
                "data": {
                    "sections": sections,
                    "bpm": bpm_val,
                    "time_sig": f"{ts_num}/{ts_den}",
                    "arrangement_mode": st_res.arrangement_mode,
                    "warnings": st_res.warnings,
                    "tempo_map_summary": st_res.tempo_map_summary,
                    "tempo_map": st_res.tempo_map.to_compact_dict() if st_res.tempo_map is not None else None,
                    "tempo_map_hash": st_res.tempo_map_hash,
                    "analysis_engine": st_res.analysis_engine,
                    "ml_requested": bool(st_res.ml_requested),
                    "ml_status": st_res.ml_status,
                    "ml_model_version": st_res.ml_model_version,
                    "ml_model_sha256": st_res.ml_model_sha256,
                    "ml_license_tier": st_res.ml_license_tier,
                    "fusion_profile": st_res.fusion_profile,
                    "calibration_version": st_res.calibration_version,
                    "fallback_reason": st_res.fallback_reason,
                    "ml_diagnostics": st_res.ml_diagnostics,
                },
            })
            return

        if args.command == "resolve-section-edits":
            from engine.dsp.structure import resolve_section_edit_action

            data = resolve_section_edit_action(
                sections_raw=req.get("sections") or [],
                tempo_map_dict=req.get("tempo_map"),
                bpm=float(req.get("bpm") or 120.0),
                time_sig=str(req.get("time_sig") or "4/4"),
                action=str(req.get("action") or ""),
                params=req.get("params") or {},
            )
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "analyze-gainstage":
            gcfg = _parse_gainstage_cfg(req.get("gain_cfg"))
            _emit_progress("analyze", 30, "Đang phân tích cấu trúc & đo LUFS / Peak từng đoạn...")
            with bus_override_scope(None, custom_buses=req.get("custom_buses")):
                data = analyze_project_gain_staging(
                    req["path"],
                    cfg=gcfg,
                    sections_override=req.get("sections_override"),
                    mode_overrides=req.get("mode_overrides"),
                    tempo_map_override=req.get("tempo_map_override"),
                    ml_mode=str(req.get("ml_mode") or "off"),
                    ml_model_dir=req.get("ml_model_dir"),
                    allow_research_models=bool(req.get("allow_research_models", False)),
                    progress_cb=_emit_progress,
                )
            _emit_progress("done", 100, "Phân tích Gain-Staging hoàn tất!")
            _emit({"type": "result", "ok": True, "data": data})
            return

        if args.command == "run-gainstage":
            gcfg = _parse_gainstage_cfg(req.get("gain_cfg"))
            _emit_progress("analyze", 25, "Đang đo Integrated Loudness (-18 LUFS) & Peak (-8 dBFS)...")
            _emit_progress("write", 70, "Đang ghi Clip Gain & Marker vào project DAW...")
            with bus_override_scope(None, custom_buses=req.get("custom_buses")):
                res = apply_gain_staging_project(
                    req["path"],
                    gain_cfg=gcfg,
                    sections_override=req.get("sections_override"),
                    mode_overrides=req.get("mode_overrides"),
                    update_markers=bool(req.get("update_markers", True)),
                    overwrite=bool(req.get("overwrite", False)),
                )
            try:
                from engine.dsp.feedback_tracker import register_tracked_project

                out_p = str(res.get("output_path") or req["path"])
                secs_ov = req.get("sections_override") or []
                if out_p and secs_ov:
                    register_tracked_project(
                        out_p,
                        daw_type=str(res.get("daw") or ""),
                        context="multitrack",
                        bpm=float(req.get("bpm") or 120.0),
                        time_sig_num=int(req.get("time_sig_num") or 4),
                        time_sig_den=int(req.get("time_sig_den") or 4),
                        written_markers=[{"label": s.get("label", ""), "start_sec": s.get("start_sec", 0.0)} for s in secs_ov],
                    )
            except Exception:
                pass
            _emit_progress("done", 100, "Gain-Staging hoàn tất!")
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "organize":
            overrides = req.get("bus_overrides") or {}
            excluded_tracks = req.get("excluded_tracks") or []
            custom_buses = req.get("custom_buses")
            scfg = _parse_silence_cfg(req.get("silence_cfg"))
            _emit_progress("load", 15, "Đang đọc cấu trúc project DAW...")
            _emit_progress("process", 45, "Đang gom Bus, đo Tempo & cắt im lặng bám Grid...")
            with bus_override_scope(
                overrides,
                custom_buses=custom_buses,
                excluded_tracks=excluded_tracks,
            ), structure_ml_scope(
                ml_mode=str(req.get("ml_mode") or "off").strip().lower(),
                ml_model_dir=req.get("ml_model_dir"),
                allow_research_models=bool(req.get("allow_research_models", False)),
            ):
                vocal_name = get_active_vocal_bus_name()
                eff_group_vocals = (
                    bool(req.get("group_vocals", False))
                    or (vocal_name in overrides.values())
                    or ("VOCAL BUS" in overrides.values())
                )
                res = organize_project(
                    req["path"],
                    color_children=bool(req.get("color_children", True)),
                    group_vocals=eff_group_vocals,
                    overwrite=bool(req.get("overwrite", False)),
                    silence_cfg=scfg,
                    detect_markers=bool(req.get("detect_markers", True)),
                    markers_override=req.get("markers_override"),
                )
            try:
                from engine.dsp.feedback_tracker import register_tracked_project

                out_p = str(res.get("output_path") or "")
                secs_w = req.get("markers_override") or res.get("sections") or []
                if out_p and secs_w:
                    register_tracked_project(
                        out_p,
                        daw_type=str(res.get("daw") or ""),
                        context="multitrack",
                        bpm=float(res.get("bpm") or 120.0),
                        time_sig_num=int(res.get("time_sig_num") or 4),
                        time_sig_den=int(res.get("time_sig_den") or 4),
                        written_markers=[{"label": s.get("label", ""), "start_sec": s.get("start_sec", 0.0)} for s in secs_w],
                    )
            except Exception:
                pass
            _emit_progress("write", 90, "Đang hoàn thiện file đầu ra...")
            _emit_progress("done", 100, "Hoàn tất!")
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "list-templates":
            res = discover_daw_templates(
                custom_dirs=req.get("custom_dirs"),
                pinned_files=req.get("pinned_files"),
                include_factory=bool(req.get("include_factory", False)),
            )
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "create-multitrack":
            overrides = req.get("bus_overrides") or {}
            custom_buses = req.get("custom_buses")
            scfg = _parse_silence_cfg(req.get("silence_cfg"))
            _emit_progress("scan", 15, "Đang quét danh sách file WAV multitrack...")
            _emit_progress("tempo", 35, "Đang đo Tempo & phân tích khoảng im lặng...")
            _emit_progress("build", 65, "Đang tạo project cho các DAW đã chọn...")
            with bus_override_scope(overrides, custom_buses=custom_buses), structure_ml_scope(
                ml_mode=str(req.get("ml_mode") or "off").strip().lower(),
                ml_model_dir=req.get("ml_model_dir"),
                allow_research_models=bool(req.get("allow_research_models", False)),
            ):
                vocal_name = get_active_vocal_bus_name()
                eff_group_vocals = (
                    bool(req.get("group_vocals", False))
                    or (vocal_name in overrides.values())
                    or ("VOCAL BUS" in overrides.values())
                )
                res = create_projects_from_multitrack(
                    req["inputs"],
                    req["target_daws"],
                    out_dir=req.get("out_dir"),
                    project_name=req.get("project_name"),
                    color_children=bool(req.get("color_children", True)),
                    group_vocals=eff_group_vocals,
                    silence_cfg=scfg,
                    bpm_override=scfg.bpm_override,
                    create_subfolder=bool(req.get("create_subfolder", True)),
                    copy_audio=bool(req.get("copy_audio", False)),
                    detect_markers=bool(req.get("detect_markers", True)),
                    markers_override=req.get("markers_override"),
                    template_paths=req.get("template_paths"),
                )
            _emit_progress("done", 100, "Tạo Project hoàn tất!")
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "vault-status":
            from pathlib import Path
            from engine.dsp.ml_structure import resolve_default_model_dir
            from engine.dsp.ml_vault import (
                get_auth_worker_url,
                get_device_id,
                load_activated_license,
                worker_health,
            )

            lic, lock_reason = load_activated_license()
            mdir = resolve_default_model_dir(allow_research_models=True)
            is_enc = bool(mdir and (Path(mdir) / "model.onnx.enc").is_file())
            health = None
            if req.get("check_worker"):
                try:
                    health = worker_health()
                except Exception as exc:
                    health = {"ok": False, "error": str(exc)}
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": {
                        "unlocked": lic is not None,
                        "email": (lic or {}).get("email"),
                        "expires_at": (lic or {}).get("expires_at"),
                        "models": (lic or {}).get("models") or [],
                        "device_id": get_device_id(),
                        "lock_reason": lock_reason,
                        "model_dir": mdir,
                        "is_encrypted_model": is_enc,
                        "worker_url": get_auth_worker_url(),
                        "worker_health": health,
                    },
                }
            )
            return

        if args.command == "vault-request-otp":
            from engine.dsp.ml_vault import worker_request_otp

            res = worker_request_otp(
                email=str(req.get("email") or ""),
                totp_code=str(req.get("totp_code") or ""),
                device_label=str(req.get("device_label") or ""),
                worker_url=req.get("worker_url"),
            )
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "vault-verify-otp":
            from engine.dsp.ml_structure import clear_model_cache, resolve_default_model_dir, validate_and_load_artifact_bundle
            from engine.dsp.ml_vault import worker_verify_otp

            lic_info = worker_verify_otp(
                challenge_id=str(req.get("challenge_id") or ""),
                email=str(req.get("email") or ""),
                otp=str(req.get("otp") or ""),
                worker_url=req.get("worker_url"),
            )
            clear_model_cache()
            mdir = resolve_default_model_dir(allow_research_models=True)
            bundle, ferr, _ = validate_and_load_artifact_bundle(mdir or "", allow_research_models=True)
            if bundle is None:
                raise RuntimeError(f"Đã lưu license nhưng không nạp được model vào RAM ({ferr}).")
            _emit(
                {
                    "type": "result",
                    "ok": True,
                    "data": {
                        "unlocked": True,
                        **lic_info,
                        "model_version": bundle.model_version,
                    },
                }
            )
            return

        if args.command == "vault-deactivate":
            from engine.dsp.ml_structure import clear_model_cache
            from engine.dsp.ml_vault import clear_activated_license

            removed = clear_activated_license()
            clear_model_cache()
            _emit({"type": "result", "ok": True, "data": {"removed": removed, "unlocked": False}})
            return

        if args.command == "feedback-idle-scan":
            from engine.dsp.feedback_tracker import run_idle_feedback_scan

            res = run_idle_feedback_scan(max_projects_per_tick=int(req.get("max_projects", 2)))
            _emit({"type": "result", "ok": True, "data": res})
            return

        if args.command == "feedback-status":
            from engine.dsp.feedback_tracker import get_feedback_status

            _emit({"type": "result", "ok": True, "data": get_feedback_status()})
            return

    except UnsupportedDAWError as exc:
        _emit({"type": "result", "ok": False, "unsupported": True, "error": str(exc)})
    except Exception as exc:
        _emit({"type": "result", "ok": False, "unsupported": False, "error": str(exc)})


if __name__ == "__main__":
    main()
