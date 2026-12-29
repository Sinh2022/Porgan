"""
Validation-only calibration/threshold tuner AND untouched test ablation suite (E0-E5)
for Porgan Hybrid DSP + ML Integration Spec v2 (Sections 4.3, 5.3, 8.3, 11.1-11.4).

Runs through the EXACT production engine/dsp/ml_structure.py sliding-window inference
and engine/dsp/structure.py fusion + DP + UPGMA + A0 labeling pipeline!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mir_eval
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools" / "ml") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools" / "ml"))

from calibration_eval import compare_boundary_calibrators, compute_binary_calibration_metrics
from engine.dsp.beat_grid import TempoMap, get_canonical_beat_anchors, time_to_beat_position
from engine.dsp.ml_structure import (
    MLInferenceOutcome,
    apply_boundary_calibration_array,
    run_a3_inference,
    validate_and_load_artifact_bundle,
)
from engine.dsp.structure import StructureConfig, analyze_song_structure, extract_bar_features
from export_release_artifact import write_checksums


def _load_research_helpers(research_repo: Path) -> Any:
    sys.path.insert(0, str(research_repo))
    sys.path.insert(0, str(research_repo / "tools" / "training"))
    from porgan_ml.beatgrid_adapter import extract_tempo_map_for_audio
    from porgan_ml.datasets import (
        build_pairwise_and_boundary_targets,
        map_salami_function_to_porgan,
        parse_salami_annotation,
        resolve_track_paths,
    )
    from porgan_ml.evaluate import (
        aggregate_track_metrics,
        evaluate_track_predictions,
        segment_and_group_a3,
    )
    from porgan_ml.features import config_hash, extract_mlevel_patches
    from porgan_ml.hw_safety import get_peak_rss_mb

    return {
        "extract_tempo_map_for_audio": extract_tempo_map_for_audio,
        "build_pairwise_and_boundary_targets": build_pairwise_and_boundary_targets,
        "map_salami_function_to_porgan": map_salami_function_to_porgan,
        "parse_salami_annotation": parse_salami_annotation,
        "resolve_track_paths": resolve_track_paths,
        "aggregate_track_metrics": aggregate_track_metrics,
        "evaluate_track_predictions": evaluate_track_predictions,
        "segment_and_group_a3": segment_and_group_a3,
        "config_hash": config_hash,
        "extract_mlevel_patches": extract_mlevel_patches,
        "get_peak_rss_mb": get_peak_rss_mb,
    }


def _paired_bootstrap_delta(
    base_vals: list[float],
    cand_vals: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if not base_vals or len(base_vals) != len(cand_vals):
        return {"mean_delta": 0.0, "ci95": [0.0, 0.0], "wins": 0, "ties": 0, "losses": 0}
    b = np.asarray(base_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    d = c - b
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(d, size=d.size, replace=True))) for _ in range(n_boot)]
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    ties = int(d.size - wins - losses)
    return {
        "mean_delta": round(float(np.mean(d)), 4),
        "std_delta": round(float(np.std(d)), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def _load_tracks_for_split(
    data_root: Path,
    splits_path: Path,
    split_name: str,
    sources: list[str],
    rh: Any,
    golden_test_ids: set[str],
    max_tracks: int = 0,
) -> list[dict[str, Any]]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    target_ids = {str(x) for x in splits.get(split_name, [])}
    src_map = {
        "salami_ia": "salami_ia_index.json",
        "songformbench": "songformbench_index.json",
        "harmonixset": "harmonixset_index.json",
    }
    raw_tracks: list[dict[str, Any]] = []
    for s in sources:
        idx_p = data_root / src_map[s.strip().lower()]
        if not idx_p.is_file():
            continue
        for tr in json.loads(idx_p.read_text(encoding="utf-8")).get("tracks", []):
            if str(tr["song_id"]) in target_ids:
                tc = dict(tr)
                tc.setdefault("source_dataset", s.strip().upper())
                raw_tracks.append(tc)

    bg_cache = str(data_root / "cache" / "beatgrids")
    feat_cache = str(data_root / "cache" / "features")
    loaded: list[dict[str, Any]] = []
    for tr in raw_tracks:
        sid = str(tr["song_id"])
        ap, ann_dir_str = rh["resolve_track_paths"](tr, str(data_root))
        if not os.path.isfile(ap):
            continue
        try:
            tmap = rh["extract_tempo_map_for_audio"](ap, cache_dir=bg_cache)
            mf = rh["extract_mlevel_patches"](ap, tmap, cache_dir=feat_cache, cache_dtype="float16")
            dur = float(tmap.duration_sec)
            ann_dir = Path(ann_dir_str)
            up_int, up_lbl = rh["parse_salami_annotation"](str(ann_dir / "textfile1_uppercase.txt"), dur)
            lo_p = ann_dir / "textfile1_lowercase.txt"
            lo_int, lo_lbl = rh["parse_salami_annotation"](str(lo_p), dur) if lo_p.is_file() else (None, None)
            fn_p = ann_dir / "textfile1_functions.txt"
            fn_int, fn_lbl = rh["parse_salami_annotation"](str(fn_p), dur) if (fn_p.is_file() and fn_p.stat().st_size > 10) else (None, None)
            bt = mf["beat_times_sec"]
            bq = mf["beat_positions_qn"]
            tgts = rh["build_pairwise_and_boundary_targets"](bt, up_int, up_lbl, fn_int, fn_lbl)
            bpm_est = float(tmap.tempo_events[0].bpm_qn) if tmap.tempo_events else 120.0
            a0_feat = extract_bar_features([{"wav_path": ap, "bus": "MASTER", "name": sid}], bpm=bpm_est, cfg=StructureConfig(ml_mode="off"))
            bpms = [float(e.bpm_qn) for e in tmap.tempo_events] if tmap.tempo_events else [bpm_est]
            tempo_stab = "variable" if (len(bpms) > 1 and (max(bpms) - min(bpms)) > 2.0) else "stable"
            loaded.append({
                "song_id": sid,
                "source_dataset": str(tr.get("source_dataset") or "SALAMI_IA"),
                "is_golden_36": sid in golden_test_ids,
                "audio_path": ap,
                "duration_sec": dur,
                "bpm_hint": bpm_est,
                "tempo_stability": tempo_stab,
                "tempo_map": tmap,
                "a0_feat": a0_feat,
                "patches": mf["patches"],
                "beat_times_sec": bt,
                "beat_positions_qn": bq,
                "boundary_times_sec": 0.5 * (bt[:-1] + bt[1:]),
                "boundary_qns": np.asarray([time_to_beat_position(float(t), tmap) for t in 0.5 * (bt[:-1] + bt[1:])], dtype=np.float64),
                "n_beats": int(len(bt)),
                "upper_int": up_int,
                "upper_lbl": up_lbl,
                "lower_int": lo_int,
                "lower_lbl": lo_lbl,
                "func_int": fn_int,
                "func_lbl": fn_lbl,
                **tgts,
            })
        except Exception:
            continue
        if max_tracks > 0 and len(loaded) >= max_tracks:
            break
    return loaded


def _eval_sections_to_metrics(
    tr: dict[str, Any],
    est_int: np.ndarray,
    est_lbl: list[str],
    rh: Any,
    label_confs: list[float] | None = None,
    est_lower_int: np.ndarray | None = None,
    est_lower_lbl: list[str] | None = None,
    skip_lmeasure: bool = False,
) -> tuple[dict[str, Any], list[str], list[str], list[float]]:
    dur = float(tr["duration_sec"])
    m = rh["evaluate_track_predictions"](
        tr["upper_int"], tr["upper_lbl"], est_int, est_lbl, dur,
        None if skip_lmeasure else tr.get("lower_int"),
        None if skip_lmeasure else tr.get("lower_lbl"),
        None if skip_lmeasure else est_lower_int,
        None if skip_lmeasure else est_lower_lbl,
    )
    m["song_id"] = tr["song_id"]
    m["source_dataset"] = tr["source_dataset"]
    m["is_golden_36"] = bool(tr.get("is_golden_36", False))
    m["tempo_stability"] = str(tr.get("tempo_stability") or "stable")
    m["n_beats"] = int(tr["n_beats"])
    m["duration_sec"] = round(dur, 2)
    m["n_est_segs"] = int(len(est_int))
    m["n_ref_segs"] = int(len(tr["upper_int"]))

    # Missed boundary rate @ 3.0s
    ref_b = tr["upper_int"][1:, 0]
    est_b = est_int[1:, 0]
    if len(ref_b) > 0:
        if len(est_b) == 0:
            m["missed_bound_rate_3s"] = 1.0
        else:
            m["missed_bound_rate_3s"] = float(np.mean([np.min(np.abs(est_b - rb)) > 3.0 for rb in ref_b]))
    else:
        m["missed_bound_rate_3s"] = 0.0

    yt: list[str] = []
    yp: list[str] = []
    yc: list[float] = []
    if tr.get("func_int") is not None and len(tr["func_int"]) > 0:
        fi = tr["func_int"]
        fl = tr["func_lbl"]
        for t_probe in np.arange(0.25, dur, 0.5):
            ri = max(0, min(len(fi) - 1, int(np.searchsorted(fi[:, 0], t_probe, side="right")) - 1))
            gt = rh["map_salami_function_to_porgan"](fl[ri])
            if gt is None:
                continue
            ei = max(0, min(len(est_int) - 1, int(np.searchsorted(est_int[:, 0], t_probe, side="right")) - 1))
            pr = str(est_lbl[ei]).upper()
            if pr == "FINAL CHORUS":
                pr = "CHORUS"
            yt.append(gt)
            yp.append(pr)
            yc.append(float(label_confs[ei]) if (label_confs is not None and ei < len(label_confs)) else 0.5)
    return m, yt, yp, yc


def _semantic_summary(yt: list[str], yp: list[str], yc: list[float]) -> dict[str, Any]:
    if not yt:
        return {"macro_f1": 0.0, "per_class": {}, "confusion_matrix": [], "labels": [], "conf_conditioned_acc": {}}
    labels = sorted(set(yt))
    p, r, f, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    per_cls = {
        lbl: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f[i]), 4),
            "support_frames": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }
    macro_f1 = round(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)), 4)
    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    yt_arr = np.array(yt)
    yp_arr = np.array(yp)
    yc_arr = np.array(yc, dtype=np.float64)
    cond = {}
    for tier, lo, hi in [("low", 0.0, 0.45), ("med", 0.45, 0.70), ("high", 0.70, 1.01)]:
        mask = (yc_arr >= lo) & (yc_arr < hi)
        if np.any(mask):
            cond[tier] = {"count": int(np.sum(mask)), "accuracy": round(float(np.mean(yt_arr[mask] == yp_arr[mask])), 4)}
        else:
            cond[tier] = {"count": 0, "accuracy": 0.0}
    return {"macro_f1": macro_f1, "per_class": per_cls, "labels": labels, "confusion_matrix": cm, "conf_conditioned_acc": cond}


def _length_bucket(n_beats: int) -> str:
    if n_beats <= 256:
        return "<=256"
    if n_beats <= 512:
        return "257-512"
    if n_beats <= 768:
        return "513-768"
    if n_beats <= 1024:
        return "769-1024"
    return "1025+"


def _run_ml_for_tracks(tracks: list[dict[str, Any]], model_dir: Path, allow_research: bool) -> list[MLInferenceOutcome]:
    outs: list[MLInferenceOutcome] = []
    for tr in tracks:
        out = run_a3_inference(
            [],
            tr["tempo_map"],
            model_dir=str(model_dir),
            allow_research_models=allow_research,
            require_calibration=False,
            precomputed_patches=tr["patches"],
            precomputed_beats=(tr["beat_times_sec"], tr["beat_positions_qn"], tr["boundary_times_sec"], tr["boundary_qns"]),
        )
        outs.append(out)
    return outs


def _apply_cal_to_outcome(out: MLInferenceOutcome, cal_obj: dict[str, Any]) -> MLInferenceOutcome:
    if not out.used:
        return out
    probs, is_cal, cver = apply_boundary_calibration_array(out.boundary_logits, cal_obj, np)
    return MLInferenceOutcome(
        **{
            **out.__dict__,
            "boundary_probs": probs if is_cal else None,
            "is_calibrated": is_cal,
            "calibration_version": cver,
        }
    )


def _eval_pipeline_variant(
    tracks: list[dict[str, Any]],
    ml_outs: list[MLInferenceOutcome] | None,
    cfg_factory: Any,
    rh: Any,
    *,
    label_mode: str = "a0",  # "a0" | "e4_diag"
    e5_standalone: bool = False,
    skip_lmeasure: bool = False,
) -> dict[str, Any]:
    per_track: list[dict[str, Any]] = []
    yt_all: list[str] = []
    yp_all: list[str] = []
    yc_all: list[float] = []
    t_tot = 0.0
    dur_tot = 0.0

    for idx, tr in enumerate(tracks):
        dur = float(tr["duration_sec"])
        dur_tot += dur
        t0 = time.perf_counter()
        if e5_standalone and ml_outs is not None and ml_outs[idx].used:
            mo = ml_outs[idx]
            # Construct standalone approximate dense pair_probs for A3 reference using window matrices
            n_b = len(mo.beat_times_sec)
            pair_p = np.zeros((n_b, n_b, 3), dtype=np.float32)
            pair_p[:, :, 2] = 1.0
            for ws, we, ssec, sseg in mo.pairwise_windows:
                ssec_f = ssec.astype(np.float32)
                sseg_f = sseg.astype(np.float32)
                pair_p[ws:we, ws:we, 0] = sseg_f
                pair_p[ws:we, ws:we, 1] = np.clip(ssec_f - sseg_f, 0.0, 1.0)
                pair_p[ws:we, ws:we, 2] = np.clip(1.0 - ssec_f, 0.0, 1.0)
            b_probs = mo.boundary_probs if mo.boundary_probs is not None else (1.0 / (1.0 + np.exp(-np.clip(mo.boundary_logits, -20, 20))))
            zc = mo.z_full[:, :64]
            zr = mo.z_full[:, 64:]
            ci, cl, ri, rl, sl = rh["segment_and_group_a3"](
                zc, zr, pair_p, b_probs, mo.section_probs,
                mo.beat_times_sec, dur, penalty=4.2, b_weight=2.4, q_cut=0.50,
            )
            dt = time.perf_counter() - t0
            est_int, est_lbl, est_lo_int, est_lo_lbl = ci, sl, ri, rl
            l_confs = [0.5] * len(est_int)
        else:
            cfg = cfg_factory(ml_outs[idx] if ml_outs is not None else None)
            res = analyze_song_structure(
                [{"wav_path": tr["audio_path"], "bus": "MASTER", "name": tr["song_id"]}],
                bpm=float(tr["bpm_hint"]),
                config=cfg,
                precomputed_feat=tr.get("a0_feat"),
            )
            dt = time.perf_counter() - t0
            if res.sections:
                est_int = np.clip(np.asarray([[s.start_sec, s.end_sec] for s in res.sections], dtype=np.float64), 0.0, dur)
                valid = (est_int[:, 1] - est_int[:, 0]) > 0.05
                est_int = est_int[valid]
                kept_secs = [s for s, v in zip(res.sections, valid) if v]
                if label_mode == "e4_diag":
                    est_lbl = [s.ml_suggested_label or s.label for s in kept_secs]
                    l_confs = [float(s.ml_suggested_score or s.label_confidence) for s in kept_secs]
                else:
                    est_lbl = [s.label for s in kept_secs]
                    l_confs = [float(s.label_confidence) for s in kept_secs]
            else:
                est_int = np.array([[0.0, dur]], dtype=np.float64)
                est_lbl = ["UNKNOWN"]
                l_confs = [0.0]
            est_lo_int = est_lo_lbl = None

        t_tot += dt
        if len(est_int) == 0:
            est_int = np.array([[0.0, dur]], dtype=np.float64)
            est_lbl = ["UNKNOWN"]
            l_confs = [0.0]

        m, yt, yp, yc = _eval_sections_to_metrics(
            tr, est_int, est_lbl, rh,
            label_confs=l_confs, est_lower_int=est_lo_int, est_lower_lbl=est_lo_lbl,
            skip_lmeasure=skip_lmeasure,
        )
        m["runtime_sec"] = round(dt, 4)
        per_track.append(m)
        yt_all.extend(yt)
        yp_all.extend(yp)
        yc_all.extend(yc)

    agg = rh["aggregate_track_metrics"](per_track)
    agg["missed_bound_rate_3s"] = round(float(np.mean([p["missed_bound_rate_3s"] for p in per_track])), 4) if per_track else 0.0
    agg["mean_est_segs"] = round(float(np.mean([p["n_est_segs"] for p in per_track])), 2) if per_track else 0.0
    agg["mean_ref_segs"] = round(float(np.mean([p["n_ref_segs"] for p in per_track])), 2) if per_track else 0.0
    agg["wall_sec_per_audio_min"] = round(t_tot / max(1e-3, dur_tot / 60.0), 3)
    agg["peak_ram_mb"] = rh["get_peak_rss_mb"]()
    sem = _semantic_summary(yt_all, yp_all, yc_all)
    agg["semantic_macro_f1"] = sem["macro_f1"]
    agg["semantic_per_class"] = sem["per_class"]
    agg["semantic_conf_conditioned_acc"] = sem["conf_conditioned_acc"]

    # Per-domain, per-length, and tempo-stability bucket summaries
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_len: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tempo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in per_track:
        by_dom[p["source_dataset"]].append(p)
        if p.get("is_golden_36"):
            by_dom["Golden_SALAMI_36"].append(p)
        by_len[_length_bucket(int(p["n_beats"]))].append(p)
        by_tempo[str(p.get("tempo_stability") or "stable")].append(p)

    dom_agg = {k: rh["aggregate_track_metrics"](v) for k, v in sorted(by_dom.items())}
    len_agg = {k: rh["aggregate_track_metrics"](v) for k, v in sorted(by_len.items())}
    tempo_agg = {k: rh["aggregate_track_metrics"](v) for k, v in sorted(by_tempo.items())}
    return {
        "summary": agg,
        "per_domain": dom_agg,
        "per_length_bucket": len_agg,
        "per_tempo_stability": tempo_agg,
        "semantic_confusion": {"labels": sem["labels"], "matrix": sem["confusion_matrix"]},
        "per_track": per_track,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-repo", default=r"D:\Porgan Train")
    ap.add_argument("--data-root", default=r"D:\porgan_data")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--golden-splits", default=None)
    ap.add_argument("--sources", default="salami_ia,songformbench,harmonixset")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--allow-research", action="store_true")
    ap.add_argument("--fit-val-only", action="store_true", help="Fit calibration & DP thresholds on val and update model_dir")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    args = ap.parse_args()

    rh = _load_research_helpers(Path(args.research_repo))
    data_root = Path(args.data_root)
    model_dir = Path(args.model_dir)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    golden_test_ids: set[str] = set()
    if args.golden_splits and os.path.isfile(args.golden_splits):
        golden_test_ids = {str(x) for x in json.loads(Path(args.golden_splits).read_text(encoding="utf-8")).get("test", [])}

    bundle, err, _ = validate_and_load_artifact_bundle(str(model_dir), allow_research_models=args.allow_research)
    if bundle is None:
        raise RuntimeError(f"Cannot load artifact bundle {model_dir}: {err}")

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "model_version": bundle.model_version,
        "model_sha256": bundle.model_sha256,
        "license_tier": bundle.license_tier,
        "sources": sources,
    }

    if args.fit_val_only:
        val_tracks = _load_tracks_for_split(data_root, Path(args.splits), "val", sources, rh, golden_test_ids, max_tracks=args.max_val)
        print(f"[Val-Fit] Loaded {len(val_tracks)} validation tracks.", flush=True)
        val_ml = _run_ml_for_tracks(val_tracks, model_dir, args.allow_research)
        val_logits = np.concatenate([m.boundary_logits for m in val_ml if m.used])
        val_targets = np.concatenate([t["boundary_mid_targets"] for m, t in zip(val_ml, val_tracks) if m.used])

        ds_digest = str(bundle.manifest.get("dataset_manifest_digest") or "")
        cal_res = compare_boundary_calibrators(val_logits, val_targets, model_sha256=bundle.model_sha256, dataset_digest=ds_digest, split_name="val")
        (model_dir / "calibration.json").write_text(json.dumps(cal_res, indent=2), encoding="utf-8")
        print(f"[Val-Fit] Winner calibrator={cal_res['method']} | NLL={cal_res['val_after']['nll']} ECE={cal_res['val_after']['ece']} Brier={cal_res['val_after']['brier']} top_gap={cal_res['val_after']['top_bin_gap']}", flush=True)

        val_ml_cal = [_apply_cal_to_outcome(m, cal_res) for m in val_ml]
        # Grid search DP penalty & novelty bonus on validation ONLY (including OverSeg penalty per Spec 4.5)
        best_cfg = {"dp_penalty": 0.85, "dp_nov_bonus": 1.65, "score": -1e9, "hr05_f": 0.0, "over_seg": 0.0}
        grid_results = []
        for pen in (1.2, 1.8, 2.8, 4.2, 6.0):
            for nb in (1.4, 1.8):
                ev = _eval_pipeline_variant(
                    val_tracks, val_ml_cal,
                    lambda mo, p=pen, b=nb: StructureConfig(
                        ml_mode="hybrid", ml_precomputed_outcome=mo,
                        ml_dp_penalty_override=p, ml_nov_bonus_override=b,
                        ml_pairwise_blend_weight=0.20,
                    ),
                    rh,
                    skip_lmeasure=True,
                )
                sm = ev["summary"]
                over_pen = 0.08 * max(0.0, float(sm["over_seg_rate"]) - 0.45)
                sc = 0.40 * sm["hr05_f"] + 0.25 * sm["hr30_f"] + 0.20 * sm["pfc_f"] + 0.15 * sm["v_measure"] - over_pen
                row = {"dp_penalty": pen, "dp_nov_bonus": nb, "score": round(sc, 4), "hr05_f": sm["hr05_f"], "hr30_f": sm["hr30_f"], "pfc_f": sm["pfc_f"], "v_measure": sm["v_measure"], "over_seg_rate": sm["over_seg_rate"], "under_seg_rate": sm["under_seg_rate"]}
                grid_results.append(row)
                if sc > best_cfg["score"]:
                    best_cfg = {"dp_penalty": pen, "dp_nov_bonus": nb, "score": round(sc, 4), "hr05_f": sm["hr05_f"], "over_seg": sm["over_seg_rate"]}

        # Pairwise UPGMA blend weight ablation on val (0.0, 0.10, 0.20, 0.30)
        upgma_val = {}
        best_pw_w = 0.20
        best_pw_sc = -1e9
        for pw_w in (0.0, 0.10, 0.20, 0.30):
            ev_pw = _eval_pipeline_variant(
                val_tracks, val_ml_cal,
                lambda mo, w=pw_w: StructureConfig(
                    ml_mode="hybrid", ml_precomputed_outcome=mo,
                    ml_dp_penalty_override=best_cfg["dp_penalty"],
                    ml_nov_bonus_override=best_cfg["dp_nov_bonus"],
                    ml_pairwise_blend_weight=w,
                ),
                rh,
                skip_lmeasure=True,
            )
            spw = ev_pw["summary"]
            sc_pw = 0.5 * spw["pfc_f"] + 0.5 * spw["v_measure"]
            upgma_val[f"{int(pw_w * 100)}pct"] = {"pfc_f": spw["pfc_f"], "v_measure": spw["v_measure"], "nce_f": spw["nce_f"]}
            if sc_pw > best_pw_sc:
                best_pw_sc = sc_pw
                best_pw_w = pw_w

        thr_obj = json.loads((model_dir / "thresholds.json").read_text(encoding="utf-8"))
        thr_obj["thresholds_version"] = f"val_tuned_{bundle.model_version}"
        thr_obj["tuned_on_split"] = "val"
        for pf in ("single_mix", "multistem", "conservative"):
            thr_obj["fusion_profiles"][pf]["dp_penalty"] = best_cfg["dp_penalty"]
            thr_obj["fusion_profiles"][pf]["dp_nov_bonus"] = best_cfg["dp_nov_bonus"]
        thr_obj["pairwise_upgma"]["blend_weight_default"] = best_pw_w
        thr_obj["val_dp_grid"] = grid_results
        thr_obj["val_upgma_ablation"] = upgma_val
        (model_dir / "thresholds.json").write_text(json.dumps(thr_obj, indent=2), encoding="utf-8")

        # Update manifest metadata & checksums
        mf_obj = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
        mf_obj["calibration_method"] = cal_res["method"]
        mf_obj["calibration_version"] = cal_res["calibration_version"]
        mf_obj["threshold_profile"] = thr_obj["thresholds_version"]
        (model_dir / "model_manifest.json").write_text(json.dumps(mf_obj, indent=2), encoding="utf-8")
        write_checksums(model_dir)
        report["val_calibration"] = cal_res
        report["val_best_dp"] = best_cfg
        report["val_upgma_ablation"] = upgma_val
        # Clear cached session so test run reloads updated calibration/thresholds
        from engine.dsp.ml_structure import clear_model_cache
        clear_model_cache()

    # Untouched Test Split Evaluation (E0 - E5)
    test_tracks = _load_tracks_for_split(data_root, Path(args.splits), "test", sources, rh, golden_test_ids, max_tracks=args.max_test)
    print(f"[Test-Eval] Loaded {len(test_tracks)} untouched test tracks.", flush=True)
    t_load0 = time.perf_counter()
    bundle_t, err_t, _ = validate_and_load_artifact_bundle(str(model_dir), allow_research_models=args.allow_research)
    if bundle_t is None:
        raise RuntimeError(f"Reload failed: {err_t}")
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0
    test_ml = _run_ml_for_tracks(test_tracks, model_dir, args.allow_research)
    report["runtime_cold_load_ms"] = round(cold_load_ms, 2)
    report["ml_warm_sec_per_track"] = round(float(np.mean([m.runtime_sec for m in test_ml if m.used])), 3) if test_ml else 0.0
    report["test_calibration"] = compute_binary_calibration_metrics(
        np.concatenate([m.boundary_probs for m in test_ml if m.used and m.boundary_probs is not None]),
        np.concatenate([t["boundary_mid_targets"] for m, t in zip(test_ml, test_tracks) if m.used and m.boundary_probs is not None]),
    ) if any(m.boundary_probs is not None for m in test_ml) else {}

    best_pw_w = float((bundle_t.thresholds.get("pairwise_upgma") or {}).get("blend_weight_default", 0.20))

    ablations: dict[str, Any] = {}
    print("[Test-Eval] Running E0 (A0 DSP baseline)...", flush=True)
    ablations["E0_A0_DSP"] = _eval_pipeline_variant(test_tracks, None, lambda _mo: StructureConfig(ml_mode="off"), rh)

    print("[Test-Eval] Running E1 (A3 boundary only + A0 DP/UPGMA/labels)...", flush=True)
    ablations["E1_BoundaryOnly"] = _eval_pipeline_variant(
        test_tracks, test_ml,
        lambda mo: StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=mo, ml_use_pairwise_adjacent=False, ml_pairwise_blend_weight=0.0),
        rh,
    )

    print("[Test-Eval] Running E2 (A3 boundary + pairwise adjacent + A0 UPGMA/labels)...", flush=True)
    ablations["E2_BoundPairAdj"] = _eval_pipeline_variant(
        test_tracks, test_ml,
        lambda mo: StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=mo, ml_use_pairwise_adjacent=True, ml_pairwise_blend_weight=0.0),
        rh,
    )

    print(f"[Test-Eval] Running E3 (E2 + guarded A3 pairwise UPGMA w={best_pw_w:.2f})...", flush=True)
    ablations["E3_Hybrid_GuardedUPGMA"] = _eval_pipeline_variant(
        test_tracks, test_ml,
        lambda mo, w=best_pw_w: StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=mo, ml_use_pairwise_adjacent=True, ml_pairwise_blend_weight=w),
        rh,
    )

    # Extra UPGMA 10/20/30% comparison on test
    upgma_test: dict[str, Any] = {}
    for w_cand in (0.10, 0.20, 0.30):
        ev_u = _eval_pipeline_variant(
            test_tracks, test_ml,
            lambda mo, w=w_cand: StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=mo, ml_use_pairwise_adjacent=True, ml_pairwise_blend_weight=w),
            rh,
        )
        upgma_test[f"{int(w_cand * 100)}pct"] = ev_u["summary"]
    report["upgma_blend_ablation_test"] = upgma_test

    print("[Test-Eval] Running E4 (E3 + diagnostic A3 node semantic labels)...", flush=True)
    ablations["E4_NodeDiag"] = _eval_pipeline_variant(
        test_tracks, test_ml,
        lambda mo, w=best_pw_w: StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=mo, ml_use_pairwise_adjacent=True, ml_pairwise_blend_weight=w),
        rh, label_mode="e4_diag",
    )

    print("[Test-Eval] Running E5 (A3 standalone reference)...", flush=True)
    ablations["E5_A3_Standalone"] = _eval_pipeline_variant(
        test_tracks, test_ml, lambda _mo: StructureConfig(ml_mode="off"), rh, e5_standalone=True,
    )

    # Paired bootstrap CIs vs E0
    e0_pt = ablations["E0_A0_DSP"]["per_track"]
    boot_vs_e0: dict[str, Any] = {}
    for k in ("E1_BoundaryOnly", "E2_BoundPairAdj", "E3_Hybrid_GuardedUPGMA", "E4_NodeDiag", "E5_A3_Standalone"):
        kp = ablations[k]["per_track"]
        boot_vs_e0[k] = {
            metric: _paired_bootstrap_delta([x[metric] for x in e0_pt], [x[metric] for x in kp])
            for metric in ("hr05_f", "hr30_f", "pfc_f", "v_measure", "over_seg_rate", "under_seg_rate", "median_err_sec")
        }
    report["paired_bootstrap_vs_E0"] = boot_vs_e0

    # Over-segmentation failure gallery (worst 8 tracks in E3)
    e3_pt = sorted(ablations["E3_Hybrid_GuardedUPGMA"]["per_track"], key=lambda x: x["over_seg_rate"], reverse=True)
    report["overseg_failure_gallery"] = e3_pt[:8]
    report["ablations"] = ablations

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Saved full ablation report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
