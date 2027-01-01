"""
Background Feedback Tracker, Dynamic Trust Weights, and Rolling Feature Buffer.

- 100% stdlib-only at import time (lazy-imports numpy only when writing .npz).
- Never stores raw WAV audio; stores only compact float16 embeddings (z_full) +
  metrical_feats + user-edited markers for recent projects.
- Idle scanner checks previously processed DAW projects only when Porgan is open
  and the user is idle, skips stabilized projects after STABILITY_DAYS, and
  updates dynamic (tau_ml, tau_dsp) trust weights automatically.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

DEFAULT_TRUST: dict[str, dict[str, float]] = {
    "multitrack": {"tau_ml": 0.42, "tau_dsp": 0.58},
    "single_mix": {"tau_ml": 0.62, "tau_dsp": 0.38},
}
TRUST_MIN = 0.15
TRUST_MAX = 0.85
STABILITY_DAYS = 14.0
MAX_RECENT_FINETUNE_PROJECTS = 100


def get_feedback_dir() -> Path:
    env_dir = os.environ.get("PORGAN_FEEDBACK_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    from engine.dsp.ml_vault import get_vault_state_dir

    return get_vault_state_dir().parent / "feedback"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_trust_map() -> dict[str, dict[str, float]]:
    p = get_feedback_dir() / "trust_weights.json"
    out = {k: dict(v) for k, v in DEFAULT_TRUST.items()}
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for ctx in ("multitrack", "single_mix"):
                    if isinstance(raw.get(ctx), dict):
                        t_ml = float(raw[ctx].get("tau_ml", out[ctx]["tau_ml"]))
                        t_dsp = float(raw[ctx].get("tau_dsp", out[ctx]["tau_dsp"]))
                        s = max(1e-6, t_ml + t_dsp)
                        t_ml = max(TRUST_MIN, min(TRUST_MAX, t_ml / s))
                        t_dsp = 1.0 - t_ml
                        out[ctx] = {"tau_ml": round(t_ml, 4), "tau_dsp": round(t_dsp, 4)}
        except Exception:
            pass
    return out


def get_trust_weights(context: str = "multitrack") -> tuple[float, float]:
    ctx = "single_mix" if str(context).strip().lower() == "single_mix" else "multitrack"
    tmap = _load_trust_map()
    entry = tmap.get(ctx, DEFAULT_TRUST[ctx])
    return float(entry["tau_ml"]), float(entry["tau_dsp"])


def update_trust_weights(
    context: str,
    ml_score: float,
    dsp_score: float,
    eta: float = 0.18,
) -> tuple[float, float]:
    ctx = "single_mix" if str(context).strip().lower() == "single_mix" else "multitrack"
    tmap = _load_trust_map()
    cur_ml = float(tmap[ctx]["tau_ml"])
    cur_dsp = float(tmap[ctx]["tau_dsp"])

    new_ml = cur_ml * math.exp(max(-1.0, min(1.0, float(eta) * float(ml_score))))
    new_dsp = cur_dsp * math.exp(max(-1.0, min(1.0, float(eta) * float(dsp_score))))
    total = max(1e-9, new_ml + new_dsp)
    new_ml = max(TRUST_MIN, min(TRUST_MAX, new_ml / total))
    new_dsp = round(1.0 - new_ml, 4)
    new_ml = round(new_ml, 4)

    tmap[ctx] = {"tau_ml": new_ml, "tau_dsp": new_dsp}
    _atomic_write_json(get_feedback_dir() / "trust_weights.json", tmap)
    return new_ml, new_dsp


def read_daw_project_markers(path: str) -> Optional[list[dict[str, Any]]]:
    p = Path(path)
    if not p.is_file():
        return None
    ext = p.suffix.lower()
    try:
        if ext in (".npr", ".cpr"):
            from engine.daws.cubase_nuendo import read_nuendo_markers

            return read_nuendo_markers(str(p))

        if ext == ".rpp":
            txt = p.read_text(encoding="utf-8", errors="replace")
            out: list[dict[str, Any]] = []
            for m in re.finditer(r'^\s*MARKER\s+\d+\s+([0-9eE.+\-]+)\s+"([^"]*)"', txt, re.MULTILINE):
                out.append({"start_sec": round(float(m.group(1)), 4), "label": m.group(2).strip().upper()})
            out.sort(key=lambda x: x["start_sec"])
            return out

        if ext == ".dawproject":
            with zipfile.ZipFile(str(p), "r") as zf:
                if "project.xml" not in zf.namelist():
                    return None
                root = ET.fromstring(zf.read("project.xml"))
            out = []
            for el in root.iter():
                if el.tag.endswith("Marker"):
                    t_val = el.attrib.get("time") or el.attrib.get("position")
                    nm = (el.attrib.get("name") or "").strip().upper()
                    if t_val is not None:
                        out.append({"start_sec": round(float(t_val), 4), "label": nm or "MARKER"})
            out.sort(key=lambda x: x["start_sec"])
            return out

        if ext == ".tracktionedit":
            root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"))
            out = []
            for el in root.iter("MARKER"):
                t_val = el.attrib.get("start") or el.attrib.get("time")
                nm = (el.attrib.get("name") or "").strip().upper()
                if t_val is not None:
                    out.append({"start_sec": round(float(t_val), 4), "label": nm or "MARKER"})
            out.sort(key=lambda x: x["start_sec"])
            return out
    except Exception:
        return None
    return None


def _project_hash(path: str) -> str:
    norm = os.path.normcase(os.path.abspath(path))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _load_tracked_projects() -> dict[str, dict[str, Any]]:
    p = get_feedback_dir() / "tracked_projects.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _prune_recent_features(feat_dir: Path, cap: int = MAX_RECENT_FINETUNE_PROJECTS) -> None:
    if not feat_dir.is_dir():
        return
    npz_files = sorted(feat_dir.glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)
    for old_f in npz_files[cap:]:
        try:
            old_f.unlink()
            gt_f = feat_dir / f"{old_f.stem}_gt.json"
            if gt_f.is_file():
                gt_f.unlink()
        except OSError:
            pass


def register_tracked_project(
    project_path: str,
    *,
    daw_type: str,
    context: str,
    bpm: float,
    time_sig_num: int,
    time_sig_den: int,
    written_markers: list[dict[str, Any]],
    a3_snapshot: Optional[dict[str, Any]] = None,
    dsp_snapshot: Optional[dict[str, Any]] = None,
    z_full: Any = None,
    metrical_feats: Any = None,
    beat_times_sec: Any = None,
    is_downbeat: Any = None,
) -> dict[str, Any]:
    if not project_path or not os.path.isfile(project_path):
        return {"registered": False}

    fb_dir = get_feedback_dir()
    feat_dir = fb_dir / "recent_features"
    ph = _project_hash(project_path)
    now = time.time()
    try:
        mtime = float(os.path.getmtime(project_path))
    except OSError:
        mtime = now

    clean_markers = [
        {"label": str(m.get("label") or "").strip().upper(), "start_sec": round(float(m.get("start_sec", 0.0)), 4)}
        for m in (written_markers or [])
    ]
    tracked = _load_tracked_projects()
    tracked[ph] = {
        "project_hash": ph,
        "project_path": os.path.abspath(project_path),
        "daw_type": str(daw_type or ""),
        "context": "single_mix" if str(context).lower() == "single_mix" else "multitrack",
        "bpm": round(float(bpm or 120.0), 3),
        "time_sig_num": int(time_sig_num or 4),
        "time_sig_den": int(time_sig_den or 4),
        "status": "watching",
        "last_porgan_run_ts": now,
        "last_scanned_ts": now,
        "last_scanned_mtime": mtime,
        "written_markers": clean_markers,
        "a3_snapshot": a3_snapshot or {},
        "dsp_snapshot": dsp_snapshot or {},
    }
    _atomic_write_json(fb_dir / "tracked_projects.json", tracked)

    if z_full is not None and metrical_feats is not None:
        try:
            import numpy as np  # type: ignore

            feat_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(feat_dir / f"{ph}.npz"),
                z_full=np.asarray(z_full, dtype=np.float16),
                metrical_feats=np.asarray(metrical_feats, dtype=np.float16),
                beat_times_sec=np.asarray(beat_times_sec if beat_times_sec is not None else [], dtype=np.float32),
                is_downbeat=np.asarray(is_downbeat if is_downbeat is not None else [], dtype=bool),
            )
            _prune_recent_features(feat_dir, MAX_RECENT_FINETUNE_PROJECTS)
        except Exception:
            pass

    return {"registered": True, "project_hash": ph}


def _markers_differ(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    if len(a) != len(b):
        return True
    for ma, mb in zip(a, b):
        if str(ma.get("label") or "").strip().upper() != str(mb.get("label") or "").strip().upper():
            return True
        if abs(float(ma.get("start_sec", 0.0)) - float(mb.get("start_sec", 0.0))) > 0.20:
            return True
    return False


def _score_source_against_gt(
    cand_bounds: list[float],
    cand_labels: list[str],
    gt_markers: list[dict[str, Any]],
) -> float:
    if not gt_markers or not cand_bounds:
        return 0.0
    gt_t = [float(m.get("start_sec", 0.0)) for m in gt_markers]

    def _f1(tol: float) -> float:
        used: set[int] = set()
        hits = 0
        for g in gt_t:
            bj, bd = -1, 1e9
            for j, et in enumerate(cand_bounds):
                if j in used:
                    continue
                d = abs(et - g)
                if d <= tol and d < bd:
                    bd, bj = d, j
            if bj >= 0:
                used.add(bj)
                hits += 1
        p = hits / max(1, len(cand_bounds))
        r = hits / max(1, len(gt_t))
        return (2.0 * p * r / max(1e-9, p + r)) if hits > 0 else 0.0

    f05 = _f1(0.5)
    f30 = _f1(3.0)

    # Approximate label agreement at matched GT markers
    lbl_ok = 0
    for m in gt_markers:
        g_t = float(m.get("start_sec", 0.0))
        g_l = str(m.get("label") or "").strip().upper()
        best_idx = min(range(len(cand_bounds)), key=lambda idx: abs(cand_bounds[idx] - g_t))
        if best_idx < len(cand_labels) and str(cand_labels[best_idx]).strip().upper() == g_l:
            lbl_ok += 1
    lbl_acc = lbl_ok / max(1, len(gt_markers))
    return 0.40 * f05 + 0.35 * f30 + 0.25 * lbl_acc


def _upsert_feedback_log(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ph = record["project_hash"]
    kept: list[str] = []
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if obj.get("project_hash") == ph:
                    continue
            except Exception:
                pass
            kept.append(s)
    kept.append(json.dumps(record, ensure_ascii=False))
    # Keep rolling cap on log entries matching recent finetune window * 5
    if len(kept) > MAX_RECENT_FINETUNE_PROJECTS * 5:
        kept = kept[-(MAX_RECENT_FINETUNE_PROJECTS * 5) :]
    tmp = log_path.with_name(f"{log_path.name}.tmp.{os.getpid()}")
    tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
    os.replace(tmp, log_path)


def run_idle_feedback_scan(
    *,
    max_projects_per_tick: int = 2,
    stability_days: float = STABILITY_DAYS,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    fb_dir = get_feedback_dir()
    feat_dir = fb_dir / "recent_features"
    tracked = _load_tracked_projects()
    now = float(now_ts if now_ts is not None else time.time())
    stab_sec = float(stability_days) * 86400.0

    scanned = 0
    updated = 0
    stabilized = 0
    missing = 0
    updated_projects: list[str] = []
    dirty = False

    for ph, entry in tracked.items():
        if entry.get("status") != "watching":
            continue
        ppath = str(entry.get("project_path") or "")
        if not ppath or not os.path.isfile(ppath):
            entry["status"] = "missing"
            missing += 1
            dirty = True
            continue

        try:
            mtime = float(os.path.getmtime(ppath))
        except OSError:
            entry["status"] = "missing"
            missing += 1
            dirty = True
            continue

        last_mtime = float(entry.get("last_scanned_mtime") or 0.0)
        last_run = float(entry.get("last_porgan_run_ts") or now)

        if mtime <= last_mtime + 1e-3:
            if (now - max(mtime, last_run)) >= stab_sec:
                entry["status"] = "stabilized"
                entry["last_scanned_ts"] = now
                stabilized += 1
                dirty = True
            continue

        if scanned >= max(1, int(max_projects_per_tick)):
            continue

        scanned += 1
        dirty = True
        user_markers = read_daw_project_markers(ppath)
        entry["last_scanned_mtime"] = mtime
        entry["last_scanned_ts"] = now

        if not user_markers:
            continue

        written = entry.get("written_markers") or []
        if _markers_differ(user_markers, written):
            a3_snap = entry.get("a3_snapshot") or {}
            dsp_snap = entry.get("dsp_snapshot") or {}
            s_ml = _score_source_against_gt(
                [float(x) for x in (a3_snap.get("boundary_times_sec") or [])],
                list(a3_snap.get("labels") or []),
                user_markers,
            )
            s_dsp = _score_source_against_gt(
                [float(x) for x in (dsp_snap.get("boundary_times_sec") or [])],
                list(dsp_snap.get("labels") or []),
                user_markers,
            )
            ctx = str(entry.get("context") or "multitrack")
            tau_ml, tau_dsp = update_trust_weights(ctx, s_ml, s_dsp)

            rec = {
                "project_hash": ph,
                "daw_type": entry.get("daw_type", ""),
                "context": ctx,
                "bpm": entry.get("bpm", 120.0),
                "time_sig_num": entry.get("time_sig_num", 4),
                "time_sig_den": entry.get("time_sig_den", 4),
                "updated_ts": now,
                "ml_score": round(s_ml, 4),
                "dsp_score": round(s_dsp, 4),
                "tau_ml_after": tau_ml,
                "tau_dsp_after": tau_dsp,
                "user_markers": user_markers,
            }
            _upsert_feedback_log(fb_dir / "feedback_log.jsonl", rec)

            if (feat_dir / f"{ph}.npz").is_file():
                _atomic_write_json(feat_dir / f"{ph}_gt.json", {"project_hash": ph, "user_markers": user_markers, "updated_ts": now})
                _prune_recent_features(feat_dir, MAX_RECENT_FINETUNE_PROJECTS)

            entry["written_markers"] = user_markers
            updated += 1
            updated_projects.append(ph)

    if dirty:
        _atomic_write_json(fb_dir / "tracked_projects.json", tracked)

    gt_count = len(list(feat_dir.glob("*_gt.json"))) if feat_dir.is_dir() else 0
    return {
        "scanned": scanned,
        "updated": updated,
        "stabilized": stabilized,
        "missing": missing,
        "watching": sum(1 for e in tracked.values() if e.get("status") == "watching"),
        "recent_finetune_ready": gt_count,
        "trust_weights": _load_trust_map(),
        "updated_projects": updated_projects,
    }


def get_feedback_status() -> dict[str, Any]:
    fb_dir = get_feedback_dir()
    feat_dir = fb_dir / "recent_features"
    tracked = _load_tracked_projects()
    gt_count = len(list(feat_dir.glob("*_gt.json"))) if feat_dir.is_dir() else 0
    return {
        "total_tracked": len(tracked),
        "watching": sum(1 for e in tracked.values() if e.get("status") == "watching"),
        "stabilized": sum(1 for e in tracked.values() if e.get("status") == "stabilized"),
        "missing": sum(1 for e in tracked.values() if e.get("status") == "missing"),
        "recent_finetune_ready": gt_count,
        "recent_cap": MAX_RECENT_FINETUNE_PROJECTS,
        "trust_weights": _load_trust_map(),
    }
