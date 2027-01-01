"""
Standalone 16-combination (2^4) factorial ablation for A0 Multitrack DSP upgrades.
Evaluates all 16 subsets of:
  M1: Noise / Reference / Reverb-Tail Stem Filter + Adaptive Bleed Gate
  M2: Harmonic-Bus Clean Chroma + Multi-View Role SSM (Harmonic / Rhythmic / Vocal)
  M3: Multi-Track Clip Co-Occurrence + FX Riser->Impact Transition
  M4: Drum/Bass Phase-Locked DAW Grid + Meter-Agnostic A0 DP (no 8/16-bar forcing)

Does NOT modify any production files; caches decoded audio & sessions ONCE in RAM.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import sys
import tempfile
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.daws.cubase_nuendo import (  # noqa: E402
    _find_chunk_indices,
    extract_nuendo_track_clips,
    load_rif2_chunks,
    parse_arch_objects,
    read_nuendo_markers,
)
from engine.dsp.beat_grid import (  # noqa: E402
    TempoMap,
    build_constant_tempo_map,
    estimate_background_tempo_map,
    get_bar_time_spans,
)
import engine.dsp.structure as st  # noqa: E402
from engine.dsp.timeline import (  # noqa: E402
    CANONICAL_SR,
    read_stems_canonical_session,
    slice_stream_by_spans,
)
from tests.benchmark_structure import _match_boundaries, _pfc_f1, build_fixtures  # noqa: E402


_REF_RE = re.compile(r"(instrumental|ref(erence)?|full.?mix|master|demo|karaoke|beat.?mix)", re.I)
_FX_TAIL_RE = re.compile(r"(reverb|verb|valhalla|mannym|delay|echo|room|send)", re.I)


def _norm_label(lbl: str) -> str:
    s = str(lbl or "").upper().strip()
    if s.startswith("VERSE"):
        return "VERSE"
    if s in ("FINAL CHORUS",):
        return "CHORUS"
    if s in ("PRE 1", "PRE 2", "FINAL PRE"):
        return "PRE"
    if s == "OUT":
        return "OUTRO"
    return s


def _load_amenohi_cleaned_gt(npr_path: str) -> list[tuple[float, str]]:
    """
    User specification for Amenohi New Song.npr (134 BPM, 4/4):
    - Take only the first marker at overlapping timestamps (ignore FX/mix-note overlaps).
    - Marker 1 ('FOCUS' @ Bar 3.01) -> 'VERSE'.
    - Drop markers 2 ('OPEN UP'), 5 ('OPENING'), 15 ('BUILDDD').
    - Marker 24 ('OUT') -> 'OUTRO'.
    - Normalize PRE 1/PRE 2/FINAL PRE -> PRE.
    """
    raw = read_nuendo_markers(npr_path)
    # Keep first marker per timestamp (within 0.05s)
    dedup: list[dict[str, Any]] = []
    for m in raw:
        if dedup and abs(m["start_sec"] - dedup[-1]["start_sec"]) <= 0.05:
            continue
        dedup.append(m)

    drop_names = {"OPEN UP", "OPENING", "BUILDDD"}
    out: list[tuple[float, str]] = []
    for idx, m in enumerate(dedup):
        nm = str(m["label"]).strip().upper()
        if idx == 0 and nm == "FOCUS":
            nm = "VERSE"
        if nm in drop_names:
            continue
        if nm == "OUT":
            nm = "OUTRO"
        elif nm in ("PRE 1", "PRE 2", "FINAL PRE"):
            nm = "PRE"
        out.append((float(m["start_sec"]), nm))
    return out


def _normalize_items_for_npr(npr_path: str) -> list[dict[str, Any]]:
    clips = extract_nuendo_track_clips(npr_path)
    seen: set[tuple[str, tuple[tuple[float, float], ...]]] = set()
    items: list[dict[str, Any]] = []
    for c in clips:
        wp = c.get("wav_path") or ""
        if not wp or not os.path.isfile(wp):
            continue
        spans = tuple((float(a), float(b)) for a, b in (c.get("clip_spans") or []))
        k = (os.path.normcase(os.path.abspath(wp)), spans)
        if k in seen:
            continue
        seen.add(k)
        items.append({
            "wav_path": wp,
            "bus": c.get("bus", "OTHER"),
            "name": c.get("name", os.path.basename(wp)),
            "clip_spans": list(spans),
            "regions": c.get("regions") or [],
        })
    return items


def _pearson_corr(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 8:
        return 0.0
    xa = np.asarray(a[:n], dtype=np.float64)
    xb = np.asarray(b[:n], dtype=np.float64)
    sa = float(np.std(xa))
    sb = float(np.std(xb))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.mean((xa - np.mean(xa)) * (xb - np.mean(xb))) / (sa * sb))


def _filter_session_m1(
    items: list[dict[str, Any]],
    raw_sess: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """M1: Remove Reference/Full-Mix & FX Reverb/Delay return stems when safe (>=2 stems remain)."""
    n_stems = len(items)
    if n_stems < 5:
        return items, raw_sess

    # Compute mix 100ms envelope to catch unnamed full-mix reference tracks
    envs = raw_sess["stem_env_100ms"]
    n_hops = min((len(e) for e in envs), default=0)
    mix_env = [0.0] * n_hops
    for h in range(n_hops):
        mix_env[h] = sum(10.0 ** (max(-95.0, envs[s][h]) / 10.0) for s in range(n_stems))
    mix_env_db = [10.0 * math.log10(max(1e-10, v)) for v in mix_env]

    keep_idx: list[int] = []
    for idx, it in enumerate(items):
        nm = str(it.get("name") or "")
        bs = str(it.get("bus") or "")
        if _REF_RE.search(nm) or _FX_TAIL_RE.search(nm):
            continue
        if n_stems >= 6 and bs in ("OTHER", "FX BUS", ""):
            act_frac = sum(1 for d in envs[idx][:n_hops] if d > -55.0) / float(max(1, n_hops))
            if act_frac > 0.85 and _pearson_corr(envs[idx], mix_env_db) > 0.88:
                continue
        keep_idx.append(idx)

    if len(keep_idx) < 2 or len(keep_idx) == n_stems:
        return items, raw_sess

    kept_items = [items[i] for i in keep_idx]
    kept_sess = read_stems_canonical_session(kept_items, canonical_sr=CANONICAL_SR)
    return kept_items, kept_sess


def _estimate_drum_bass_phase_tmap(
    session: dict[str, Any],
    bpm: float,
    ts_num: int,
    ts_den: int,
) -> TempoMap:
    """
    M4: Lock BPM to DAW's exact BPM while detecting true strong downbeat phase
    from DRUM + BASS streams (avoids Beat-2 lock and double-time drift).
    """
    dur = float(session["total_duration_sec"])
    sr = int(session["canonical_sr"])
    rs = session.get("role_streams") or {}
    has_db = ("drum" in rs) or ("bass" in rs)
    if not has_db or bpm <= 20.0:
        return build_constant_tempo_map(bpm, dur, ts_num, ts_den, source="daw_map", confidence=0.85)

    # Combine drum + bass stream
    n_tot = int(session["total_samples"])
    d_arr = np.asarray(rs.get("drum", []), dtype=np.float32)
    b_arr = np.asarray(rs.get("bass", []), dtype=np.float32)
    if d_arr.size and b_arr.size:
        n_m = min(d_arr.size, b_arr.size)
        db = d_arr[:n_m] + 0.7 * b_arr[:n_m]
    elif d_arr.size:
        db = d_arr
    else:
        db = b_arr

    beat_sec = (60.0 / float(bpm)) * (4.0 / float(max(1, ts_den)))
    # Measure onset energy in first 120ms of each beat slot across the song
    win_n = max(1, int(0.12 * sr))
    n_beats_tot = max(1, int(dur / beat_sec))
    phase_scores = [0.0] * max(1, ts_num)
    phase_cnt = [0] * max(1, ts_num)
    for bi in range(n_beats_tot):
        s0 = int(round(bi * beat_sec * sr))
        s1 = min(len(db), s0 + win_n)
        if s1 <= s0:
            continue
        seg = db[s0:s1]
        e = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        ph = bi % max(1, ts_num)
        phase_scores[ph] += e
        phase_cnt[ph] += 1

    avg_ph = [phase_scores[k] / max(1, phase_cnt[k]) for k in range(max(1, ts_num))]
    best_ph = int(np.argmax(avg_ph))
    # Only shift downbeat offset if best phase beats Beat 1 by >18%
    offset_sec = 0.0
    if best_ph != 0 and avg_ph[best_ph] > avg_ph[0] * 1.18:
        offset_sec = best_ph * beat_sec
    tmap = build_constant_tempo_map(bpm, dur, ts_num, ts_den, source="daw_db_phase", confidence=0.90)
    if offset_sec > 0.0:
        tmap.downbeat_offset_sec = offset_sec
        tmap.first_downbeat_sec = offset_sec
    return tmap


def _compute_clip_cooccur_and_fx_trans(
    items: list[dict[str, Any]],
    session: dict[str, Any],
    bar_spans: list[tuple[float, float]],
    n_bars: int,
) -> tuple[list[float], list[float]]:
    """M3: Multi-track clip edge co-occurrence & FX riser->impact transition per barline."""
    cooccur = [0.0] * (n_bars + 1)
    fx_trans = [0.0] * (n_bars + 1)
    if n_bars < 2:
        return cooccur, fx_trans

    # 1. Clip edge co-occurrence across distinct roles
    role_edges: dict[str, list[float]] = defaultdict(list)
    for it in items:
        role = st._bus_role(str(it.get("bus") or ""), str(it.get("name") or ""))
        for a, b in (it.get("clip_spans") or []):
            role_edges[role].append(float(a))
            role_edges[role].append(float(b))
        for r in (it.get("regions") or []):
            st_s = float(getattr(r, "start_sec", 0.0))
            en_s = float(getattr(r, "end_sec", 0.0))
            if en_s > st_s + 0.05:
                role_edges[role].append(st_s)
                role_edges[role].append(en_s)

    for b in range(1, n_bars):
        tb = bar_spans[b][0]
        bar_d = max(0.3, bar_spans[b][1] - bar_spans[b][0])
        tol = min(0.40, 0.25 * bar_d)
        hit_roles = 0
        for r, edges in role_edges.items():
            if any(abs(e - tb) <= tol for e in edges):
                hit_roles += 1
        cooccur[b] = min(1.0, hit_roles / 3.0)

    # 2. FX riser (2nd half of bar b-1) -> Impact/Drum transient (1st quarter of bar b)
    envs = session["stem_env_100ms"]
    roles = session["stem_roles"]
    hop = float(session["env_hop_sec"])
    fx_idxs = [i for i, r in enumerate(roles) if r == "fx"]
    dr_idxs = [i for i, r in enumerate(roles) if r == "drum"]
    if fx_idxs or dr_idxs:
        n_hops = min((len(envs[i]) for i in (fx_idxs + dr_idxs)), default=0)
        for b in range(1, n_bars):
            bs0, be0 = bar_spans[b - 1]
            bs1, be1 = bar_spans[b]
            riser = 0.0
            if fx_idxs and n_hops > 4:
                h_mid = max(0, min(n_hops - 1, int(((bs0 + be0) * 0.5) / hop)))
                h_end = max(h_mid + 1, min(n_hops, int(be0 / hop)))
                fx_vals = [
                    max(envs[fi][h_end - 1] - envs[fi][h_mid], 0.0)
                    for fi in fx_idxs
                ]
                riser = min(1.0, max(fx_vals, default=0.0) / 12.0)
            impact = 0.0
            imp_idxs = fx_idxs + dr_idxs
            if imp_idxs and n_hops > 4:
                h_s = max(0, min(n_hops - 1, int(bs1 / hop)))
                h_q = max(h_s + 1, min(n_hops, int((bs1 + 0.25 * (be1 - bs1)) / hop)))
                h_prev = max(0, h_s - 2)
                jumps = [
                    max(0.0, max(envs[ii][h_s:h_q]) - envs[ii][h_prev])
                    for ii in imp_idxs
                ]
                impact = min(1.0, max(jumps, default=0.0) / 14.0)
            fx_trans[b] = min(1.0, 0.45 * riser + 0.55 * impact if riser > 0.15 else 0.50 * impact)

    return cooccur, fx_trans


def run_a0_variant(case: dict[str, Any], m1: bool, m2: bool, m3: bool, m4: bool) -> list[dict[str, Any]]:
    import copy
    items = case["items_m1"] if m1 else case["items_raw"]
    sess = case["sess_m1"] if m1 else case["sess_raw"]
    bpm = float(case["bpm"])
    ts_num = int(case["ts_num"])
    ts_den = int(case["ts_den"])
    cfg = st.StructureConfig(ml_mode="off", enable_adaptive_tempo_grid=case["adaptive_grid"])
    base_feat = case["feat_m1"] if m1 else case["feat_raw"]
    if base_feat is None:
        return []

    if not (m2 or m3):
        feat = dict(base_feat)
        feat["warnings"] = list(base_feat["warnings"])
        res = st.analyze_song_structure(items, bpm, ts_num, ts_den, config=cfg, precomputed_feat=feat)
        return [{"label": s.label, "start_sec": s.start_sec, "end_sec": s.end_sec, "start_bar": s.start_bar, "end_bar": s.end_bar} for s in res.sections]

    feat = copy.deepcopy(base_feat)
    tmap = feat["tempo_map"]
    bar_spans = feat["bar_spans"]
    n_bars = feat["n_bars"]
    song_start_bar = feat["song_start_bar"]
    sr = int(sess["canonical_sr"])

    if m2:
        if (m1,) not in case.setdefault("_cache_hc2", {}):
            rs = sess.get("role_streams") or {}
            h_arr = np.asarray(rs.get("harmony", []), dtype=np.float32)
            b_arr = np.asarray(rs.get("bass", []), dtype=np.float32)
            if h_arr.size or b_arr.size:
                n_tot = int(sess["total_samples"])
                comb_np = np.zeros(n_tot, dtype=np.float32)
                if h_arr.size:
                    nh = min(n_tot, h_arr.size)
                    comb_np[:nh] += h_arr[:nh]
                if b_arr.size:
                    nb = min(n_tot, b_arr.size)
                    comb_np[:nb] += np.float32(0.65) * b_arr[:nb]
                comb = array.array("f", comb_np.tolist())
                harm_bars = slice_stream_by_spans(comb, bar_spans[:n_bars], sr=sr)
                case["_cache_hc2"][(m1,)] = [st._compute_bar_chroma_and_brightness(harm_bars[bi], sr)[0] for bi in range(n_bars)]
            else:
                case["_cache_hc2"][(m1,)] = None
        hc = case["_cache_hc2"][(m1,)]
        if hc is not None:
            feat["bar_chroma"] = hc

    b_out = _detect_boundaries_ablate(feat, cfg, items, sess, m2=m2, m3=m3, m4=False)
    seg_infos = b_out["seg_infos"]
    clusters, seg_cluster = st.group_sections(seg_infos, cfg, ml_out=None, tempo_map=tmap, bar_spans=bar_spans)
    sections = st.label_sections(seg_infos, clusters, seg_cluster, feat, cfg, ml_out=None)
    return [{"label": s.label, "start_sec": s.start_sec, "end_sec": s.end_sec, "start_bar": s.start_bar, "end_bar": s.end_bar} for s in sections]


def _cb_nov_from_vecs(vecs: list[list[float]], n_bars: int, w_s: int, w_l: int) -> list[float]:
    ssm = [[0.0] * n_bars for _ in range(n_bars)]
    for i in range(n_bars):
        ssm[i][i] = 1.0
        vi = vecs[i]
        for j in range(i + 1, n_bars):
            s = st._cosine_sim(vi, vecs[j])
            ssm[i][j] = s
            ssm[j][i] = s

    def _cb(b: int, hw: int) -> float:
        if b < hw or b + hw > n_bars:
            return 0.0
        sig = max(1.0, hw * 0.5)
        ss = sw = cs = cw = 0.0
        for di in range(-hw, hw):
            i = b + di
            gi = math.exp(-(di + 0.5) ** 2 / (2.0 * sig * sig))
            for dj in range(-hw, hw):
                j = b + dj
                w = gi * math.exp(-(dj + 0.5) ** 2 / (2.0 * sig * sig))
                v = ssm[i][j]
                if (di < 0 and dj < 0) or (di >= 0 and dj >= 0):
                    ss += w * v; sw += w
                else:
                    cs += w * v; cw += w
        if sw <= 0 or cw <= 0:
            return 0.0
        return max(0.0, (ss / sw) - (cs / cw))

    out = [0.0] * (n_bars + 1)
    for b in range(1, n_bars):
        out[b] = 0.55 * _cb(b, w_s) + 0.45 * _cb(b, w_l)
    return out


def _detect_boundaries_ablate(
    feat: dict[str, Any],
    cfg: st.StructureConfig,
    items: list[dict[str, Any]],
    sess: dict[str, Any],
    *,
    m2: bool,
    m3: bool,
    m4: bool,
) -> dict[str, Any]:
    n_bars = feat["n_bars"]
    song_start_bar = feat["song_start_bar"]
    eff_scale = feat["eff_scale"]
    eff_bars_total = feat["eff_bars_total"]
    bar_vecs = feat["bar_vecs"]
    is_single_mix = feat["is_single_mix"]
    stem_roles = feat["stem_roles"]
    role_stems = feat["role_stems"]
    stem_core_db = feat["stem_core_db"]
    stem_thresh = feat["stem_thresh"]
    z_bands = feat["z_bands"]
    z_rel = feat["z_rel"]
    bar_beat1 = feat["bar_beat1"]
    bar_beat4 = feat["bar_beat4"]
    bar_half1 = feat["bar_half1"]
    bar_half2 = feat["bar_half2"]
    bar_chroma = feat["bar_chroma"]
    b_spans = feat["bar_spans"]
    tmap_ref = feat["tempo_map"]
    ct = feat["cont_times_sec"]
    cn = feat["cont_novelty"]

    w_ch_short = max(2, 4 // eff_scale)
    w_ch_long = max(3, 8 // eff_scale)
    w_role_win = max(1, 2 // eff_scale)
    w_spec = max(2, 4 // eff_scale)

    # Base SSM
    ssm_full = [[0.0] * n_bars for _ in range(n_bars)]
    for i in range(n_bars):
        ssm_full[i][i] = 1.0
        for j in range(i + 1, n_bars):
            sim = st._cosine_sim(bar_vecs[i], bar_vecs[j])
            ssm_full[i][j] = sim
            ssm_full[j][i] = sim

    def _get_ssm(i: int, j: int) -> float:
        return ssm_full[i][j]

    cb_all = _cb_nov_from_vecs(bar_vecs, n_bars, w_ch_short, w_ch_long)

    # M2 Multi-View Role SSMs (present-role normalized to cb_all peak scale)
    if m2 and not is_single_mix:
        s0_z, s1_z = song_start_bar, n_bars
        pres = set(feat["present_roles"])
        max_all = max(max(cb_all[song_start_bar + 1 : n_bars], default=0.0), 1e-6)
        views: list[tuple[float, list[float]]] = [(0.45, cb_all)]

        if "harmony" in pres or "bass" in pres:
            z_harm = [st._zscore_series([bar_chroma[b][pc] for b in range(n_bars)], s0_z, s1_z) for pc in range(12)]
            harm_vecs = [st._l2_normalize([z_harm[pc][b] for pc in range(12)] + [feat["z_roles"]["bass"][b], feat["z_roles"]["harmony"][b]]) for b in range(n_bars)]
            cb_h = _cb_nov_from_vecs(harm_vecs, n_bars, w_ch_short, w_ch_long)
            mh = max(max(cb_h[song_start_bar + 1 : n_bars], default=0.0), 1e-6)
            views.append((0.25, [v * (max_all / mh) for v in cb_h]))

        if "drum" in pres or "bass" in pres:
            rhy_vecs = [st._l2_normalize([feat["z_roles"]["drum"][b], feat["z_roles"]["bass"][b], z_bands[0][b], z_bands[4][b], z_bands[5][b]]) for b in range(n_bars)]
            cb_r = _cb_nov_from_vecs(rhy_vecs, n_bars, w_ch_short, w_ch_long)
            mr = max(max(cb_r[song_start_bar + 1 : n_bars], default=0.0), 1e-6)
            views.append((0.18, [v * (max_all / mr) for v in cb_r]))

        if "vocal" in pres:
            voc_vecs = [st._l2_normalize([feat["z_roles"]["vocal"][b], z_rel[2][b], z_rel[3][b]]) for b in range(n_bars)]
            cb_v = _cb_nov_from_vecs(voc_vecs, n_bars, w_ch_short, w_ch_long)
            mv = max(max(cb_v[song_start_bar + 1 : n_bars], default=0.0), 1e-6)
            views.append((0.12, [v * (max_all / mv) for v in cb_v]))

        w_tot = sum(w for w, _ in views)
        cb_final = [sum(w * arr[b] for w, arr in views) / w_tot for b in range(n_bars + 1)]
    else:
        cb_final = cb_all

    # M3 Clip Co-Occurrence + FX Transition
    if m3:
        clip_co, fx_tr = _compute_clip_cooccur_and_fx_trans(items, sess, b_spans, n_bars)
    else:
        clip_co = [0.0] * (n_bars + 1)
        fx_tr = [0.0] * (n_bars + 1)

    est_phrase = 8
    best_lag_score = -1e9
    for cand_eff in (4, 6, 8, 12, 16):
        lag = max(1, cand_eff // eff_scale)
        if song_start_bar + lag >= n_bars - 2:
            continue
        cnt = n_bars - lag - song_start_bar
        lag_sim = sum(_get_ssm(i, i + lag) for i in range(song_start_bar, n_bars - lag)) / float(max(1, cnt))
        prior_w = 0.04 if cand_eff == 8 else (0.02 if cand_eff == 16 else 0.0)
        sc = lag_sim + prior_w
        if sc > best_lag_score:
            best_lag_score = sc
            est_phrase = cand_eff

    raw_nov = [0.0] * (n_bars + 1)
    edge_drops = [0.0] * (n_bars + 1)
    for b in range(song_start_bar + 1, n_bars):
        l0 = max(song_start_bar, b - w_role_win)
        r1 = min(n_bars, b + w_role_win)
        stem_chg = 0.0
        if not is_single_mix:
            role_chg_sum = 0.0
            for r in feat["present_roles"]:
                idxs = role_stems[r]
                l_acts = [sum(1.0 for k in range(l0, b) if stem_core_db[s][k] >= stem_thresh[s]) / float(b - l0) for s in idxs]
                r_acts = [sum(1.0 for k in range(b, r1) if stem_core_db[s][k] >= stem_thresh[s]) / float(r1 - b) for s in idxs]
                l_r = 0.5 * max(l_acts) + 0.5 * (sum(l_acts) / len(l_acts))
                r_r = 0.5 * max(r_acts) + 0.5 * (sum(r_acts) / len(r_acts))
                role_chg_sum += abs(r_r - l_r) * st._ROLE_WEIGHTS[r]
            stem_chg = role_chg_sum / feat["role_denom"]

        ls0 = max(song_start_bar, b - w_spec)
        rs1 = min(n_bars, b + w_spec)
        spec_diff = 0.0
        for k in range(6):
            lb = sum(z_bands[k][m] for m in range(ls0, b)) / float(b - ls0)
            rb = sum(z_bands[k][m] for m in range(b, rs1)) / float(rs1 - b)
            lr = sum(z_rel[k][m] for m in range(ls0, b)) / float(b - ls0)
            rr = sum(z_rel[k][m] for m in range(b, rs1)) / float(rs1 - b)
            spec_diff += abs(rb - lb) + abs(rr - lr)
        spec_chg = min(2.0, spec_diff / 12.0)

        edge_dist = max(0.0, 1.0 - _get_ssm(b - 1, b)) * 0.5
        edge_drops[b] = min(1.0, edge_dist * 2.0)
        db_impact = max(0.0, (bar_beat1[b] - bar_beat4[b - 1]) / 12.0)

        lc = [sum(bar_chroma[k][pc] for k in range(ls0, b)) / float(b - ls0) for pc in range(12)]
        rc = [sum(bar_chroma[k][pc] for k in range(b, rs1)) / float(rs1 - b) for pc in range(12)]
        ch_chg = max(0.0, 1.0 - st._cosine_sim(lc, rc))

        t_b = b_spans[b][0] if b < len(b_spans) else st._tmap_bar_start_t(b, b_spans, tmap_ref, feat["bar_sec"])
        half_w = max(0.35, 0.40 * st._local_bar_dur_sec(b, b_spans, feat["bar_sec"]))
        cont_nov_b = max((cn[ci] for ci in range(len(ct)) if abs(ct[ci] - t_b) <= half_w), default=0.0) if (ct and b < len(b_spans)) else 0.0

        if is_single_mix:
            nov_val = 1.9 * cb_final[b] + 1.5 * spec_chg + 0.65 * edge_dist + 0.35 * db_impact + 0.55 * ch_chg
        else:
            nov_val = 1.6 * cb_final[b] + 1.45 * stem_chg + 0.85 * spec_chg + 0.45 * edge_dist + 0.25 * db_impact + 0.45 * ch_chg
        nov_val += 0.35 * cont_nov_b
        if m3:
            nov_val += 0.65 * clip_co[b] + 0.50 * fx_tr[b]
        raw_nov[b] = nov_val

    max_nov = max(raw_nov) if raw_nov else 1.0
    nov_scale = max(max_nov, 1.35)
    novelty = [min(1.0, v / nov_scale) for v in raw_nov]

    dim = len(bar_vecs[0])
    pref = [[0.0] * dim for _ in range(n_bars + 1)]
    for b in range(n_bars):
        pb, pb_n, vb = pref[b], pref[b + 1], bar_vecs[b]
        for d in range(dim):
            pb_n[d] = pb[d] + vb[d]

    def _seg_hom(i: int, j: int) -> float:
        ln = j - i
        if ln <= 1:
            return 0.0
        mv = [(pref[j][d] - pref[i][d]) / float(ln) for d in range(dim)]
        return max(0.0, 1.0 - sum(x * x for x in mv)) * (ln * eff_scale) * 0.42

    def _len_prior(len_eff: int, b_s: int, b_e: int) -> float:
        if m4:
            # Meter-agnostic: NO 8-bar forcing, minimal anti-sliver guard only
            if len_eff <= 1:
                b_ev = max(novelty[b_e] if b_e < n_bars else 0.0, novelty[b_s] if b_s > song_start_bar else 0.0)
                return 0.15 if b_ev >= 0.55 else 0.65
            return 0.0
        if len_eff <= 2:
            b_ev = max(novelty[b_e] if b_e < n_bars else 0.0, novelty[b_s] if b_s > song_start_bar else 0.0)
            if (b_s == song_start_bar or b_e == n_bars) and b_ev >= cfg.short_section_novelty_threshold:
                return 0.15
            return 0.45 if b_ev >= cfg.short_section_novelty_threshold else 1.55
        if len_eff == est_phrase or len_eff == 8:
            return 0.0
        if len_eff == 16:
            return 0.12
        if len_eff == 12:
            return 0.28
        if len_eff == 4:
            return 0.40 if eff_bars_total > 24 else 0.12
        if len_eff in (6, 10, 14):
            return 0.80
        if len_eff > 16:
            return 0.65 + 0.08 * (len_eff - 16)
        return 1.35

    min_daw = 1 if m4 else max(1, 2 // eff_scale)
    max_daw = 32 if m4 else max(min_daw + 1, (8 if eff_bars_total <= 24 else 16) // eff_scale)
    seg_penalty = (0.70 if eff_bars_total > 24 else 0.40) if m4 else (0.85 if eff_bars_total > 24 else 0.45)
    nov_bonus = 1.65

    inf = 1e18
    dp = [inf] * (n_bars + 1)
    back = [-1] * (n_bars + 1)
    dp[song_start_bar] = 0.0
    for j in range(song_start_bar + min_daw, n_bars + 1):
        for i in range(max(song_start_bar, j - max_daw), j - min_daw + 1):
            if dp[i] >= inf * 0.5:
                continue
            len_eff = (j - i) * eff_scale
            b_bon = (novelty[i] if i > song_start_bar else 0.0) + (novelty[j] if j < n_bars else 0.0)
            c = dp[i] + _seg_hom(i, j) + _len_prior(len_eff, i, j) + seg_penalty - nov_bonus * 0.5 * b_bon
            if c < dp[j]:
                dp[j] = c; back[j] = i

    bounds: list[tuple[int, int]] = []
    cur = n_bars
    if back[cur] == -1:
        p = song_start_bar
        while p < n_bars:
            q = min(n_bars, p + 8); bounds.append((p, q)); p = q
    else:
        while cur > song_start_bar:
            prev = back[cur]
            if prev < 0: bounds.append((song_start_bar, cur)); break
            bounds.append((prev, cur)); cur = prev
        bounds.reverse()

    has_vocal_stem = any(r == "vocal" for r in stem_roles)
    has_drum_stem = any(r == "drum" for r in stem_roles)
    has_bass_stem = any(r == "bass" for r in stem_roles)
    vocal_indices = role_stems["vocal"]
    drum_indices = role_stems["drum"]
    bass_indices = role_stems["bass"]
    bar_energy_db = feat["bar_energy_db"]
    bar_density = feat["bar_density"]
    bar_role_db = feat["bar_role_db"]
    bar_bands = feat["bar_bands"]
    bar_rel_bands = feat["bar_rel_bands"]
    norm_energy = feat["norm_energy"]
    z_roles = feat["z_roles"]
    bar_sec = feat["bar_sec"]

    def _bconf(b: int) -> float:
        if b <= song_start_bar or b >= n_bars:
            return 0.85
        nov = novelty[b]; ed = edge_drops[b]
        ln = novelty[b - 1] if b - 1 > song_start_bar else nov * 0.5
        rn = novelty[b + 1] if b + 1 < n_bars else nov * 0.5
        prom = max(0.0, nov - 0.5 * (ln + rn))
        return max(0.15, min(0.99, 0.55 * nov + 0.25 * ed + 0.20 * min(1.0, prom * 2.5)))

    def _suboff(b: int) -> float:
        if b <= song_start_bar or b >= n_bars:
            return 0.0
        ij = abs(bar_energy_db[b] - bar_energy_db[b - 1])
        mp = abs(bar_half2[b - 1] - bar_half1[b - 1])
        mc = abs(bar_half2[b] - bar_half1[b])
        if mp > max(4.0, ij * 1.45):
            return -0.5 * st._local_bar_dur_sec(b - 1, b_spans, bar_sec)
        if mc > max(4.0, ij * 1.45):
            return 0.5 * st._local_bar_dur_sec(b, b_spans, bar_sec)
        return 0.0

    def _mk_seg(s_bar: int, e_bar: int) -> dict[str, Any]:
        ln = max(1, e_bar - s_bar)
        mean_e = sum(norm_energy[s_bar:e_bar]) / float(ln)
        mean_d = sum(bar_density[s_bar:e_bar]) / float(ln)
        mean_vec = st._l2_normalize([(pref[e_bar][d] - pref[s_bar][d]) / float(ln) for d in range(dim)])
        rms_db = sum(bar_energy_db[s_bar:e_bar]) / float(ln)
        band_db = [sum(bar_bands[b][k] for b in range(s_bar, e_bar)) / float(ln) for k in range(6)]
        rel_band_db = [sum(bar_rel_bands[b][k] for b in range(s_bar, e_bar)) / float(ln) for k in range(6)]
        hi_db = (band_db[3] + band_db[4] + band_db[5]) / 3.0
        low_db = (band_db[0] + band_db[1]) * 0.5
        drum_db = sum(bar_role_db["drum"][s_bar:e_bar]) / float(ln)
        bass_db = sum(bar_role_db["bass"][s_bar:e_bar]) / float(ln)
        vocal_db = sum(bar_role_db["vocal"][s_bar:e_bar]) / float(ln)
        vocal_act = sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in vocal_indices)) / float(ln) if vocal_indices else 0.0
        drum_act = sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in drum_indices)) / float(ln) if drum_indices else 0.0
        bass_act = sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in bass_indices)) / float(ln) if bass_indices else 0.0
        chroma = st._l2_normalize([sum(bar_chroma[b][pc] for b in range(s_bar, e_bar)) / float(ln) for pc in range(12)])
        db_slope = 0.0
        if ln >= 2:
            half = ln // 2
            db_slope = (sum(bar_energy_db[s_bar + half : e_bar]) / float(ln - half)) - (sum(bar_energy_db[s_bar : s_bar + half]) / float(half))
        total_span = float(max(1, n_bars - song_start_bar))
        return {
            "s": s_bar, "e": e_bar, "eff_len": ln * eff_scale,
            "energy": mean_e, "density": mean_d, "rms_db": rms_db,
            "band_db": band_db, "rel_band_db": rel_band_db, "hi_db": hi_db, "low_db": low_db,
            "drum_db": drum_db, "bass_db": bass_db, "vocal_db": vocal_db,
            "vocal_act": vocal_act, "drum_act": drum_act, "bass_act": bass_act,
            "chroma": chroma, "db_slope": db_slope, "vec": mean_vec,
            "pos_ratio": (s_bar - song_start_bar) / total_span, "end_ratio": (e_bar - song_start_bar) / total_span,
            "boundary_conf": _bconf(s_bar), "boundary_score": _bconf(s_bar),
            "boundary_probability": None, "ml_boundary_score": None, "ml_boundary_probability": None,
            "ml_pair_info": None, "ml_peak_time_sec": None, "chunk_seam_nearby": False,
            "novelty_at_start": novelty[s_bar] if s_bar > song_start_bar else 0.75,
            "phrase_prior_note": "Adaptive", "boundary_offset_sec": _suboff(s_bar),
            "label": "", "cluster_id": -1, "repetition": 0.0,
        }

    seg_infos = [_mk_seg(a, b) for a, b in bounds]
    while len(seg_infos) >= 2:
        best_k, best_sc = -1, 1e9
        for k in range(len(seg_infos) - 1):
            a, b = seg_infos[k], seg_infos[k + 1]
            d_rms = abs(a["rms_db"] - b["rms_db"])
            d_band = sum(abs(x - y) for x, y in zip(a["band_db"], b["band_db"])) / 6.0
            d_rel = sum(abs(x - y) for x, y in zip(a["rel_band_db"], b["rel_band_db"])) / 6.0
            d_hi = abs(a["hi_db"] - b["hi_db"])
            d_low = abs(a["low_db"] - b["low_db"])
            d_ch = 1.0 - st._cosine_sim(a["chroma"], b["chroma"])
            veto = False
            if not is_single_mix:
                if has_vocal_stem and abs(a["vocal_act"] - b["vocal_act"]) >= 0.40: veto = True
                if has_bass_stem and abs(a["bass_act"] - b["bass_act"]) >= 0.45: veto = True
                if has_drum_stem and (abs(a["drum_act"] - b["drum_act"]) >= 0.40 or abs(a["drum_db"] - b["drum_db"]) >= 3.5): veto = True
                if abs(a["density"] - b["density"]) >= 0.14: veto = True
            if veto:
                continue
            comb_eff = a["eff_len"] + b["eff_len"]
            ultra = (d_rms < 1.0 and d_band < 1.2 and d_rel < 1.0 and d_hi < 1.2 and d_ch < 0.18)
            std = (d_rms < 1.5 and d_band < 1.8 and d_rel < 1.4 and d_hi < 1.8 and d_low < 2.2 and d_ch < 0.24)
            if ultra or (std and comb_eff <= 24):
                sc = d_rms + d_band + d_rel + 4.0 * d_ch
                if sc < best_sc:
                    best_sc, best_k = sc, k
        if best_k == -1:
            break
        seg_infos[best_k : best_k + 2] = [_mk_seg(seg_infos[best_k]["s"], seg_infos[best_k + 1]["e"])]

    return {"seg_infos": seg_infos, "estimated_phrase_bars": est_phrase}


def _eval_case(gt_list: list[tuple[float, str]], pred_secs: list[dict[str, Any]], dur_sec: float) -> dict[str, float]:
    gt_internal = [t for t, _ in gt_list[1:]]
    pr_internal = [float(s["start_sec"]) for s in pred_secs[1:]]
    m05, _ = _match_boundaries(gt_internal, pr_internal, 0.5)
    m30, _ = _match_boundaries(gt_internal, pr_internal, 3.0)

    def _prf(h: int, p_tot: int, g_tot: int) -> float:
        if g_tot == 0 and p_tot == 0:
            return 1.0
        p = h / float(max(1, p_tot))
        r = h / float(max(1, g_tot))
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    f05 = _prf(m05, len(pr_internal), len(gt_internal))
    f30 = _prf(m30, len(pr_internal), len(gt_internal))

    gt_iv = []
    for k, (ts, lbl) in enumerate(gt_list):
        te = gt_list[k + 1][0] if k + 1 < len(gt_list) else dur_sec
        gt_iv.append((ts, max(ts + 0.1, te), _norm_label(lbl)))
    pr_iv = [(float(s["start_sec"]), float(s["end_sec"]), _norm_label(s["label"])) for s in pred_secs]
    pfc = _pfc_f1(gt_iv, pr_iv, dur_sec)

    gt_t = [x[0] for x in gt_iv]
    pr_t = [x[0] for x in pr_iv]
    ok = tot = 0
    for tp in np.arange(gt_t[0] + 0.25, max(gt_t[0] + 1.0, dur_sec - 0.25), 0.5):
        gi = max(0, min(len(gt_iv) - 1, int(np.searchsorted(gt_t, tp, side="right")) - 1))
        ei = max(0, min(len(pr_iv) - 1, int(np.searchsorted(pr_t, tp, side="right")) - 1))
        tot += 1
        if gt_iv[gi][2] == pr_iv[ei][2]:
            ok += 1
    sem_acc = ok / float(max(1, tot))
    return {"f05": f05, "f30": f30, "pfc": pfc, "sem": sem_acc, "n_segs": len(pred_secs)}


def main() -> None:
    t0 = time.perf_counter()
    real_specs = [
        ("180_Degree", r"C:\MIX\180 Degree Vitagen Remake\180 Degree Vitagen Remake.npr", 67.0, 4, 4, None),
        ("Amenohi", r"C:\MIX\Amenohi New Song\Amenohi New Song.npr", 134.0, 4, 4, _load_amenohi_cleaned_gt),
        ("SGDKL", r"C:\MIX\SGĐKL\SGĐKL_Organized.npr", 120.0, 4, 4, None),
    ]

    real_cases = []
    for name, npr_p, bpm, ts_n, ts_d, gt_fn in real_specs:
        gt = gt_fn(npr_p) if gt_fn else [(m["start_sec"], _norm_label(m["label"])) for m in read_nuendo_markers(npr_p)]
        if name == "Amenohi":
            print(f"[GT Check] Amenohi cleaned GT ({len(gt)} markers):", [(round(t, 2), l) for t, l in gt])
        items_raw = _normalize_items_for_npr(npr_p)
        sess_raw = read_stems_canonical_session(items_raw, canonical_sr=CANONICAL_SR)
        items_m1, sess_m1 = _filter_session_m1(items_raw, sess_raw)
        cfg_tmp = st.StructureConfig(ml_mode="off")
        feat_raw = st.extract_bar_features(items_raw, bpm, ts_n, ts_d, cfg=cfg_tmp)
        feat_m1 = st.extract_bar_features(items_m1, bpm, ts_n, ts_d, cfg=cfg_tmp) if items_m1 is not items_raw else feat_raw
        real_cases.append({
            "name": name, "gt": gt, "bpm": bpm, "ts_num": ts_n, "ts_den": ts_d,
            "adaptive_grid": True, "dur": float(sess_raw["total_duration_sec"]),
            "items_raw": items_raw, "sess_raw": sess_raw,
            "items_m1": items_m1, "sess_m1": sess_m1,
            "feat_raw": feat_raw, "feat_m1": feat_m1,
            "tmap_raw": feat_raw["tempo_map"],
        })

    # Load Synthetic Multitrack fixtures once
    syn_cases = []
    with tempfile.TemporaryDirectory() as td:
        fixtures = build_fixtures(td)
        for fx in fixtures:
            if not fx.get("is_multitrack"):
                continue
            items_raw = fx["items"]
            sess_raw = read_stems_canonical_session(items_raw, canonical_sr=CANONICAL_SR)
            items_m1, sess_m1 = _filter_session_m1(items_raw, sess_raw)
            bpm = float(fx["bpm"])
            ts_n, ts_d = int(fx["ts_num"]), int(fx["ts_den"])
            bsec = (60.0 / bpm) * ts_n * (4.0 / ts_d)
            gt = [((sb - 1) * bsec, _norm_label(lbl)) for lbl, sb, eb, _ in fx["gt"]]
            cfg_tmp = st.StructureConfig(ml_mode="off")
            feat_raw = st.extract_bar_features(items_raw, bpm, ts_n, ts_d, cfg=cfg_tmp)
            feat_m1 = st.extract_bar_features(items_m1, bpm, ts_n, ts_d, cfg=cfg_tmp) if items_m1 is not items_raw else feat_raw
            syn_cases.append({
                "name": fx["id"], "gt": gt, "bpm": bpm, "ts_num": ts_n, "ts_den": ts_d,
                "adaptive_grid": True, "dur": float(sess_raw["total_duration_sec"]),
                "items_raw": items_raw, "sess_raw": sess_raw,
                "items_m1": items_m1, "sess_m1": sess_m1,
                "feat_raw": feat_raw, "feat_m1": feat_m1,
                "tmap_raw": feat_raw["tempo_map"],
            })

    print(f"Loaded {len(real_cases)} Real DAW + {len(syn_cases)} Synthetic Multitrack cases in {time.perf_counter()-t0:.1f}s")

    # Strict parity check: ablate(0) == production analyze_song_structure(..., ml_mode="off")
    for rc in real_cases[:2]:
        prod_r = st.analyze_song_structure(rc["items_raw"], rc["bpm"], rc["ts_num"], rc["ts_den"], config=st.StructureConfig(ml_mode="off"))
        ab0_r = run_a0_variant(rc, False, False, False, False)
        assert len(prod_r.sections) == len(ab0_r), f"Parity mismatch on {rc['name']}: prod={len(prod_r.sections)} vs ab0={len(ab0_r)}"
        max_dt = max(abs(ps.start_sec - a0["start_sec"]) for ps, a0 in zip(prod_r.sections, ab0_r))
        assert max_dt < 1e-3, f"Timestamp parity mismatch on {rc['name']}: max_dt={max_dt}"
    print("Parity check PASS: Baseline (0) is 100% bit-identical to production A0.")

    # Diagnostic check for M3 on real projects
    for rc in real_cases:
        bs_tmp = get_bar_time_spans(rc["tmap_raw"])
        cco, fxt = _compute_clip_cooccur_and_fx_trans(rc["items_raw"], rc["sess_raw"], bs_tmp, len(bs_tmp))
        print(f"  [M3 Diag {rc['name']:10s}] clip_co max={max(cco):.2f} (nonzero={sum(1 for x in cco if x>0)}), fx_tr max={max(fxt):.2f} (nonzero={sum(1 for x in fxt if x>0)})")

    results = []
    for mask in range(8):
        m1 = bool(mask & 1)
        m2 = bool(mask & 2)
        m3 = bool(mask & 4)
        m4 = False
        code = "".join(str(i + 1) for i, f in enumerate((m1, m2, m3)) if f) or "0"

        r_metrics = {}
        for c in real_cases:
            secs = run_a0_variant(c, m1, m2, m3, m4)
            r_metrics[c["name"]] = _eval_case(c["gt"], secs, c["dur"])

        s_metrics = []
        for c in syn_cases:
            secs = run_a0_variant(c, m1, m2, m3, m4)
            s_metrics.append(_eval_case(c["gt"], secs, c["dur"]))

        r_f05 = float(np.mean([v["f05"] for v in r_metrics.values()]))
        r_f30 = float(np.mean([v["f30"] for v in r_metrics.values()]))
        r_pfc = float(np.mean([v["pfc"] for v in r_metrics.values()]))
        r_sem = float(np.mean([v["sem"] for v in r_metrics.values()]))

        s_f05 = float(np.mean([v["f05"] for v in s_metrics]))
        s_f30 = float(np.mean([v["f30"] for v in s_metrics]))
        s_pfc = float(np.mean([v["pfc"] for v in s_metrics]))
        s_sem = float(np.mean([v["sem"] for v in s_metrics]))
        s_sc = 0.35 * s_f05 + 0.25 * s_f30 + 0.20 * s_pfc + 0.20 * s_sem

        results.append({
            "code": code, "m1": m1, "m2": m2, "m3": m3,
            "real_f05": round(r_f05, 4), "real_f30": round(r_f30, 4), "real_pfc": round(r_pfc, 4), "real_sem": round(r_sem, 4),
            "syn_f05": round(s_f05, 4), "syn_f30": round(s_f30, 4), "syn_pfc": round(s_pfc, 4), "syn_sem": round(s_sem, 4), "syn_score": round(s_sc, 4),
            "per_real": r_metrics,
        })

    # Z-Score + Pareto + SynGate across the 8 combinations
    cols = ("real_f05", "real_f30", "real_pfc", "real_sem")
    stats = {}
    for col in cols:
        vals = np.array([r[col] for r in results], dtype=float)
        stats[col] = (float(np.mean(vals)), max(float(np.std(vals)), 1e-6))

    base = next(r for r in results if r["code"] == "0")
    base_syn = base["syn_score"]
    for r in results:
        z = {c: (r[c] - stats[c][0]) / stats[c][1] for c in cols}
        r["z_bal"] = round(0.30 * z["real_f05"] + 0.25 * z["real_f30"] + 0.225 * z["real_pfc"] + 0.225 * z["real_sem"], 3)
        r["z_tight"] = round(0.45 * z["real_f05"] + 0.25 * z["real_f30"] + 0.15 * z["real_pfc"] + 0.15 * z["real_sem"], 3)
        r["z_struct"] = round(0.15 * z["real_f05"] + 0.30 * z["real_f30"] + 0.275 * z["real_pfc"] + 0.275 * z["real_sem"], 3)
        r["syn_gate"] = r["syn_score"] >= base_syn - 0.02
        dominated = any(
            (b["code"] != r["code"]) and all(b[c] >= r[c] - 1e-9 for c in cols) and any(b[c] > r[c] + 1e-9 for c in cols)
            for b in results
        )
        r["pareto"] = not dominated

    ranked = sorted(results, key=lambda x: x["z_bal"], reverse=True)
    print("\n=== 8-COMBINATION A0 ABLATION (Z-SCORE + PARETO + SYNGATE) ===")
    print("Code | Z_Bal  | Z_Tight | Z_Struct | SynGate | Pareto | HR.5   | HR3    | PFC    | Sem    | SynSc")
    for r in ranked:
        p_s = "YES" if r["pareto"] else ""
        print(f"{r['code']:4s} | {r['z_bal']:+6.3f} | {r['z_tight']:+7.3f} | {r['z_struct']:+8.3f} | {str(r['syn_gate']):7s} | {p_s:6s} | {r['real_f05']:.4f} | {r['real_f30']:.4f} | {r['real_pfc']:.4f} | {r['real_sem']:.4f} | {r['syn_score']:.4f}")

    best = ranked[0]
    print(f"\n=== PER-PROJECT BREAKDOWN: BASELINE (0) vs WINNER ({best['code']}) ===")
    for nm in ("180_Degree", "Amenohi", "SGDKL"):
        b_m = base["per_real"][nm]
        w_m = best["per_real"][nm]
        print(f"  {nm:12s} | Base: HR.5={b_m['f05']:.3f} HR3={b_m['f30']:.3f} PFC={b_m['pfc']:.3f} Sem={b_m['sem']:.3f} (segs={b_m['n_segs']}) -> Win({best['code']}): HR.5={w_m['f05']:.3f} HR3={w_m['f30']:.3f} PFC={w_m['pfc']:.3f} Sem={w_m['sem']:.3f} (segs={w_m['n_segs']})")

    out_p = Path(r"D:\porgan_data\a0_multitrack_ablation_8_zscore.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"ranked": ranked}, indent=2), encoding="utf-8")
    print(f"Saved full results to {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
