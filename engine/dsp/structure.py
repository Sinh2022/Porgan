"""
Porgan Song Structure Detection — 4-Stage Offline DSP Pipeline.

Stages:
1. extract_bar_features: canonical 8000 Hz bar features, role-normalized density,
   non-destructive quiet tail handling, and half-bar offset sensing.
2. detect_boundaries: multi-scale SSM + novelty (with O(N) banded SSM guard for
   long tracks > 320 bars), adaptive phrase-length prior, short-section exception,
   DP segmentation, homogeneous merge, and calibrated boundary_confidence.
3. group_sections: deterministic UPGMA (average-linkage) hierarchical agglomerative
   clustering with transposition-tolerant chroma similarity.
4. label_sections: evidence-gated semantic labeling (INTRO, VERSE, PRE, CHORUS,
   POST, BRIDGE, FINAL CHORUS, OUTRO, INSTRUMENTAL, TRANSITION, UNKNOWN),
   calibrated label_confidence, explainable evidence, and abstention.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from engine.core.classifier import classify_track
from engine.dsp.beat_grid import (
    TempoMap,
    beat_position_to_bar_beat,
    beat_position_to_time,
    build_constant_tempo_map,
    estimate_background_tempo_map,
    get_bar_time_spans,
    time_to_beat_position,
)
from engine.dsp.timeline import (
    CANONICAL_SR,
    AudioRegion,
    bus_role,
    read_stems_canonical_session,
    slice_stream_by_spans,
)

SECTION_COLORS: dict[str, str] = {
    "INTRO": "#64748B",
    "VERSE": "#38BDF8",
    "PRE": "#A78BFA",
    "CHORUS": "#F97316",
    "POST": "#FBBF24",
    "BRIDGE": "#EC4899",
    "FINAL CHORUS": "#EF4444",
    "OUTRO": "#6366F1",
    "INSTRUMENTAL": "#14B8A6",
    "TRANSITION": "#94A3B8",
    "UNKNOWN": "#6B7280",
}

CANONICAL_SECTION_LABELS: tuple[str, ...] = (
    "INTRO",
    "VERSE",
    "PRE",
    "CHORUS",
    "POST",
    "BRIDGE",
    "FINAL CHORUS",
    "OUTRO",
)

EXTENDED_SECTION_LABELS: tuple[str, ...] = CANONICAL_SECTION_LABELS + (
    "INSTRUMENTAL",
    "TRANSITION",
    "UNKNOWN",
)

_ROLE_WEIGHTS: dict[str, float] = {
    "drum": 1.25,
    "bass": 1.15,
    "vocal": 1.30,
    "harmony": 1.15,
    "fx": 0.55,
}


@dataclass
class StructureConfig:
    canonical_sr: int = CANONICAL_SR
    min_active_bars_for_structure: int = 8
    tail_relative_drop_db: float = 30.0
    tail_abs_floor_db: float = -62.0
    tail_ambient_floor_db: float = -68.0
    short_section_novelty_threshold: float = 0.62
    cluster_sim_threshold: float = 0.62
    min_label_confidence: float = 0.45
    ssm_max_bars: int = 320
    ssm_band_radius: int = 32
    abstain_low_confidence: bool = True
    enable_adaptive_tempo_grid: bool = True
    snap_mode: str = "auto"  # "auto" | "off" | "beat" | "bar"
    snap_tolerance_ms: float = 550.0
    cont_window_sec: float = 1.0
    cont_hop_sec: float = 0.25


@dataclass
class SongSection:
    label: str
    start_bar: int
    end_bar: int
    start_sec: float
    end_sec: float
    color_hex: str
    energy: float = 0.0
    stem_density: float = 0.0
    boundary_confidence: float = 1.0
    label_confidence: float = 1.0
    evidence: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    cluster_id: int = -1
    source: str = "detected"
    boundary_offset_sec: float = 0.0
    raw_start_sec: Optional[float] = None
    raw_end_sec: Optional[float] = None
    snap_mode: str = "bar"
    snap_delta_ms: float = 0.0
    start_beat_qn: float = 0.0
    end_beat_qn: float = 0.0
    offset_from_nearest_beat_ms: float = 0.0
    tempo_map_confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        r_start = self.start_sec if self.raw_start_sec is None else self.raw_start_sec
        r_end = self.end_sec if self.raw_end_sec is None else self.raw_end_sec
        return {
            "label": self.label,
            "start_bar": int(self.start_bar),
            "end_bar": int(self.end_bar),
            "start_sec": round(float(self.start_sec), 4),
            "end_sec": round(float(self.end_sec), 4),
            "color_hex": self.color_hex,
            "energy": round(float(self.energy), 4),
            "stem_density": round(float(self.stem_density), 4),
            "boundary_confidence": round(float(self.boundary_confidence), 4),
            "label_confidence": round(float(self.label_confidence), 4),
            "evidence": {k: round(float(v), 4) for k, v in (self.evidence or {}).items()},
            "warnings": list(self.warnings or []),
            "cluster_id": int(self.cluster_id),
            "source": str(self.source or "detected"),
            "boundary_offset_sec": round(float(self.boundary_offset_sec), 4),
            "raw_start_sec": round(float(r_start), 4),
            "raw_end_sec": round(float(r_end), 4),
            "snap_mode": str(self.snap_mode or "bar"),
            "snap_delta_ms": round(float(self.snap_delta_ms), 2),
            "start_beat_qn": round(float(self.start_beat_qn), 4),
            "end_beat_qn": round(float(self.end_beat_qn), 4),
            "offset_from_nearest_beat_ms": round(float(self.offset_from_nearest_beat_ms), 2),
            "tempo_map_confidence": round(float(self.tempo_map_confidence), 4),
        }


@dataclass
class StructureAnalysisResult:
    sections: list[SongSection]
    arrangement_mode: str = "aligned_stems"
    canonical_sr: int = CANONICAL_SR
    warnings: list[str] = field(default_factory=list)
    estimated_phrase_bars: int = 8
    raw_bars: int = 0
    active_start_bar: int = 0
    active_end_bar: int = 0
    boundary_scores: list[float] = field(default_factory=list)
    cluster_assignments: list[int] = field(default_factory=list)
    tempo_map_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sections": [s.to_dict() for s in self.sections],
            "arrangement_mode": self.arrangement_mode,
            "canonical_sr": self.canonical_sr,
            "warnings": list(self.warnings),
            "estimated_phrase_bars": int(self.estimated_phrase_bars),
            "raw_bars": int(self.raw_bars),
            "active_start_bar": int(self.active_start_bar),
            "active_end_bar": int(self.active_end_bar),
            "boundary_scores": [round(float(x), 4) for x in self.boundary_scores],
            "cluster_assignments": list(self.cluster_assignments),
            "tempo_map_summary": dict(self.tempo_map_summary),
        }


def section_color_for(label: str) -> str:
    return SECTION_COLORS.get((label or "").strip().upper(), "#64748B")


def _bus_role(bus_name: str, track_name: str) -> str:
    return bus_role(bus_name, track_name)


# Precompute 4 octaves of MIDI note frequencies (C2..B5 = MIDI 36..83)
_CHROMA_FREQS: list[tuple[int, float]] = [
    (midi % 12, 440.0 * (2.0 ** ((midi - 69) / 12.0)))
    for midi in range(36, 84)
]


def _compute_bar_chroma_and_brightness(samples: list[float], eff_sr: float) -> tuple[list[float], float]:
    """Compute 12-bin L2-normalized Goertzel chroma + high-frequency brightness ratio."""
    if not samples or eff_sr <= 200.0:
        return [0.0] * 12, 0.0

    n = len(samples)
    if n > 1536:
        step = n / 1536.0
        win = [samples[int(i * step)] for i in range(1536)]
        sr_win = eff_sr / step
    else:
        win = samples
        sr_win = eff_sr

    nw = len(win)
    if nw < 32:
        return [0.0] * 12, 0.0

    tot_sq = 0.0
    diff_sq = 0.0
    prev = win[0]
    for x in win:
        tot_sq += x * x
        d = x - prev
        diff_sq += d * d
        prev = x
    if tot_sq < 1e-12:
        return [0.0] * 12, 0.0
    brightness = min(1.0, math.sqrt(diff_sq / tot_sq) * 0.5)

    two_pi_over_n = (2.0 * math.pi) / (nw - 1)
    hw = [win[i] * (0.5 - 0.5 * math.cos(two_pi_over_n * i)) for i in range(nw)]

    chroma = [0.0] * 12
    nyq = sr_win * 0.48
    for pc, freq in _CHROMA_FREQS:
        if freq >= nyq or freq < 50.0:
            continue
        omega = 2.0 * math.pi * freq / sr_win
        coeff = 2.0 * math.cos(omega)
        q1 = 0.0
        q2 = 0.0
        for x in hw:
            q0 = coeff * q1 - q2 + x
            q2 = q1
            q1 = q0
        power = q1 * q1 + q2 * q2 - coeff * q1 * q2
        if power > 0.0:
            chroma[pc] += power

    norm = math.sqrt(sum(c * c for c in chroma))
    if norm > 1e-12:
        chroma = [c / norm for c in chroma]
    return chroma, brightness


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(na * nb)))


def _max_circular_chroma_sim(a: list[float], b: list[float]) -> float:
    """Transposition-tolerant chroma similarity across all 12 semitone shifts."""
    best = _cosine_sim(a, b)
    for shift in range(1, 12):
        rot = b[shift:] + b[:shift]
        s = _cosine_sim(a, rot)
        if s > best:
            best = s
    return best


def _l2_normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    if n <= 1e-12:
        return [0.0] * len(vec)
    return [x / n for x in vec]


def _band_and_flux_features(
    samples: list[float],
    fs: float,
) -> tuple[list[float], list[float], float, float, float, float, float, float, float]:
    """
    Pure-Python 6-band spectral log-energy + relative spectral shape + 3-band percussive onset flux
    + beat1/beat4/half1/half2 dB levels.
    """
    n = len(samples)
    if n < 8 or fs < 800.0:
        return [-80.0] * 6, [0.0] * 6, 0.0, 0.0, 0.0, -80.0, -80.0, -80.0, -80.0

    q = max(1, n // 4)
    h = max(1, n // 2)
    seg0 = samples[:q]
    seg3 = samples[3 * q :]
    h1 = samples[:h]
    h2 = samples[h:]
    beat1_db = 10.0 * math.log10(max(sum(x * x for x in seg0) / max(1, len(seg0)), 1e-10))
    beat4_db = 10.0 * math.log10(max(sum(x * x for x in seg3) / max(1, len(seg3)), 1e-10))
    half1_db = 10.0 * math.log10(max(sum(x * x for x in h1) / max(1, len(h1)), 1e-10))
    half2_db = 10.0 * math.log10(max(sum(x * x for x in h2) / max(1, len(h2)), 1e-10))

    two_pi_over_fs = 2.0 * math.pi / fs
    nyq = fs * 0.44
    a1 = 1.0 - math.exp(-two_pi_over_fs * min(nyq * 0.2, 120.0))
    a2 = 1.0 - math.exp(-two_pi_over_fs * min(nyq * 0.4, 280.0))
    a3 = 1.0 - math.exp(-two_pi_over_fs * min(nyq * 0.6, 750.0))
    a4 = 1.0 - math.exp(-two_pi_over_fs * min(nyq * 0.8, 1800.0))
    a5 = 1.0 - math.exp(-two_pi_over_fs * min(nyq, 4200.0))

    l1 = l2 = l3 = l4 = l5 = 0.0
    e1 = e2 = e3 = e4 = e5 = e6 = 0.0

    hop = max(1, int(fs * 0.02))
    h_tot = h_low = h_hi = 0.0
    h_cnt = 0
    p_tot = p_low = p_hi = 0.0
    f_tot = f_low = f_hi = 0.0
    n_hops = 0

    for x in samples:
        l1 += a1 * (x - l1)
        l2 += a2 * (x - l2)
        l3 += a3 * (x - l3)
        l4 += a4 * (x - l4)
        l5 += a5 * (x - l5)
        b1 = l1
        b2 = l2 - l1
        b3 = l3 - l2
        b4 = l4 - l3
        b5 = l5 - l4
        b6 = x - l5
        e1 += b1 * b1
        e2 += b2 * b2
        e3 += b3 * b3
        e4 += b4 * b4
        e5 += b5 * b5
        e6 += b6 * b6

        low_v = l2
        hi_v = x - l4
        h_tot += x * x
        h_low += low_v * low_v
        h_hi += hi_v * hi_v
        h_cnt += 1
        if h_cnt >= hop:
            rt = math.sqrt(h_tot / h_cnt)
            rl = math.sqrt(h_low / h_cnt)
            rh = math.sqrt(h_hi / h_cnt)
            if n_hops > 0:
                if rt > p_tot:
                    f_tot += rt - p_tot
                if rl > p_low:
                    f_low += rl - p_low
                if rh > p_hi:
                    f_hi += rh - p_hi
            p_tot, p_low, p_hi = rt, rl, rh
            h_tot = h_low = h_hi = 0.0
            h_cnt = 0
            n_hops += 1

    inv_n = 1.0 / n
    bands_db = [10.0 * math.log10(max(e * inv_n, 1e-10)) for e in (e1, e2, e3, e4, e5, e6)]
    tot_e = (e1 + e2 + e3 + e4 + e5 + e6) * inv_n
    tot_db = 10.0 * math.log10(max(tot_e, 1e-10))
    rel_bands = [b - tot_db for b in bands_db]
    dh = max(1, n_hops - 1)
    flx_tot = (f_tot / dh) / max(math.sqrt(max(tot_e, 1e-10)), 1e-5)
    flx_low = (f_low / dh) / max(math.sqrt(max((e1 + e2) * inv_n, 1e-10)), 1e-5)
    flx_hi = (f_hi / dh) / max(math.sqrt(max((e5 + e6) * inv_n, 1e-10)), 1e-5)
    return bands_db, rel_bands, flx_tot, flx_low, flx_hi, beat1_db, beat4_db, half1_db, half2_db


def _stem_core_db(samples: list[float]) -> float:
    """Pickup-resistant stem bar dB using beats 1-3 so beat-4 pickups/fills don't fire 1 bar early."""
    n = len(samples)
    if n < 8:
        return -100.0
    q = max(1, (3 * n) // 4)
    seg = samples[:q]
    sq = sum(x * x for x in seg) / max(1, len(seg))
    return 10.0 * math.log10(max(sq, 1e-10))


def _zscore_series(vals: list[float], s0: int, s1: int, clamp: float = 2.5) -> list[float]:
    sub = vals[s0:s1]
    if len(sub) < 2:
        return [0.0] * len(vals)
    mu = sum(sub) / len(sub)
    sd = math.sqrt(sum((x - mu) ** 2 for x in sub) / len(sub))
    if sd < 1e-4:
        return [0.0] * len(vals)
    return [max(-clamp, min(clamp, (x - mu) / sd)) for x in vals]


# ---------------------------------------------------------------------------
# Pass A: Overlapping Continuous-Time Feature & Novelty Timeline (O(T))
# ---------------------------------------------------------------------------


def compute_continuous_novelty(
    session: dict[str, Any],
    cfg: StructureConfig,
) -> tuple[list[float], list[float]]:
    """
    Compute overlapping continuous-time novelty (default 1.0s window / 0.25s hop)
    with explicit frame center timestamps in absolute seconds. Runs in O(T) time.
    """
    mix_stream = session["mix_stream"]
    sr = int(session["canonical_sr"])
    n_tot = len(mix_stream)
    win_n = max(1, int(round(cfg.cont_window_sec * sr)))
    hop_n = max(1, int(round(cfg.cont_hop_sec * sr)))
    if n_tot < win_n + hop_n:
        return [], []

    n_frames = (n_tot - win_n) // hop_n + 1
    times_sec: list[float] = []
    frame_vecs: list[list[float]] = []

    # Fast 4-band log-RMS + RMS per overlapping 1.0s window (subsampled 4x -> 2000 Hz for speed)
    two_pi_fs = 2.0 * math.pi / (sr * 0.25)
    a1 = 1.0 - math.exp(-two_pi_fs * 180.0)
    a2 = 1.0 - math.exp(-two_pi_fs * 650.0)
    a3 = 1.0 - math.exp(-two_pi_fs * 1800.0)

    stem_envs = session["stem_env_100ms"]
    env_hop = float(session["env_hop_sec"])
    n_stems = len(stem_envs)

    for fi in range(n_frames):
        s0 = fi * hop_n
        s1 = s0 + win_n
        t_c = (s0 + 0.5 * win_n) / float(sr)
        times_sec.append(t_c)

        seg = mix_stream[s0:s1:4]
        l1 = l2 = l3 = 0.0
        e1 = e2 = e3 = e4 = 0.0
        for x in seg:
            l1 += a1 * (x - l1)
            l2 += a2 * (x - l2)
            l3 += a3 * (x - l3)
            b1 = l1
            b2 = l2 - l1
            b3 = l3 - l2
            b4 = x - l3
            e1 += b1 * b1
            e2 += b2 * b2
            e3 += b3 * b3
            e4 += b4 * b4
        inv_n = 1.0 / float(max(1, len(seg)))
        tot_db = 10.0 * math.log10(max((e1 + e2 + e3 + e4) * inv_n, 1e-10))
        b_dbs = [10.0 * math.log10(max(e * inv_n, 1e-10)) for e in (e1, e2, e3, e4)]

        # Include mean stem envelope level in this continuous window
        eh0 = max(0, int((s0 / float(sr)) / env_hop))
        eh1 = max(eh0 + 1, int((s1 / float(sr)) / env_hop))
        act_cnt = 0.0
        for st_e in stem_envs:
            sl = st_e[eh0:min(len(st_e), eh1)]
            if sl and (sum(sl) / len(sl)) > -55.0:
                act_cnt += 1.0
        dens = (act_cnt / float(max(1, n_stems))) * 12.0
        frame_vecs.append([tot_db] + b_dbs + [dens])

    # Multi-scale left-vs-right contrast novelty (+/-1.5s and +/-3.0s)
    r_short = max(1, int(round(1.5 / cfg.cont_hop_sec)))
    r_long = max(2, int(round(3.0 / cfg.cont_hop_sec)))
    dim = len(frame_vecs[0])
    pref = [[0.0] * dim for _ in range(n_frames + 1)]
    for i in range(n_frames):
        pi = pref[i]
        pn = pref[i + 1]
        vi = frame_vecs[i]
        for d in range(dim):
            pn[d] = pi[d] + vi[d]

    raw_nov = [0.0] * n_frames
    for i in range(r_short, n_frames - r_short):
        def _diff(rad: int) -> float:
            l0 = max(0, i - rad)
            r1 = min(n_frames, i + rad)
            nl = float(max(1, i - l0))
            nr = float(max(1, r1 - i))
            tot = 0.0
            for d in range(dim):
                ml = (pref[i][d] - pref[l0][d]) / nl
                mr = (pref[r1][d] - pref[i][d]) / nr
                tot += abs(mr - ml)
            return tot / float(dim)

        raw_nov[i] = 0.55 * _diff(r_short) + 0.45 * _diff(r_long)

    mx = max(raw_nov) if raw_nov else 1.0
    scale = max(mx, 2.0)
    return times_sec, [min(1.0, v / scale) for v in raw_nov]


# ---------------------------------------------------------------------------
# Stage 1: Feature Extraction & Non-Destructive Tail Handling
# ---------------------------------------------------------------------------


def extract_bar_features(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    cfg: Optional[StructureConfig] = None,
) -> Optional[dict[str, Any]]:
    if cfg is None:
        cfg = StructureConfig()
    if not wav_items or bpm <= 0.0:
        return None

    bar_sec = (60.0 / float(bpm)) * max(1, int(time_sig_num)) * (4.0 / max(1, int(time_sig_den)))
    if bar_sec <= 0.0:
        return None

    normalized_items: list[dict[str, Any]] = []
    seen_keys: set[tuple] = set()
    for it in wav_items:
        if isinstance(it, str):
            wp = it
            nm = os.path.splitext(os.path.basename(wp))[0]
            bs = classify_track(nm, group_vocals=True) or "FX BUS"
            spans: list[tuple[float, float, float]] = []
            regs: list[AudioRegion] = []
        elif isinstance(it, dict):
            wp = str(it.get("wav_path") or it.get("path") or "")
            nm = str(it.get("name") or os.path.splitext(os.path.basename(wp))[0])
            bs = str(it.get("bus") or "")
            raw_spans = it.get("clip_spans") or []
            spans = [(float(s), float(e), float(o)) for s, e, o in raw_spans if float(e) > float(s)]
            raw_regs = it.get("regions") or []
            regs = list(raw_regs) if raw_regs else [
                AudioRegion(wav_path=wp, start_sec=s, end_sec=e, source_offset_sec=o)
                for s, e, o in spans
            ]
        else:
            continue
        if not wp or not os.path.isfile(wp):
            continue
        norm_p = os.path.normcase(os.path.abspath(wp))
        dedup_k = (norm_p, tuple(spans))
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)
        normalized_items.append({"wav_path": wp, "bus": bs, "name": nm, "clip_spans": spans, "regions": regs})

    if not normalized_items:
        return None

    session = read_stems_canonical_session(normalized_items, canonical_sr=cfg.canonical_sr)
    if session["n_stems"] == 0 or session["total_samples"] <= 0:
        return None

    eff_sr_ref = float(cfg.canonical_sr)
    warnings = list(session["warnings"])
    dur_sec = float(session["total_duration_sec"])

    # Pass A: Background adaptive beat/downbeat/tempo-map + continuous-time novelty
    if cfg.enable_adaptive_tempo_grid:
        tempo_map = estimate_background_tempo_map(
            session["mix_stream"],
            session["role_streams"],
            bpm,
            time_sig_num,
            time_sig_den,
            duration_sec=dur_sec,
            sr=cfg.canonical_sr,
        )
        for w in tempo_map.warnings:
            if w not in warnings:
                warnings.append(w)
    else:
        tempo_map = build_constant_tempo_map(bpm, dur_sec, time_sig_num, time_sig_den, source="daw_map", confidence=0.85)

    cont_times_sec, cont_novelty = compute_continuous_novelty(session, cfg)

    # Pass B: Slice canonical mix & per-stem envelopes along variable-grid bar_spans
    bar_spans = get_bar_time_spans(tempo_map)
    if not bar_spans:
        return None
    mix_bars = slice_stream_by_spans(session["mix_stream"], bar_spans, sr=cfg.canonical_sr)
    max_bars = len(bar_spans)
    n_stems = session["n_stems"]
    stem_roles = session["stem_roles"]
    env_hop = float(session["env_hop_sec"])

    stem_bars_db: list[list[float]] = []
    stem_core_db: list[list[float]] = []
    for st_env in session["stem_env_100ms"]:
        s_bars: list[float] = []
        s_core: list[float] = []
        n_e = len(st_env)
        for b_s, b_e in bar_spans:
            i0 = max(0, min(n_e - 1, int(math.floor(b_s / env_hop))))
            i1 = max(i0 + 1, min(n_e, int(math.ceil(b_e / env_hop))))
            sub = st_env[i0:i1]
            # Power average in linear domain for accurate bar RMS dB
            lin_mean = sum(10.0 ** (max(-95.0, d) / 10.0) for d in sub) / float(max(1, len(sub)))
            s_bars.append(10.0 * math.log10(max(lin_mean, 1e-10)))
            c_hi = max(i0 + 1, i0 + max(1, (3 * (i1 - i0)) // 4))
            sub_c = st_env[i0:c_hi]
            lin_c = sum(10.0 ** (max(-95.0, d) / 10.0) for d in sub_c) / float(max(1, len(sub_c)))
            s_core.append(10.0 * math.log10(max(lin_c, 1e-10)))
        stem_bars_db.append(s_bars)
        stem_core_db.append(s_core)

    # Per-stem active threshold based on 75th percentile of core dB
    stem_thresh: list[float] = []
    for c_db in stem_core_db:
        active_vals = sorted([d for d in c_db if d > -72.0])
        if active_vals:
            p75 = active_vals[int(0.75 * (len(active_vals) - 1))]
            stem_thresh.append(max(-62.0, p75 - 18.0))
        else:
            stem_thresh.append(-62.0)

    # Non-destructive tail trimming: preserve quiet ambient pads/intros/fades > -68 dBFS
    bar_tot_db = [
        10.0 * math.log10(max(1e-10, sum(10.0 ** (max(-95.0, stem_bars_db[s][b]) / 10.0) for s in range(n_stems))))
        for b in range(max_bars)
    ]
    active_bar_dbs = sorted(d for d in bar_tot_db if d > -70.0)
    song_p50_db = active_bar_dbs[len(active_bar_dbs) // 2] if active_bar_dbs else -40.0
    tail_floor_db = max(cfg.tail_abs_floor_db, song_p50_db - cfg.tail_relative_drop_db)

    def _is_sustained_ambient(b_idx: int) -> bool:
        if bar_tot_db[b_idx] <= cfg.tail_ambient_floor_db:
            return False
        left_ok = b_idx > 0 and bar_tot_db[b_idx - 1] > cfg.tail_ambient_floor_db
        right_ok = b_idx + 1 < max_bars and bar_tot_db[b_idx + 1] > cfg.tail_ambient_floor_db
        return left_ok or right_ok

    last_active_bar = 0
    for b in range(max_bars):
        if bar_tot_db[b] > tail_floor_db or _is_sustained_ambient(b):
            last_active_bar = b
    n_bars = min(max_bars, last_active_bar + 1)

    first_active_bar = 0
    for b in range(n_bars):
        if bar_tot_db[b] > tail_floor_db or _is_sustained_ambient(b):
            first_active_bar = b
            break
    song_start_bar = first_active_bar if (first_active_bar >= 2 or (first_active_bar == 1 and bar_tot_db[0] <= -68.0)) else 0

    is_halftime = bpm < 85.0
    eff_scale = 2 if is_halftime else 1
    eff_bars_total = (n_bars - song_start_bar) * eff_scale

    # Group stems by role for role-normalized density (fixes multi-mic drum bias)
    role_stems: dict[str, list[int]] = {r: [] for r in ("drum", "bass", "vocal", "harmony", "fx")}
    for s_idx, r in enumerate(stem_roles):
        role_stems[r].append(s_idx)
    present_roles = [r for r, idxs in role_stems.items() if idxs]
    role_denom = sum(_ROLE_WEIGHTS[r] for r in present_roles) or 1.0

    # Per-bar acoustic & role-normalized stem features
    bar_energy_db: list[float] = []
    bar_density: list[float] = []
    bar_role_db: dict[str, list[float]] = {r: [] for r in role_stems}
    bar_bands: list[list[float]] = []
    bar_rel_bands: list[list[float]] = []
    bar_flux: list[tuple[float, float, float]] = []
    bar_beat1: list[float] = []
    bar_beat4: list[float] = []
    bar_half1: list[float] = []
    bar_half2: list[float] = []
    bar_chroma: list[list[float]] = []
    bar_act_raw: list[list[float]] = []

    for b in range(n_bars):
        act_row: list[float] = []
        role_sq: dict[str, float] = {r: 0.0 for r in role_stems}
        tot_sq = 0.0
        for s in range(n_stems):
            cdb = stem_core_db[s][b]
            is_act = 1.0 if cdb >= stem_thresh[s] else 0.0
            soft = max(0.0, min(1.0, (cdb + 62.0) / 50.0))
            act_row.append(0.70 * is_act + 0.30 * soft)
            lin_sq = 10.0 ** (max(-95.0, cdb) / 10.0)
            tot_sq += lin_sq
            role_sq[stem_roles[s]] += lin_sq

        # Role-normalized arrangement density (0..1)
        role_dens_sum = 0.0
        for r in present_roles:
            idxs = role_stems[r]
            acts = [1.0 if stem_core_db[s][b] >= stem_thresh[s] else 0.0 for s in idxs]
            r_act = 0.5 * max(acts) + 0.5 * (sum(acts) / float(len(acts)))
            role_dens_sum += r_act * _ROLE_WEIGHTS[r]
        bar_density.append(role_dens_sum / role_denom)

        bar_act_raw.append(act_row)
        bar_energy_db.append(10.0 * math.log10(max(tot_sq, 1e-10)))
        for r in role_stems:
            bar_role_db[r].append(10.0 * math.log10(max(role_sq[r], 1e-10)))

        samp = mix_bars[b] if b < len(mix_bars) else []
        bdb, rb, ft, fl, fh, b1, b4, h1, h2 = _band_and_flux_features(samp, eff_sr_ref)
        bar_bands.append(bdb)
        bar_rel_bands.append(rb)
        bar_flux.append((ft, fl, fh))
        bar_beat1.append(b1)
        bar_beat4.append(b4)
        bar_half1.append(h1)
        bar_half2.append(h2)

        ch, _br = _compute_bar_chroma_and_brightness(samp, eff_sr_ref)
        bar_chroma.append(ch)

    active_e = sorted(bar_energy_db[song_start_bar:n_bars]) if n_bars > song_start_bar else [-40.0]
    e_lo = active_e[max(0, int(0.05 * len(active_e)))]
    e_hi = active_e[min(len(active_e) - 1, int(0.95 * len(active_e)))]
    e_span = max(3.0, e_hi - e_lo)
    norm_energy = [max(0.0, min(1.0, (e - e_lo) / e_span)) for e in bar_energy_db]

    z_energy = _zscore_series(bar_energy_db, song_start_bar, n_bars)
    z_bands = [_zscore_series([bar_bands[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(6)]
    z_rel = [_zscore_series([bar_rel_bands[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(6)]
    z_flux = [_zscore_series([bar_flux[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(3)]
    z_roles = {r: _zscore_series(bar_role_db[r], song_start_bar, n_bars) for r in ("drum", "bass", "vocal", "harmony", "fx")}
    z_stems = [_zscore_series([bar_act_raw[b][s] for b in range(n_bars)], song_start_bar, n_bars) for s in range(n_stems)]

    smooth_chroma: list[list[float]] = []
    for b in range(n_bars):
        lo = max(song_start_bar, b - 1)
        hi = min(n_bars, b + 2)
        if hi <= lo:
            smooth_chroma.append([0.0] * 12)
        else:
            sc = [sum(bar_chroma[k][pc] for k in range(lo, hi)) / float(hi - lo) for pc in range(12)]
            smooth_chroma.append(_l2_normalize(sc))
    z_chroma = [_zscore_series([smooth_chroma[b][pc] for b in range(n_bars)], song_start_bar, n_bars) for pc in range(12)]

    is_single_mix = (n_stems == 1)
    if is_single_mix:
        w_stem_per_s = [0.0] * n_stems
        w_role = 0.0
        w_band = 1.35 / math.sqrt(6.0)
        w_rel = 1.45 / math.sqrt(6.0)
        w_flux = 0.75 / math.sqrt(3.0)
        w_eng = 0.90
        w_ch = 0.90 / math.sqrt(12.0)
    else:
        # Role-normalized stem weights so 6 drum mics don't outweigh 1 vocal stem
        w_stem_per_s = [
            (1.65 / math.sqrt(max(1, len(present_roles)))) / math.sqrt(max(1, len(role_stems[stem_roles[s]])))
            for s in range(n_stems)
        ]
        w_role = 1.35 / math.sqrt(5.0)
        w_band = 0.95 / math.sqrt(6.0)
        w_rel = 0.85 / math.sqrt(6.0)
        w_flux = 0.45 / math.sqrt(3.0)
        w_eng = 0.75
        w_ch = 0.85 / math.sqrt(12.0)

    bar_vecs: list[list[float]] = []
    for b in range(n_bars):
        vec: list[float] = []
        if not is_single_mix:
            vec.extend(z_stems[s][b] * w_stem_per_s[s] for s in range(n_stems))
            vec.extend(z_roles[r][b] * w_role for r in ("drum", "bass", "vocal", "harmony", "fx"))
        vec.extend(z_bands[k][b] * w_band for k in range(6))
        vec.extend(z_rel[k][b] * w_rel for k in range(6))
        vec.extend(z_flux[k][b] * w_flux for k in range(3))
        vec.append(z_energy[b] * w_eng)
        vec.extend(z_chroma[pc][b] * w_ch for pc in range(12))
        bar_vecs.append(_l2_normalize(vec))

    return {
        "bar_sec": bar_sec,
        "bpm": bpm,
        "time_sig_num": time_sig_num,
        "time_sig_den": time_sig_den,
        "raw_bars": max_bars,
        "n_bars": n_bars,
        "song_start_bar": song_start_bar,
        "eff_scale": eff_scale,
        "eff_bars_total": eff_bars_total,
        "n_stems": n_stems,
        "is_single_mix": is_single_mix,
        "stem_roles": stem_roles,
        "role_stems": role_stems,
        "present_roles": present_roles,
        "role_denom": role_denom,
        "stem_core_db": stem_core_db,
        "stem_thresh": stem_thresh,
        "bar_energy_db": bar_energy_db,
        "song_p95_db": e_hi,
        "norm_energy": norm_energy,
        "bar_density": bar_density,
        "bar_role_db": bar_role_db,
        "bar_bands": bar_bands,
        "bar_rel_bands": bar_rel_bands,
        "bar_flux": bar_flux,
        "bar_beat1": bar_beat1,
        "bar_beat4": bar_beat4,
        "bar_half1": bar_half1,
        "bar_half2": bar_half2,
        "bar_chroma": bar_chroma,
        "z_bands": z_bands,
        "z_rel": z_rel,
        "z_roles": z_roles,
        "bar_vecs": bar_vecs,
        "warnings": warnings,
        "tempo_map": tempo_map,
        "bar_spans": bar_spans,
        "cont_times_sec": cont_times_sec,
        "cont_novelty": cont_novelty,
    }


# ---------------------------------------------------------------------------
# Stage 2: SSM, Novelty, Adaptive Phrase DP, Homogeneous Merge
# ---------------------------------------------------------------------------


def detect_boundaries(feat: dict[str, Any], cfg: StructureConfig) -> dict[str, Any]:
    n_bars = feat["n_bars"]
    song_start_bar = feat["song_start_bar"]
    eff_scale = feat["eff_scale"]
    eff_bars_total = feat["eff_bars_total"]
    bar_vecs = feat["bar_vecs"]
    is_single_mix = feat["is_single_mix"]
    n_stems = feat["n_stems"]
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

    # P2 Long-Track SSM Scaling Guard: banded local SSM for > 320 bars
    use_banded = n_bars > cfg.ssm_max_bars
    band_r = cfg.ssm_band_radius
    if use_banded:
        feat["warnings"].append(f"Long track ({n_bars} bars): using banded local SSM (radius={band_r}).")
        ssm_band: list[dict[int, float]] = [{} for _ in range(n_bars)]
        for i in range(n_bars):
            ssm_band[i][i] = 1.0
            vi = bar_vecs[i]
            j_hi = min(n_bars, i + band_r + 1)
            for j in range(i + 1, j_hi):
                sim = _cosine_sim(vi, bar_vecs[j])
                ssm_band[i][j] = sim
                ssm_band[j][i] = sim

        def _get_ssm(i: int, j: int) -> float:
            if i == j:
                return 1.0
            return ssm_band[i].get(j, 0.0)
    else:
        ssm_full = [[0.0] * n_bars for _ in range(n_bars)]
        for i in range(n_bars):
            ssm_full[i][i] = 1.0
            vi = bar_vecs[i]
            for j in range(i + 1, n_bars):
                sim = _cosine_sim(vi, bar_vecs[j])
                ssm_full[i][j] = sim
                ssm_full[j][i] = sim

        def _get_ssm(i: int, j: int) -> float:
            return ssm_full[i][j]

    def _cb_novelty(b: int, half_w: int) -> float:
        if b < half_w or b + half_w > n_bars:
            return 0.0
        sigma = max(1.0, half_w * 0.5)
        same_sum = same_w = cross_sum = cross_w = 0.0
        for di in range(-half_w, half_w):
            i = b + di
            if i < 0 or i >= n_bars:
                continue
            gi = math.exp(-(di + 0.5) ** 2 / (2.0 * sigma * sigma))
            for dj in range(-half_w, half_w):
                j = b + dj
                if j < 0 or j >= n_bars:
                    continue
                w = gi * math.exp(-(dj + 0.5) ** 2 / (2.0 * sigma * sigma))
                val = _get_ssm(i, j)
                if (di < 0 and dj < 0) or (di >= 0 and dj >= 0):
                    same_sum += w * val
                    same_w += w
                else:
                    cross_sum += w * val
                    cross_w += w
        if same_w <= 0.0 or cross_w <= 0.0:
            return 0.0
        return max(0.0, (same_sum / same_w) - (cross_sum / cross_w))

    # Adaptive phrase-length estimation from SSM lag profile
    est_phrase = 8
    best_lag_score = -1e9
    for cand_eff in (4, 6, 8, 12, 16):
        lag = max(1, cand_eff // eff_scale)
        if song_start_bar + lag >= n_bars - 2:
            continue
        cnt = n_bars - lag - song_start_bar
        lag_sim = sum(_get_ssm(i, i + lag) for i in range(song_start_bar, n_bars - lag)) / float(max(1, cnt))
        # Slight tie-break preference toward canonical 8-bar phrasing
        prior_w = 0.04 if cand_eff == 8 else (0.02 if cand_eff == 16 else 0.0)
        sc = lag_sim + prior_w
        if sc > best_lag_score:
            best_lag_score = sc
            est_phrase = cand_eff

    # Multi-scale boundary novelty
    w_role_win = max(1, 2 // eff_scale)
    w_ch_short = max(2, 4 // eff_scale)
    w_ch_long = max(3, 8 // eff_scale)
    w_spec = max(2, 4 // eff_scale)
    raw_nov = [0.0] * (n_bars + 1)
    edge_drops = [0.0] * (n_bars + 1)

    for b in range(song_start_bar + 1, n_bars):
        cb_s = _cb_novelty(b, w_ch_short)
        cb_l = _cb_novelty(b, w_ch_long)
        cb = 0.55 * cb_s + 0.45 * cb_l

        l0 = max(song_start_bar, b - w_role_win)
        r1 = min(n_bars, b + w_role_win)
        stem_chg = 0.0
        if not is_single_mix:
            # Role-normalized stem activity change
            role_chg_sum = 0.0
            for r in feat["present_roles"]:
                idxs = role_stems[r]
                l_acts = [sum(1.0 for k in range(l0, b) if stem_core_db[s][k] >= stem_thresh[s]) / float(b - l0) for s in idxs]
                r_acts = [sum(1.0 for k in range(b, r1) if stem_core_db[s][k] >= stem_thresh[s]) / float(r1 - b) for s in idxs]
                l_r = 0.5 * max(l_acts) + 0.5 * (sum(l_acts) / len(l_acts))
                r_r = 0.5 * max(r_acts) + 0.5 * (sum(r_acts) / len(r_acts))
                role_chg_sum += abs(r_r - l_r) * _ROLE_WEIGHTS[r]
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
        c_jump = max(0.0, 1.0 - _cosine_sim(lc, rc))

        if is_single_mix:
            nov_val = 1.9 * cb + 1.5 * spec_chg + 0.65 * edge_dist + 0.35 * db_impact + 0.55 * c_jump
        else:
            nov_val = 1.6 * cb + 1.45 * stem_chg + 0.85 * spec_chg + 0.45 * edge_dist + 0.25 * db_impact + 0.45 * c_jump

        # Pass A continuous-time novelty reinforcement around bar boundary
        ct = feat.get("cont_times_sec") or []
        cn = feat.get("cont_novelty") or []
        b_spans = feat.get("bar_spans") or []
        if ct and cn and b < len(b_spans):
            t_b = b_spans[b][0]
            half_w = max(0.35, 0.40 * feat["bar_sec"])
            c_pk = max((cn[k] for k, t in enumerate(ct) if abs(t - t_b) <= half_w), default=0.0)
            nov_val += 0.35 * c_pk

        raw_nov[b] = nov_val

    max_nov = max(raw_nov) if raw_nov else 1.0
    nov_scale = max(max_nov, 1.35)
    novelty = [min(1.0, v / nov_scale) for v in raw_nov]

    # Prefix sums of bar_vecs for O(1) within-segment homogeneity cost
    dim = len(bar_vecs[0])
    pref = [[0.0] * dim for _ in range(n_bars + 1)]
    for b in range(n_bars):
        pb = pref[b]
        pb_next = pref[b + 1]
        vb = bar_vecs[b]
        for d in range(dim):
            pb_next[d] = pb[d] + vb[d]

    def _seg_homogeneity_cost(i: int, j: int) -> float:
        length = j - i
        if length <= 1:
            return 0.0
        mean_v = [(pref[j][d] - pref[i][d]) / float(length) for d in range(dim)]
        sq_norm = sum(x * x for x in mean_v)
        var = max(0.0, 1.0 - sq_norm)
        return var * (length * eff_scale) * 0.42

    def _length_prior(len_eff: int, b_start: int, b_end: int) -> float:
        # Short-section exception: crisp 2-bar intros/transitions/codas with strong novelty
        if len_eff <= 2:
            b_ev = max(novelty[b_end] if b_end < n_bars else 0.0, novelty[b_start] if b_start > song_start_bar else 0.0)
            if (b_start == song_start_bar or b_end == n_bars) and b_ev >= cfg.short_section_novelty_threshold:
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

    min_daw = max(1, 2 // eff_scale)
    max_daw = max(min_daw + 1, (8 if eff_bars_total <= 24 else 16) // eff_scale)

    inf = 1e18
    dp = [inf] * (n_bars + 1)
    back = [-1] * (n_bars + 1)
    dp[song_start_bar] = 0.0

    nov_bonus = 1.65
    seg_penalty = 0.85 if eff_bars_total > 24 else 0.45

    for j in range(song_start_bar + min_daw, n_bars + 1):
        i_min = max(song_start_bar, j - max_daw)
        i_max = j - min_daw
        for i in range(i_min, i_max + 1):
            if dp[i] >= inf * 0.5:
                continue
            len_eff = (j - i) * eff_scale
            b_bonus = (novelty[i] if i > song_start_bar else 0.0) + (novelty[j] if j < n_bars else 0.0)
            cost = (
                dp[i]
                + _seg_homogeneity_cost(i, j)
                + _length_prior(len_eff, i, j)
                + seg_penalty
                - nov_bonus * 0.5 * b_bonus
            )
            if cost < dp[j]:
                dp[j] = cost
                back[j] = i

    bounds: list[tuple[int, int]] = []
    cur = n_bars
    if back[cur] == -1:
        step = max(1, 8 // eff_scale)
        p = song_start_bar
        while p < n_bars:
            q = min(n_bars, p + step)
            bounds.append((p, q))
            p = q
    else:
        while cur > song_start_bar:
            prev = back[cur]
            if prev < 0:
                bounds.append((song_start_bar, cur))
                break
            bounds.append((prev, cur))
            cur = prev
        bounds.reverse()

    # Build physical segment descriptors + homogeneous merge
    song_p95_db = feat["song_p95_db"]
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

    def _boundary_conf_at(b: int) -> float:
        if b <= song_start_bar or b >= n_bars:
            return 0.85
        nov = novelty[b]
        ed = edge_drops[b]
        left_n = novelty[b - 1] if b - 1 > song_start_bar else nov * 0.5
        right_n = novelty[b + 1] if b + 1 < n_bars else nov * 0.5
        prom = max(0.0, nov - 0.5 * (left_n + right_n))
        return max(0.15, min(0.99, 0.55 * nov + 0.25 * ed + 0.20 * min(1.0, prom * 2.5)))

    def _subbar_offset_at(b: int) -> float:
        if b <= song_start_bar or b >= n_bars:
            return 0.0
        int_jump = abs(bar_energy_db[b] - bar_energy_db[b - 1])
        mid_jump_prev = abs(bar_half2[b - 1] - bar_half1[b - 1])
        mid_jump_curr = abs(bar_half2[b] - bar_half1[b])
        if mid_jump_prev > max(4.0, int_jump * 1.45):
            return -0.5 * bar_sec
        if mid_jump_curr > max(4.0, int_jump * 1.45):
            return 0.5 * bar_sec
        return 0.0

    def _build_seg_info(s_bar: int, e_bar: int) -> dict[str, Any]:
        ln = max(1, e_bar - s_bar)
        mean_e = sum(norm_energy[s_bar:e_bar]) / float(ln)
        mean_d = sum(bar_density[s_bar:e_bar]) / float(ln)
        mean_v = sum(z_roles["vocal"][s_bar:e_bar]) / float(ln)
        mean_dr = sum(z_roles["drum"][s_bar:e_bar]) / float(ln)
        mean_hi = sum(z_bands[3][s_bar:e_bar] + z_bands[4][s_bar:e_bar] + z_bands[5][s_bar:e_bar]) / float(3 * ln)
        mean_bz = sum(z_bands[0][s_bar:e_bar] + z_bands[1][s_bar:e_bar]) / float(2 * ln)
        mean_vec = _l2_normalize([(pref[e_bar][d] - pref[s_bar][d]) / float(ln) for d in range(dim)])
        rms_db = sum(bar_energy_db[s_bar:e_bar]) / float(ln)
        band_db = [sum(bar_bands[b][k] for b in range(s_bar, e_bar)) / float(ln) for k in range(6)]
        rel_band_db = [sum(bar_rel_bands[b][k] for b in range(s_bar, e_bar)) / float(ln) for k in range(6)]
        hi_db = (band_db[3] + band_db[4] + band_db[5]) / 3.0
        low_db = (band_db[0] + band_db[1]) * 0.5
        drum_db = sum(bar_role_db["drum"][s_bar:e_bar]) / float(ln)
        bass_db = sum(bar_role_db["bass"][s_bar:e_bar]) / float(ln)
        vocal_db = sum(bar_role_db["vocal"][s_bar:e_bar]) / float(ln)
        vocal_act = (
            sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in vocal_indices)) / float(ln)
            if vocal_indices else 0.0
        )
        drum_act = (
            sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in drum_indices)) / float(ln)
            if drum_indices else 0.0
        )
        bass_act = (
            sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in bass_indices)) / float(ln)
            if bass_indices else 0.0
        )
        chroma = _l2_normalize([sum(bar_chroma[b][pc] for b in range(s_bar, e_bar)) / float(ln) for pc in range(12)])
        if ln >= 2:
            mid_b = s_bar + ln // 2
            db_slope = (sum(bar_energy_db[mid_b:e_bar]) / float(e_bar - mid_b)) - (
                sum(bar_energy_db[s_bar:mid_b]) / float(mid_b - s_bar)
            )
        else:
            db_slope = 0.0
        phys_energy = max(0.0, min(1.0, 1.0 + (rms_db - song_p95_db) / 14.0))
        total_span = float(max(1, n_bars - song_start_bar))
        return {
            "s": s_bar,
            "e": e_bar,
            "eff_len": ln * eff_scale,
            "energy": mean_e,
            "phys_energy": phys_energy,
            "density": mean_d,
            "vocal_z": mean_v,
            "drum_z": mean_dr,
            "hi_z": mean_hi,
            "bass_z": mean_bz,
            "rms_db": rms_db,
            "band_db": band_db,
            "rel_band_db": rel_band_db,
            "hi_db": hi_db,
            "low_db": low_db,
            "drum_db": drum_db,
            "bass_db": bass_db,
            "vocal_db": vocal_db,
            "vocal_act": vocal_act,
            "drum_act": drum_act,
            "bass_act": bass_act,
            "chroma": chroma,
            "db_slope": db_slope,
            "vec": mean_vec,
            "pos_ratio": (s_bar - song_start_bar) / total_span,
            "end_ratio": (e_bar - song_start_bar) / total_span,
            "boundary_conf": _boundary_conf_at(s_bar),
            "novelty_at_start": novelty[s_bar] if s_bar > song_start_bar else 0.75,
            "boundary_offset_sec": _subbar_offset_at(s_bar),
            "label": "",
            "cluster_id": -1,
            "repetition": 0.0,
        }

    def _should_merge_adjacent(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
        d_rms = abs(a["rms_db"] - b["rms_db"])
        d_band = sum(abs(x - y) for x, y in zip(a["band_db"], b["band_db"])) / 6.0
        d_rel = sum(abs(x - y) for x, y in zip(a["rel_band_db"], b["rel_band_db"])) / 6.0
        d_hi = abs(a["hi_db"] - b["hi_db"])
        d_low = abs(a["low_db"] - b["low_db"])
        d_chroma = 1.0 - _cosine_sim(a["chroma"], b["chroma"])
        if not is_single_mix:
            if has_vocal_stem and abs(a["vocal_act"] - b["vocal_act"]) >= 0.40:
                return False, 1e9
            if has_bass_stem and abs(a["bass_act"] - b["bass_act"]) >= 0.45:
                return False, 1e9
            if has_drum_stem and (abs(a["drum_act"] - b["drum_act"]) >= 0.40 or abs(a["drum_db"] - b["drum_db"]) >= 3.5):
                return False, 1e9
            if abs(a["density"] - b["density"]) >= 0.14:
                return False, 1e9
        comb_eff = a["eff_len"] + b["eff_len"]
        ultra_homog = (d_rms < 1.0 and d_band < 1.2 and d_rel < 1.0 and d_hi < 1.2 and d_chroma < 0.18)
        std_homog = (d_rms < 1.5 and d_band < 1.8 and d_rel < 1.4 and d_hi < 1.8 and d_low < 2.2 and d_chroma < 0.24)
        if not (ultra_homog or (std_homog and comb_eff <= 24)):
            return False, 1e9
        return True, d_rms + d_band + d_rel + 4.0 * d_chroma

    seg_infos: list[dict[str, Any]] = [_build_seg_info(s_bar, e_bar) for s_bar, e_bar in bounds]
    while len(seg_infos) >= 2:
        best_k = -1
        best_m_score = 1e9
        for k in range(len(seg_infos) - 1):
            ok_m, m_sc = _should_merge_adjacent(seg_infos[k], seg_infos[k + 1])
            if ok_m and m_sc < best_m_score:
                best_m_score = m_sc
                best_k = k
        if best_k == -1:
            break
        seg_infos[best_k : best_k + 2] = [_build_seg_info(seg_infos[best_k]["s"], seg_infos[best_k + 1]["e"])]

    return {
        "seg_infos": seg_infos,
        "novelty": novelty,
        "estimated_phrase_bars": est_phrase,
        "build_seg_info": _build_seg_info,
    }


# ---------------------------------------------------------------------------
# Stage 3: True UPGMA Hierarchical Agglomerative Section Grouping
# ---------------------------------------------------------------------------


def _seg_phys_sim(a: dict[str, Any], b: dict[str, Any]) -> float:
    d_rms = abs(a["rms_db"] - b["rms_db"])
    d_rel = sum(abs(x - y) for x, y in zip(a["rel_band_db"], b["rel_band_db"])) / 6.0
    c_direct = _cosine_sim(a["chroma"], b["chroma"])
    c_trans = _max_circular_chroma_sim(a["chroma"], b["chroma"])
    c_sim = 0.85 * c_direct + 0.15 * c_trans
    v_sim = _cosine_sim(a["vec"], b["vec"])
    phys_close = 1.0 - min(1.0, (d_rms / 5.0 + d_rel / 4.0) * 0.5)
    return 0.40 * v_sim + 0.30 * c_sim + 0.30 * phys_close


def group_sections(
    seg_infos: list[dict[str, Any]],
    cfg: StructureConfig,
) -> tuple[list[list[int]], list[int]]:
    """
    Order-independent average-linkage (UPGMA) hierarchical agglomerative clustering.
    Returns (clusters, seg_cluster).
    """
    n_segs = len(seg_infos)
    if n_segs == 0:
        return [], []
    if n_segs == 1:
        seg_infos[0]["cluster_id"] = 0
        seg_infos[0]["repetition"] = 0.0
        return [[0]], [0]

    sim_mat = [[1.0] * n_segs for _ in range(n_segs)]
    for i in range(n_segs):
        for j in range(i + 1, n_segs):
            if abs(seg_infos[i]["rms_db"] - seg_infos[j]["rms_db"]) > 4.0:
                s_val = -1.0
            else:
                s_val = _seg_phys_sim(seg_infos[i], seg_infos[j])
            sim_mat[i][j] = s_val
            sim_mat[j][i] = s_val

    active_clusters: list[list[int]] = [[i] for i in range(n_segs)]
    while len(active_clusters) > 1:
        best_pair: Optional[tuple[int, int]] = None
        best_sim = cfg.cluster_sim_threshold
        for ci in range(len(active_clusters)):
            mi = active_clusters[ci]
            for cj in range(ci + 1, len(active_clusters)):
                mj = active_clusters[cj]
                if any(sim_mat[a][b] < 0.0 for a in mi for b in mj):
                    continue
                avg_sim = sum(sim_mat[a][b] for a in mi for b in mj) / float(len(mi) * len(mj))
                if avg_sim > best_sim + 1e-9 or (
                    abs(avg_sim - best_sim) <= 1e-9
                    and best_pair is not None
                    and (min(mi), min(mj)) < (min(active_clusters[best_pair[0]]), min(active_clusters[best_pair[1]]))
                ):
                    best_sim = avg_sim
                    best_pair = (ci, cj)
        if best_pair is None:
            break
        ci, cj = best_pair
        merged_members = sorted(active_clusters[ci] + active_clusters[cj])
        active_clusters[ci] = merged_members
        active_clusters.pop(cj)

    # Order clusters deterministically by first member appearance
    active_clusters.sort(key=lambda m: m[0])
    seg_cluster = [-1] * n_segs
    for cid, members in enumerate(active_clusters):
        for m in members:
            seg_cluster[m] = cid
            seg_infos[m]["cluster_id"] = cid
            if len(members) >= 2:
                others = [sim_mat[m][o] for o in members if o != m]
                seg_infos[m]["repetition"] = max(0.0, min(1.0, sum(others) / float(len(others))))
            else:
                seg_infos[m]["repetition"] = 0.0

    return active_clusters, seg_cluster


# ---------------------------------------------------------------------------
# Stage 4: Evidence-Gated Semantic Labeling, Confidence & Abstention
# ---------------------------------------------------------------------------


def label_sections(
    seg_infos: list[dict[str, Any]],
    clusters: list[list[int]],
    seg_cluster: list[int],
    feat: dict[str, Any],
    cfg: StructureConfig,
) -> list[SongSection]:
    n_segs = len(seg_infos)
    bar_sec = feat["bar_sec"]
    is_single_mix = feat["is_single_mix"]
    stem_roles = feat["stem_roles"]
    song_p95_db = feat["song_p95_db"]
    has_vocal_stem = any(r == "vocal" for r in stem_roles)
    has_drum_stem = any(r == "drum" for r in stem_roles)
    has_bass_stem = any(r == "bass" for r in stem_roles)
    any_vocal_active = has_vocal_stem and any(s["vocal_act"] >= 0.45 for s in seg_infos)

    if n_segs == 1:
        s0 = seg_infos[0]
        # Single segment with no internal contrast -> abstain to UNKNOWN
        if cfg.abstain_low_confidence:
            lbl = "UNKNOWN"
            l_conf = 0.25
            warns = ["No distinct structural contrast detected"]
        else:
            lbl = "VERSE"
            l_conf = 0.40
            warns = []
        return [
            SongSection(
                label=lbl,
                start_bar=s0["s"] + 1,
                end_bar=s0["e"] + 1,
                start_sec=s0["s"] * bar_sec,
                end_sec=s0["e"] * bar_sec,
                color_hex=section_color_for(lbl),
                energy=s0["energy"],
                stem_density=s0["density"],
                boundary_confidence=0.80,
                label_confidence=l_conf,
                evidence={
                    "novelty": 0.0,
                    "repetition": 0.0,
                    "energy_contrast": 0.0,
                    "role_contrast": 0.0,
                    "harmonic_contrast": 0.0,
                },
                warnings=warns,
                cluster_id=0,
                source="detected",
                boundary_offset_sec=0.0,
            )
        ]

    rms_vals = [s["rms_db"] for s in seg_infos]
    hi_vals = [s["hi_db"] for s in seg_infos]
    den_vals = [s["density"] for s in seg_infos]
    rms_range = max(rms_vals) - min(rms_vals)
    hi_range = max(hi_vals) - min(hi_vals)
    dens_range = max(den_vals) - min(den_vals)
    song_mean_hi = sum(hi_vals) / len(hi_vals)
    has_chorus_contrast = (rms_range >= 1.8) or (hi_range >= 2.0) or (dens_range >= 0.18)

    ch_mean_db = max(rms_vals)
    ch_mean_hi = max(hi_vals)
    ch_mean_low = max(s["low_db"] for s in seg_infos)
    ch_mean_den = max(den_vals)
    ch_mean_chroma = seg_infos[0]["chroma"]
    has_chorus_anchor = False

    if n_segs >= 2 and has_chorus_contrast:
        best_chorus_cluster = -1
        best_chorus_score = -1e9
        for cid, members in enumerate(clusters):
            m_rms = sum(seg_infos[m]["rms_db"] for m in members) / len(members)
            m_phys_e = max(0.0, min(1.0, 1.0 + (m_rms - song_p95_db) / 14.0))
            m_hi_rel = max(-1.0, min(1.0, ((sum(seg_infos[m]["hi_db"] for m in members) / len(members)) - song_mean_hi) / 4.0))
            m_den = sum(seg_infos[m]["density"] for m in members) / len(members)
            m_dr_act = sum(seg_infos[m]["drum_act"] for m in members) / len(members)
            m_vo_act = sum(seg_infos[m]["vocal_act"] for m in members) / len(members)
            m_len = sum(seg_infos[m]["eff_len"] for m in members) / len(members)
            rep_bonus = 0.22 if len(members) >= 2 else 0.0
            len_bonus = 0.12 if m_len >= 8 else (-0.22 if m_len <= 4 else 0.0)
            if is_single_mix:
                sc = 0.48 * m_phys_e + 0.32 * m_hi_rel + 0.20 * (sum(seg_infos[m]["energy"] for m in members) / len(members)) + rep_bonus + len_bonus
            else:
                voc_b = 0.16 * m_vo_act if has_vocal_stem else 0.0
                drm_b = 0.14 * m_dr_act if has_drum_stem else 0.0
                sc = 0.40 * m_phys_e + 0.28 * m_den + 0.12 * m_hi_rel + drm_b + voc_b + rep_bonus + len_bonus
            if len(members) == 1 and members[0] == 0 and n_segs >= 3:
                sc -= 0.25
            if sc > best_chorus_score:
                best_chorus_score = sc
                best_chorus_cluster = cid

        ch_members = clusters[best_chorus_cluster]
        ch_mean_db = sum(seg_infos[m]["rms_db"] for m in ch_members) / len(ch_members)
        ch_mean_hi = sum(seg_infos[m]["hi_db"] for m in ch_members) / len(ch_members)
        ch_mean_low = sum(seg_infos[m]["low_db"] for m in ch_members) / len(ch_members)
        ch_mean_den = sum(seg_infos[m]["density"] for m in ch_members) / len(ch_members)
        ch_mean_chroma = _l2_normalize([sum(seg_infos[m]["chroma"][pc] for m in ch_members) for pc in range(12)])
        ch_rep = seg_infos[ch_members[0]]
        chorus_indices = [
            i for i in range(n_segs)
            if (
                seg_cluster[i] == best_chorus_cluster
                or (
                    _seg_phys_sim(seg_infos[i], ch_rep) >= 0.62
                    and seg_infos[i]["rms_db"] >= ch_mean_db - 2.2
                    and seg_infos[i]["hi_db"] >= ch_mean_hi - 2.2
                    and seg_infos[i]["eff_len"] >= 6
                )
                or (
                    abs(seg_infos[i]["rms_db"] - ch_mean_db) <= 1.2
                    and abs(seg_infos[i]["hi_db"] - ch_mean_hi) <= 1.8
                    and abs(seg_infos[i]["density"] - ch_mean_den) <= 0.12
                    and seg_infos[i]["eff_len"] >= 8
                    and (not has_vocal_stem or seg_infos[i]["vocal_act"] >= 0.50)
                )
            )
            and seg_infos[i]["rms_db"] >= ch_mean_db - 3.0
        ]
        if 0 in chorus_indices and n_segs >= 3 and (seg_infos[0]["rms_db"] < ch_mean_db - 0.8 or len(chorus_indices) >= 2):
            chorus_indices.remove(0)

        for idx in chorus_indices:
            seg_infos[idx]["label"] = "CHORUS"
        has_chorus_anchor = len(chorus_indices) > 0

        distinct_ch_blocks = [
            idx for k, idx in enumerate(chorus_indices)
            if k == 0 or idx != chorus_indices[k - 1] + 1
        ]
        if len(distinct_ch_blocks) >= 2:
            last_ch_start = distinct_ch_blocks[-1]
            last_ch_end = last_ch_start
            while last_ch_end + 1 < n_segs and seg_infos[last_ch_end + 1]["label"] == "CHORUS":
                last_ch_end += 1
            if seg_infos[last_ch_end]["end_ratio"] >= 0.65 or seg_infos[last_ch_start]["pos_ratio"] >= 0.50:
                for k in range(last_ch_start, last_ch_end + 1):
                    seg_infos[k]["label"] = "FINAL CHORUS"

    # 2. OUTRO
    last_ch_idx = max((i for i in range(n_segs) if seg_infos[i]["label"] in ("CHORUS", "FINAL CHORUS")), default=-1)
    outro_min_idx = max(1, last_ch_idx + 1)
    k_out = n_segs - 1
    while k_out >= outro_min_idx and not seg_infos[k_out]["label"]:
        sk = seg_infos[k_out]
        ref_s = seg_infos[last_ch_idx] if last_ch_idx != -1 else seg_infos[k_out - 1]
        softer = (ref_s["rms_db"] - sk["rms_db"] >= 2.0)
        sparser = (not is_single_mix) and (
            (ref_s["density"] - sk["density"] >= 0.14)
            or (has_vocal_stem and ref_s["vocal_act"] >= 0.50 and sk["vocal_act"] < 0.25)
            or (has_drum_stem and ref_s["drum_act"] >= 0.60 and sk["drum_act"] < 0.30)
        )
        fading = (sk["db_slope"] <= -2.5)
        coda_tail = (last_ch_idx != -1) and (sk["eff_len"] <= 6) and (_cosine_sim(sk["chroma"], ref_s["chroma"]) < 0.72)
        if softer or sparser or fading or coda_tail:
            sk["label"] = "OUTRO"
            if last_ch_idx == -1:
                break
            k_out -= 1
        else:
            break

    # 3. INTRO (evidence-gated, supports 1-2 bar short intros)
    if not seg_infos[0]["label"] and n_segs >= 2:
        s0 = seg_infos[0]
        s1 = seg_infos[1]
        if s0["eff_len"] <= 16:
            later_start = 2 if n_segs >= 3 else 1
            matches_later_verse = any(
                seg_infos[k]["label"] not in ("CHORUS", "FINAL CHORUS", "OUTRO")
                and (
                    seg_cluster[k] == seg_cluster[0]
                    or (
                        abs(s0["rms_db"] - seg_infos[k]["rms_db"]) < 1.5
                        and abs(s0["hi_db"] - seg_infos[k]["hi_db"]) < 1.5
                        and abs(s0["density"] - seg_infos[k]["density"]) < 0.12
                        and (not has_vocal_stem or abs(s0["vocal_act"] - seg_infos[k]["vocal_act"]) < 0.30)
                    )
                )
                for k in range(later_start, n_segs)
            )
            vocal_intro = has_vocal_stem and s0["vocal_act"] < 0.25 and any(x["vocal_act"] >= 0.50 for x in seg_infos[1:])
            sparse_intro = (not is_single_mix) and (
                (s1["density"] - s0["density"] >= 0.14)
                or (has_drum_stem and s0["drum_act"] < 0.30 and s1["drum_act"] >= 0.60)
                or (has_bass_stem and s0["bass_act"] < 0.30 and s1["bass_act"] >= 0.60)
            )
            soft_intro = (s1["rms_db"] - s0["rms_db"] >= 2.0) or (
                has_chorus_contrast and (ch_mean_db - s0["rms_db"] >= 3.0) and s0["eff_len"] <= 8 and not matches_later_verse
            )
            swell_intro = (s0["db_slope"] >= 2.5 and s0["eff_len"] <= 8)
            short_pick_intro = (s0["eff_len"] <= 4 and s1["rms_db"] - s0["rms_db"] >= 1.5)
            if (vocal_intro or sparse_intro or soft_intro or swell_intro or short_pick_intro) and not (
                matches_later_verse and not vocal_intro and not sparse_intro
            ):
                s0["label"] = "INTRO"

    # 4. BRIDGE
    ch_blocks = [
        i for i in range(n_segs)
        if seg_infos[i]["label"] in ("CHORUS", "FINAL CHORUS")
        and (i == 0 or seg_infos[i - 1]["label"] not in ("CHORUS", "FINAL CHORUS"))
    ]
    first_chorus_idx = ch_blocks[0] if ch_blocks else n_segs
    if len(ch_blocks) >= 2:
        first_ch_end = ch_blocks[0]
        while first_ch_end + 1 < n_segs and seg_infos[first_ch_end + 1]["label"] in ("CHORUS", "FINAL CHORUS"):
            first_ch_end += 1
        last_ch_start = ch_blocks[-1]
        if last_ch_start > first_ch_end + 1:
            early_verses = [
                seg_infos[k] for k in range(0, first_chorus_idx) if seg_infos[k]["label"] in ("", "VERSE")
            ]
            verse_ref_db = (sum(v["rms_db"] for v in early_verses) / len(early_verses)) if early_verses else (ch_mean_db - 2.0)
            for i in range(first_ch_end + 1, last_ch_start):
                if seg_infos[i]["label"] or seg_infos[i]["pos_ratio"] < 0.30:
                    continue
                si = seg_infos[i]
                matches_verse = any(
                    seg_cluster[i] == seg_cluster[k]
                    or (_seg_phys_sim(si, seg_infos[k]) >= 0.65 and abs(si["rms_db"] - seg_infos[k]["rms_db"]) < 1.5)
                    for k in range(0, first_chorus_idx)
                    if seg_infos[k]["label"] in ("", "VERSE")
                )
                if matches_verse:
                    continue
                is_breakdown = (ch_mean_db - si["rms_db"] >= 2.2) and (
                    (verse_ref_db - si["rms_db"] >= 1.2)
                    or (ch_mean_low - si["low_db"] >= 2.2)
                    or ((not is_single_mix) and (ch_mean_den - si["density"] >= 0.18))
                )
                is_harmonic_contrast = (
                    (_cosine_sim(si["chroma"], ch_mean_chroma) < 0.60)
                    and (all(_cosine_sim(si["chroma"], ev["chroma"]) < 0.62 for ev in early_verses) if early_verses else True)
                    and ((ch_mean_db - si["rms_db"] >= 1.2) or (ch_mean_low - si["low_db"] >= 1.8))
                )
                if is_breakdown or is_harmonic_contrast:
                    if any_vocal_active and si["vocal_act"] < 0.15 and (ch_mean_db - si["rms_db"] < 3.5) and (si["rms_db"] >= verse_ref_db + 1.0):
                        si["label"] = "INSTRUMENTAL"
                    else:
                        si["label"] = "BRIDGE"

    # 5. PRE-CHORUS
    for i in range(2, n_segs):
        if seg_infos[i]["label"] in ("CHORUS", "FINAL CHORUS") and not seg_infos[i - 1]["label"]:
            prev_s = seg_infos[i - 1]
            before_s = seg_infos[i - 2]
            if before_s["label"] not in ("", "VERSE", "BRIDGE") or prev_s["eff_len"] > 8:
                continue
            matches_early_verse = any(
                seg_infos[k]["label"] in ("", "VERSE")
                and seg_cluster[i - 1] == seg_cluster[k]
                and abs(prev_s["rms_db"] - before_s["rms_db"]) < 1.2
                for k in range(0, i - 1)
            )
            if matches_early_verse:
                continue
            energy_step = (prev_s["rms_db"] >= before_s["rms_db"] + 1.2) and (prev_s["rms_db"] <= seg_infos[i]["rms_db"] - 0.6)
            crescendo = (prev_s["db_slope"] >= 1.8) and (prev_s["rms_db"] <= seg_infos[i]["rms_db"] - 0.6)
            stem_build = (
                (not is_single_mix)
                and ((prev_s["density"] - before_s["density"] >= 0.08) or (has_drum_stem and prev_s["drum_db"] - before_s["drum_db"] >= 2.5))
                and (prev_s["rms_db"] < seg_infos[i]["rms_db"] - 0.4)
            )
            if energy_step or crescendo or stem_build:
                prev_s["label"] = "PRE"

    # 6. POST-CHORUS
    early_v_for_post = [seg_infos[k] for k in range(0, first_chorus_idx) if seg_infos[k]["label"] in ("", "VERSE")]
    for i in range(n_segs - 2):
        if seg_infos[i]["label"] == "CHORUS" and not seg_infos[i + 1]["label"]:
            next_s = seg_infos[i + 1]
            after_s = seg_infos[i + 2]
            if after_s["label"] not in ("", "VERSE", "BRIDGE") or next_s["eff_len"] > 6:
                continue
            if early_v_for_post and any(
                _seg_phys_sim(next_s, ev) >= 0.68 and abs(next_s["rms_db"] - ev["rms_db"]) < 1.2
                for ev in early_v_for_post
            ):
                continue
            distinct_from_after = (
                abs(next_s["rms_db"] - after_s["rms_db"]) >= 1.2
                or (not is_single_mix and abs(next_s["density"] - after_s["density"]) >= 0.10)
                or (has_vocal_stem and next_s["vocal_act"] < 0.35 and after_s["vocal_act"] >= 0.50)
                or _seg_phys_sim(next_s, after_s) < 0.58
            )
            if distinct_from_after:
                next_s["label"] = "POST"

    # 7. Remaining unlabeled -> INSTRUMENTAL / VERSE / UNKNOWN (abstention when no Chorus anchor & weak evidence)
    for i, s in enumerate(seg_infos):
        # Compute explainable evidence
        nb_e = []
        nb_r = []
        nb_h = []
        if i > 0:
            nb_e.append(abs(s["rms_db"] - seg_infos[i - 1]["rms_db"]) / 8.0)
            nb_r.append(abs(s["density"] - seg_infos[i - 1]["density"]) * 2.5)
            nb_h.append(1.0 - _cosine_sim(s["chroma"], seg_infos[i - 1]["chroma"]))
        if i + 1 < n_segs:
            nb_e.append(abs(s["rms_db"] - seg_infos[i + 1]["rms_db"]) / 8.0)
            nb_r.append(abs(s["density"] - seg_infos[i + 1]["density"]) * 2.5)
            nb_h.append(1.0 - _cosine_sim(s["chroma"], seg_infos[i + 1]["chroma"]))

        e_con = min(1.0, max(nb_e) if nb_e else 0.0)
        r_con = min(1.0, max(nb_r) if nb_r else 0.0)
        h_con = min(1.0, max(nb_h) if nb_h else 0.0)
        nov_ev = min(1.0, float(s["novelty_at_start"]))
        rep_ev = min(1.0, float(s["repetition"]))
        s["evidence"] = {
            "novelty": nov_ev,
            "repetition": rep_ev,
            "energy_contrast": e_con,
            "role_contrast": r_con,
            "harmonic_contrast": h_con,
        }
        s["warnings"] = []

        if not s["label"]:
            if any_vocal_active and s["vocal_act"] < 0.20:
                s["label"] = "INSTRUMENTAL"
                s["label_confidence"] = max(0.55, min(0.92, 0.55 + 0.25 * max(r_con, h_con) + 0.20 * (1.0 - s["vocal_act"])))
                continue

            # VERSE confidence
            v_conf = 0.28 + 0.25 * (1.0 if has_chorus_anchor else 0.0) + 0.22 * rep_ev + 0.15 * max(e_con, h_con)
            if has_vocal_stem and s["vocal_act"] >= 0.45:
                v_conf += 0.12
            v_conf = max(0.15, min(0.95, v_conf))

            if cfg.abstain_low_confidence and not has_chorus_anchor and v_conf < cfg.min_label_confidence:
                s["label"] = "UNKNOWN"
                s["label_confidence"] = round(v_conf, 4)
                s["warnings"].append("Low semantic confidence (no clear Chorus anchor)")
            else:
                s["label"] = "VERSE"
                s["label_confidence"] = round(v_conf, 4)
        else:
            lbl = s["label"]
            if lbl in ("CHORUS", "FINAL CHORUS"):
                lc = 0.55 + 0.25 * rep_ev + 0.20 * max(e_con, r_con)
            elif lbl in ("INTRO", "OUTRO"):
                lc = 0.55 + 0.25 * max(e_con, r_con) + 0.20 * (1.0 - s["vocal_act"] if has_vocal_stem else nov_ev)
            elif lbl == "BRIDGE":
                lc = 0.52 + 0.28 * max(e_con, h_con) + 0.20 * nov_ev
            else:  # PRE, POST
                lc = 0.50 + 0.30 * max(e_con, r_con) + 0.20 * nov_ev
            s["label_confidence"] = max(0.35, min(0.98, lc))

    # 8. Merge consecutive identical semantic labels (never merge CHORUS + FINAL CHORUS, or UNKNOWN from diff clusters)
    merged: list[dict[str, Any]] = []
    for s in seg_infos:
        if (
            merged
            and merged[-1]["label"] == s["label"]
            and not (s["label"] == "UNKNOWN" and merged[-1]["cluster_id"] != s["cluster_id"])
        ):
            prev = merged[-1]
            l_a = max(1, prev["e"] - prev["s"])
            l_b = max(1, s["e"] - s["s"])
            tot_l = l_a + l_b
            prev["energy"] = (prev["energy"] * l_a + s["energy"] * l_b) / tot_l
            prev["density"] = (prev["density"] * l_a + s["density"] * l_b) / tot_l
            prev["label_confidence"] = (prev["label_confidence"] * l_a + s["label_confidence"] * l_b) / tot_l
            prev["e"] = s["e"]
            prev["eff_len"] += s["eff_len"]
        else:
            merged.append(dict(s))

    b_spans = feat.get("bar_spans") or []
    tmap: TempoMap = feat["tempo_map"]
    ct = feat.get("cont_times_sec") or []
    cn = feat.get("cont_novelty") or []
    snap_mode_req = (cfg.snap_mode or "auto").strip().lower()
    tol_sec = max(0.05, cfg.snap_tolerance_ms / 1000.0)

    def _bar_start_t(b_idx: int) -> float:
        if b_idx < len(b_spans):
            return float(b_spans[b_idx][0])
        if b_spans:
            return float(b_spans[-1][1]) + max(0, b_idx - len(b_spans)) * bar_sec
        return float(b_idx) * bar_sec

    def _bar_end_t(b_idx: int) -> float:
        if b_idx > 0 and b_idx - 1 < len(b_spans):
            return float(b_spans[b_idx - 1][1])
        return _bar_start_t(b_idx)

    # First compute nominal bar-boundary times, then refine internal boundaries with Pass A continuous novelty
    raw_bounds: list[float] = [_bar_start_t(merged[0]["s"])]
    for k in range(1, len(merged)):
        t_nom = _bar_start_t(merged[k]["s"])
        t_raw = t_nom
        if ct and cn and cfg.enable_adaptive_tempo_grid:
            search_w = max(0.45, 0.50 * bar_sec)
            cands = [(cn[ci], ct[ci]) for ci in range(len(ct)) if abs(ct[ci] - t_nom) <= search_w]
            if cands:
                best_nv, best_ct = max(cands, key=lambda x: x[0])
                at_nom = max((cn[ci] for ci in range(len(ct)) if abs(ct[ci] - t_nom) <= 0.25), default=0.0)
                # Only shift away from barline when continuous peak is clearly sharper (> +0.25) & > 0.25s off-bar
                if abs(best_ct - t_nom) > 0.25 and best_nv >= at_nom + 0.25:
                    t_raw = best_ct
        raw_bounds.append(max(raw_bounds[-1] + 0.10, t_raw))
    raw_bounds.append(max(raw_bounds[-1] + 0.10, _bar_end_t(merged[-1]["e"])))

    sections: list[SongSection] = []
    snapped_starts: list[float] = []
    snap_modes_used: list[str] = []
    snap_deltas_ms: list[float] = []
    beat_qns: list[float] = []
    beat_offsets_ms: list[float] = []

    for k in range(len(merged)):
        t_raw = raw_bounds[k]
        q_raw = time_to_beat_position(t_raw, tmap)
        t_bar_near = _bar_start_t(merged[k]["s"])
        q_near_beat = round(q_raw)
        t_beat_near = beat_position_to_time(q_near_beat, tmap)
        off_beat_ms = (t_raw - t_beat_near) * 1000.0

        t_snap = t_raw
        used_mode = "off"
        if snap_mode_req == "off":
            t_snap = t_raw
            used_mode = "off"
        elif snap_mode_req == "beat":
            if tmap.global_confidence >= 0.45 and abs(t_beat_near - t_raw) <= tol_sec:
                t_snap = t_beat_near
                used_mode = "beat"
        elif snap_mode_req == "bar":
            if tmap.global_confidence >= 0.45 and abs(t_bar_near - t_raw) <= tol_sec:
                t_snap = t_bar_near
                used_mode = "bar"
        else:  # "auto"
            if tmap.global_confidence >= 0.45 and abs(t_bar_near - t_raw) <= tol_sec:
                t_snap = t_bar_near
                used_mode = "bar"
            elif tmap.global_confidence >= 0.45 and abs(t_beat_near - t_raw) <= tol_sec * 0.65:
                t_snap = t_beat_near
                used_mode = "beat"

        if snapped_starts and t_snap <= snapped_starts[-1] + 0.05:
            t_snap = max(t_raw, snapped_starts[-1] + 0.05)
        snapped_starts.append(t_snap)
        snap_modes_used.append(used_mode)
        snap_deltas_ms.append((t_snap - t_raw) * 1000.0)
        beat_qns.append(time_to_beat_position(t_snap, tmap))
        beat_offsets_ms.append(off_beat_ms)

    end_t_final = max(snapped_starts[-1] + 0.05, raw_bounds[-1])
    end_q_final = time_to_beat_position(end_t_final, tmap)

    for k, s in enumerate(merged):
        ss = snapped_starts[k]
        es = snapped_starts[k + 1] if k + 1 < len(merged) else end_t_final
        r_ss = raw_bounds[k]
        r_es = raw_bounds[k + 1]
        q_s = beat_qns[k]
        q_e = beat_qns[k + 1] if k + 1 < len(merged) else end_q_final
        sb_map, _ = beat_position_to_bar_beat(q_s, tmap)
        eb_map, _ = beat_position_to_bar_beat(max(q_s + 0.5, q_e), tmap)
        sb = max(1, sb_map) if tmap.is_variable_tempo or tmap.downbeat_offset_sec >= 0.08 else (int(s["s"]) + 1)
        eb = max(sb + 1, eb_map) if tmap.is_variable_tempo or tmap.downbeat_offset_sec >= 0.08 else max(sb + 1, int(s["e"]) + 1)
        sections.append(
            SongSection(
                label=s["label"],
                start_bar=sb,
                end_bar=eb,
                start_sec=ss,
                end_sec=max(ss + 0.05, es),
                color_hex=section_color_for(s["label"]),
                energy=s["energy"],
                stem_density=s["density"],
                boundary_confidence=s["boundary_conf"],
                label_confidence=s["label_confidence"],
                evidence=s["evidence"],
                warnings=list(s["warnings"]),
                cluster_id=int(s["cluster_id"]),
                source="detected",
                boundary_offset_sec=float(s["boundary_offset_sec"]),
                raw_start_sec=r_ss,
                raw_end_sec=max(r_ss + 0.05, r_es),
                snap_mode=snap_modes_used[k],
                snap_delta_ms=snap_deltas_ms[k],
                start_beat_qn=q_s,
                end_beat_qn=q_e,
                offset_from_nearest_beat_ms=beat_offsets_ms[k],
                tempo_map_confidence=tmap.global_confidence,
            )
        )
    return sections


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def analyze_song_structure(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    *,
    arrangement_mode: Optional[str] = None,
    extra_warnings: Optional[list[str]] = None,
    config: Optional[StructureConfig] = None,
) -> StructureAnalysisResult:
    """
    Full 4-stage Song Structure analysis returning sections, confidence, evidence,
    warnings, and metadata.
    """
    cfg = config or StructureConfig()
    feat = extract_bar_features(wav_items, bpm, time_sig_num, time_sig_den, cfg=cfg)
    if feat is None:
        return StructureAnalysisResult(
            sections=[],
            arrangement_mode=arrangement_mode or "aligned_stems",
            canonical_sr=cfg.canonical_sr,
            warnings=list(extra_warnings or []),
        )

    all_warnings = list(extra_warnings or [])
    for w in feat["warnings"]:
        if w not in all_warnings:
            all_warnings.append(w)

    eff_mode = arrangement_mode
    if eff_mode is None:
        has_spans = any(isinstance(it, dict) and (it.get("clip_spans") or it.get("regions")) for it in wav_items)
        eff_mode = "timeline" if has_spans else "aligned_stems"

    if feat["eff_bars_total"] < cfg.min_active_bars_for_structure:
        warn_short = "Insufficient duration for reliable structure analysis"
        if warn_short not in all_warnings:
            all_warnings.append(warn_short)
        sb = feat["song_start_bar"]
        eb = max(sb + 1, feat["n_bars"])
        bar_sec = feat["bar_sec"]
        return StructureAnalysisResult(
            sections=[
                SongSection(
                    label="UNKNOWN",
                    start_bar=sb + 1,
                    end_bar=eb + 1,
                    start_sec=sb * bar_sec,
                    end_sec=eb * bar_sec,
                    color_hex=section_color_for("UNKNOWN"),
                    energy=0.5,
                    stem_density=0.5,
                    boundary_confidence=0.25,
                    label_confidence=0.10,
                    evidence={"novelty": 0.0, "repetition": 0.0, "energy_contrast": 0.0, "role_contrast": 0.0, "harmonic_contrast": 0.0},
                    warnings=[warn_short],
                    cluster_id=0,
                    source="detected",
                    boundary_offset_sec=0.0,
                )
            ],
            arrangement_mode=eff_mode,
            canonical_sr=cfg.canonical_sr,
            warnings=all_warnings,
            estimated_phrase_bars=8,
            raw_bars=feat["raw_bars"],
            active_start_bar=feat["song_start_bar"],
            active_end_bar=feat["n_bars"],
            boundary_scores=[],
            cluster_assignments=[0],
        )

    b_out = detect_boundaries(feat, cfg)
    for w in feat["warnings"]:
        if w not in all_warnings:
            all_warnings.append(w)
    seg_infos = b_out["seg_infos"]
    clusters, seg_cluster = group_sections(seg_infos, cfg)
    sections = label_sections(seg_infos, clusters, seg_cluster, feat, cfg)

    tmap_summary = feat["tempo_map"].to_summary_dict() if feat.get("tempo_map") else {}
    return StructureAnalysisResult(
        sections=sections,
        arrangement_mode=eff_mode,
        canonical_sr=cfg.canonical_sr,
        warnings=all_warnings,
        estimated_phrase_bars=b_out["estimated_phrase_bars"],
        raw_bars=feat["raw_bars"],
        active_start_bar=feat["song_start_bar"],
        active_end_bar=feat["n_bars"],
        boundary_scores=[round(float(s.boundary_confidence), 4) for s in sections],
        cluster_assignments=[int(s.cluster_id) for s in sections],
        tempo_map_summary=tmap_summary,
    )


def detect_song_structure(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> list[SongSection]:
    """
    Backward-compatible entry point returning list[SongSection].
    """
    return analyze_song_structure(wav_items, bpm, time_sig_num, time_sig_den).sections
