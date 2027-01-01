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

import contextvars
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from engine.core.classifier import classify_track
from engine.dsp.beat_grid import (
    TempoMap,
    bar_beat_to_beat_position,
    beat_position_to_bar_beat,
    beat_position_to_time,
    build_constant_tempo_map,
    estimate_background_tempo_map,
    get_bar_time_spans,
    tempo_map_hash,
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

_REF_STEM_RE = re.compile(r"(instrumental|ref(erence)?|full.?mix|master|demo|karaoke|beat.?mix)", re.I)
_FX_RETURN_STEM_RE = re.compile(r"(reverb|verb|valhalla|mannym|delay|echo|room|send)", re.I)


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
    enable_multitrack_stem_filter: bool = True
    snap_mode: str = "auto"  # "auto" | "off" | "beat" | "bar"
    snap_tolerance_ms: float = 550.0
    cont_window_sec: float = 1.0
    cont_hop_sec: float = 0.25
    # Controlled Hybrid ML integration (default "off" until Section 11 gates pass)
    ml_mode: str = "off"  # "off" | "shadow" | "hybrid"
    ml_model_dir: Optional[str] = None
    allow_research_models: bool = False
    ml_require_calibration: bool = False
    ml_timeout_sec: float = 30.0
    ml_fusion_profile_override: Optional[str] = None  # "single_mix" | "multistem" | "conservative"
    ml_pairwise_blend_weight: float = 0.20
    ml_semantic_lambda: float = 0.0  # Diagnostic only; keep 0.0 unless per-class gain proven
    ml_use_pairwise_adjacent: bool = True
    ml_dp_penalty_override: Optional[float] = None
    ml_nov_bonus_override: Optional[float] = None
    ml_precomputed_outcome: Any = None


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
    # Separated Section 9.2 confidence & ML diagnostic fields
    boundary_score: Optional[float] = None
    boundary_probability: Optional[float] = None
    label_score: Optional[float] = None
    label_source: str = "a0_dsp"
    ml_boundary_score: Optional[float] = None
    ml_boundary_probability: Optional[float] = None
    ml_pair_relation: Optional[str] = None
    ml_pair_probs: Optional[dict[str, float]] = None
    ml_pair_disagreement: bool = False
    ml_suggested_label: Optional[str] = None
    ml_suggested_score: Optional[float] = None
    chunk_seam_nearby: bool = False
    phrase_prior_note: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        r_start = self.start_sec if self.raw_start_sec is None else self.raw_start_sec
        r_end = self.end_sec if self.raw_end_sec is None else self.raw_end_sec
        b_score = self.boundary_confidence if self.boundary_score is None else self.boundary_score
        l_score = self.label_confidence if self.label_score is None else self.label_score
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
            "boundary_score": round(float(b_score), 4),
            "boundary_probability": None if self.boundary_probability is None else round(float(self.boundary_probability), 4),
            "label_score": round(float(l_score), 4),
            "label_source": str(self.label_source or "a0_dsp"),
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
            "ml_boundary_score": None if self.ml_boundary_score is None else round(float(self.ml_boundary_score), 4),
            "ml_boundary_probability": None if self.ml_boundary_probability is None else round(float(self.ml_boundary_probability), 4),
            "ml_pair_relation": self.ml_pair_relation,
            "ml_pair_probs": None if self.ml_pair_probs is None else {k: round(float(v), 4) for k, v in self.ml_pair_probs.items()},
            "ml_pair_disagreement": bool(self.ml_pair_disagreement),
            "ml_suggested_label": self.ml_suggested_label,
            "ml_suggested_score": None if self.ml_suggested_score is None else round(float(self.ml_suggested_score), 4),
            "chunk_seam_nearby": bool(self.chunk_seam_nearby),
            "phrase_prior_note": self.phrase_prior_note,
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
    # Section 12.4 optional IPC additions (backward-compatible)
    analysis_engine: str = "dsp"
    ml_requested: bool = False
    ml_status: str = "disabled"  # "disabled" | "used" | "fallback" | "shadow"
    ml_model_version: Optional[str] = None
    ml_model_sha256: Optional[str] = None
    ml_license_tier: Optional[str] = None
    fusion_profile: Optional[str] = None
    calibration_version: Optional[str] = None
    fallback_reason: Optional[str] = None
    tempo_map_hash: str = ""
    tempo_map: Optional[TempoMap] = None
    ml_diagnostics: dict[str, Any] = field(default_factory=dict)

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
            "analysis_engine": self.analysis_engine,
            "ml_requested": bool(self.ml_requested),
            "ml_status": self.ml_status,
            "ml_model_version": self.ml_model_version,
            "ml_model_sha256": self.ml_model_sha256,
            "ml_license_tier": self.ml_license_tier,
            "fusion_profile": self.fusion_profile,
            "calibration_version": self.calibration_version,
            "fallback_reason": self.fallback_reason,
            "tempo_map_hash": self.tempo_map_hash,
            "tempo_map": self.tempo_map.to_compact_dict() if self.tempo_map is not None else None,
            "ml_diagnostics": dict(self.ml_diagnostics),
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


def _robust_zscore(vals: list[float], s0: int, s1: int, lo: float = -2.5, hi: float = 3.5) -> list[float]:
    """Track-wise median/IQR robust standardization with outlier clipping (Section 4.1)."""
    sub = sorted(vals[s0:s1])
    if len(sub) < 4:
        return [0.0] * len(vals)
    n = len(sub)
    med = sub[n // 2] if n % 2 == 1 else 0.5 * (sub[n // 2 - 1] + sub[n // 2])
    q25 = sub[int(0.25 * (n - 1))]
    q75 = sub[int(0.75 * (n - 1))]
    iqr_sd = (q75 - q25) / 1.349
    if iqr_sd < 1e-3:
        # Fallback to sample std if median/IQR is flat (e.g. sparse binary/peaky curves)
        mu = sum(sub) / float(n)
        sd = math.sqrt(sum((x - mu) ** 2 for x in sub) / float(n))
        if sd < 1e-4:
            return [0.0] * len(vals)
        return [max(lo, min(hi, (x - mu) / sd)) for x in vals]
    return [max(lo, min(hi, (x - med) / iqr_sd)) for x in vals]


def _local_bar_dur_sec(b_idx: int, bar_spans: list[tuple[float, float]], fallback_bar_sec: float) -> float:
    if bar_spans:
        i = max(0, min(len(bar_spans) - 1, b_idx))
        d = float(bar_spans[i][1] - bar_spans[i][0])
        if d > 0.05:
            return d
    return max(0.05, float(fallback_bar_sec))


def _tmap_bar_start_t(b_idx: int, bar_spans: list[tuple[float, float]], tmap: Optional[TempoMap], fallback_bar_sec: float) -> float:
    if 0 <= b_idx < len(bar_spans):
        return float(bar_spans[b_idx][0])
    if tmap is not None:
        return float(beat_position_to_time(bar_beat_to_beat_position(max(1, b_idx + 1), 1.0, tmap), tmap))
    if bar_spans:
        return float(bar_spans[-1][1]) + max(0, b_idx - len(bar_spans)) * fallback_bar_sec
    return float(b_idx) * fallback_bar_sec


def _tmap_bar_end_t(b_idx: int, bar_spans: list[tuple[float, float]], tmap: Optional[TempoMap], fallback_bar_sec: float) -> float:
    if 0 < b_idx <= len(bar_spans):
        return float(bar_spans[b_idx - 1][1])
    return _tmap_bar_start_t(b_idx, bar_spans, tmap, fallback_bar_sec)


_DEFAULT_FUSION_PROFILES: dict[str, dict[str, float]] = {
    "single_mix": {
        "w_ml": 0.30, "w_pair": 0.15, "w_cont": 0.20, "w_bar": 0.10,
        "w_role": 0.00, "w_chroma": 0.10, "w_phrase": 0.15,
    },
    "multistem": {
        "w_ml": 0.15, "w_pair": 0.10, "w_cont": 0.10, "w_bar": 0.10,
        "w_role": 0.35, "w_chroma": 0.00, "w_phrase": 0.20,
    },
    "conservative": {
        "w_ml": 0.20, "w_pair": 0.10, "w_cont": 0.15, "w_bar": 0.15,
        "w_role": 0.10, "w_chroma": 0.10, "w_phrase": 0.20,
    },
}


def _select_fusion_profile(feat: dict[str, Any], cfg: StructureConfig, thresholds: Optional[dict[str, Any]] = None) -> tuple[str, dict[str, float]]:
    tmap: Optional[TempoMap] = feat.get("tempo_map")
    is_single_mix = bool(feat.get("is_single_mix", True))
    present_roles = feat.get("present_roles") or []
    if cfg.ml_fusion_profile_override in _DEFAULT_FUSION_PROFILES:
        prof_name = cfg.ml_fusion_profile_override
    elif tmap is not None and tmap.global_confidence < 0.45:
        prof_name = "conservative"
    elif is_single_mix:
        prof_name = "single_mix"
    elif len(present_roles) >= 2:
        prof_name = "multistem"
    else:
        prof_name = "conservative"

    weights = dict(_DEFAULT_FUSION_PROFILES[prof_name])
    if isinstance(thresholds, dict):
        prof_ov = ((thresholds.get("fusion_profiles") or {}).get(prof_name) or {}).get("weights")
        if isinstance(prof_ov, dict):
            for k in weights:
                if k in prof_ov:
                    weights[k] = float(prof_ov[k])
    if not cfg.ml_use_pairwise_adjacent:
        weights["w_pair"] = 0.0
    # Re-normalize non-zero weights if pairwise was ablated off
    w_sum = sum(max(0.0, v) for v in weights.values())
    if w_sum > 1e-6:
        weights = {k: max(0.0, v) / w_sum for k, v in weights.items()}
    return prof_name, weights


def _musical_time_nms_qn(
    candidates: list[tuple[float, float, int]],
    min_gap_qn: float = 4.0,
    short_exception_score: float = 2.0,
) -> list[tuple[float, float, int]]:
    """
    Tempo-invariant Non-Maximum Suppression in quarter-note beats (Section 4.4).
    Input elements: (beat_qn, score, payload_index).
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x[1], reverse=True)
    kept: list[tuple[float, float, int]] = []
    for q_pos, score, idx in ordered:
        gap_req = min(min_gap_qn, 2.0) if score >= short_exception_score else min_gap_qn
        if all(abs(q_pos - kq) >= gap_req for kq, _, _ in kept):
            kept.append((q_pos, score, idx))
    kept.sort(key=lambda x: x[0])
    return kept


def _bar_range_to_beat_range(s_bar: int, e_bar: int, bar_spans: list[tuple[float, float]], tmap: Optional[TempoMap], beat_times: Any) -> tuple[int, int]:
    """Map bar index range [s_bar, e_bar) to beat anchor index range [i0, i1)."""
    import bisect as _bisect

    t0 = _tmap_bar_start_t(s_bar, bar_spans, tmap, 2.0)
    t1 = _tmap_bar_end_t(e_bar, bar_spans, tmap, 2.0)
    n_b = len(beat_times)
    if n_b == 0:
        return 0, 0
    bt_list = beat_times if isinstance(beat_times, list) else beat_times.tolist()
    i0 = max(0, min(n_b - 1, _bisect.bisect_left(bt_list, t0 - 0.05)))
    i1 = max(i0 + 1, min(n_b, _bisect.bisect_right(bt_list, t1 + 0.05)))
    return i0, i1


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


def _pearson_corr_py(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 8:
        return 0.0
    ma = sum(a[:n]) / float(n)
    mb = sum(b[:n]) / float(n)
    cov = 0.0
    va = 0.0
    vb = 0.0
    for i in range(n):
        da = a[i] - ma
        db = b[i] - mb
        cov += da * db
        va += da * da
        vb += db * db
    if va <= 1e-16 or vb <= 1e-16:
        return 0.0
    return cov / math.sqrt(va * vb)


def _filter_multitrack_noise_stems(
    normalized_items: list[dict[str, Any]],
    canonical_sr: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """
    Exclude reference/full-mix and FX reverb/delay return tracks from multitrack
    structure analysis when safe (>= 2 stems remain). Uses pure Python (stdlib only).
    """
    n_orig = len(normalized_items)
    work_items = normalized_items

    # Stage 1: Name-based pre-filter before audio decode (zero extra disk I/O)
    if n_orig >= 5:
        stage1_kept = [
            it
            for it in normalized_items
            if not (
                _REF_STEM_RE.search(str(it.get("name") or ""))
                or _FX_RETURN_STEM_RE.search(str(it.get("name") or ""))
            )
        ]
        if len(stage1_kept) >= 2:
            work_items = stage1_kept

    session = read_stems_canonical_session(work_items, canonical_sr=canonical_sr)
    if session["n_stems"] == 0 or session["total_samples"] <= 0:
        return work_items, session, []

    # Stage 2: Envelope-correlation filter for unnamed full-mix reference tracks
    n_work = len(work_items)
    envs = session.get("stem_env_100ms") or []
    if n_work >= 6 and len(envs) == n_work:
        n_hops = min((len(e) for e in envs), default=0)
        if n_hops >= 8:
            mix_env_db = [
                10.0 * math.log10(
                    max(1e-10, sum(10.0 ** (max(-95.0, envs[s][h]) / 10.0) for s in range(n_work)))
                )
                for h in range(n_hops)
            ]
            stage2_kept: list[dict[str, Any]] = []
            for idx, it in enumerate(work_items):
                bs = str(it.get("bus") or "")
                if bs in ("OTHER", "FX BUS", ""):
                    act_frac = sum(1 for d in envs[idx][:n_hops] if d > -55.0) / float(n_hops)
                    if act_frac > 0.85 and _pearson_corr_py(envs[idx], mix_env_db) > 0.88:
                        continue
                stage2_kept.append(it)
            if 2 <= len(stage2_kept) < n_work:
                work_items = stage2_kept
                session = read_stems_canonical_session(work_items, canonical_sr=canonical_sr)

    filter_warnings: list[str] = []
    n_dropped = n_orig - len(work_items)
    if n_dropped > 0:
        filter_warnings.append(
            f"Excluded {n_dropped} reference/FX return track(s) from structure analysis."
        )
    return work_items, session, filter_warnings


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

    if cfg.enable_multitrack_stem_filter:
        filtered_items, session, filter_warnings = _filter_multitrack_noise_stems(
            normalized_items, canonical_sr=cfg.canonical_sr
        )
        normalized_items = filtered_items
    else:
        session = read_stems_canonical_session(normalized_items, canonical_sr=cfg.canonical_sr)
        filter_warnings = []
    if session["n_stems"] == 0 or session["total_samples"] <= 0:
        return None

    eff_sr_ref = float(cfg.canonical_sr)
    warnings = list(session["warnings"])
    for fw in filter_warnings:
        if fw not in warnings:
            warnings.append(fw)
    dur_sec = float(session["total_duration_sec"])

    # Pass A: Background adaptive beat/downbeat/tempo-map + continuous-time novelty
    ml_mix_22k = None
    ml_metrical_feats = None
    tempo_map: Optional[TempoMap] = None
    if cfg.enable_adaptive_tempo_grid:
        if (cfg.ml_mode or "off").strip().lower() in ("hybrid", "shadow"):
            try:
                from engine.dsp.beat_this_onnx import (
                    beat_this_to_tempo_map,
                    resolve_default_beat_this_model,
                    run_beat_this_onnx,
                )
                from engine.dsp.ml_structure import assemble_timeline_22k

                bt_path = resolve_default_beat_this_model()
                if bt_path:
                    mix_22k, sr_22k, dec_warns = assemble_timeline_22k(normalized_items, target_sr=22050)
                    for w in dec_warns:
                        if w not in warnings:
                            warnings.append(w)
                    if mix_22k.size >= sr_22k * 2:
                        bt_out = run_beat_this_onnx(mix_22k, bt_path)
                        if len(bt_out.get("beat_times_sec", [])) >= 4:
                            tempo_map = beat_this_to_tempo_map(
                                bt_out, duration_sec=dur_sec, ts_num=time_sig_num, ts_den=time_sig_den
                            )
                            ml_mix_22k = mix_22k
                            ml_metrical_feats = bt_out.get("metrical_feats")
            except Exception as exc:
                warnings.append(f"Beat This! downbeat tracker unavailable ({type(exc).__name__}); using A0 tempo map.")
                tempo_map = None

        if tempo_map is None:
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
        "normalized_items": normalized_items,
        "ml_mix_22k": ml_mix_22k,
        "ml_metrical_feats": ml_metrical_feats,
    }


# ---------------------------------------------------------------------------
# Stage 2: SSM, Novelty, Hybrid Fusion, Adaptive Phrase DP, Homogeneous Merge
# ---------------------------------------------------------------------------


def detect_boundaries(feat: dict[str, Any], cfg: StructureConfig, ml_out: Any = None) -> dict[str, Any]:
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
    stream_bar_cb = [0.0] * (n_bars + 1)
    stream_cont = [0.0] * (n_bars + 1)
    stream_role = [0.0] * (n_bars + 1)
    stream_chroma = [0.0] * (n_bars + 1)
    stream_phrase = [0.0] * (n_bars + 1)
    tmap_ref: Optional[TempoMap] = feat.get("tempo_map")
    b_spans = feat.get("bar_spans") or []
    ct = feat.get("cont_times_sec") or []
    cn = feat.get("cont_novelty") or []

    for b in range(song_start_bar + 1, n_bars):
        cb_s = _cb_novelty(b, w_ch_short)
        cb_l = _cb_novelty(b, w_ch_long)
        cb = 0.55 * cb_s + 0.45 * cb_l
        stream_bar_cb[b] = cb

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
        stream_role[b] = stem_chg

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
        stream_chroma[b] = c_jump

        if is_single_mix:
            nov_val = 1.9 * cb + 1.5 * spec_chg + 0.65 * edge_dist + 0.35 * db_impact + 0.55 * c_jump
        else:
            nov_val = 1.6 * cb + 1.45 * stem_chg + 0.85 * spec_chg + 0.45 * edge_dist + 0.25 * db_impact + 0.45 * c_jump

        # Pass A continuous-time novelty reinforcement around bar boundary (local bar duration!)
        c_pk = 0.0
        if ct and cn and b < len(b_spans):
            t_b = b_spans[b][0]
            half_w = max(0.35, 0.40 * _local_bar_dur_sec(b, b_spans, feat["bar_sec"]))
            c_pk = max((cn[k] for k, t in enumerate(ct) if abs(t - t_b) <= half_w), default=0.0)
            nov_val += 0.35 * c_pk
        stream_cont[b] = c_pk

        # Soft phrase prior (distance to multiples of estimated phrase length)
        rel_eff = (b - song_start_bar) * eff_scale
        ph_mod = rel_eff % max(2, est_phrase)
        ph_dist = min(ph_mod, max(2, est_phrase) - ph_mod)
        stream_phrase[b] = max(0.0, 1.0 - (ph_dist / max(1.0, est_phrase * 0.5)))

        raw_nov[b] = nov_val

    max_nov = max(raw_nov) if raw_nov else 1.0
    nov_scale = max(max_nov, 1.35)
    novelty = [min(1.0, v / nov_scale) for v in raw_nov]

    # Optional Hybrid A0 + A3 7-stream evidence fusion (Section 4)
    fusion_active = bool(cfg.ml_mode == "hybrid" and ml_out is not None and getattr(ml_out, "used", False))
    fusion_profile_name: Optional[str] = None
    fused_score_bar = [0.0] * (n_bars + 1)
    ml_bar_logit: list[Optional[float]] = [None] * (n_bars + 1)
    ml_bar_prob: list[Optional[float]] = [None] * (n_bars + 1)
    ml_bar_pair_info: list[Optional[dict[str, Any]]] = [None] * (n_bars + 1)
    ml_bar_peak_time: list[Optional[float]] = [None] * (n_bars + 1)
    ml_bar_seam_flag: list[bool] = [False] * (n_bars + 1)
    z_cont_s: list[float] = [0.0] * (n_bars + 1)
    z_role_s: list[float] = [0.0] * (n_bars + 1)
    z_chroma_s: list[float] = [0.0] * (n_bars + 1)
    z_ml_s: list[float] = [0.0] * (n_bars + 1)
    z_pair_s: list[float] = [0.0] * (n_bars + 1)
    dp_score = novelty
    thresholds_cfg = getattr(ml_out, "thresholds", None) if ml_out is not None else None
    nov_bonus = 1.65
    seg_penalty = 0.85 if eff_bars_total > 24 else 0.45

    if fusion_active:
        fusion_profile_name, f_weights = _select_fusion_profile(feat, cfg, thresholds=thresholds_cfg)
        prof_cfg = ((thresholds_cfg or {}).get("fusion_profiles") or {}).get(fusion_profile_name) or {}

        # Extract ML beat-midpoint raw scores & adjacent pairwise boundary evidence
        b_logits_arr = ml_out.boundary_logits
        b_probs_arr = ml_out.boundary_probs
        b_times_arr = ml_out.boundary_times_sec
        b_qns_arr = ml_out.boundary_qns
        adj_pair_arr = ml_out.adj_pair_probs
        same_seg_id = int(ml_out.same_segment_id)
        same_sec_id = int(ml_out.same_section_id)
        diff_sec_id = int(ml_out.diff_section_id)

        ml_scores_raw = [
            float(b_probs_arr[i]) if b_probs_arr is not None else float(b_logits_arr[i])
            for i in range(len(b_logits_arr))
        ]
        # Union candidate peak extraction with musical-time NMS in QN (Section 4.4)
        ml_peak_cands: list[tuple[float, float, int]] = []
        for i in range(len(ml_scores_raw)):
            is_loc = (
                (i == 0 and len(ml_scores_raw) > 1 and ml_scores_raw[i] >= ml_scores_raw[i + 1])
                or (i == len(ml_scores_raw) - 1 and len(ml_scores_raw) > 1 and ml_scores_raw[i] > ml_scores_raw[i - 1])
                or (0 < i < len(ml_scores_raw) - 1 and ml_scores_raw[i] >= ml_scores_raw[i - 1] and ml_scores_raw[i] >= ml_scores_raw[i + 1])
            )
            if is_loc:
                ml_peak_cands.append((float(b_qns_arr[i]), ml_scores_raw[i], i))
        nms_gap_qn = float(prof_cfg.get("min_nms_qn", 4.0))
        ml_nms_peaks = _musical_time_nms_qn(ml_peak_cands, min_gap_qn=nms_gap_qn)
        ml_nms_idx_set = {idx for _, _, idx in ml_nms_peaks}

        stream_ml_b = [0.0] * (n_bars + 1)
        stream_ml_pair = [0.0] * (n_bars + 1)
        for b in range(song_start_bar + 1, n_bars):
            t_b = _tmap_bar_start_t(b, b_spans, tmap_ref, feat["bar_sec"])
            half_w = max(0.30, 0.50 * _local_bar_dur_sec(b, b_spans, feat["bar_sec"]))
            # Consider all ML beat-midpoints inside [t_b - half_w, t_b + half_w], prioritizing NMS peaks
            best_i = -1
            best_sc = -1e9
            best_nms_i = -1
            best_nms_sc = -1e9
            for i in range(len(b_times_arr)):
                ti = float(b_times_arr[i])
                if abs(ti - t_b) <= half_w:
                    sc_i = ml_scores_raw[i]
                    if sc_i > best_sc:
                        best_sc = sc_i
                        best_i = i
                    if i in ml_nms_idx_set and sc_i > best_nms_sc:
                        best_nms_sc = sc_i
                        best_nms_i = i
            chosen_i = best_nms_i if best_nms_i >= 0 else best_i
            if chosen_i >= 0:
                stream_ml_b[b] = ml_scores_raw[chosen_i]
                p_adj = adj_pair_arr[chosen_i]
                p_seg = float(p_adj[same_seg_id])
                p_sec = float(p_adj[same_sec_id])
                p_dif = float(p_adj[diff_sec_id])
                stream_ml_pair[b] = max(0.0, min(1.0, 1.0 - p_seg))
                ml_bar_logit[b] = float(b_logits_arr[chosen_i])
                ml_bar_prob[b] = float(b_probs_arr[chosen_i]) if b_probs_arr is not None else None
                ml_bar_peak_time[b] = float(b_times_arr[chosen_i])
                ml_bar_seam_flag[b] = any(abs(chosen_i - sb) <= 4 for sb in (ml_out.seam_beats or []))
                dom_rel = (
                    "same-segment" if (p_seg >= p_sec and p_seg >= p_dif)
                    else ("same-section" if p_sec >= p_dif else "different-section")
                )
                ml_bar_pair_info[b] = {
                    "relation": dom_rel,
                    "probs": {
                        "same_segment": p_seg,
                        "same_section": p_sec,
                        "different_section": p_dif,
                    },
                    "p_boundary": max(0.0, min(1.0, 1.0 - p_seg)),
                }

        s0_z, s1_z = song_start_bar + 1, n_bars
        z_ml_s = _robust_zscore(stream_ml_b, s0_z, s1_z)
        z_pair_s = _robust_zscore(stream_ml_pair, s0_z, s1_z)
        z_cont_s = _robust_zscore(stream_cont, s0_z, s1_z)
        z_bar_s = _robust_zscore(stream_bar_cb, s0_z, s1_z)
        z_role_s = _robust_zscore(stream_role, s0_z, s1_z)
        z_chroma_s = _robust_zscore(stream_chroma, s0_z, s1_z)
        z_phrase_s = _robust_zscore(stream_phrase, s0_z, s1_z)

        fused_norm = [0.0] * (n_bars + 1)
        for b in range(s0_z, s1_z):
            sb_val = (
                f_weights["w_ml"] * z_ml_s[b]
                + f_weights["w_pair"] * z_pair_s[b]
                + f_weights["w_cont"] * z_cont_s[b]
                + f_weights["w_bar"] * z_bar_s[b]
                + f_weights["w_role"] * z_role_s[b]
                + f_weights["w_chroma"] * z_chroma_s[b]
                + f_weights["w_phrase"] * z_phrase_s[b]
            )
            fused_score_bar[b] = sb_val
            # Map standardized fused score smoothly to [0, 1] for DP bonus;
            # uncorroborated single-stream spike cannot exceed ~0.55 on its own!
            raw_dp_s = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, sb_val * 1.15 - 0.35))))
            # Preserve strong DSP peak even if ML is quiet (Section 15.2)
            dsp_floor = 0.72 * novelty[b] if novelty[b] >= 0.70 else 0.0
            fused_norm[b] = max(dsp_floor, min(1.0, raw_dp_s))

        # Keep A0 fallback segmentation when fused candidate scores are uniformly flat
        if max(fused_norm[s0_z:s1_z], default=0.0) >= 0.25:
            dp_score = fused_norm
        else:
            feat["warnings"].append("Fused ML+DSP boundary scores low; using A0 novelty for DP.")
            dp_score = novelty

        # Apply validation-derived DP operating points if available
        if cfg.ml_dp_penalty_override is not None:
            seg_penalty = float(cfg.ml_dp_penalty_override)
        elif "dp_penalty" in prof_cfg:
            seg_penalty = float(prof_cfg["dp_penalty"])
        if cfg.ml_nov_bonus_override is not None:
            nov_bonus = float(cfg.ml_nov_bonus_override)
        elif "dp_nov_bonus" in prof_cfg:
            nov_bonus = float(prof_cfg["dp_nov_bonus"])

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
            b_ev = max(dp_score[b_end] if b_end < n_bars else 0.0, dp_score[b_start] if b_start > song_start_bar else 0.0)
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

    for j in range(song_start_bar + min_daw, n_bars + 1):
        i_min = max(song_start_bar, j - max_daw)
        i_max = j - min_daw
        for i in range(i_min, i_max + 1):
            if dp[i] >= inf * 0.5:
                continue
            len_eff = (j - i) * eff_scale
            b_bonus = (dp_score[i] if i > song_start_bar else 0.0) + (dp_score[j] if j < n_bars else 0.0)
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
            return 0.85 if not fusion_active else 0.70
        nov = novelty[b]
        ed = edge_drops[b]
        left_n = novelty[b - 1] if b - 1 > song_start_bar else nov * 0.5
        right_n = novelty[b + 1] if b + 1 < n_bars else nov * 0.5
        prom = max(0.0, nov - 0.5 * (left_n + right_n))
        a0_conf = max(0.15, min(0.99, 0.55 * nov + 0.25 * ed + 0.20 * min(1.0, prom * 2.5)))
        if not fusion_active:
            return a0_conf
        # Separate calibrated probability from evidence-agreement confidence (Section 9.2)
        p_cal = ml_bar_prob[b]
        if p_cal is None:
            # Uncalibrated ML cannot elevate confidence to High (>0.65)
            return max(0.15, min(0.65, a0_conf * 0.85))
        agree = max(0.0, 1.0 - min(1.0, abs(nov - p_cal)))
        tier_conf = 0.45 * p_cal + 0.35 * a0_conf + 0.20 * agree
        if fusion_profile_name == "conservative":
            tier_conf -= 0.10
        return max(0.15, min(0.95, tier_conf))

    def _subbar_offset_at(b: int) -> float:
        if b <= song_start_bar or b >= n_bars:
            return 0.0
        int_jump = abs(bar_energy_db[b] - bar_energy_db[b - 1])
        mid_jump_prev = abs(bar_half2[b - 1] - bar_half1[b - 1])
        mid_jump_curr = abs(bar_half2[b] - bar_half1[b])
        if mid_jump_prev > max(4.0, int_jump * 1.45):
            return -0.5 * _local_bar_dur_sec(b - 1, b_spans, bar_sec)
        if mid_jump_curr > max(4.0, int_jump * 1.45):
            return 0.5 * _local_bar_dur_sec(b, b_spans, bar_sec)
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
            "boundary_score": float(fused_score_bar[s_bar]) if fusion_active else float(_boundary_conf_at(s_bar)),
            "boundary_probability": ml_bar_prob[s_bar] if fusion_active else None,
            "ml_boundary_score": ml_bar_logit[s_bar] if fusion_active else None,
            "ml_boundary_probability": ml_bar_prob[s_bar] if fusion_active else None,
            "ml_pair_info": ml_bar_pair_info[s_bar] if fusion_active else None,
            "ml_peak_time_sec": ml_bar_peak_time[s_bar] if fusion_active else None,
            "chunk_seam_nearby": bool(ml_bar_seam_flag[s_bar]) if fusion_active else False,
            "novelty_at_start": novelty[s_bar] if s_bar > song_start_bar else 0.75,
            "phrase_prior_note": (
                f"Near {est_phrase}-bar phrase boundary"
                if ((s_bar - song_start_bar) * eff_scale) % max(2, est_phrase) == 0
                else (
                    "Short-section novelty exception"
                    if ln * eff_scale <= 2
                    else f"Off {est_phrase}-bar phrase grid"
                )
            ),
            "boundary_offset_sec": _subbar_offset_at(s_bar),
            "label": "",
            "cluster_id": -1,
            "repetition": 0.0,
        }

    def _should_merge_adjacent(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, float]:
        # Hybrid merge veto: preserve boundary corroborated by ML fused score AND >=1 physical cue
        if fusion_active:
            b_idx = int(b["s"])
            phys_ok = (z_cont_s[b_idx] >= 0.8 or z_chroma_s[b_idx] >= 0.8 or z_role_s[b_idx] >= 0.8)
            if fused_score_bar[b_idx] >= 1.25 and phys_ok:
                return False, 1e9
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

    use_downbeat_a3_dp = (
        fusion_active
        and ml_out is not None
        and getattr(ml_out, "used_metrical_input", False)
        and getattr(ml_out, "boundary_alignment", "") == "onbeat_entering"
        and getattr(ml_out, "beat_times_sec", None) is not None
        and getattr(ml_out, "boundary_probs", None) is not None
        and ml_out.build_same_segment_matrix() is not None
    )

    if use_downbeat_a3_dp:
        import bisect as _bisect
        import numpy as _np
        from engine.dsp.feedback_tracker import get_trust_weights

        bt_arr = _np.asarray(ml_out.beat_times_sec, dtype=_np.float64)
        b_probs_arr = _np.asarray(ml_out.boundary_probs, dtype=_np.float64)
        b_logits_arr = _np.asarray(ml_out.boundary_logits, dtype=_np.float64)
        is_db_arr = (
            _np.asarray(ml_out.beat_is_downbeat, dtype=bool)
            if getattr(ml_out, "beat_is_downbeat", None) is not None
            else _np.zeros(len(bt_arr), dtype=bool)
        )
        same_seg_mat = ml_out.build_same_segment_matrix()
        n_b = len(bt_arr)
        dur_tot = float(tmap_ref.duration_sec) if tmap_ref is not None else float(bt_arr[-1] + 0.5)

        db_idx = _np.nonzero(is_db_arr)[0]
        if len(db_idx) >= 4:
            med_bpb = int(round(float(_np.median(_np.diff(db_idx)))))
            med_bpb = max(2, min(12, med_bpb))
        elif tmap_ref is not None and tmap_ref.meter_events:
            med_bpb = max(2, min(12, int(tmap_ref.meter_events[0].numerator)))
        else:
            med_bpb = max(2, min(12, int(feat.get("time_sig_num") or 4)))

        cands_set = {0, n_b}
        for idx_d in db_idx:
            if 0 < int(idx_d) < n_b:
                cands_set.add(int(idx_d))
        for i_p in range(1, n_b):
            if float(b_probs_arr[i_p - 1]) >= 0.70:
                cands_set.add(i_p)
        cands = sorted(cands_set)

        dp_cfg = (thresholds_cfg or {}).get("v050_downbeat_dp") or {}
        dp_pen = float(dp_cfg.get("penalty", 4.5))
        dp_bw = float(dp_cfg.get("b_weight", 5.5))
        stem_bonus_max = float(dp_cfg.get("stem_role_bonus_max", 1.2))
        ctx_name = "single_mix" if is_single_mix else "multitrack"
        _tau_ml, tau_dsp_cut = get_trust_weights(ctx_name)
        eff_stem_scale = 0.0 if is_single_mix else stem_bonus_max * min(1.5, tau_dsp_cut / 0.5)

        b_starts = [bs[0] for bs in b_spans]
        max_sr = max(stream_role[song_start_bar:n_bars], default=0.0) if n_bars > song_start_bar else 0.0
        cand_stem_bonus = [0.0] * len(cands)
        if eff_stem_scale > 0.0 and max_sr > 1e-6 and b_starts:
            for ci, idx_c in enumerate(cands):
                if 0 < idx_c < n_b:
                    t_c = float(bt_arr[idx_c])
                    bi = max(song_start_bar, min(n_bars - 1, _bisect.bisect_left(b_starts, t_c)))
                    if bi > song_start_bar and abs(b_starts[bi - 1] - t_c) < abs(b_starts[bi] - t_c):
                        bi = bi - 1
                    cand_stem_bonus[ci] = eff_stem_scale * min(1.0, stream_role[bi] / max_sr)

        ps = _np.zeros((n_b + 1, n_b + 1), dtype=_np.float64)
        ps[1:, 1:] = _np.cumsum(_np.cumsum(same_seg_mat.astype(_np.float64), axis=0), axis=1)
        min_beats_dyn = max(2, med_bpb - 1)
        max_beats_dyn = max(80, med_bpb * 40)

        m_len = len(cands)
        dp_db = _np.full(m_len, 1e18, dtype=_np.float64)
        back_db = _np.full(m_len, -1, dtype=_np.int64)
        dp_db[0] = 0.0
        for cj in range(1, m_len):
            j_b = cands[cj]
            t_j = dur_tot if j_b >= n_b else float(bt_arr[j_b])
            for ci in range(cj - 1, -1, -1):
                i_b = cands[ci]
                ln_b = j_b - i_b
                if ln_b > max_beats_dyn:
                    break
                if ln_b < min_beats_dyn and not (i_b == 0 or j_b >= n_b):
                    continue
                t_i = 0.0 if i_b == 0 else float(bt_arr[i_b])
                if (t_j - t_i) < 1.2 and not (i_b == 0 or j_b >= n_b):
                    continue
                if dp_db[ci] >= 1e17:
                    continue
                mean_ss = (ps[j_b, j_b] - ps[i_b, j_b] - ps[j_b, i_b] + ps[i_b, i_b]) / float(ln_b * ln_b)
                b_bon = (dp_bw * float(b_probs_arr[i_b - 1]) + cand_stem_bonus[ci]) if i_b > 0 else 0.0
                cost_v = dp_db[ci] + (1.0 - mean_ss) * ln_b + dp_pen - b_bon
                if cost_v < dp_db[cj]:
                    dp_db[cj] = cost_v
                    back_db[cj] = ci

        beat_cuts: list[tuple[int, int]] = []
        cur_c = m_len - 1
        while cur_c > 0:
            prev_c = max(0, int(back_db[cur_c]))
            beat_cuts.append((cands[prev_c], cands[cur_c]))
            cur_c = prev_c
        beat_cuts.reverse()

        seg_infos = []
        prev_e_bar = song_start_bar
        for k_c, (bi0, bi1) in enumerate(beat_cuts):
            t0_c = 0.0 if bi0 == 0 else float(bt_arr[bi0])
            t1_c = dur_tot if bi1 >= n_b else float(bt_arr[bi1])
            s_b = prev_e_bar if k_c > 0 else song_start_bar
            if k_c == len(beat_cuts) - 1:
                e_b = n_bars
            else:
                raw_e_b = _bisect.bisect_left(b_starts, t1_c) if b_starts else (s_b + 1)
                rem_cuts = len(beat_cuts) - 1 - k_c
                e_b = max(s_b + 1, min(n_bars - rem_cuts, raw_e_b))
            prev_e_bar = e_b

            si = _build_seg_info(s_b, e_b)
            si["exact_start_sec"] = t0_c
            si["exact_end_sec"] = max(t0_c + 0.05, t1_c)
            si["beat_range"] = (bi0, bi1)
            si["is_downbeat_anchored"] = True
            si["ml_peak_time_sec"] = t0_c
            if bi0 > 0:
                p_c = float(b_probs_arr[bi0 - 1])
                l_c = float(b_logits_arr[bi0 - 1])
                si["ml_boundary_probability"] = p_c
                si["boundary_probability"] = p_c
                si["ml_boundary_score"] = l_c
                si["boundary_score"] = p_c
                si["boundary_conf"] = max(0.20, min(0.95, 0.65 * p_c + 0.35 * si["boundary_conf"]))
            seg_infos.append(si)
    else:
        seg_infos = [_build_seg_info(s_bar, e_bar) for s_bar, e_bar in bounds]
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

        # Micro-segment absorption in Hybrid mode when calibrated ML rejects the split
        if (
            fusion_active
            and ml_out is not None
            and getattr(ml_out, "is_calibrated", False)
            and getattr(ml_out, "beat_times_sec", None) is not None
        ):
            ml_bt_list = ml_out.beat_times_sec.tolist()

            def _seg_ml_label(seg: dict[str, Any]) -> tuple[Optional[str], float]:
                br = _bar_range_to_beat_range(int(seg["s"]), int(seg["e"]), b_spans, tmap_ref, ml_bt_list)
                return ml_out.segment_suggested_label(br)

            while len(seg_infos) >= 2:
                best_cand: Optional[tuple[int, float, int, int]] = None  # (tier, p_b, merge_idx, k_micro)
                for k in range(len(seg_infos)):
                    seg_k = seg_infos[k]
                    dur_k = _tmap_bar_end_t(int(seg_k["e"]), b_spans, tmap_ref, bar_sec) - _tmap_bar_start_t(
                        int(seg_k["s"]), b_spans, tmap_ref, bar_sec
                    )
                    is_micro = (int(seg_k["e"]) - int(seg_k["s"])) <= 1 or (seg_k["eff_len"] <= 2 and dur_k < 4.5)
                    if not is_micro:
                        continue
                    lbl_k, _ = _seg_ml_label(seg_k)

                    if k > 0:
                        b_l = int(seg_k["s"])
                        p_l = ml_bar_prob[b_l] if 0 <= b_l < len(ml_bar_prob) else None
                        if p_l is not None:
                            lbl_l, _ = _seg_ml_label(seg_infos[k - 1])
                            if p_l < 0.18 and lbl_k is not None and lbl_l == lbl_k:
                                cand = (0, float(p_l), k - 1, k)
                                if best_cand is None or (cand[0], cand[1]) < (best_cand[0], best_cand[1]):
                                    best_cand = cand
                            elif p_l < 0.10 and novelty[b_l] < 0.70:
                                cand = (1, float(p_l), k - 1, k)
                                if best_cand is None or (cand[0], cand[1]) < (best_cand[0], best_cand[1]):
                                    best_cand = cand

                    if k + 1 < len(seg_infos):
                        b_r = int(seg_k["e"])
                        p_r = ml_bar_prob[b_r] if 0 <= b_r < len(ml_bar_prob) else None
                        if p_r is not None:
                            lbl_r, _ = _seg_ml_label(seg_infos[k + 1])
                            if p_r < 0.18 and lbl_k is not None and lbl_r == lbl_k:
                                cand = (0, float(p_r), k, k)
                                if best_cand is None or (cand[0], cand[1]) < (best_cand[0], best_cand[1]):
                                    best_cand = cand
                            elif p_r < 0.10 and novelty[b_r] < 0.70:
                                cand = (1, float(p_r), k, k)
                                if best_cand is None or (cand[0], cand[1]) < (best_cand[0], best_cand[1]):
                                    best_cand = cand

                if best_cand is None:
                    break
                _, _, merge_idx, _ = best_cand
                seg_infos[merge_idx : merge_idx + 2] = [
                    _build_seg_info(seg_infos[merge_idx]["s"], seg_infos[merge_idx + 1]["e"])
                ]

    return {
        "seg_infos": seg_infos,
        "novelty": novelty,
        "dp_score": dp_score,
        "estimated_phrase_bars": est_phrase,
        "build_seg_info": _build_seg_info,
        "fusion_active": fusion_active,
        "fusion_profile": fusion_profile_name,
        "fused_score_bar": fused_score_bar,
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
    ml_out: Any = None,
    tempo_map: Optional[TempoMap] = None,
    bar_spans: Optional[list[tuple[float, float]]] = None,
) -> tuple[list[list[int]], list[int]]:
    """
    Order-independent average-linkage (UPGMA) hierarchical agglomerative clustering.
    Optionally blends guarded A3 pairwise similarity when coverage >= 0.50 and physical
    similarity >= 0.35 (Section 5.3).
    """
    n_segs = len(seg_infos)
    if n_segs == 0:
        return [], []
    if n_segs == 1:
        seg_infos[0]["cluster_id"] = 0
        seg_infos[0]["repetition"] = 0.0
        return [[0]], [0]

    use_ml_pw = (
        cfg.ml_mode == "hybrid"
        and cfg.ml_pairwise_blend_weight > 0.0
        and ml_out is not None
        and getattr(ml_out, "used", False)
        and getattr(ml_out, "is_calibrated", False)
        and getattr(ml_out, "pairwise_windows", None)
    )
    beat_ranges: list[tuple[int, int]] = []
    if use_ml_pw:
        bt_list = ml_out.beat_times_sec.tolist()
        for si in seg_infos:
            beat_ranges.append(_bar_range_to_beat_range(si["s"], si["e"], bar_spans or [], tempo_map, bt_list))
    w_ml_g = max(0.0, min(0.50, float(cfg.ml_pairwise_blend_weight)))

    sim_mat = [[1.0] * n_segs for _ in range(n_segs)]
    disagree_flags = [False] * n_segs
    for i in range(n_segs):
        for j in range(i + 1, n_segs):
            if abs(seg_infos[i]["rms_db"] - seg_infos[j]["rms_db"]) > 4.0:
                s_val = -1.0
            else:
                s_a0 = _seg_phys_sim(seg_infos[i], seg_infos[j])
                s_val = s_a0
                if use_ml_pw and s_a0 >= 0.35:
                    s_ml, cov, _p3 = ml_out.query_segment_pair_similarity(beat_ranges[i], beat_ranges[j])
                    if s_ml is not None and cov >= 0.50:
                        if abs(s_a0 - s_ml) >= 0.35:
                            disagree_flags[i] = True
                            disagree_flags[j] = True
                        s_val = (1.0 - w_ml_g) * s_a0 + w_ml_g * s_ml
            sim_mat[i][j] = s_val
            sim_mat[j][i] = s_val
    for i in range(n_segs):
        if disagree_flags[i]:
            seg_infos[i]["ml_pair_disagreement"] = True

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
    ml_out: Any = None,
) -> list[SongSection]:
    n_segs = len(seg_infos)
    bar_sec = feat["bar_sec"]
    b_spans = feat.get("bar_spans") or []
    tmap: TempoMap = feat["tempo_map"]
    is_single_mix = feat["is_single_mix"]
    stem_roles = feat["stem_roles"]
    song_p95_db = feat["song_p95_db"]
    has_vocal_stem = any(r == "vocal" for r in stem_roles)
    has_drum_stem = any(r == "drum" for r in stem_roles)
    has_bass_stem = any(r == "bass" for r in stem_roles)
    any_vocal_active = has_vocal_stem and any(s["vocal_act"] >= 0.45 for s in seg_infos)

    def _bar_start_t(b_idx: int) -> float:
        return _tmap_bar_start_t(b_idx, b_spans, tmap, bar_sec)

    def _bar_end_t(b_idx: int) -> float:
        return _tmap_bar_end_t(b_idx, b_spans, tmap, bar_sec)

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
        ts0 = _bar_start_t(s0["s"])
        te0 = max(ts0 + 0.05, _bar_end_t(s0["e"]))
        q0 = time_to_beat_position(ts0, tmap)
        q1 = time_to_beat_position(te0, tmap)
        sb0, _ = beat_position_to_bar_beat(q0, tmap)
        eb0, _ = beat_position_to_bar_beat(max(q0 + 0.5, q1), tmap)
        return [
            SongSection(
                label=lbl,
                start_bar=max(1, sb0) if (tmap.is_variable_tempo or tmap.downbeat_offset_sec >= 0.08) else (s0["s"] + 1),
                end_bar=max(max(1, sb0) + 1, eb0) if (tmap.is_variable_tempo or tmap.downbeat_offset_sec >= 0.08) else (s0["e"] + 1),
                start_sec=ts0,
                end_sec=te0,
                color_hex=section_color_for(lbl),
                energy=s0["energy"],
                stem_density=s0["density"],
                boundary_confidence=0.80,
                label_confidence=l_conf,
                boundary_score=0.80,
                label_score=l_conf,
                label_source="a0_dsp",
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
                raw_start_sec=ts0,
                raw_end_sec=te0,
                snap_mode="bar",
                snap_delta_ms=0.0,
                start_beat_qn=q0,
                end_beat_qn=q1,
                tempo_map_confidence=tmap.global_confidence,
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

    # 7b. Soft Relative Confidence Arbitration + Dynamic Intra-Track Trust (v0.5.0)
    if (
        cfg.ml_mode == "hybrid"
        and ml_out is not None
        and getattr(ml_out, "used", False)
        and getattr(ml_out, "section_probs", None) is not None
        and getattr(ml_out, "node_id_to_porgan", None)
    ):
        from engine.dsp.feedback_tracker import get_trust_weights

        ctx_lbl = "single_mix" if is_single_mix else "multitrack"
        tau_ml, tau_dsp = get_trust_weights(ctx_lbl)
        ml_bt_arr = ml_out.beat_times_sec.tolist() if getattr(ml_out, "beat_times_sec", None) is not None else []
        all_classes = ("INTRO", "VERSE", "PRE", "CHORUS", "POST", "BRIDGE", "FINAL CHORUS", "OUTRO", "INSTRUMENTAL", "TRANSITION", "UNKNOWN")
        gamma = 1.5
        eta_intra = 0.08

        for k_s, s in enumerate(seg_infos):
            dsp_lbl = str(s.get("label") or "UNKNOWN")
            dsp_conf = max(0.05, min(0.98, float(s.get("label_confidence") or 0.35)))
            s["dsp_label"] = dsp_lbl
            s["dsp_confidence"] = dsp_conf

            br = s.get("beat_range")
            if br is None and ml_bt_arr:
                br = _bar_range_to_beat_range(int(s["s"]), int(s["e"]), b_spans, tmap, ml_bt_arr)
            if br is None or br[1] <= br[0]:
                continue

            b0 = max(0, int(br[0]))
            b1 = min(int(ml_out.section_probs.shape[0]), max(b0 + 1, int(br[1])))
            if b0 >= b1:
                continue

            mean_p = [float(x) for x in ml_out.section_probs[b0:b1].mean(axis=0)]
            p_ml_map: dict[str, float] = {c: 0.0 for c in all_classes}
            for idx_cls, val_p in enumerate(mean_p):
                c_name = ml_out.node_id_to_porgan.get(idx_cls)
                if c_name in p_ml_map:
                    p_ml_map[c_name] += max(0.0, float(val_p))

            # Positional guards for INTRO / OUTRO
            if k_s > 0:
                p_ml_map["INTRO"] *= 0.15
            if k_s < len(seg_infos) - 1:
                p_ml_map["OUTRO"] *= 0.15
            # Share CHORUS mass onto FINAL CHORUS when DSP sees late FINAL CHORUS
            if dsp_lbl == "FINAL CHORUS" and k_s >= max(1, len(seg_infos) - 2):
                ch_m = p_ml_map["CHORUS"]
                p_ml_map["FINAL CHORUS"] += 0.65 * ch_m
                p_ml_map["CHORUS"] = 0.35 * ch_m

            s_ml_tot = max(1e-9, sum(p_ml_map.values()))
            for c in p_ml_map:
                p_ml_map[c] /= s_ml_tot

            rem_dsp = (1.0 - dsp_conf) / float(len(all_classes) - 1)
            p_dsp_map = {c: (dsp_conf if c == dsp_lbl else rem_dsp) for c in all_classes}

            c_ml = max(0.05, min(0.98, max(p_ml_map.values())))
            c_dsp = dsp_conf
            num_ml = tau_ml * (c_ml ** gamma)
            num_dsp = tau_dsp * (c_dsp ** gamma)
            w_ml = num_ml / max(1e-9, num_ml + num_dsp)
            w_dsp = 1.0 - w_ml

            blended = {c: w_ml * p_ml_map[c] + w_dsp * p_dsp_map[c] for c in all_classes}
            best_lbl = max(all_classes, key=lambda c: blended[c])
            best_prob = blended[best_lbl]

            ml_top_lbl = max(all_classes, key=lambda c: p_ml_map[c])
            s["ml_top_label"] = ml_top_lbl
            s["label"] = best_lbl
            s["label_confidence"] = round(max(0.20, min(0.98, best_prob)), 4)
            s["label_source"] = "hybrid_soft_arb"
            if isinstance(s.get("evidence"), dict):
                s["evidence"]["w_ml"] = round(w_ml, 4)
                s["evidence"]["w_dsp"] = round(w_dsp, 4)
                s["evidence"]["tau_ml"] = round(tau_ml, 4)
                s["evidence"]["tau_dsp"] = round(tau_dsp, 4)

            # Dynamic intra-track trust update based on physical corroboration
            vocal_ok_ml = 1.0 if (not has_vocal_stem or (ml_top_lbl == "INSTRUMENTAL" and s["vocal_act"] < 0.25) or (ml_top_lbl != "INSTRUMENTAL" and s["vocal_act"] >= 0.20)) else 0.0
            vocal_ok_dsp = 1.0 if (not has_vocal_stem or (dsp_lbl == "INSTRUMENTAL" and s["vocal_act"] < 0.25) or (dsp_lbl != "INSTRUMENTAL" and s["vocal_act"] >= 0.20)) else 0.0
            r_ml = 0.5 * c_ml + 0.5 * vocal_ok_ml
            r_dsp = 0.5 * c_dsp + 0.5 * vocal_ok_dsp
            t_ml_n = tau_ml * math.exp(eta_intra * r_ml)
            t_dsp_n = tau_dsp * math.exp(eta_intra * r_dsp)
            t_sum = max(1e-9, t_ml_n + t_dsp_n)
            tau_ml = max(0.15, min(0.85, t_ml_n / t_sum))
            tau_dsp = 1.0 - tau_ml

    # 8. Merge consecutive identical semantic labels (never merge CHORUS + FINAL CHORUS, UNKNOWN from diff clusters, or crisp downbeat ML cuts)
    merged: list[dict[str, Any]] = []
    for s in seg_infos:
        crisp_db_cut = bool(s.get("is_downbeat_anchored")) and float(s.get("ml_boundary_probability") or 0.0) >= 0.55
        if (
            merged
            and not crisp_db_cut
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

    ct = feat.get("cont_times_sec") or []
    cn = feat.get("cont_novelty") or []
    snap_mode_req = (cfg.snap_mode or "auto").strip().lower()
    tol_sec = max(0.05, cfg.snap_tolerance_ms / 1000.0)
    ml_bt_list = ml_out.beat_times_sec.tolist() if (ml_out is not None and getattr(ml_out, "used", False)) else None

    # First compute nominal bar-boundary times, then refine internal boundaries with
    # Pass A continuous novelty and (when hybrid) calibrated A3 beat-midpoint peak time
    raw_bounds: list[float] = [
        float(merged[0]["exact_start_sec"]) if merged[0].get("is_downbeat_anchored") else _bar_start_t(merged[0]["s"])
    ]
    for k in range(1, len(merged)):
        if merged[k].get("is_downbeat_anchored") and merged[k].get("exact_start_sec") is not None:
            raw_bounds.append(max(raw_bounds[-1] + 0.10, float(merged[k]["exact_start_sec"])))
            continue
        t_nom = _bar_start_t(merged[k]["s"])
        t_raw = t_nom
        ml_pt = merged[k].get("ml_peak_time_sec")
        ml_prob = merged[k].get("ml_boundary_probability")
        ml_logit = merged[k].get("ml_boundary_score")
        cur_bar_dur = _local_bar_dur_sec(merged[k]["s"], b_spans, bar_sec)
        prev_bar_dur = _local_bar_dur_sec(max(0, merged[k]["s"] - 1), b_spans, bar_sec)
        local_w = min(max(0.45, 0.35 * cur_bar_dur), 0.42 * min(cur_bar_dur, prev_bar_dur))
        ml_shift_ok = (
            (ml_prob is not None and float(ml_prob) >= 0.45)
            or (ml_prob is None and ml_logit is not None and float(ml_logit) >= 1.5)
        )
        if ml_pt is not None and cfg.ml_mode == "hybrid" and ml_shift_ok and abs(float(ml_pt) - t_nom) <= local_w:
            t_raw = float(ml_pt)
        elif ct and cn and cfg.enable_adaptive_tempo_grid:
            cands = [(cn[ci], ct[ci]) for ci in range(len(ct)) if abs(ct[ci] - t_nom) <= local_w]
            if cands:
                best_nv, best_ct = max(cands, key=lambda x: x[0])
                at_nom = max((cn[ci] for ci in range(len(ct)) if abs(ct[ci] - t_nom) <= 0.25), default=0.0)
                # Only shift away from barline when continuous peak is clearly sharper (> +0.25) & > 0.25s off-bar
                if abs(best_ct - t_nom) > 0.25 and best_nv >= at_nom + 0.25:
                    t_raw = best_ct
        min_seg_gap = min(0.50 * prev_bar_dur, max(0.10, (t_nom - _bar_start_t(merged[k - 1]["s"])) * 0.55))
        if t_raw - raw_bounds[-1] < min_seg_gap:
            t_raw = t_nom
        raw_bounds.append(max(raw_bounds[-1] + 0.10, t_raw))
    raw_bounds.append(
        max(
            raw_bounds[-1] + 0.10,
            float(merged[-1]["exact_end_sec"]) if merged[-1].get("is_downbeat_anchored") else _bar_end_t(merged[-1]["e"]),
        )
    )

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
        if merged[k].get("is_downbeat_anchored"):
            t_snap = t_raw
            used_mode = "downbeat"
        elif snap_mode_req == "off":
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

    def _nearest_bar_for_qn(q: float) -> int:
        b_idx, _ = beat_position_to_bar_beat(q, tmap)
        q0 = bar_beat_to_beat_position(b_idx, 1.0, tmap)
        q1 = bar_beat_to_beat_position(b_idx + 1, 1.0, tmap)
        return max(1, (b_idx + 1) if abs(q - q1) < abs(q - q0) else b_idx)

    def _ceil_bar_for_qn(q: float) -> int:
        b_idx, _ = beat_position_to_bar_beat(q, tmap)
        q0 = bar_beat_to_beat_position(b_idx, 1.0, tmap)
        return max(1, (b_idx + 1) if (q - q0) > 0.25 else b_idx)

    daw_bpm = float(feat.get("bpm") or 0.0)
    daw_ts_num = max(2, int(feat.get("time_sig_num") or 4))
    has_db_anchored = any(bool(s.get("is_downbeat_anchored")) for s in merged)
    if has_db_anchored and daw_bpm > 20.0:
        sec_per_bar_daw = (60.0 / daw_bpm) * float(daw_ts_num)
        boundary_bars = [max(1, int(round(1.0 + snapped_starts[0] / sec_per_bar_daw)))]
        for k in range(1, len(merged)):
            b_k = max(1, int(round(1.0 + snapped_starts[k] / sec_per_bar_daw)))
            boundary_bars.append(max(boundary_bars[-1] + 1, b_k))
        b_end = max(1, int(math.ceil(1.0 + end_t_final / sec_per_bar_daw)))
        boundary_bars.append(max(boundary_bars[-1] + 1, b_end))
    else:
        use_tmap_bars = tmap.is_variable_tempo or tmap.downbeat_offset_sec >= 0.08 or len(tmap.meter_events or []) > 1
        if use_tmap_bars:
            boundary_bars = [_nearest_bar_for_qn(beat_qns[0])]
            for k in range(1, len(merged)):
                boundary_bars.append(max(boundary_bars[-1] + 1, _nearest_bar_for_qn(beat_qns[k])))
            boundary_bars.append(max(boundary_bars[-1] + 1, _ceil_bar_for_qn(end_q_final)))
        else:
            boundary_bars = [int(merged[0]["s"]) + 1]
            for k in range(1, len(merged)):
                boundary_bars.append(max(boundary_bars[-1] + 1, int(merged[k]["s"]) + 1))
            boundary_bars.append(max(boundary_bars[-1] + 1, int(merged[-1]["e"]) + 1))

    for k, s in enumerate(merged):
        ss = snapped_starts[k]
        es = snapped_starts[k + 1] if k + 1 < len(merged) else end_t_final
        r_ss = raw_bounds[k]
        r_es = raw_bounds[k + 1]
        q_s = beat_qns[k]
        q_e = beat_qns[k + 1] if k + 1 < len(merged) else end_q_final
        sb = boundary_bars[k]
        eb = boundary_bars[k + 1]

        # Diagnostic-only A3 node head suggestion (never overrides A0 label when lambda=0.0)
        ml_sug_lbl: Optional[str] = None
        ml_sug_score: Optional[float] = None
        if ml_bt_list is not None and ml_out is not None:
            br = _bar_range_to_beat_range(int(s["s"]), int(s["e"]), b_spans, tmap, ml_bt_list)
            ml_sug_lbl, sc_sug = ml_out.segment_suggested_label(br)
            if ml_sug_lbl is not None:
                ml_sug_score = sc_sug

        pw_info = s.get("ml_pair_info")
        sec_warns = list(s["warnings"])
        if s.get("chunk_seam_nearby"):
            sec_warns.append("Boundary near long-track chunk seam")
        if s.get("ml_pair_disagreement"):
            sec_warns.append("DSP vs ML pairwise similarity disagreement")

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
                boundary_score=s.get("boundary_score", s["boundary_conf"]),
                boundary_probability=s.get("boundary_probability"),
                label_score=s["label_confidence"],
                label_source=str(s.get("label_source") or "a0_dsp"),
                evidence=s["evidence"],
                warnings=sec_warns,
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
                ml_boundary_score=s.get("ml_boundary_score"),
                ml_boundary_probability=s.get("ml_boundary_probability"),
                ml_pair_relation=pw_info["relation"] if isinstance(pw_info, dict) else None,
                ml_pair_probs=pw_info["probs"] if isinstance(pw_info, dict) else None,
                ml_pair_disagreement=bool(s.get("ml_pair_disagreement", False)),
                ml_suggested_label=ml_sug_lbl,
                ml_suggested_score=ml_sug_score,
                chunk_seam_nearby=bool(s.get("chunk_seam_nearby", False)),
                phrase_prior_note=s.get("phrase_prior_note"),
            )
        )
    return sections


# ---------------------------------------------------------------------------
# Backend-Authoritative Section Edit Coordinate Resolver (Section 7.4)
# ---------------------------------------------------------------------------


def resolve_section_edit_action(
    sections_raw: list[dict[str, Any]],
    tempo_map_dict: Optional[dict[str, Any]],
    bpm: float,
    time_sig: str,
    action: str,
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Resolve UI marker edits (resnap, edit_bar, split, add) strictly through backend TempoMap.
    Never reconstructs variable-tempo times from scalar BPM and never moves user_edited markers
    during automatic resnap.
    """
    p = params or {}
    parts = str(time_sig or "4/4").split("/")
    ts_num = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 4
    ts_den = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 4

    secs = [dict(s) for s in (sections_raw or [])]
    if tempo_map_dict and isinstance(tempo_map_dict, dict):
        tmap = TempoMap.from_dict(tempo_map_dict)
    else:
        max_end = max((float(s.get("end_sec", 0.0)) for s in secs), default=60.0)
        tmap = build_constant_tempo_map(max(20.0, float(bpm or 120.0)), max(1.0, max_end), ts_num, ts_den, source="daw_map", confidence=0.85)

    def _bar_to_sec(bar_1based: int) -> tuple[float, float]:
        q = bar_beat_to_beat_position(max(1, int(bar_1based)), 1.0, tmap)
        t = beat_position_to_time(q, tmap)
        return t, q

    def _stitch_neighbors(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
        lst.sort(key=lambda s: (float(s.get("start_sec", 0.0)), int(s.get("start_bar", 1))))
        for i in range(len(lst) - 1):
            nxt = lst[i + 1]
            lst[i]["end_bar"] = max(int(lst[i]["start_bar"]) + 1, int(nxt["start_bar"]))
            lst[i]["end_sec"] = round(max(float(lst[i]["start_sec"]) + 0.05, float(nxt["start_sec"])), 4)
            lst[i]["end_beat_qn"] = round(float(nxt.get("start_beat_qn", time_to_beat_position(float(nxt["start_sec"]), tmap))), 4)
            lst[i]["raw_end_sec"] = round(float(nxt.get("raw_start_sec", nxt["start_sec"])), 4)
        return lst

    act = str(action or "").strip().lower()
    if act == "resnap":
        mode = str(p.get("snap_mode") or "auto").strip().lower()
        tol_sec = max(0.05, float(p.get("snap_tolerance_ms", 550.0)) / 1000.0)
        orig_list = p.get("detected_origin") or []
        out: list[dict[str, Any]] = []
        for idx, s in enumerate(secs):
            if str(s.get("source") or "detected") == "user_edited":
                # User-locked markers stay locked on automatic resnap (Section 7.4)
                out.append(s)
                continue
            r_s = float(s.get("raw_start_sec", s.get("start_sec", 0.0)))
            r_e = float(s.get("raw_end_sec", s.get("end_sec", r_s + 1.0)))
            q_rs = time_to_beat_position(r_s, tmap)
            q_re = time_to_beat_position(r_e, tmap)
            bar_s, _ = beat_position_to_bar_beat(q_rs, tmap)
            bar_e, _ = beat_position_to_bar_beat(max(q_rs + 0.5, q_re), tmap)
            t_bar_s, _ = _bar_to_sec(bar_s)
            t_bar_e, _ = _bar_to_sec(max(bar_s + 1, bar_e))
            t_beat_s = beat_position_to_time(round(q_rs), tmap)
            t_beat_e = beat_position_to_time(round(q_re), tmap)

            used_mode = mode
            ns, ne = r_s, r_e
            if mode == "auto":
                orig = orig_list[idx] if idx < len(orig_list) and isinstance(orig_list[idx], dict) else None
                if orig is not None:
                    ns = float(orig.get("start_sec", r_s))
                    ne = float(orig.get("end_sec", r_e))
                    used_mode = str(orig.get("snap_mode", "auto"))
                elif tmap.global_confidence >= 0.45 and abs(t_bar_s - r_s) <= tol_sec:
                    ns, ne, used_mode = t_bar_s, max(t_bar_s + 0.05, t_bar_e), "bar"
                elif tmap.global_confidence >= 0.45 and abs(t_beat_s - r_s) <= tol_sec * 0.65:
                    ns, ne, used_mode = t_beat_s, max(t_beat_s + 0.05, t_beat_e), "beat"
                else:
                    used_mode = "off"
            elif mode == "beat":
                ns = max(0.0, t_beat_s)
                ne = max(ns + 0.05, t_beat_e)
            elif mode == "bar":
                ns = max(0.0, t_bar_s)
                ne = max(ns + 0.05, t_bar_e)
            else:
                ns, ne, used_mode = r_s, max(r_s + 0.05, r_e), "off"

            if out and ns <= float(out[-1]["start_sec"]) + 0.05:
                ns = float(out[-1]["start_sec"]) + 0.05
            ne = max(ns + 0.05, ne)
            s["start_sec"] = round(ns, 4)
            s["end_sec"] = round(ne, 4)
            s["start_beat_qn"] = round(time_to_beat_position(ns, tmap), 4)
            s["end_beat_qn"] = round(time_to_beat_position(ne, tmap), 4)
            s["snap_mode"] = used_mode
            s["snap_delta_ms"] = round((ns - r_s) * 1000.0, 2)
            out.append(s)
        return {"sections": out, "tempo_map_hash": tempo_map_hash(tmap)}

    if act == "edit_bar":
        idx = int(p.get("index", -1))
        sb = max(1, int(p.get("start_bar", 1)))
        if 0 <= idx < len(secs):
            t_s, q_s = _bar_to_sec(sb)
            secs[idx]["start_bar"] = sb
            secs[idx]["start_sec"] = round(t_s, 4)
            secs[idx]["raw_start_sec"] = round(t_s, 4)
            secs[idx]["start_beat_qn"] = round(q_s, 4)
            secs[idx]["snap_mode"] = "bar"
            secs[idx]["snap_delta_ms"] = 0.0
            secs[idx]["boundary_confidence"] = 1.0
            secs[idx]["source"] = "user_edited"
            secs = _stitch_neighbors(secs)
        return {"sections": secs, "tempo_map_hash": tempo_map_hash(tmap)}

    if act == "split":
        idx = int(p.get("index", -1))
        if 0 <= idx < len(secs):
            sec = secs[idx]
            sb = int(sec.get("start_bar", 1))
            eb = int(sec.get("end_bar", sb + 2))
            if eb - sb >= 2:
                mid_bar = sb + (eb - sb) // 2
                mid_sec, mid_q = _bar_to_sec(mid_bar)
                left = dict(sec)
                left["end_bar"] = mid_bar
                left["end_sec"] = round(mid_sec, 4)
                left["raw_end_sec"] = round(mid_sec, 4)
                left["end_beat_qn"] = round(mid_q, 4)
                left["source"] = "user_edited"
                right = dict(sec)
                right["start_bar"] = mid_bar
                right["start_sec"] = round(mid_sec, 4)
                right["raw_start_sec"] = round(mid_sec, 4)
                right["start_beat_qn"] = round(mid_q, 4)
                right["boundary_confidence"] = 1.0
                right["snap_delta_ms"] = 0.0
                right["source"] = "user_edited"
                secs = secs[:idx] + [left, right] + secs[idx + 1 :]
        return {"sections": secs, "tempo_map_hash": tempo_map_hash(tmap)}

    if act == "add":
        sb = max(1, int(p.get("start_bar", 1)))
        lbl = str(p.get("label") or "VERSE").strip().upper()
        t_s, q_s = _bar_to_sec(sb)
        t_e, q_e = _bar_to_sec(sb + 8)
        added = {
            "label": lbl,
            "start_bar": sb,
            "end_bar": sb + 8,
            "start_sec": round(t_s, 4),
            "end_sec": round(max(t_s + 0.05, t_e), 4),
            "raw_start_sec": round(t_s, 4),
            "raw_end_sec": round(max(t_s + 0.05, t_e), 4),
            "start_beat_qn": round(q_s, 4),
            "end_beat_qn": round(q_e, 4),
            "snap_mode": "bar",
            "snap_delta_ms": 0.0,
            "color_hex": section_color_for(lbl),
            "boundary_confidence": 1.0,
            "label_confidence": 1.0,
            "label_source": "user_edited",
            "source": "user_edited",
            "warnings": [],
        }
        secs = [s for s in secs if int(s.get("start_bar", -1)) != sb]
        secs.append(added)
        secs = _stitch_neighbors(secs)
        return {"sections": secs, "tempo_map_hash": tempo_map_hash(tmap)}

    raise ValueError(f"Unsupported section edit action: '{action}'")


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


_STRUCTURE_ML_SCOPE: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "_STRUCTURE_ML_SCOPE", default=None
)


@contextmanager
def structure_ml_scope(
    *,
    ml_mode: str = "off",
    ml_model_dir: Optional[str] = None,
    allow_research_models: bool = False,
):
    """Scoped ML structure configuration for organize / multitrack calls without explicit StructureConfig."""
    mode = ml_mode if ml_mode in ("off", "shadow", "hybrid") else "off"
    token = _STRUCTURE_ML_SCOPE.set(
        {
            "ml_mode": mode,
            "ml_model_dir": ml_model_dir,
            "allow_research_models": bool(allow_research_models),
        }
    )
    try:
        yield
    finally:
        _STRUCTURE_ML_SCOPE.reset(token)


def analyze_song_structure(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    *,
    arrangement_mode: Optional[str] = None,
    extra_warnings: Optional[list[str]] = None,
    config: Optional[StructureConfig] = None,
    precomputed_feat: Optional[dict[str, Any]] = None,
) -> StructureAnalysisResult:
    """
    Full 4-stage Song Structure analysis returning sections, confidence, evidence,
    warnings, and metadata.
    """
    if config is not None:
        cfg = config
    else:
        scope = _STRUCTURE_ML_SCOPE.get()
        if scope is not None:
            cfg = StructureConfig(
                ml_mode=scope["ml_mode"],
                ml_model_dir=scope["ml_model_dir"],
                allow_research_models=scope["allow_research_models"],
            )
        else:
            cfg = StructureConfig()
    feat = precomputed_feat if precomputed_feat is not None else extract_bar_features(wav_items, bpm, time_sig_num, time_sig_den, cfg=cfg)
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

    tmap: Optional[TempoMap] = feat.get("tempo_map")
    b_spans = feat.get("bar_spans") or []
    tmap_sum = tmap.to_summary_dict() if tmap is not None else {}
    tmap_h = tempo_map_hash(tmap) if tmap is not None else ""

    if feat["eff_bars_total"] < cfg.min_active_bars_for_structure:
        warn_short = "Insufficient duration for reliable structure analysis"
        if warn_short not in all_warnings:
            all_warnings.append(warn_short)
        sb = feat["song_start_bar"]
        eb = max(sb + 1, feat["n_bars"])
        bar_sec = feat["bar_sec"]
        ts_short = _tmap_bar_start_t(sb, b_spans, tmap, bar_sec)
        te_short = max(ts_short + 0.05, _tmap_bar_end_t(eb, b_spans, tmap, bar_sec))
        q_short_s = time_to_beat_position(ts_short, tmap) if tmap is not None else 0.0
        q_short_e = time_to_beat_position(te_short, tmap) if tmap is not None else 0.0
        ml_req_short = cfg.ml_mode in ("hybrid", "shadow")
        return StructureAnalysisResult(
            sections=[
                SongSection(
                    label="UNKNOWN",
                    start_bar=sb + 1,
                    end_bar=eb + 1,
                    start_sec=ts_short,
                    end_sec=te_short,
                    color_hex=section_color_for("UNKNOWN"),
                    energy=0.5,
                    stem_density=0.5,
                    boundary_confidence=0.25,
                    label_confidence=0.10,
                    boundary_score=0.25,
                    label_score=0.10,
                    label_source="a0_dsp",
                    evidence={"novelty": 0.0, "repetition": 0.0, "energy_contrast": 0.0, "role_contrast": 0.0, "harmonic_contrast": 0.0},
                    warnings=[warn_short],
                    cluster_id=0,
                    source="detected",
                    boundary_offset_sec=0.0,
                    raw_start_sec=ts_short,
                    raw_end_sec=te_short,
                    start_beat_qn=q_short_s,
                    end_beat_qn=q_short_e,
                    tempo_map_confidence=tmap.global_confidence if tmap is not None else 0.5,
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
            tempo_map_summary=tmap_sum,
            analysis_engine="dsp",
            ml_requested=ml_req_short,
            ml_status="fallback" if ml_req_short else "disabled",
            fallback_reason="INSUFFICIENT_BEATS" if ml_req_short else None,
            tempo_map_hash=tmap_h,
            tempo_map=tmap,
        )

    # Lazy optional A3 ML inference (never imports numpy/onnxruntime when ml_mode == "off")
    ml_mode = (cfg.ml_mode or "off").strip().lower()
    ml_requested = ml_mode in ("shadow", "hybrid")
    ml_out: Any = None
    ml_status = "disabled"
    ml_engine = "dsp"
    ml_fallback_reason: Optional[str] = None
    ml_diag: dict[str, Any] = {}

    if ml_requested and tmap is not None:
        if cfg.ml_precomputed_outcome is not None:
            ml_out = cfg.ml_precomputed_outcome
        else:
            from engine.dsp.ml_structure import run_a3_inference

            ml_out = run_a3_inference(
                feat.get("normalized_items") or [],
                tmap,
                model_dir=cfg.ml_model_dir,
                allow_research_models=cfg.allow_research_models,
                require_calibration=cfg.ml_require_calibration,
                timeout_sec=cfg.ml_timeout_sec,
                precomputed_mix_22k=feat.get("ml_mix_22k"),
                precomputed_metrical_feats=feat.get("ml_metrical_feats"),
            )
        for mw in (getattr(ml_out, "warnings", None) or []):
            if mw not in all_warnings:
                all_warnings.append(mw)
        if getattr(ml_out, "used", False):
            ml_diag = {
                "n_beats": int(len(ml_out.beat_times_sec)) if ml_out.beat_times_sec is not None else 0,
                "is_calibrated": bool(ml_out.is_calibrated),
                "used_pos_input": bool(ml_out.used_pos_input),
                "used_metrical_input": bool(getattr(ml_out, "used_metrical_input", False)),
                "boundary_alignment": getattr(ml_out, "boundary_alignment", "midpoint"),
                "tempo_map_source": tmap.source if tmap is not None else "unknown",
                "n_seam_beats": len(ml_out.seam_beats or []),
                "runtime_sec": float(ml_out.runtime_sec),
            }
            if ml_mode == "shadow":
                ml_status = "shadow"
                ml_engine = "dsp"
            else:
                ml_status = "used"
                ml_engine = "hybrid"
        else:
            ml_status = "fallback"
            ml_engine = "dsp"
            ml_fallback_reason = getattr(ml_out, "fallback_reason", None) or "ML_UNAVAILABLE"

    b_out = detect_boundaries(feat, cfg, ml_out=(ml_out if ml_mode == "hybrid" else None))
    for w in feat["warnings"]:
        if w not in all_warnings:
            all_warnings.append(w)
    seg_infos = b_out["seg_infos"]
    clusters, seg_cluster = group_sections(
        seg_infos,
        cfg,
        ml_out=(ml_out if ml_mode == "hybrid" else None),
        tempo_map=tmap,
        bar_spans=b_spans,
    )
    sections = label_sections(
        seg_infos,
        clusters,
        seg_cluster,
        feat,
        cfg,
        ml_out=(ml_out if ml_requested else None),
    )

    res_obj = StructureAnalysisResult(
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
        tempo_map_summary=tmap_sum,
        analysis_engine=ml_engine,
        ml_requested=ml_requested,
        ml_status=ml_status,
        ml_model_version=getattr(ml_out, "model_version", None) if ml_out is not None else None,
        ml_model_sha256=getattr(ml_out, "model_sha256", None) if ml_out is not None else None,
        ml_license_tier=getattr(ml_out, "license_tier", None) if ml_out is not None else None,
        fusion_profile=b_out.get("fusion_profile"),
        calibration_version=getattr(ml_out, "calibration_version", None) if (ml_out is not None and getattr(ml_out, "is_calibrated", False)) else None,
        fallback_reason=ml_fallback_reason,
        tempo_map_hash=tmap_h,
        tempo_map=tmap,
        ml_diagnostics=ml_diag,
    )
    a3_snap = {
        "boundary_times_sec": [round(float(s.start_sec), 4) for s in sections],
        "labels": [str(si.get("ml_top_label") or s.ml_suggested_label or s.label) for si, s in zip(seg_infos, sections)],
    }
    dsp_snap = {
        "boundary_times_sec": [round(float(s.start_sec), 4) for s in sections],
        "labels": [str(si.get("dsp_label") or s.label) for si, s in zip(seg_infos, sections)],
    }
    setattr(
        res_obj,
        "_feedback_payload",
        {
            "context": "single_mix" if feat.get("is_single_mix", True) else "multitrack",
            "bpm": float(feat.get("bpm") or bpm),
            "time_sig_num": int(feat.get("time_sig_num") or time_sig_num),
            "time_sig_den": int(feat.get("time_sig_den") or time_sig_den),
            "a3_snapshot": a3_snap,
            "dsp_snapshot": dsp_snap,
            "z_full": getattr(ml_out, "z_full", None) if getattr(ml_out, "used", False) else None,
            "metrical_feats": feat.get("ml_metrical_feats"),
            "beat_times_sec": getattr(ml_out, "beat_times_sec", None) if getattr(ml_out, "used", False) else None,
            "is_downbeat": getattr(ml_out, "beat_is_downbeat", None) if getattr(ml_out, "used", False) else None,
        },
    )
    return res_obj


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
