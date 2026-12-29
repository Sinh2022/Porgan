"""
Background Adaptive Beat, Downbeat & Variable Tempo-Map Engine for Porgan.

Runs silently inside the Song Structure pipeline to handle:
- Live / unquantized recordings with tempo drift, accelerando/ritardando, or step changes
- Leading silence / non-zero downbeat phase offsets
- Wrong scalar BPM hints
- Steady-tempo drummer microtiming (without false tempo swings)

Maintains dual coordinates: absolute_time_sec <-> musical beat_position_qn / (bar, beat).
Does NOT mutate DAW Tempo Tracks or warp audio.
"""

from __future__ import annotations

import array
import bisect
import hashlib
import json
import math
import operator
from dataclasses import dataclass, field
from typing import Any, Optional

from engine.dsp.tempo import _fft_complex
from engine.dsp.timeline import CANONICAL_SR


@dataclass
class BeatAnchor:
    time_sec: float
    beat_position_qn: float
    is_downbeat: Optional[bool]
    onset_strength: float
    confidence: float
    source_role: str = "mix"
    is_user_locked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_sec": float(self.time_sec),
            "beat_position_qn": float(self.beat_position_qn),
            "is_downbeat": None if self.is_downbeat is None else bool(self.is_downbeat),
            "onset_strength": float(self.onset_strength),
            "confidence": float(self.confidence),
            "source_role": str(self.source_role),
            "is_user_locked": bool(self.is_user_locked),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeatAnchor:
        return cls(
            time_sec=float(data["time_sec"]),
            beat_position_qn=float(data["beat_position_qn"]),
            is_downbeat=None if data.get("is_downbeat") is None else bool(data["is_downbeat"]),
            onset_strength=float(data.get("onset_strength", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            source_role=str(data.get("source_role", "mix")),
            is_user_locked=bool(data.get("is_user_locked", False)),
        )


@dataclass
class TempoEvent:
    beat_position_qn: float
    bpm_qn: float
    interpolation: str = "step"
    confidence: float = 1.0
    source: str = "detected"

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat_position_qn": float(self.beat_position_qn),
            "bpm_qn": float(self.bpm_qn),
            "interpolation": str(self.interpolation),
            "confidence": float(self.confidence),
            "source": str(self.source),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TempoEvent:
        return cls(
            beat_position_qn=float(data["beat_position_qn"]),
            bpm_qn=float(data["bpm_qn"]),
            interpolation=str(data.get("interpolation", "step")),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "detected")),
        )


@dataclass
class MeterEvent:
    beat_position_qn: float
    numerator: int
    denominator: int
    confidence: float = 1.0
    source: str = "daw_map"

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat_position_qn": float(self.beat_position_qn),
            "numerator": int(self.numerator),
            "denominator": int(self.denominator),
            "confidence": float(self.confidence),
            "source": str(self.source),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeterEvent:
        return cls(
            beat_position_qn=float(data["beat_position_qn"]),
            numerator=int(data["numerator"]),
            denominator=int(data["denominator"]),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "daw_map")),
        )


@dataclass
class TempoMap:
    beat_anchors: list[BeatAnchor]
    tempo_events: list[TempoEvent]
    meter_events: list[MeterEvent]
    project_start_sec: float
    first_downbeat_sec: Optional[float]
    duration_sec: float
    global_confidence: float
    source: str = "daw_map"
    is_variable_tempo: bool = False
    tempo_range_bpm: tuple[float, float] = (120.0, 120.0)
    downbeat_offset_sec: float = 0.0
    mean_residual_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    schema_version: int = 1
    # Precomputed cumulative (t_i, q_i, bpm_i) segments for O(log M) coordinate mapping
    _seg_t: list[float] = field(default_factory=list, repr=False)
    _seg_q: list[float] = field(default_factory=list, repr=False)
    _seg_bpm: list[float] = field(default_factory=list, repr=False)
    # Precomputed cumulative meter segments for monotonic multi-meter bar/beat conversion
    _m_q: list[float] = field(default_factory=list, repr=False)
    _m_bar: list[int] = field(default_factory=list, repr=False)
    _m_num: list[int] = field(default_factory=list, repr=False)
    _m_den: list[int] = field(default_factory=list, repr=False)
    _m_bar_qn: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        evs = sorted(self.tempo_events, key=lambda e: e.beat_position_qn)
        if not evs:
            evs = [TempoEvent(0.0, 120.0, "step", 0.5, "fallback")]
            self.tempo_events = evs
        t_cur = float(self.project_start_sec)
        q_cur = float(evs[0].beat_position_qn)
        self._seg_t = [t_cur]
        self._seg_q = [q_cur]
        self._seg_bpm = [max(20.0, float(evs[0].bpm_qn))]
        for k in range(len(evs) - 1):
            dq = max(0.0, float(evs[k + 1].beat_position_qn) - q_cur)
            bpm_k = max(20.0, float(evs[k].bpm_qn))
            dt = dq * (60.0 / bpm_k)
            t_cur += dt
            q_cur = float(evs[k + 1].beat_position_qn)
            self._seg_t.append(t_cur)
            self._seg_q.append(q_cur)
            self._seg_bpm.append(max(20.0, float(evs[k + 1].bpm_qn)))

        # Build sorted cumulative meter anchors (bars never reset across meter changes)
        mevs = sorted(self.meter_events or [], key=lambda m: float(m.beat_position_qn))
        if not mevs:
            mevs = [MeterEvent(0.0, 4, 4, 1.0, "fallback")]
            self.meter_events = mevs
        m_q: list[float] = []
        m_bar: list[int] = []
        m_num: list[int] = []
        m_den: list[int] = []
        m_bar_qn: list[float] = []

        first_num = max(1, int(mevs[0].numerator))
        first_den = max(1, int(mevs[0].denominator))
        first_bqn = _bar_qn_len(first_num, first_den)
        m_q.append(0.0)
        m_bar.append(1)
        m_num.append(first_num)
        m_den.append(first_den)
        m_bar_qn.append(first_bqn)

        for mev in mevs:
            q_ev = max(0.0, float(mev.beat_position_qn))
            num_ev = max(1, int(mev.numerator))
            den_ev = max(1, int(mev.denominator))
            bqn_ev = _bar_qn_len(num_ev, den_ev)
            if q_ev <= m_q[-1] + 1e-9:
                m_num[-1] = num_ev
                m_den[-1] = den_ev
                m_bar_qn[-1] = bqn_ev
                continue
            dq_m = q_ev - m_q[-1]
            n_elapsed = max(1, int(math.ceil(dq_m / m_bar_qn[-1] - 1e-9)))
            m_q.append(q_ev)
            m_bar.append(m_bar[-1] + n_elapsed)
            m_num.append(num_ev)
            m_den.append(den_ev)
            m_bar_qn.append(bqn_ev)

        self._m_q = m_q
        self._m_bar = m_bar
        self._m_num = m_num
        self._m_den = m_den
        self._m_bar_qn = m_bar_qn

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "is_variable_tempo": bool(self.is_variable_tempo),
            "tempo_range_bpm": [round(float(self.tempo_range_bpm[0]), 2), round(float(self.tempo_range_bpm[1]), 2)],
            "downbeat_offset_sec": round(float(self.downbeat_offset_sec), 4),
            "global_confidence": round(float(self.global_confidence), 4),
            "mean_residual_ms": round(float(self.mean_residual_ms), 2),
        }

    def to_compact_dict(self) -> dict[str, Any]:
        """Export exact piecewise coordinate model without raw beat_anchors (<2 KB IPC payload)."""
        return {
            "schema_version": int(self.schema_version),
            "source": str(self.source),
            "project_start_sec": float(self.project_start_sec),
            "first_downbeat_sec": None if self.first_downbeat_sec is None else float(self.first_downbeat_sec),
            "duration_sec": float(self.duration_sec),
            "global_confidence": float(self.global_confidence),
            "is_variable_tempo": bool(self.is_variable_tempo),
            "tempo_range_bpm": [float(self.tempo_range_bpm[0]), float(self.tempo_range_bpm[1])],
            "downbeat_offset_sec": float(self.downbeat_offset_sec),
            "mean_residual_ms": float(self.mean_residual_ms),
            "warnings": [str(w) for w in (self.warnings or [])],
            "beat_anchors": [],
            "tempo_events": [e.to_dict() for e in (self.tempo_events or [])],
            "meter_events": [m.to_dict() for m in (self.meter_events or [])],
        }

    def to_dict(self) -> dict[str, Any]:
        """Export a read-only JSON-serializable representation of this TempoMap."""
        out = self.to_compact_dict()
        out["beat_anchors"] = [a.to_dict() for a in (self.beat_anchors or [])]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TempoMap:
        """Reconstruct a TempoMap from a serialized dictionary."""
        tr = data.get("tempo_range_bpm", [120.0, 120.0])
        return cls(
            beat_anchors=[BeatAnchor.from_dict(a) for a in data.get("beat_anchors", [])],
            tempo_events=[TempoEvent.from_dict(e) for e in data.get("tempo_events", [])],
            meter_events=[MeterEvent.from_dict(m) for m in data.get("meter_events", [])],
            project_start_sec=float(data.get("project_start_sec", 0.0)),
            first_downbeat_sec=None if data.get("first_downbeat_sec") is None else float(data["first_downbeat_sec"]),
            duration_sec=float(data.get("duration_sec", 0.0)),
            global_confidence=float(data.get("global_confidence", 0.5)),
            source=str(data.get("source", "daw_map")),
            is_variable_tempo=bool(data.get("is_variable_tempo", False)),
            tempo_range_bpm=(float(tr[0]), float(tr[1])),
            downbeat_offset_sec=float(data.get("downbeat_offset_sec", 0.0)),
            mean_residual_ms=float(data.get("mean_residual_ms", 0.0)),
            warnings=[str(w) for w in data.get("warnings", [])],
            schema_version=int(data.get("schema_version", 1)),
        )


def tempo_map_hash(tmap: TempoMap) -> str:
    """Deterministic 16-hex SHA256 digest of a TempoMap's coordinate mapping."""
    canonical = {
        "project_start_sec": round(float(tmap.project_start_sec), 6),
        "first_downbeat_sec": None if tmap.first_downbeat_sec is None else round(float(tmap.first_downbeat_sec), 6),
        "duration_sec": round(float(tmap.duration_sec), 6),
        "tempo_events": [
            {
                "q": round(float(e.beat_position_qn), 6),
                "b": round(float(e.bpm_qn), 4),
                "i": str(e.interpolation),
            }
            for e in sorted(tmap.tempo_events or [], key=lambda x: float(x.beat_position_qn))
        ],
        "meter_events": [
            {
                "q": round(float(m.beat_position_qn), 6),
                "n": int(m.numerator),
                "d": int(m.denominator),
            }
            for m in sorted(tmap.meter_events or [], key=lambda x: float(x.beat_position_qn))
        ],
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_constant_tempo_map(
    bpm: float,
    duration_sec: float,
    ts_num: int = 4,
    ts_den: int = 4,
    first_downbeat_sec: float = 0.0,
    source: str = "daw_map",
    confidence: float = 0.85,
) -> TempoMap:
    safe_bpm = max(20.0, min(300.0, float(bpm)))
    offset = max(0.0, float(first_downbeat_sec))
    return TempoMap(
        beat_anchors=[],
        tempo_events=[TempoEvent(0.0, safe_bpm, "step", confidence, source)],
        meter_events=[MeterEvent(0.0, max(1, int(ts_num)), max(1, int(ts_den)), confidence, source)],
        project_start_sec=offset,
        first_downbeat_sec=offset,
        duration_sec=max(0.0, float(duration_sec)),
        global_confidence=max(0.0, min(1.0, float(confidence))),
        source=source,
        is_variable_tempo=False,
        tempo_range_bpm=(safe_bpm, safe_bpm),
        downbeat_offset_sec=offset,
        mean_residual_ms=0.0,
        warnings=[],
    )


def time_to_beat_position(time_sec: float, tmap: TempoMap) -> float:
    if not tmap._seg_t:
        tmap._rebuild_index()
    t = float(time_sec)
    idx = bisect.bisect_right(tmap._seg_t, t) - 1
    if idx < 0:
        idx = 0
    dt = t - tmap._seg_t[idx]
    return tmap._seg_q[idx] + dt * (tmap._seg_bpm[idx] / 60.0)


def beat_position_to_time(beat_qn: float, tmap: TempoMap) -> float:
    if not tmap._seg_q:
        tmap._rebuild_index()
    q = float(beat_qn)
    idx = bisect.bisect_right(tmap._seg_q, q) - 1
    if idx < 0:
        idx = 0
    dq = q - tmap._seg_q[idx]
    return tmap._seg_t[idx] + dq * (60.0 / tmap._seg_bpm[idx])


def _bar_qn_len(ts_num: int, ts_den: int) -> float:
    return max(0.25, float(ts_num) * (4.0 / max(1.0, float(ts_den))))


def beat_position_to_bar_beat(beat_qn: float, tmap: TempoMap) -> tuple[int, float]:
    """Convert quarter-note beat position to 1-based monotonic (bar_index, beat_in_bar) across meter events."""
    if not tmap._m_q:
        tmap._rebuild_index()
    q = max(0.0, float(beat_qn))
    idx = bisect.bisect_right(tmap._m_q, q + 1e-9) - 1
    if idx < 0:
        idx = 0
    q_seg = tmap._m_q[idx]
    bar_seg = tmap._m_bar[idx]
    den_seg = tmap._m_den[idx]
    bar_qn_seg = tmap._m_bar_qn[idx]
    dq = max(0.0, q - q_seg)
    bar_off = int(math.floor((dq + 1e-6) / bar_qn_seg))
    bar_idx = bar_seg + bar_off
    if idx + 1 < len(tmap._m_bar) and bar_idx >= tmap._m_bar[idx + 1]:
        bar_idx = tmap._m_bar[idx + 1] - 1
        bar_off = max(0, bar_idx - bar_seg)
    rem_qn = max(0.0, dq - bar_off * bar_qn_seg)
    beat_in_bar = rem_qn * (den_seg / 4.0) + 1.0
    return max(1, bar_idx), max(1.0, beat_in_bar)


def bar_beat_to_beat_position(bar: int, beat: float, tmap: TempoMap) -> float:
    """Convert 1-based (bar, beat_in_bar) to quarter-note beat position respecting meter changes."""
    if not tmap._m_bar:
        tmap._rebuild_index()
    b = max(1, int(bar))
    idx = bisect.bisect_right(tmap._m_bar, b) - 1
    if idx < 0:
        idx = 0
    q_seg = tmap._m_q[idx]
    bar_seg = tmap._m_bar[idx]
    den_seg = tmap._m_den[idx]
    bar_qn_seg = tmap._m_bar_qn[idx]
    q = q_seg + (b - bar_seg) * bar_qn_seg + max(0.0, float(beat) - 1.0) * (4.0 / max(1, den_seg))
    if idx + 1 < len(tmap._m_q) and q > tmap._m_q[idx + 1]:
        q = tmap._m_q[idx + 1]
    return max(0.0, q)


def get_bar_time_spans(tmap: TempoMap, max_bars: Optional[int] = None) -> list[tuple[float, float]]:
    """
    Generate bar-level (start_sec, end_sec) spans in absolute time from TempoMap.
    Respects variable tempo events, leading downbeat offsets, and multi-meter changes.
    """
    dur = max(0.1, float(tmap.duration_sec))
    q_end = time_to_beat_position(dur, tmap)
    if q_end <= 1e-6:
        return [(0.0, max(0.05, dur))]

    spans: list[tuple[float, float]] = []
    b = 1
    safety_limit = max_bars if max_bars is not None else 20000
    while len(spans) < safety_limit:
        q_s = bar_beat_to_beat_position(b, 1.0, tmap)
        if q_s >= q_end - 1e-6 and spans:
            break
        q_e = bar_beat_to_beat_position(b + 1, 1.0, tmap)
        if q_e <= q_s + 1e-6:
            break
        ts = beat_position_to_time(q_s, tmap)
        te = beat_position_to_time(q_e, tmap)
        if ts >= dur - 0.02 and spans:
            break
        spans.append((max(0.0, ts), min(dur + 0.05, max(ts + 0.05, te))))
        b += 1
    return spans or [(0.0, max(0.05, dur))]


def get_canonical_beat_anchors(tmap: TempoMap) -> list[BeatAnchor]:
    """
    Return strictly ordered BeatAnchors within [0.0, tmap.duration_sec].
    When TempoMap has fewer than 2 anchors (e.g. constant-tempo fallback), synthesize
    quarter-note anchors via beat_position_to_time and multi-meter downbeat flags.
    """
    dur = float(tmap.duration_sec)
    if dur < 2.0:
        raise ValueError(f"TempoMap duration too short ({dur:.2f}s < 2.0s)")

    if tmap.beat_anchors:
        anchors = [
            a for a in tmap.beat_anchors if 0.0 <= float(a.time_sec) <= dur + 1e-6
        ]
        anchors.sort(key=lambda a: float(a.time_sec))
        deduped: list[BeatAnchor] = []
        for a in anchors:
            if not deduped or (float(a.time_sec) - float(deduped[-1].time_sec)) > 1e-3:
                deduped.append(a)
        if len(deduped) >= 2:
            return deduped

    anchors = []
    q = 0.0
    max_beats = 10000
    while len(anchors) < max_beats:
        t_sec = float(beat_position_to_time(q, tmap))
        if t_sec > dur + 1e-6:
            break
        if t_sec >= 0.0:
            _, beat_in_bar = beat_position_to_bar_beat(q, tmap)
            anchors.append(
                BeatAnchor(
                    time_sec=t_sec,
                    beat_position_qn=q,
                    is_downbeat=abs(beat_in_bar - 1.0) < 1e-3,
                    onset_strength=0.0,
                    confidence=float(tmap.global_confidence),
                    source_role="tempo_map_grid",
                )
            )
        q += 1.0

    if len(anchors) < 2:
        raise ValueError(f"TempoMap produced fewer than 2 beats ({len(anchors)})")
    return anchors


# ---------------------------------------------------------------------------
# Background Overlapping Onset & Adaptive Beat/Downbeat/Tempo-Map Estimator
# ---------------------------------------------------------------------------


def _compute_overlapping_onset_env(
    stream: array.array,
    sr: int = CANONICAL_SR,
    win_sec: float = 0.04,
    hop_sec: float = 0.02,
) -> tuple[list[float], list[float], float]:
    """
    Compute overlapping 40ms-window / 20ms-hop (50 Hz) full-band and low-band (<220 Hz)
    log-RMS positive onset flux + transient sharpness score.
    """
    n_tot = len(stream)
    hop_n = max(1, int(round(hop_sec * sr)))
    win_n = max(hop_n, int(round(win_sec * sr)))
    n_frames = max(0, (n_tot - win_n) // hop_n + 1)
    if n_frames < 50:
        return [], [], 0.0

    # 1-pole low-pass at 220 Hz on hop-averaged stream for kick/bass downbeat emphasis
    a_lp = 1.0 - math.exp(-2.0 * math.pi * 220.0 / float(sr))
    mul = operator.mul

    # Compute 20ms sub-block energies first, then combine 2 consecutive blocks for 40ms overlapping window
    n_sub = max(1, n_tot // hop_n)
    sub_f = [0.0] * n_sub
    sub_l = [0.0] * n_sub
    lp = 0.0
    for h in range(n_sub):
        s0 = h * hop_n
        blk = stream[s0 : s0 + hop_n]
        sq_f = sum(map(mul, blk, blk)) / float(len(blk))
        # Downsampled 1-pole LP at 1/4 rate (2000 Hz) for fast bass energy
        blk_d = blk[::4]
        sq_l = 0.0
        a_d = min(0.95, a_lp * 4.0)
        for x in blk_d:
            lp += a_d * (x - lp)
            sq_l += lp * lp
        sub_f[h] = sq_f
        sub_l[h] = sq_l / float(max(1, len(blk_d)))

    n_ov = max(2, n_sub - 1)
    log_f = [math.log1p(45.0 * math.sqrt(0.5 * (sub_f[i] + sub_f[i + 1]))) for i in range(n_ov)]
    log_l = [math.log1p(45.0 * math.sqrt(0.5 * (sub_l[i] + sub_l[i + 1]))) for i in range(n_ov)]

    raw_f = [0.0] * n_ov
    raw_l = [0.0] * n_ov
    for i in range(1, n_ov):
        df = log_f[i] - log_f[i - 1]
        dl = log_l[i] - log_l[i - 1]
        if df > 0.0:
            raw_f[i] = df
        if dl > 0.0:
            raw_l[i] = dl

    # Local adaptive threshold subtraction (+/- 200ms = +/- 10 hops)
    w_rad = 10
    ps_f = [0.0] * (n_ov + 1)
    ps_l = [0.0] * (n_ov + 1)
    for i in range(n_ov):
        ps_f[i + 1] = ps_f[i] + raw_f[i]
        ps_l[i + 1] = ps_l[i] + raw_l[i]

    env_f = [0.0] * n_ov
    env_l = [0.0] * n_ov
    for i in range(n_ov):
        lo = max(0, i - w_rad)
        hi = min(n_ov, i + w_rad + 1)
        cnt = float(hi - lo)
        vf = raw_f[i] - 0.92 * (ps_f[hi] - ps_f[lo]) / cnt
        vl = raw_l[i] - 0.92 * (ps_l[hi] - ps_l[lo]) / cnt
        env_f[i] = vf if vf > 0.0 else 0.0
        env_l[i] = vl if vl > 0.0 else 0.0

    nz = sorted(v for v in env_f if v > 1e-6)
    if len(nz) < 12:
        return [], [], 0.0
    p95 = nz[min(len(nz) - 1, int(0.95 * len(nz)))]
    mean_v = sum(env_f) / float(n_ov)
    sharpness = p95 / max(mean_v, 1e-5)
    inv_rms = 1.0 / max(math.sqrt(sum(v * v for v in nz) / float(len(nz))), 1e-6)
    env_f = [v * inv_rms for v in env_f]
    nz_l = [v for v in env_l if v > 1e-6]
    inv_l = (1.0 / max(math.sqrt(sum(v * v for v in nz_l) / float(len(nz_l))), 1e-6)) if nz_l else 0.0
    env_l = [v * inv_l for v in env_l]
    return env_f, env_l, sharpness


def _window_bpm_acf(
    seg: list[float],
    dt: float,
    min_bpm: float,
    max_bpm: float,
    guide_bpm: float,
) -> tuple[float, float]:
    """Estimate local BPM and periodicity SNR inside an 8s overlapping window."""
    m = len(seg)
    if m < 100:
        return guide_bpm, 0.0
    mu = sum(seg) / float(m)
    z = [x - mu for x in seg]
    e0 = sum(x * x for x in z)
    if e0 <= 1e-9:
        return guide_bpm, 0.0

    nfft = 1
    while nfft < 2 * m:
        nfft <<= 1
    buf = [complex(z[i], 0.0) if i < m else 0j for i in range(nfft)]
    _fft_complex(buf, inverse=False)
    for i in range(nfft):
        c = buf[i]
        buf[i] = complex(c.real * c.real + c.imag * c.imag, 0.0)
    _fft_complex(buf, inverse=True)

    max_lag = min(m // 2, int(60.0 / (max(40.0, min_bpm - 4.0) * dt)) * 2 + 4)
    acf = [buf[k].real / (e0 * (1.0 - k / float(m)) + 1e-9) if k < m else 0.0 for k in range(max_lag + 1)]

    def _interp(lf: float) -> float:
        lo = int(math.floor(lf))
        if lo < 1 or lo + 1 > max_lag:
            return 0.0
        f = lf - lo
        return acf[lo] * (1.0 - f) + acf[lo + 1] * f

    best_sc = -1e9
    best_b = guide_bpm
    b_lo = int(round(min_bpm * 2))
    b_hi = int(round(max_bpm * 2))
    for b2 in range(b_lo, b_hi + 1):
        bpm = b2 * 0.5
        lf = 60.0 / (bpm * dt)
        comb = _interp(lf) + 0.55 * _interp(lf * 2.0) + 0.20 * _interp(lf * 0.5)
        # Gentle continuity preference around guide_bpm (keeps octave locked without blocking 15% drift)
        dist = abs(math.log2(bpm / max(20.0, guide_bpm)))
        cont_w = math.exp(-0.5 * (dist / 0.35) ** 2)
        sc = comb * (0.85 + 0.15 * cont_w)
        if sc > best_sc:
            best_sc = sc
            best_b = bpm

    return best_b, max(0.0, best_sc)


def estimate_background_tempo_map(
    mix_stream: array.array,
    role_streams: dict[str, array.array],
    hint_bpm: float,
    ts_num: int = 4,
    ts_den: int = 4,
    duration_sec: Optional[float] = None,
    sr: int = CANONICAL_SR,
) -> TempoMap:
    """
    Automatic background adaptive beat, downbeat & variable-tempo estimator.
    Falls back cleanly to build_constant_tempo_map when rhythmic evidence is weak
    or when the performance is steady and aligned with hint_bpm.
    """
    dur = float(duration_sec) if duration_sec is not None else (len(mix_stream) / float(max(1, sr)))
    safe_hint = max(40.0, min(240.0, float(hint_bpm) if hint_bpm > 0 else 120.0))
    if dur < 6.0 or len(mix_stream) < sr * 4:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.5)

    # 1. Signal-validated multi-role onset envelope (40ms window / 20ms hop = 50 Hz)
    dt = 0.02
    role_priors = {"drum": 2.2, "bass": 1.2, "harmony": 0.9, "vocal": 0.6}
    chosen_envs: list[tuple[float, list[float], list[float], str]] = []

    for r, r_arr in role_streams.items():
        if r == "fx" or not r_arr:
            continue
        ef, el, sharp = _compute_overlapping_onset_env(r_arr, sr=sr, win_sec=0.04, hop_sec=dt)
        if ef and sharp >= 2.2:
            w = role_priors.get(r, 0.8) * min(3.0, sharp / 3.0)
            chosen_envs.append((w, ef, el, r))

    if not chosen_envs:
        ef, el, sharp = _compute_overlapping_onset_env(mix_stream, sr=sr, win_sec=0.04, hop_sec=dt)
        if not ef or sharp < 2.0:
            return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.35)
        chosen_envs.append((1.0, ef, el, "mix"))

    n_env = min(len(x[1]) for x in chosen_envs)
    tot_w = sum(x[0] for x in chosen_envs) or 1.0
    comb_f = [0.0] * n_env
    comb_l = [0.0] * n_env
    dom_role = max(chosen_envs, key=lambda x: x[0])[3]
    for w, ef, el, _ in chosen_envs:
        wn = w / tot_w
        for i in range(n_env):
            comb_f[i] += ef[i] * wn
            comb_l[i] += el[i] * wn

    # Require >= 0.45 rhythmic onset peaks/sec (prevents sustained sine/pad section steps from triggering)
    min_req_peaks = max(8, int(dur * 0.45))
    n_peaks = sum(1 for v in comb_f if v > 1.0)
    if n_peaks < min_req_peaks:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.35)

    # 2. Sliding-window local tempo curve (8.0s window, 2.0s hop = 75% overlap)
    win_f = int(round(8.0 / dt))
    hop_f = int(round(2.0 / dt))
    min_b = max(48.0, safe_hint * 0.68)
    max_b = min(260.0, safe_hint * 1.45)

    win_centers: list[int] = []
    win_bpms: list[float] = []
    win_snrs: list[float] = []

    if n_env < win_f:
        lb, snr = _window_bpm_acf(comb_f, dt, min_b, max_b, safe_hint)
        win_centers.append(n_env // 2)
        win_bpms.append(lb)
        win_snrs.append(snr)
    else:
        pos = 0
        guide = safe_hint
        while pos + win_f <= n_env:
            lb, snr = _window_bpm_acf(comb_f[pos : pos + win_f], dt, min_b, max_b, guide)
            win_centers.append(pos + win_f // 2)
            win_bpms.append(lb)
            win_snrs.append(snr)
            if snr > 0.30:
                guide = 0.7 * guide + 0.3 * lb
            pos += hop_f

    mean_snr = sum(win_snrs) / float(max(1, len(win_snrs)))
    if mean_snr < 0.42:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=min(0.42, mean_snr))

    # 3-window median smoothing suppresses isolated drum-fill jitter while keeping ramps/steps
    sm_bpms = list(win_bpms)
    if len(win_bpms) >= 3:
        for i in range(1, len(win_bpms) - 1):
            sm_bpms[i] = sorted(win_bpms[i - 1 : i + 2])[1]

    # Interpolate local_bpm per onset frame
    local_bpm = [sm_bpms[0]] * n_env
    if len(win_centers) >= 2:
        for k in range(len(win_centers) - 1):
            c0, c1 = win_centers[k], win_centers[k + 1]
            b0, b1 = sm_bpms[k], sm_bpms[k + 1]
            span = max(1, c1 - c0)
            for idx in range(c0, min(n_env, c1)):
                frac = (idx - c0) / float(span)
                local_bpm[idx] = b0 + frac * (b1 - b0)
        for idx in range(win_centers[-1], n_env):
            local_bpm[idx] = sm_bpms[-1]

    # 3. Ellis-style Viterbi / DP Beat Tracking
    dp = [0.0] * n_env
    back = [-1] * n_env
    alpha = 6.5
    for t in range(n_env):
        p_loc = 60.0 / (max(40.0, local_bpm[t]) * dt)
        p_min = max(4, int(round(0.60 * p_loc)))
        p_max = min(t, int(round(1.48 * p_loc)))
        best_prev = 0.0
        best_idx = -1
        for p in range(p_min, p_max + 1):
            cand = dp[t - p] - alpha * (math.log(p / p_loc) ** 2)
            if cand > best_prev:
                best_prev = cand
                best_idx = t - p
        dp[t] = comb_f[t] + best_prev
        back[t] = best_idx

    # Backtrack from strongest beat near the end
    tail_s = max(0, n_env - int(round(4.0 / dt)))
    end_t = max(range(tail_s, n_env), key=lambda i: dp[i])
    beat_frames: list[int] = []
    cur = end_t
    while cur >= 0:
        beat_frames.append(cur)
        cur = back[cur]
    beat_frames.reverse()

    if len(beat_frames) < 6:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.40)

    # 4. Downbeat / bar-phase inference using low-band (<220 Hz) + full-band accent
    beats_per_bar = max(1, int(round(float(ts_num) * (4.0 / max(1, int(ts_den))))))
    phase_scores = [0.0] * beats_per_bar
    for b_idx, fr in enumerate(beat_frames):
        lo = max(0, fr - 1)
        hi = min(n_env, fr + 2)
        low_pk = max(comb_l[lo:hi])
        full_pk = max(comb_f[lo:hi])
        phase_scores[b_idx % beats_per_bar] += 0.65 * low_pk + 0.35 * full_pk
    best_phase = max(range(beats_per_bar), key=lambda p: phase_scores[p])
    sorted_ps = sorted(phase_scores)
    phase_clarity = (
        (sorted_ps[-1] - sorted_ps[-2]) / max(sorted_ps[-1], 1e-6)
        if beats_per_bar >= 2 and sorted_ps[-1] > 1e-6
        else 0.0
    )

    # Convert beat_frames to BeatAnchors (first_downbeat normalized modulo bar or beat when phase unclear)
    first_db_idx = best_phase if best_phase < len(beat_frames) else 0
    est_beat_sec = 60.0 / max(20.0, sm_bpms[0])
    est_bar_sec = est_beat_sec * beats_per_bar
    if phase_clarity < 0.08:
        # Bar phase is ambiguous (e.g. four-on-the-floor equal beats): preserve beat-phase offset only
        first_db_idx = 0
        first_db_sec = (beat_frames[0] * dt) % est_beat_sec
        if est_beat_sec - first_db_sec < 0.08:
            first_db_sec = 0.0
        n_pre_beats = max(0, int(round((beat_frames[0] * dt - first_db_sec) / max(0.1, est_beat_sec))))
        q_shift = float(n_pre_beats)
    else:
        raw_first_db_t = beat_frames[first_db_idx] * dt
        first_db_sec = raw_first_db_t
        if est_bar_sec > 0.2:
            first_db_sec = first_db_sec % est_bar_sec
            if est_bar_sec - first_db_sec < 0.08:
                first_db_sec = 0.0
        n_pre_bars = max(0, int(round((raw_first_db_t - first_db_sec) / max(0.2, est_bar_sec))))
        q_shift = float(n_pre_bars * beats_per_bar)

    anchors: list[BeatAnchor] = []
    for k, fr in enumerate(beat_frames):
        t_s = fr * dt
        q_pos = float(k - first_db_idx) + q_shift
        anchors.append(
            BeatAnchor(
                time_sec=t_s,
                beat_position_qn=q_pos,
                is_downbeat=((k % beats_per_bar) == best_phase),
                onset_strength=float(comb_f[fr]),
                confidence=min(1.0, max(0.2, mean_snr)),
                source_role=dom_role,
            )
        )

    # 5. Piecewise tempo-curve fitting & sparsification (residual-bounded)
    # Build raw interval BPMs starting from anchors[first_db_idx:]
    active_anchors = [a for a in anchors if a.beat_position_qn >= 0.0]
    if len(active_anchors) < 4:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.42)

    raw_intervals: list[tuple[float, float, float]] = []  # (q_start, q_end, bpm_interval)
    for k in range(len(active_anchors) - 1):
        dt_k = active_anchors[k + 1].time_sec - active_anchors[k].time_sec
        dq_k = active_anchors[k + 1].beat_position_qn - active_anchors[k].beat_position_qn
        if dt_k > 0.15 and dq_k > 0.0:
            raw_intervals.append((active_anchors[k].beat_position_qn, active_anchors[k + 1].beat_position_qn, 60.0 * dq_k / dt_k))

    if not raw_intervals:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=0.42)

    # Greedy residual-bounded piecewise segmentation (max_residual_ms = 24ms, min 4 beats per segment)
    events: list[TempoEvent] = []
    i = 0
    n_int = len(raw_intervals)
    t_cur = first_db_sec
    while i < n_int:
        q_start_seg = 0.0 if i == 0 else active_anchors[i].beat_position_qn
        t_start_seg = first_db_sec if i == 0 else t_cur
        best_j = min(n_int, i + 4)
        for j in range(min(n_int, i + 4), n_int + 1):
            t_end = active_anchors[j].time_sec
            dq_tot = active_anchors[j].beat_position_qn - q_start_seg
            if t_end <= t_start_seg or dq_tot <= 0.0:
                continue
            cand_bpm = 60.0 * dq_tot / (t_end - t_start_seg)
            # Measure max timing residual against all anchors in [i..j]
            max_err_ms = 0.0
            for m_idx in range(i, j + 1):
                t_pred = t_start_seg + (active_anchors[m_idx].beat_position_qn - q_start_seg) * (60.0 / cand_bpm)
                err_ms = abs(t_pred - active_anchors[m_idx].time_sec) * 1000.0
                if err_ms > max_err_ms:
                    max_err_ms = err_ms
            if max_err_ms <= 24.0:
                best_j = j
            else:
                break
        t_end = active_anchors[best_j].time_sec
        dq_tot = active_anchors[best_j].beat_position_qn - q_start_seg
        seg_bpm = round(max(40.0, min(240.0, 60.0 * dq_tot / max(0.1, t_end - t_start_seg))), 3)
        events.append(TempoEvent(q_start_seg, seg_bpm, "step", min(1.0, mean_snr), "detected"))
        t_cur = t_start_seg + dq_tot * (60.0 / seg_bpm)
        i = best_j

    bpms_ev = [e.bpm_qn for e in events]
    min_ev_bpm = min(bpms_ev)
    max_ev_bpm = max(bpms_ev)
    mean_ev_bpm = sum(bpms_ev) / float(len(bpms_ev))
    bpm_spread_pct = (max_ev_bpm - min_ev_bpm) / max(1.0, mean_ev_bpm)
    hint_dev_pct = max(abs(b - safe_hint) / safe_hint for b in bpms_ev)

    # Compute mean residual on active_anchors
    tmap_cand = TempoMap(
        beat_anchors=anchors,
        tempo_events=events,
        meter_events=[MeterEvent(0.0, max(1, int(ts_num)), max(1, int(ts_den)), min(1.0, 0.5 + phase_clarity), "detected")],
        project_start_sec=first_db_sec,
        first_downbeat_sec=first_db_sec,
        duration_sec=dur,
        global_confidence=min(0.98, max(0.35, mean_snr * 0.95)),
        source="audio_estimate",
        is_variable_tempo=(bpm_spread_pct >= 0.022),
        tempo_range_bpm=(min_ev_bpm, max_ev_bpm),
        downbeat_offset_sec=first_db_sec,
        mean_residual_ms=0.0,
    )
    res_list = [abs(beat_position_to_time(a.beat_position_qn, tmap_cand) - a.time_sec) * 1000.0 for a in active_anchors]
    mean_res_ms = sum(res_list) / float(max(1, len(res_list)))
    tmap_cand.mean_residual_ms = mean_res_ms

    # Penalize confidence if fit residual is noisy
    fit_q = max(0.0, min(1.0, 1.0 - (mean_res_ms - 12.0) / 45.0))
    tmap_cand.global_confidence = round(min(0.98, max(0.25, 0.65 * min(1.0, mean_snr) + 0.35 * fit_q)), 4)

    # Safety Gate: don't perturb steady aligned DAW projects due to microtiming
    if tmap_cand.global_confidence < 0.48:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, source="daw_map", confidence=tmap_cand.global_confidence)

    if hint_dev_pct < 0.015 and bpm_spread_pct < 0.020 and first_db_sec < 0.08:
        return build_constant_tempo_map(safe_hint, dur, ts_num, ts_den, first_downbeat_sec=0.0, source="hybrid", confidence=tmap_cand.global_confidence)

    if tmap_cand.is_variable_tempo:
        tmap_cand.warnings.append(f"Background adaptive tempo map active ({min_ev_bpm:.1f}–{max_ev_bpm:.1f} BPM).")
    elif abs(mean_ev_bpm - safe_hint) / safe_hint >= 0.018:
        tmap_cand.warnings.append(f"Audio tempo (~{mean_ev_bpm:.1f} BPM) differs from project BPM ({safe_hint:.1f}); adaptive grid applied.")
    if first_db_sec >= 0.08:
        tmap_cand.warnings.append(f"Leading downbeat offset detected (+{int(round(first_db_sec * 1000))} ms).")

    return tmap_cand
