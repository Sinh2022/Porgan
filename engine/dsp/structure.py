import array
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

from engine.core.classifier import classify_track
from engine.dsp.silence import _parse_wav_header

SECTION_COLORS: dict[str, str] = {
    "INTRO": "#64748B",
    "VERSE": "#38BDF8",
    "PRE": "#A78BFA",
    "CHORUS": "#F97316",
    "POST": "#FBBF24",
    "BRIDGE": "#EC4899",
    "FINAL CHORUS": "#EF4444",
    "OUTRO": "#6366F1",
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "start_bar": int(self.start_bar),
            "end_bar": int(self.end_bar),
            "start_sec": round(float(self.start_sec), 4),
            "end_sec": round(float(self.end_sec), 4),
            "color_hex": self.color_hex,
            "energy": round(float(self.energy), 4),
            "stem_density": round(float(self.stem_density), 4),
        }


def section_color_for(label: str) -> str:
    return SECTION_COLORS.get((label or "").strip().upper(), "#64748B")


def _bus_role(bus_name: str, track_name: str) -> str:
    b = (bus_name or "").upper()
    if not b:
        b = (classify_track(track_name, group_vocals=True) or "FX BUS").upper()
    if "DRUM" in b or "PERC" in b:
        return "drum"
    if "BASS" in b:
        return "bass"
    if "VOCAL" in b:
        return "vocal"
    if "FX" in b:
        return "fx"
    return "harmony"


def _decode_decimated_mono(
    chunk: bytes,
    afmt: int,
    nch: int,
    ba: int,
    bps: int,
    elem_stride: int,
) -> list[float]:
    usable = len(chunk) - (len(chunk) % ba)
    if usable <= 0:
        return []
    if len(chunk) != usable:
        chunk = chunk[:usable]
    if afmt == 3 and bps == 32:
        a = array.array("f")
        a.frombytes(chunk)
        return list(a[::elem_stride])
    if afmt == 3 and bps == 64:
        a = array.array("d")
        a.frombytes(chunk)
        return list(a[::elem_stride])
    if afmt == 1 and bps == 16:
        a = array.array("h")
        a.frombytes(chunk)
        inv = 1.0 / 32768.0
        return [x * inv for x in a[::elem_stride]]
    if afmt == 1 and bps == 32:
        a = array.array("i")
        a.frombytes(chunk)
        inv = 1.0 / 2147483648.0
        return [x * inv for x in a[::elem_stride]]
    if afmt == 1 and bps == 24:
        step = 3 * elem_stride
        inv = 1.0 / 8388608.0
        mv = memoryview(chunk)
        return [
            int.from_bytes(mv[idx : idx + 3], "little", signed=True) * inv
            for idx in range(0, usable - 2, step)
        ]
    return []


def _read_bar_decimated_mono(
    f,
    afmt: int,
    nch: int,
    sr: int,
    ba: int,
    bps: int,
    data_off: int,
    data_sz: int,
    bar_sec: float,
    target_sr: float = 6000.0,
) -> tuple[list[float], list[list[float]]]:
    """
    Stream WAV in 1-bar chunks, decimated to ~target_sr mono.
    Returns (bar_rms_db_list, bar_mono_samples_list).
    """
    total_frames = data_sz // ba
    if total_frames <= 0 or bar_sec <= 0.0:
        return [], []

    frame_stride = max(1, int(round(sr / target_sr)))
    elem_stride = frame_stride * nch
    bar_frames = max(1, int(round(bar_sec * sr)))
    n_bars = max(1, int(math.ceil(total_frames / float(bar_frames))))

    bar_rms_db: list[float] = []
    bar_samples: list[list[float]] = []

    f.seek(data_off)
    rem_bytes = data_sz

    for _ in range(n_bars):
        want_bytes = min(rem_bytes, bar_frames * ba)
        if want_bytes <= 0:
            break
        chunk = f.read(want_bytes)
        if not chunk:
            break
        rem_bytes -= len(chunk)
        mono = _decode_decimated_mono(chunk, afmt, nch, ba, bps, elem_stride)
        if not mono:
            bar_rms_db.append(-100.0)
            bar_samples.append([])
            continue

        sq_sum = 0.0
        for x in mono:
            sq_sum += x * x
        rms = math.sqrt(sq_sum / len(mono))
        db = 20.0 * math.log10(max(rms, 1e-6))
        bar_rms_db.append(db)
        bar_samples.append(mono)

    return bar_rms_db, bar_samples


def _read_timeline_bar_decimated_mono(
    f,
    afmt: int,
    nch: int,
    sr: int,
    ba: int,
    bps: int,
    data_off: int,
    data_sz: int,
    bar_sec: float,
    clip_spans: list[tuple[float, float, float]],
    target_sr: float = 6000.0,
) -> tuple[list[float], list[list[float]]]:
    """
    Read WAV according to actual timeline clip_spans [(start_sec, end_sec, offset_sec)],
    returning bar-indexed decimated mono audio matching the DAW timeline.
    """
    total_frames = data_sz // ba
    if total_frames <= 0 or bar_sec <= 0.0 or not clip_spans:
        return [], []

    max_end = max(float(e) for _, e, _ in clip_spans)
    if max_end <= 0.0:
        return [], []

    frame_stride = max(1, int(round(sr / target_sr)))
    elem_stride = frame_stride * nch
    bar_dec_len = max(1, int(round((bar_sec * sr) / float(frame_stride))))
    n_bars = max(1, int(math.ceil(max_end / bar_sec)))

    bar_rms_db: list[float] = []
    bar_samples: list[list[float]] = []

    for b in range(n_bars):
        b_s = b * bar_sec
        b_e = (b + 1) * bar_sec
        buf = [0.0] * bar_dec_len
        has_audio = False

        for cs, ce, coff in clip_spans:
            ov_s = max(b_s, float(cs))
            ov_e = min(b_e, float(ce))
            if ov_e <= ov_s + 1e-5:
                continue
            src_s = float(coff) + (ov_s - float(cs))
            src_e = float(coff) + (ov_e - float(cs))
            sf0 = max(0, min(total_frames, int(round(src_s * sr))))
            sf1 = max(sf0, min(total_frames, int(round(src_e * sr))))
            if sf1 <= sf0:
                continue
            f.seek(data_off + sf0 * ba)
            chunk = f.read((sf1 - sf0) * ba)
            dec = _decode_decimated_mono(chunk, afmt, nch, ba, bps, elem_stride)
            if not dec:
                continue
            dst_i = max(0, min(bar_dec_len - 1, int(round(((ov_s - b_s) / bar_sec) * bar_dec_len))))
            copy_n = min(len(dec), bar_dec_len - dst_i)
            for k in range(copy_n):
                buf[dst_i + k] += dec[k]
            has_audio = True

        if not has_audio:
            bar_rms_db.append(-100.0)
            bar_samples.append([])
        else:
            sq_sum = sum(x * x for x in buf)
            rms = math.sqrt(sq_sum / len(buf))
            bar_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))
            bar_samples.append(buf)

    return bar_rms_db, bar_samples


# Precompute 4 octaves of MIDI note frequencies (C2..B5 = MIDI 36..83)
_CHROMA_FREQS: list[tuple[int, float]] = [
    (midi % 12, 440.0 * (2.0 ** ((midi - 69) / 12.0)))
    for midi in range(36, 84)
]


def _compute_bar_chroma_and_brightness(samples: list[float], eff_sr: float) -> tuple[list[float], float]:
    """Compute 12-bin L2-normalized Goertzel chroma + high-frequency brightness ratio."""
    if not samples or eff_sr <= 200.0:
        return [0.0] * 12, 0.0

    # Down-select up to 1536 evenly spaced samples across the bar for fast Goertzel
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

    # Brightness: ratio of 1st-order difference RMS to total RMS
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

    # Apply Hann window for cleaner chroma peaks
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


def _l2_normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    if n <= 1e-12:
        return [0.0] * len(vec)
    return [x / n for x in vec]


def _checkerboard_novelty(ssm: list[list[float]], b: int, half_w: int) -> float:
    n = len(ssm)
    if b < half_w or b + half_w > n:
        return 0.0
    sigma = max(1.0, half_w * 0.5)
    same_sum = 0.0
    same_w = 0.0
    cross_sum = 0.0
    cross_w = 0.0
    for di in range(-half_w, half_w):
        i = b + di
        if i < 0 or i >= n:
            continue
        gi = math.exp(-(di + 0.5) ** 2 / (2.0 * sigma * sigma))
        for dj in range(-half_w, half_w):
            j = b + dj
            if j < 0 or j >= n:
                continue
            w = gi * math.exp(-(dj + 0.5) ** 2 / (2.0 * sigma * sigma))
            val = ssm[i][j]
            if (di < 0 and dj < 0) or (di >= 0 and dj >= 0):
                same_sum += w * val
                same_w += w
            else:
                cross_sum += w * val
                cross_w += w
    if same_w <= 0.0 or cross_w <= 0.0:
        return 0.0
    return max(0.0, (same_sum / same_w) - (cross_sum / cross_w))


def _band_and_flux_features(
    samples: list[float],
    fs: float,
) -> tuple[list[float], list[float], float, float, float, float, float]:
    """
    Pure-Python 6-band spectral log-energy + relative spectral shape + 3-band percussive onset flux.
    Cutoffs: 120, 280, 750, 1800, 4200 Hz (clamped safely below Nyquist).
    """
    n = len(samples)
    if n < 8 or fs < 800.0:
        return [-80.0] * 6, [0.0] * 6, 0.0, 0.0, 0.0, -80.0, -80.0

    q = max(1, n // 4)
    seg0 = samples[:q]
    seg3 = samples[3 * q :]
    beat1_db = 10.0 * math.log10(max(sum(x * x for x in seg0) / max(1, len(seg0)), 1e-10))
    beat4_db = 10.0 * math.log10(max(sum(x * x for x in seg3) / max(1, len(seg3)), 1e-10))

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
    return bands_db, rel_bands, flx_tot, flx_low, flx_hi, beat1_db, beat4_db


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


def detect_song_structure(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> list[SongSection]:
    """
    Analyze single-mix or multi-stem WAV tracks in pure Python and detect musical Song Structure
    markers (INTRO, VERSE, PRE, CHORUS, POST, BRIDGE, FINAL CHORUS, OUTRO)
    snapped to integer DAW bars.
    """
    if not wav_items or bpm <= 0.0:
        return []

    bar_sec = (60.0 / float(bpm)) * max(1, int(time_sig_num)) * (4.0 / max(1, int(time_sig_den)))
    if bar_sec <= 0.0:
        return []

    # Normalize inputs into [{"wav_path", "bus", "name", "clip_spans"}]
    normalized_items: list[dict[str, Any]] = []
    seen_keys: set[tuple] = set()
    for it in wav_items:
        if isinstance(it, str):
            wp = it
            nm = os.path.splitext(os.path.basename(wp))[0]
            bs = classify_track(nm, group_vocals=True) or "FX BUS"
            spans: list[tuple[float, float, float]] = []
        elif isinstance(it, dict):
            wp = str(it.get("wav_path") or it.get("path") or "")
            nm = str(it.get("name") or os.path.splitext(os.path.basename(wp))[0])
            bs = str(it.get("bus") or "")
            raw_spans = it.get("clip_spans") or []
            spans = [(float(s), float(e), float(o)) for s, e, o in raw_spans if float(e) > float(s)]
        else:
            continue
        if not wp or not os.path.isfile(wp):
            continue
        norm_p = os.path.normcase(os.path.abspath(wp))
        dedup_k = (norm_p, tuple(spans))
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)
        normalized_items.append({"wav_path": wp, "bus": bs, "name": nm, "clip_spans": spans})

    if not normalized_items:
        return []

    target_sr = 8000.0 if len(normalized_items) <= 4 else (5000.0 if len(normalized_items) <= 12 else 3600.0)
    stem_bars_db: list[list[float]] = []
    stem_core_db: list[list[float]] = []
    stem_roles: list[str] = []
    mix_bars: list[list[float]] = []
    eff_sr_ref = target_sr
    max_bars = 0

    from engine.dsp.audio_convert import ensure_readable_wav

    for item in normalized_items:
        resolved_path = ensure_readable_wav(item["wav_path"]) or item["wav_path"]
        try:
            with open(resolved_path, "rb") as f:
                parsed = _parse_wav_header(f)
                if parsed is None:
                    continue
                afmt, nch, sr, ba, bps, data_off, data_sz = parsed
                stride = max(1, int(round(sr / target_sr)))
                eff_sr_ref = sr / float(stride)
                if item["clip_spans"]:
                    b_db, b_samp = _read_timeline_bar_decimated_mono(
                        f, afmt, nch, sr, ba, bps, data_off, data_sz, bar_sec, item["clip_spans"], target_sr=target_sr
                    )
                else:
                    b_db, b_samp = _read_bar_decimated_mono(
                        f, afmt, nch, sr, ba, bps, data_off, data_sz, bar_sec, target_sr=target_sr
                    )
        except OSError:
            continue

        if not b_db:
            continue
        stem_bars_db.append(b_db)
        stem_core_db.append([_stem_core_db(s) for s in b_samp])
        stem_roles.append(_bus_role(item["bus"], item["name"]))
        if len(b_db) > max_bars:
            max_bars = len(b_db)
        while len(mix_bars) < len(b_samp):
            mix_bars.append([])
        for bi, samp in enumerate(b_samp):
            if not mix_bars[bi]:
                mix_bars[bi] = list(samp)
            else:
                mb = mix_bars[bi]
                ml = min(len(mb), len(samp))
                for k in range(ml):
                    mb[k] += samp[k]
                if len(samp) > ml:
                    mb.extend(samp[ml:])

    n_stems = len(stem_bars_db)
    if n_stems == 0 or max_bars == 0:
        return []

    # Pad shorter stems with -100 dB
    for s_db, c_db in zip(stem_bars_db, stem_core_db):
        if len(s_db) < max_bars:
            pad_len = max_bars - len(s_db)
            s_db.extend([-100.0] * pad_len)
            c_db.extend([-100.0] * pad_len)

    # Per-stem active threshold based on its own 75th percentile of core dB
    stem_thresh: list[float] = []
    for c_db in stem_core_db:
        active_vals = sorted([d for d in c_db if d > -65.0])
        if active_vals:
            p75 = active_vals[int(0.75 * (len(active_vals) - 1))]
            stem_thresh.append(max(-54.0, p75 - 16.0))
        else:
            stem_thresh.append(-54.0)

    # Relative silence / reverb-tail trimming across combined stems
    bar_tot_db = [
        10.0 * math.log10(max(1e-10, sum(10.0 ** (max(-90.0, stem_bars_db[s][b]) / 10.0) for s in range(n_stems))))
        for b in range(max_bars)
    ]
    active_bar_dbs = sorted(d for d in bar_tot_db if d > -65.0)
    song_p50_db = active_bar_dbs[len(active_bar_dbs) // 2] if active_bar_dbs else -40.0
    tail_floor_db = max(-54.0, song_p50_db - 24.0)

    last_active_bar = 0
    for b in range(max_bars):
        if bar_tot_db[b] > tail_floor_db:
            last_active_bar = b
    n_bars = last_active_bar + 1

    first_active_bar = 0
    for b in range(n_bars):
        if bar_tot_db[b] > tail_floor_db:
            first_active_bar = b
            break
    song_start_bar = first_active_bar if (first_active_bar >= 2 or (first_active_bar == 1 and bar_tot_db[0] <= -60.0)) else 0

    is_halftime = bpm < 85.0
    eff_scale = 2 if is_halftime else 1
    eff_bars_total = (n_bars - song_start_bar) * eff_scale

    if eff_bars_total < 8:
        end_sec = n_bars * bar_sec
        return [
            SongSection(
                label="INTRO",
                start_bar=song_start_bar + 1,
                end_bar=n_bars + 1,
                start_sec=song_start_bar * bar_sec,
                end_sec=end_sec,
                color_hex=section_color_for("INTRO"),
                energy=0.7,
                stem_density=0.7,
            )
        ]

    # Build per-bar acoustic & stem features
    bar_energy_db: list[float] = []
    bar_density: list[float] = []
    bar_role_db: dict[str, list[float]] = {r: [] for r in ("drum", "bass", "vocal", "harmony", "fx")}
    bar_bands: list[list[float]] = []
    bar_rel_bands: list[list[float]] = []
    bar_flux: list[tuple[float, float, float]] = []
    bar_beat1: list[float] = []
    bar_beat4: list[float] = []
    bar_chroma: list[list[float]] = []
    bar_act_raw: list[list[float]] = []

    has_vocal_stem = any(r == "vocal" for r in stem_roles)
    has_drum_stem = any(r == "drum" for r in stem_roles)

    for b in range(n_bars):
        act_row: list[float] = []
        role_sq: dict[str, float] = {r: 0.0 for r in bar_role_db}
        tot_sq = 0.0
        act_cnt = 0
        for s in range(n_stems):
            cdb = stem_core_db[s][b]
            is_act = 1.0 if cdb >= stem_thresh[s] else 0.0
            act_cnt += 1 if is_act > 0.5 else 0
            soft = max(0.0, min(1.0, (cdb + 55.0) / 45.0))
            act_row.append(0.70 * is_act + 0.30 * soft)
            lin_sq = 10.0 ** (max(-90.0, cdb) / 10.0)
            tot_sq += lin_sq
            role_sq[stem_roles[s]] += lin_sq

        bar_act_raw.append(act_row)
        bar_density.append(act_cnt / float(n_stems))
        bar_energy_db.append(10.0 * math.log10(max(tot_sq, 1e-10)))
        for r in bar_role_db:
            bar_role_db[r].append(10.0 * math.log10(max(role_sq[r], 1e-10)))

        samp = mix_bars[b] if b < len(mix_bars) else []
        bdb, rb, ft, fl, fh, b1, b4 = _band_and_flux_features(samp, eff_sr_ref)
        bar_bands.append(bdb)
        bar_rel_bands.append(rb)
        bar_flux.append((ft, fl, fh))
        bar_beat1.append(b1)
        bar_beat4.append(b4)

        ch, _br = _compute_bar_chroma_and_brightness(samp, eff_sr_ref)
        bar_chroma.append(ch)

    # Normalize global energy 0..1 over active bars (robust p05..p95 of dB)
    active_e = sorted(bar_energy_db[song_start_bar:n_bars])
    e_lo = active_e[max(0, int(0.05 * len(active_e)))]
    e_hi = active_e[min(len(active_e) - 1, int(0.95 * len(active_e)))]
    e_span = max(3.0, e_hi - e_lo)
    norm_energy = [max(0.0, min(1.0, (e - e_lo) / e_span)) for e in bar_energy_db]

    # Z-score continuous features across active bars so constant stems never dilute SSM contrast
    z_energy = _zscore_series(bar_energy_db, song_start_bar, n_bars)
    z_bands = [_zscore_series([bar_bands[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(6)]
    z_rel = [_zscore_series([bar_rel_bands[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(6)]
    z_flux = [_zscore_series([bar_flux[b][k] for b in range(n_bars)], song_start_bar, n_bars) for k in range(3)]
    z_roles = {r: _zscore_series(bar_role_db[r], song_start_bar, n_bars) for r in ("drum", "bass", "vocal", "harmony", "fx")}
    z_stems = [_zscore_series([bar_act_raw[b][s] for b in range(n_bars)], song_start_bar, n_bars) for s in range(n_stems)]

    # 3-bar locally smoothed chroma captures harmonic progression context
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
        w_stem = 0.0
        w_role = 0.0
        w_band = 1.35 / math.sqrt(6.0)
        w_rel = 1.45 / math.sqrt(6.0)
        w_flux = 0.75 / math.sqrt(3.0)
        w_eng = 0.90
        w_ch = 0.90 / math.sqrt(12.0)
    else:
        w_stem = 1.65 / math.sqrt(max(1, n_stems))
        w_role = 1.35 / math.sqrt(5.0)
        w_band = 0.95 / math.sqrt(6.0)
        w_rel = 0.85 / math.sqrt(6.0)
        w_flux = 0.45 / math.sqrt(3.0)
        w_eng = 0.75
        w_ch = 0.85 / math.sqrt(12.0)

    bar_vecs: list[list[float]] = []
    for b in range(n_bars):
        vec: list[float] = []
        if w_stem > 0.0:
            vec.extend(z_stems[s][b] * w_stem for s in range(n_stems))
        if w_role > 0.0:
            vec.extend(z_roles[r][b] * w_role for r in ("drum", "bass", "vocal", "harmony", "fx"))
        vec.extend(z_bands[k][b] * w_band for k in range(6))
        vec.extend(z_rel[k][b] * w_rel for k in range(6))
        vec.extend(z_flux[k][b] * w_flux for k in range(3))
        vec.append(z_energy[b] * w_eng)
        vec.extend(z_chroma[pc][b] * w_ch for pc in range(12))
        bar_vecs.append(_l2_normalize(vec))

    # Signed cosine SSM preserves negative off-diagonal contrast for checkerboard novelty
    ssm = [[0.0] * n_bars for _ in range(n_bars)]
    for i in range(n_bars):
        ssm[i][i] = 1.0
        vi = bar_vecs[i]
        for j in range(i + 1, n_bars):
            sim = _cosine_sim(vi, bar_vecs[j])
            ssm[i][j] = sim
            ssm[j][i] = sim

    # Multi-scale boundary novelty
    w_role_win = max(1, 2 // eff_scale)
    w_ch_short = max(2, 4 // eff_scale)
    w_ch_long = max(3, 8 // eff_scale)
    w_spec = max(2, 4 // eff_scale)
    novelty = [0.0] * (n_bars + 1)

    role_weights = {"drum": 1.6, "bass": 1.5, "vocal": 1.6, "harmony": 1.0, "fx": 0.7}
    stem_denom = sum(role_weights[r] for r in stem_roles) or 1.0

    for b in range(song_start_bar + 1, n_bars):
        cb_s = _checkerboard_novelty(ssm, b, w_ch_short)
        cb_l = _checkerboard_novelty(ssm, b, w_ch_long)
        cb = 0.55 * cb_s + 0.45 * cb_l

        l0 = max(song_start_bar, b - w_role_win)
        r1 = min(n_bars, b + w_role_win)
        stem_chg = 0.0
        if not is_single_mix:
            sc_sum = 0.0
            for s in range(n_stems):
                l_act = sum(1.0 for k in range(l0, b) if stem_core_db[s][k] >= stem_thresh[s]) / float(b - l0)
                r_act = sum(1.0 for k in range(b, r1) if stem_core_db[s][k] >= stem_thresh[s]) / float(r1 - b)
                sc_sum += abs(r_act - l_act) * role_weights[stem_roles[s]]
            stem_chg = sc_sum / stem_denom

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

        edge_dist = max(0.0, 1.0 - ssm[b - 1][b]) * 0.5
        db_impact = max(0.0, (bar_beat1[b] - bar_beat4[b - 1]) / 12.0)

        lc = [sum(bar_chroma[k][pc] for k in range(ls0, b)) / float(b - ls0) for pc in range(12)]
        rc = [sum(bar_chroma[k][pc] for k in range(b, rs1)) / float(rs1 - b) for pc in range(12)]
        c_jump = max(0.0, 1.0 - _cosine_sim(lc, rc))

        if is_single_mix:
            novelty[b] = 1.9 * cb + 1.5 * spec_chg + 0.65 * edge_dist + 0.35 * db_impact + 0.55 * c_jump
        else:
            novelty[b] = 1.6 * cb + 1.45 * stem_chg + 0.85 * spec_chg + 0.45 * edge_dist + 0.25 * db_impact + 0.45 * c_jump

    raw_nov = list(novelty)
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

    def _length_prior(len_eff: int) -> float:
        if len_eff == 8:
            return 0.0
        if len_eff == 16:
            return 0.12
        if len_eff == 12:
            return 0.28
        if len_eff == 4:
            return 0.45 if eff_bars_total > 24 else 0.15
        if len_eff in (6, 10, 14):
            return 0.85
        if len_eff > 16:
            return 0.65 + 0.08 * (len_eff - 16)
        return 1.35

    # Global Optimal Dynamic Programming Segmentation
    min_daw = max(1, 4 // eff_scale)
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
                + _length_prior(len_eff)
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

    if not bounds:
        return []

    # Build physical segment descriptors + iterative post-DP homogeneous merge
    song_p95_db = e_hi
    has_bass_stem = any(r == "bass" for r in stem_roles)
    vocal_indices = [s for s in range(n_stems) if stem_roles[s] == "vocal"]
    drum_indices = [s for s in range(n_stems) if stem_roles[s] == "drum"]
    bass_indices = [s for s in range(n_stems) if stem_roles[s] == "bass"]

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
            if vocal_indices
            else 0.0
        )
        drum_act = (
            sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in drum_indices)) / float(ln)
            if drum_indices
            else 0.0
        )
        bass_act = (
            sum(1.0 for b in range(s_bar, e_bar) if any(stem_core_db[s][b] >= stem_thresh[s] for s in bass_indices)) / float(ln)
            if bass_indices
            else 0.0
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
        intensity = (
            max(0.0, min(1.0, 0.45 * mean_e + 0.35 * ((mean_hi + 2.0) / 4.0) + 0.20 * ((mean_bz + 2.0) / 4.0)))
            if is_single_mix
            else mean_e
        )
        total_span = float(max(1, n_bars - song_start_bar))
        return {
            "s": s_bar,
            "e": e_bar,
            "eff_len": ln * eff_scale,
            "energy": mean_e,
            "phys_energy": phys_energy,
            "intensity": intensity,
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
            "label": "",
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

    n_segs = len(seg_infos)
    if n_segs == 1:
        s0 = seg_infos[0]
        return [
            SongSection(
                label="VERSE",
                start_bar=s0["s"] + 1,
                end_bar=s0["e"] + 1,
                start_sec=s0["s"] * bar_sec,
                end_sec=s0["e"] * bar_sec,
                color_hex=section_color_for("VERSE"),
                energy=s0["energy"],
                stem_density=s0["density"],
            )
        ]

    def _seg_phys_sim(a: dict[str, Any], b: dict[str, Any]) -> float:
        d_rms = abs(a["rms_db"] - b["rms_db"])
        d_rel = sum(abs(x - y) for x, y in zip(a["rel_band_db"], b["rel_band_db"])) / 6.0
        c_sim = _cosine_sim(a["chroma"], b["chroma"])
        v_sim = _cosine_sim(a["vec"], b["vec"])
        phys_close = 1.0 - min(1.0, (d_rms / 5.0 + d_rel / 4.0) * 0.5)
        return 0.40 * v_sim + 0.30 * c_sim + 0.30 * phys_close

    # Average-linkage clustering of repeating sections via physical + z-scored similarity >= 0.62
    clusters: list[list[int]] = []
    seg_cluster = [-1] * n_segs
    for idx in range(n_segs):
        best_c = -1
        best_sim = 0.62
        for cid, members in enumerate(clusters):
            if any(abs(seg_infos[idx]["rms_db"] - seg_infos[m]["rms_db"]) > 3.0 for m in members):
                continue
            sim = sum(_seg_phys_sim(seg_infos[idx], seg_infos[m]) for m in members) / len(members)
            if sim >= best_sim:
                best_sim = sim
                best_c = cid
        if best_c == -1:
            best_c = len(clusters)
            clusters.append([])
        clusters[best_c].append(idx)
        seg_cluster[idx] = best_c

    rms_vals = [s["rms_db"] for s in seg_infos]
    hi_vals = [s["hi_db"] for s in seg_infos]
    den_vals = [s["density"] for s in seg_infos]
    rms_range = max(rms_vals) - min(rms_vals)
    hi_range = max(hi_vals) - min(hi_vals)
    dens_range = max(den_vals) - min(den_vals)
    song_mean_hi = sum(hi_vals) / len(hi_vals)
    has_chorus_contrast = (rms_range >= 1.8) or (hi_range >= 2.0) or (dens_range >= 0.18)

    # 1. Identify CHORUS cluster & FINAL CHORUS (only when real musical contrast exists)
    ch_mean_db = max(rms_vals)
    ch_mean_hi = max(hi_vals)
    ch_mean_low = max(s["low_db"] for s in seg_infos)
    ch_mean_den = max(den_vals)
    ch_mean_chroma = seg_infos[0]["chroma"]
    ch_mean_e = 0.7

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
            rep_bonus = 0.18 if len(members) >= 2 else 0.0
            len_bonus = 0.10 if m_len >= 8 else (-0.22 if m_len <= 4 else 0.0)
            if is_single_mix:
                sc = 0.50 * m_phys_e + 0.30 * m_hi_rel + 0.20 * (sum(seg_infos[m]["energy"] for m in members) / len(members)) + rep_bonus + len_bonus
            else:
                voc_b = 0.10 * m_vo_act if has_vocal_stem else 0.0
                drm_b = 0.14 * m_dr_act if has_drum_stem else 0.0
                sc = 0.45 * m_phys_e + 0.30 * m_den + drm_b + voc_b + rep_bonus + len_bonus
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
        ch_mean_e = sum(seg_infos[m]["energy"] for m in ch_members) / len(ch_members)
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

    # 2. Identify OUTRO first (so trailing outro doesn't spoof matches_later_verse for INTRO)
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
        if softer or sparser or fading:
            sk["label"] = "OUTRO"
            if last_ch_idx == -1:
                break
            k_out -= 1
        else:
            break

    # 3. Identify INTRO (strictly evidence-gated on seg_0)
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
            if (vocal_intro or sparse_intro or soft_intro or swell_intro) and not (
                matches_later_verse and not vocal_intro and not sparse_intro
            ):
                s0["label"] = "INTRO"

    # 4. Identify BRIDGE (strictly between earlier Chorus and a returning Chorus/Final Chorus)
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
                    si["label"] = "BRIDGE"

    # 5. Identify PRE-CHORUS (strictly requires preceding VERSE/BRIDGE + real lift)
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

    # 6. Identify POST-CHORUS (strictly short turnaround/hook between non-final CHORUS and following VERSE/BRIDGE)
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

    # 7. Remaining unlabeled sections -> VERSE
    for s in seg_infos:
        if not s["label"]:
            s["label"] = "VERSE"

    # 8. Merge consecutive identical labels (never merge CHORUS + FINAL CHORUS)
    merged: list[dict[str, Any]] = []
    for s in seg_infos:
        if merged and merged[-1]["label"] == s["label"]:
            prev = merged[-1]
            tot_l = prev["e"] - prev["s"] + (s["e"] - s["s"])
            prev["energy"] = (prev["energy"] * (prev["e"] - prev["s"]) + s["energy"] * (s["e"] - s["s"])) / max(1, tot_l)
            prev["density"] = (prev["density"] * (prev["e"] - prev["s"]) + s["density"] * (s["e"] - s["s"])) / max(1, tot_l)
            prev["e"] = s["e"]
            prev["eff_len"] += s["eff_len"]
        else:
            merged.append(dict(s))

    return [
        SongSection(
            label=s["label"],
            start_bar=s["s"] + 1,
            end_bar=s["e"] + 1,
            start_sec=s["s"] * bar_sec,
            end_sec=s["e"] * bar_sec,
            color_hex=section_color_for(s["label"]),
            energy=s["energy"],
            stem_density=s["density"],
        )
        for s in merged
    ]
