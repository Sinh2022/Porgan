"""
Canonical Audio Decoding, Anti-Aliased Resampling & DAW Arrangement Timeline Model.

Phase 0 (P0) foundation for Porgan DSP:
- Decodes all channels cleanly (mono, stereo, 5.1, arbitrary N-channel) across
  16/24/32-bit PCM and 32/64-bit IEEE float WAVs.
- Channel-aware, energy-preserving, phase-cancellation-safe downmix.
- Pure-Python CIC-3 (3-stage cascaded boxcar) anti-aliased low-pass resampler to
  a single canonical sample rate (CANONICAL_SR = 8000 Hz).
- Unified AudioRegion / TimelineStem model so all DAW adapters and multitrack
  workflows share one exact timebase.
"""

from __future__ import annotations

import array
import itertools
import math
import operator
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from engine.core.classifier import classify_track
from engine.dsp.audio_convert import ensure_readable_wav
from engine.dsp.silence import _parse_wav_header

CANONICAL_SR: int = 8000
SOURCE_AUDIO_ONLY_WARNING: str = "Analysis uses source audio, not the complete DAW arrangement"

_NP_CACHE: Any = False


def _try_import_numpy() -> Any:
    global _NP_CACHE
    if _NP_CACHE is False:
        try:
            import numpy as np  # type: ignore

            _NP_CACHE = np
        except Exception:
            _NP_CACHE = None
    return _NP_CACHE


@dataclass
class AudioRegion:
    wav_path: str
    start_sec: float
    end_sec: float
    source_offset_sec: float = 0.0
    muted: bool = False
    gain_linear: float = 1.0
    stretch_ratio: float = 1.0


@dataclass
class TimelineStem:
    name: str
    bus: str
    role: str
    wav_path: Optional[str] = None
    regions: list[AudioRegion] = field(default_factory=list)
    muted: bool = False
    arrangement_mode: str = "aligned_stems"


def bus_role(bus_name: str, track_name: str) -> str:
    b = (bus_name or "").upper()
    if not b:
        b = (classify_track(track_name, group_vocals=True) or "FX BUS").upper()
    if "DRUM" in b or "PERC" in b:
        return "drum"
    if "BASS" in b:
        return "bass"
    if "VOCAL" in b or "CHOIR" in b:
        return "vocal"
    if "FX" in b:
        return "fx"
    return "harmony"


def decode_wav_channels(
    chunk: bytes,
    afmt: int,
    nch: int,
    ba: int,
    bps: int,
) -> list[list[float]]:
    """
    Decode raw interleaved PCM/float bytes into per-channel float lists [ch0, ch1, ...]
    normalized to [-1.0, 1.0]. Never drops channels.
    """
    if nch <= 0 or ba <= 0:
        return []
    usable = len(chunk) - (len(chunk) % ba)
    if usable <= 0:
        return []
    if len(chunk) != usable:
        chunk = chunk[:usable]

    if afmt == 3 and bps == 32:
        a = array.array("f")
        a.frombytes(chunk)
        return [list(a[c::nch]) for c in range(nch)]

    if afmt == 3 and bps == 64:
        a = array.array("d")
        a.frombytes(chunk)
        return [list(a[c::nch]) for c in range(nch)]

    if afmt == 1 and bps == 16:
        a = array.array("h")
        a.frombytes(chunk)
        inv = 1.0 / 32768.0
        return [[x * inv for x in a[c::nch]] for c in range(nch)]

    if afmt == 1 and bps == 32:
        a = array.array("i")
        a.frombytes(chunk)
        inv = 1.0 / 2147483648.0
        return [[x * inv for x in a[c::nch]] for c in range(nch)]

    if afmt == 1 and bps == 24:
        # C-speed bytearray slice assignment: pack 3-byte LE samples into upper 3 bytes of int32
        n_samps = usable // 3
        buf = bytearray(n_samps * 4)
        mv = memoryview(chunk)
        buf[1::4] = mv[0::3]
        buf[2::4] = mv[1::3]
        buf[3::4] = mv[2::3]
        a = array.array("i")
        a.frombytes(buf)
        inv = 1.0 / 2147483648.0
        if nch == 1:
            return [[x * inv for x in a]]
        return [[x * inv for x in a[c::nch]] for c in range(nch)]

    return []


def downmix_channels_energy_preserving(
    channels: list[list[float]],
) -> tuple[list[float], float, bool]:
    """
    Channel-aware, energy-preserving, phase-cancellation-safe downmix to mono.
    Returns (mono_samples, target_rms, phase_cancelled_flag).

    - Mono: direct pass-through.
    - Stereo: uses Mid (L+R) when coherent; switches to Side (L-R) when out-of-phase
      cancellation drops Mid energy below 25% of total L/R energy, and scales to
      preserve true per-channel RMS energy (so L-only, R-only, and L=-R all match).
    - N-channel (>2, e.g. 5.1): aligns channel polarities against strongest channel,
      applies ITU BS.775 weights for 6-ch or uniform weights otherwise, and normalizes
      to mean channel RMS.
    """
    if not channels or not channels[0]:
        return [], 0.0, False

    nch = len(channels)
    n = min(len(c) for c in channels)
    if n <= 0:
        return [], 0.0, False

    if nch == 1:
        ch0 = channels[0][:n]
        sq = sum(map(operator.mul, ch0, ch0))
        return ch0, math.sqrt(sq / float(n)), False

    if nch == 2:
        l_ch = channels[0][:n]
        r_ch = channels[1][:n]
        mid = list(map(operator.add, l_ch, r_ch))
        side = list(map(operator.sub, l_ch, r_ch))
        e_mid = sum(map(operator.mul, mid, mid))
        e_side = sum(map(operator.mul, side, side))
        e_tot = e_mid + e_side  # equals 2 * (E_L + E_R) by parallelogram law
        if e_tot <= 1e-24:
            return [0.0] * n, 0.0, False
        target_rms = math.sqrt(e_tot / (4.0 * float(n)))  # sqrt(0.5 * (E_L + E_R) / n)
        if e_mid >= 0.25 * e_tot:
            scale = math.sqrt(e_tot / (4.0 * max(e_mid, 1e-24)))
            return [x * scale for x in mid], target_rms, False
        # Inverted polarity / strong out-of-phase stereo: fall back to Side to prevent silent cancellation
        scale = math.sqrt(e_tot / (4.0 * max(e_side, 1e-24)))
        return [x * scale for x in side], target_rms, True

    # 3+ channels (e.g. 5.1 surround)
    ch_energies = [sum(map(operator.mul, c[:n], c[:n])) for c in channels]
    tot_e = sum(ch_energies)
    if tot_e <= 1e-24:
        return [0.0] * n, 0.0, False
    ref_idx = max(range(nch), key=lambda idx: ch_energies[idx])
    ref_ch = channels[ref_idx][:n]
    weights = [1.0, 1.0, 1.0, 0.5, 0.7071, 0.7071] if nch == 6 else [1.0] * nch

    acc = [0.0] * n
    any_flipped = False
    for c_idx in range(nch):
        ch = channels[c_idx][:n]
        w = weights[c_idx]
        if c_idx != ref_idx:
            dot = sum(map(operator.mul, ref_ch, ch))
            if dot < 0.0:
                w = -w
                any_flipped = True
        for i in range(n):
            acc[i] += ch[i] * w

    e_acc = sum(map(operator.mul, acc, acc))
    target_rms = math.sqrt(tot_e / float(nch * n))
    if e_acc <= 1e-24:
        return list(ref_ch), math.sqrt(ch_energies[ref_idx] / float(n)), True
    scale = (target_rms * math.sqrt(float(n))) / math.sqrt(e_acc)
    return [x * scale for x in acc], target_rms, any_flipped


def resample_to_canonical(
    samples: list[float],
    sr_in: float,
    sr_out: int = CANONICAL_SR,
    target_n: Optional[int] = None,
    pre_scale: float = 1.0,
) -> list[float]:
    """
    Anti-aliased resampling using multi-rate C-speed triangular 2x decimation
    followed by a zero-phase-shift 3-stage cascaded boxcar (CIC-3) low-pass filter
    before downsampling to sr_out (canonical 8000 Hz).
    """
    n_in = len(samples)
    if n_in == 0:
        return [0.0] * target_n if target_n else []

    n_out = target_n if target_n is not None else max(1, int(round(n_in * (sr_out / float(max(1.0, sr_in))))))
    if sr_in == sr_out and n_in == n_out:
        return [x * pre_scale for x in samples] if pre_scale != 1.0 else list(samples)

    y: Any = samples
    cur_sr = float(sr_in)
    gain = float(pre_scale)
    add = operator.add
    sub = operator.sub
    acc_fn = itertools.accumulate

    if cur_sr > sr_out:
        # Fast C-level 3-tap [0.25, 0.5, 0.25] anti-aliased 2x decimation while cur_sr >= 3 * sr_out
        while cur_sr >= 3.0 * sr_out and len(y) >= 8:
            n2 = (len(y) - 1) // 2
            if n2 < 4:
                break
            e0 = y[0 : 2 * n2 : 2]
            o0 = y[1 : 2 * n2 : 2]
            e1 = y[2 : 2 * n2 + 1 : 2]
            if len(e1) == len(e0):
                y = list(map(add, map(add, e0, o0), map(add, o0, e1)))
                gain *= 0.25
            else:
                y = list(map(add, e0, o0))
                gain *= 0.5
            cur_sr *= 0.5

        m = max(2, int(math.ceil(cur_sr / float(sr_out))))
        total_taps = 3 * (m - 1)
        if len(y) >= m * 2:
            pad_l = total_taps // 2
            pad_r = total_taps - pad_l
            padded = [y[0]] * pad_l + list(y) + [y[-1]] * pad_r
            a1 = list(acc_fn(padded, initial=0.0))
            y1 = list(map(sub, a1[m:], a1))
            a2 = list(acc_fn(y1, initial=0.0))
            y2 = list(map(sub, a2[m:], a2))
            a3 = list(acc_fn(y2, initial=0.0))
            y = list(map(sub, a3[m:], a3))
            gain /= float(m * m * m)

        ny = len(y)
        if ny <= 1:
            val = (y[0] * gain) if ny == 1 else 0.0
            return [val] * n_out

        # Exact integer-ratio decimation fast path (e.g., 48000 -> 8000, 96000 -> 8000)
        ratio = cur_sr / float(sr_out)
        step_i = int(round(ratio))
        if abs(ratio - step_i) < 1e-6 and n_out > 1 and abs(ny - n_out * step_i) <= step_i:
            sliced = y[::step_i][:n_out]
            out = [v * gain for v in sliced]
            if len(out) < n_out:
                out.extend([out[-1] if out else 0.0] * (n_out - len(out)))
            return out

        scale = (ny - 1) / float(max(1, n_out - 1))
        return [
            (
                y[int(i * scale)]
                + (i * scale - int(i * scale)) * (y[min(ny - 1, int(i * scale) + 1)] - y[int(i * scale)])
            )
            * gain
            for i in range(n_out)
        ]

    # Upsampling (sr_in <= sr_out): linear interpolation
    if n_in == 1:
        return [samples[0] * gain] * n_out
    scale = (n_in - 1) / float(max(1, n_out - 1))
    return [
        (
            samples[int(i * scale)]
            + (i * scale - int(i * scale)) * (samples[min(n_in - 1, int(i * scale) + 1)] - samples[int(i * scale)])
        )
        * gain
        for i in range(n_out)
    ]


def decode_downmix_resample_chunk(
    chunk: bytes,
    afmt: int,
    nch: int,
    ba: int,
    bps: int,
    sr_in: int,
    sr_out: int = CANONICAL_SR,
    target_n: Optional[int] = None,
) -> tuple[list[float], bool]:
    """
    Fast C-accelerated decode + energy-preserving phase-safe downmix + anti-aliased
    resampling for a raw WAV chunk. Short-circuits silent chunks (< -100 dBFS) instantly.
    """
    if nch <= 0 or ba <= 0:
        return [], False
    usable = len(chunk) - (len(chunk) % ba)
    if usable <= 0:
        return [], False
    if len(chunk) != usable:
        chunk = chunk[:usable]

    np = _try_import_numpy()
    if np is not None and nch in (1, 2) and (afmt, bps) in ((3, 32), (3, 64), (1, 16), (1, 32), (1, 24)):
        inv_pcm = 1.0
        if afmt == 3 and bps == 32:
            flat = np.frombuffer(chunk, dtype="<f4").astype(np.float32, copy=False)
        elif afmt == 3 and bps == 64:
            flat = np.frombuffer(chunk, dtype="<f8").astype(np.float32)
        elif afmt == 1 and bps == 16:
            flat = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
            inv_pcm = 1.0 / 32768.0
        elif afmt == 1 and bps == 32:
            flat = np.frombuffer(chunk, dtype="<i4").astype(np.float32)
            inv_pcm = 1.0 / 2147483648.0
        else:
            b = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, 3)
            packed = np.zeros((b.shape[0], 4), dtype=np.uint8)
            packed[:, 1:4] = b
            flat = packed.view("<i4").ravel().astype(np.float32)
            inv_pcm = 1.0 / 2147483648.0

        if flat.size == 0:
            return [], False
        if float(np.max(np.abs(flat))) * inv_pcm < 1e-5:
            return [], False

        phase_cancelled = False
        cur_sr = float(sr_in)
        gain = 1.0

        if nch == 1:
            y = flat.astype(np.float64, copy=False)
            gain = inv_pcm
        else:
            l_all = flat[0::2]
            r_all = flat[1::2]
            ls = l_all[::8] if l_all.size >= 8 else l_all
            rs = r_all[::8] if r_all.size >= 8 else r_all
            ms = ls.astype(np.float64) + rs.astype(np.float64)
            ss = ls.astype(np.float64) - rs.astype(np.float64)
            em = float(np.dot(ms, ms))
            es = float(np.dot(ss, ss))
            et = em + es
            if et <= 1e-24:
                return [], False
            phase_cancelled = em < 0.25 * et
            e_chosen = es if phase_cancelled else em
            sc = math.sqrt(et / (4.0 * max(e_chosen, 1e-24))) * inv_pcm
            if cur_sr >= 3.0 * sr_out and flat.size >= 16:
                n4 = (flat.size // 4) * 4
                f4 = flat[:n4]
                if phase_cancelled:
                    y = ((f4[0::4].astype(np.float64) - f4[1::4]) + (f4[2::4].astype(np.float64) - f4[3::4]))
                else:
                    y = ((f4[0::4].astype(np.float64) + f4[1::4]) + (f4[2::4].astype(np.float64) + f4[3::4]))
                cur_sr *= 0.5
                gain = sc * 0.5
            else:
                y = (l_all.astype(np.float64) - r_all) if phase_cancelled else (l_all.astype(np.float64) + r_all)
                gain = sc

        n_in = int(y.size)
        n_out = target_n if target_n is not None else max(1, int(round(n_in * (sr_out / float(max(1.0, cur_sr))))))
        while cur_sr >= 3.0 * sr_out and y.size >= 8:
            n2 = (y.size - 1) // 2
            if n2 < 4:
                break
            y = y[0 : 2 * n2 : 2] + 2.0 * y[1 : 2 * n2 : 2] + y[2 : 2 * n2 + 1 : 2]
            gain *= 0.25
            cur_sr *= 0.5

        m = max(2, int(math.ceil(cur_sr / float(sr_out))))
        total_taps = 3 * (m - 1)
        if y.size >= m * 2:
            pad_l = total_taps // 2
            pad_r = total_taps - pad_l
            yp = np.pad(y, (pad_l, pad_r), mode="edge")
            for _ in range(3):
                cs = np.concatenate(([0.0], np.cumsum(yp, dtype=np.float64)))
                yp = cs[m:] - cs[:-m]
            y = yp
            gain /= float(m * m * m)

        ny = int(y.size)
        if ny <= 1:
            val = float(y[0] * gain) if ny == 1 else 0.0
            return [val] * n_out, phase_cancelled

        ratio = cur_sr / float(sr_out)
        step_i = int(round(ratio))
        if abs(ratio - step_i) < 1e-6 and n_out > 1 and abs(ny - n_out * step_i) <= step_i:
            sliced = y[::step_i][:n_out]
            out_arr = sliced * gain
            if out_arr.size < n_out:
                pad_v = float(out_arr[-1]) if out_arr.size else 0.0
                out_arr = np.concatenate((out_arr, np.full(n_out - out_arr.size, pad_v, dtype=np.float64)))
            return out_arr.tolist(), phase_cancelled

        xi = np.linspace(0.0, float(ny - 1), n_out, dtype=np.float64)
        out_arr = np.interp(xi, np.arange(ny, dtype=np.float64), y) * gain
        return out_arr.tolist(), phase_cancelled

    a: Any = None
    inv_pcm = 1.0
    if afmt == 3 and bps == 32:
        a = array.array("f")
        a.frombytes(chunk)
    elif afmt == 3 and bps == 64:
        a = array.array("d")
        a.frombytes(chunk)
    elif afmt == 1 and bps == 16:
        a = array.array("h")
        a.frombytes(chunk)
        inv_pcm = 1.0 / 32768.0
    elif afmt == 1 and bps == 32:
        a = array.array("i")
        a.frombytes(chunk)
        inv_pcm = 1.0 / 2147483648.0
    elif afmt == 1 and bps == 24:
        n_samps = usable // 3
        buf = bytearray(n_samps * 4)
        mv = memoryview(chunk)
        buf[1::4] = mv[0::3]
        buf[2::4] = mv[1::3]
        buf[3::4] = mv[2::3]
        a = array.array("i")
        a.frombytes(buf)
        inv_pcm = 1.0 / 2147483648.0
    else:
        return [], False

    if not a:
        return [], False

    # Instant silent-bar short-circuit in C (< -100 dBFS)
    pk = max(abs(min(a)), abs(max(a))) * inv_pcm
    if pk < 1e-5:
        return [], False

    if nch == 1:
        return resample_to_canonical(a, sr_in, sr_out, target_n=target_n, pre_scale=inv_pcm), False

    if nch == 2:
        add = operator.add
        sub = operator.sub
        mul = operator.mul
        # Fast phase check on 1/8th frame stride
        ls = a[0::16]
        rs = a[1::16]
        if not ls:
            ls = a[0::2]
            rs = a[1::2]
        m_s = list(map(add, ls, rs))
        s_s = list(map(sub, ls, rs))
        em = sum(map(mul, m_s, m_s))
        es = sum(map(mul, s_s, s_s))
        et = em + es
        if et <= 1e-24:
            return [], False
        phase_cancelled = em < 0.25 * et
        op_lr = sub if phase_cancelled else add
        e_chosen = es if phase_cancelled else em
        sc = math.sqrt(et / (4.0 * max(e_chosen, 1e-24))) * inv_pcm

        # Fused stereo downmix + 2x box decimation when sr_in >= 3 * sr_out
        if sr_in >= 3 * sr_out and len(a) >= 16:
            n4 = (len(a) // 4) * 4
            mv_a = a[:n4]
            y = list(map(add, map(op_lr, mv_a[0::4], mv_a[1::4]), map(op_lr, mv_a[2::4], mv_a[3::4])))
            return resample_to_canonical(y, sr_in * 0.5, sr_out, target_n=target_n, pre_scale=sc * 0.5), phase_cancelled

        y = list(map(op_lr, a[0::2], a[1::2]))
        return resample_to_canonical(y, float(sr_in), sr_out, target_n=target_n, pre_scale=sc), phase_cancelled

    # Generic 3+ channels (e.g. 5.1 surround)
    if inv_pcm != 1.0:
        chs = [[x * inv_pcm for x in a[c::nch]] for c in range(nch)]
    else:
        chs = [list(a[c::nch]) for c in range(nch)]
    mono, _, p_cancel = downmix_channels_energy_preserving(chs)
    if not mono:
        return [], p_cancel
    return resample_to_canonical(mono, float(sr_in), sr_out, target_n=target_n), p_cancel


def read_stem_canonical_bars(
    wav_path: str,
    bar_sec: float,
    regions: Optional[list[AudioRegion]] = None,
    canonical_sr: int = CANONICAL_SR,
) -> tuple[list[float], list[list[float]], dict[str, Any]]:
    """
    Stream & assemble a WAV (or its DAW AudioRegions) onto the canonical_sr bar timeline.
    Returns (bar_rms_db, bar_mono_samples, meta_info).
    Every returned bar has exact length int(round(bar_sec * canonical_sr)) when active.
    """
    meta: dict[str, Any] = {
        "sr": 0,
        "channels": 0,
        "phase_cancelled": False,
        "warnings": [],
    }
    if not wav_path or not os.path.isfile(wav_path) or bar_sec <= 0.0:
        return [], [], meta

    resolved_path = ensure_readable_wav(wav_path) or wav_path
    try:
        with open(resolved_path, "rb") as f:
            parsed = _parse_wav_header(f)
            if parsed is None:
                meta["warnings"].append(f"Invalid or unsupported WAV header: {os.path.basename(wav_path)}")
                return [], [], meta
            afmt, nch, sr, ba, bps, data_off, data_sz = parsed
            total_frames = data_sz // ba
            if total_frames <= 0 or sr <= 0:
                meta["warnings"].append(f"Zero-frame WAV skipped: {os.path.basename(wav_path)}")
                return [], [], meta

            meta["sr"] = sr
            meta["channels"] = nch

            bar_canon_len = max(1, int(round(bar_sec * canonical_sr)))
            bar_rms_db: list[float] = []
            bar_samples: list[list[float]] = []
            any_phase_cancel = False

            if regions:
                active_regs = [r for r in regions if (not r.muted) and r.end_sec > r.start_sec + 1e-4]
                if not active_regs:
                    return [], [], meta
                max_end = max(r.end_sec for r in active_regs)
                n_bars = max(1, int(math.ceil(max_end / bar_sec)))

                for b in range(n_bars):
                    b_s = b * bar_sec
                    b_e = (b + 1) * bar_sec
                    buf = [0.0] * bar_canon_len
                    has_audio = False

                    for reg in active_regs:
                        ov_s = max(b_s, reg.start_sec)
                        ov_e = min(b_e, reg.end_sec)
                        if ov_e <= ov_s + 1e-5:
                            continue
                        stretch = reg.stretch_ratio if reg.stretch_ratio > 0.05 else 1.0
                        src_s = max(0.0, reg.source_offset_sec + (ov_s - reg.start_sec) * stretch)
                        src_e = max(src_s, reg.source_offset_sec + (ov_e - reg.start_sec) * stretch)
                        sf0 = max(0, min(total_frames, int(round(src_s * sr))))
                        sf1 = max(sf0, min(total_frames, int(round(src_e * sr))))
                        if sf1 <= sf0:
                            continue

                        f.seek(data_off + sf0 * ba)
                        chunk = f.read((sf1 - sf0) * ba)
                        dst_i = max(0, min(bar_canon_len - 1, int(round(((ov_s - b_s) / bar_sec) * bar_canon_len))))
                        dst_end = max(dst_i + 1, min(bar_canon_len, int(round(((ov_e - b_s) / bar_sec) * bar_canon_len))))
                        seg_n = dst_end - dst_i
                        resamp, p_cancel = decode_downmix_resample_chunk(
                            chunk, afmt, nch, ba, bps, sr, canonical_sr, target_n=seg_n
                        )
                        if p_cancel:
                            any_phase_cancel = True
                        if not resamp:
                            continue
                        g = float(reg.gain_linear)
                        for k in range(min(seg_n, len(resamp))):
                            buf[dst_i + k] += resamp[k] * g
                        has_audio = True

                    if not has_audio:
                        bar_rms_db.append(-100.0)
                        bar_samples.append([])
                    else:
                        sq_sum = sum(map(operator.mul, buf, buf))
                        rms = math.sqrt(sq_sum / float(bar_canon_len))
                        bar_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))
                        bar_samples.append(buf)
            else:
                dur_sec = total_frames / float(sr)
                n_bars = max(1, int(math.ceil(dur_sec / bar_sec)))
                for b in range(n_bars):
                    sf0 = max(0, min(total_frames, int(round(b * bar_sec * sr))))
                    sf1 = max(sf0, min(total_frames, int(round((b + 1) * bar_sec * sr))))
                    if sf1 <= sf0:
                        break
                    f.seek(data_off + sf0 * ba)
                    chunk = f.read((sf1 - sf0) * ba)
                    actual_bar_dur = (sf1 - sf0) / float(sr)
                    tgt_n = max(1, int(round(actual_bar_dur * canonical_sr)))
                    if abs(tgt_n - bar_canon_len) <= 2:
                        tgt_n = bar_canon_len
                    resamp, p_cancel = decode_downmix_resample_chunk(
                        chunk, afmt, nch, ba, bps, sr, canonical_sr, target_n=tgt_n
                    )
                    if p_cancel:
                        any_phase_cancel = True
                    if not resamp:
                        bar_rms_db.append(-100.0)
                        bar_samples.append([])
                        continue
                    sq_sum = sum(map(operator.mul, resamp, resamp))
                    rms = math.sqrt(sq_sum / float(max(1, len(resamp))))
                    bar_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))
                    bar_samples.append(resamp)

            meta["phase_cancelled"] = any_phase_cancel
            if any_phase_cancel:
                meta["warnings"].append(f"Phase-inverted stereo detected on {os.path.basename(wav_path)}; Side energy preserved.")
            return bar_rms_db, bar_samples, meta
    except OSError:
        meta["warnings"].append(f"Could not read WAV file: {os.path.basename(wav_path)}")
        return [], [], meta


def _add_into_stream(dst: array.array, offset: int, src: list[float], gain: float = 1.0) -> None:
    """Add src * gain into float32 array.array dst starting at sample index offset, growing if needed."""
    end_idx = offset + len(src)
    cur_len = len(dst)
    if end_idx > cur_len:
        dst.extend([0.0] * (end_idx - cur_len))
    if gain == 1.0:
        for k, v in enumerate(src):
            dst[offset + k] += v
    else:
        for k, v in enumerate(src):
            dst[offset + k] += v * gain


def read_stems_canonical_session(
    normalized_items: list[dict[str, Any]],
    canonical_sr: int = CANONICAL_SR,
    chunk_sec: float = 2.0,
) -> dict[str, Any]:
    """
    Single-pass canonical WAV/AudioRegion reader returning:
    - mix_stream: array('f') summed canonical mono mix at canonical_sr
    - role_streams: dict[role, array('f')] summed per-role mono streams
    - stem_env_100ms: list[list[float]] per-stem overlapping 200ms-window / 100ms-hop RMS dB
    - stem_roles: list[str]
    - total_duration_sec: float
    - sample_rates_seen: set[int]
    - warnings: list[str]
    """
    mix_stream = array.array("f")
    role_streams: dict[str, array.array] = {}
    stem_env_100ms: list[list[float]] = []
    stem_roles: list[str] = []
    warnings: list[str] = []
    sample_rates_seen: set[int] = set()
    max_samples = 0

    hop_s = 0.10
    hop_canon = max(1, int(round(hop_s * canonical_sr)))
    mul = operator.mul

    def _chunk_100ms_sq(samples: list[float], n_hops: int) -> list[float]:
        out_sq = [0.0] * n_hops
        ns = len(samples)
        for h in range(n_hops):
            i0 = h * hop_canon
            if i0 >= ns:
                break
            i1 = min(ns, i0 + hop_canon)
            sub = samples[i0:i1]
            out_sq[h] = sum(map(mul, sub, sub)) / float(max(1, i1 - i0))
        return out_sq

    for item in normalized_items:
        wp = item["wav_path"]
        resolved_path = ensure_readable_wav(wp) or wp
        regions: list[AudioRegion] = item.get("regions") or []
        role = bus_role(item.get("bus", ""), item.get("name", ""))

        try:
            with open(resolved_path, "rb") as f:
                parsed = _parse_wav_header(f)
                if parsed is None:
                    warnings.append(f"Invalid or unsupported WAV header: {os.path.basename(wp)}")
                    continue
                afmt, nch, sr, ba, bps, data_off, data_sz = parsed
                total_frames = data_sz // ba
                if total_frames <= 0 or sr <= 0:
                    warnings.append(f"Zero-frame WAV skipped: {os.path.basename(wp)}")
                    continue
                sample_rates_seen.add(int(sr))

                any_phase_cancel = False
                hop_sq_map: dict[int, float] = {}
                stem_max_samp = 0

                if role not in role_streams:
                    role_streams[role] = array.array("f")
                r_stream = role_streams[role]

                if regions:
                    active_regs = [r for r in regions if (not r.muted) and r.end_sec > r.start_sec + 1e-4]
                    if not active_regs:
                        continue
                    for reg in active_regs:
                        stretch = reg.stretch_ratio if reg.stretch_ratio > 0.05 else 1.0
                        reg_dur = reg.end_sec - reg.start_sec
                        pos = 0.0
                        while pos < reg_dur - 1e-5:
                            seg_dur = min(chunk_sec, reg_dur - pos)
                            tl_s = reg.start_sec + pos
                            src_s = max(0.0, reg.source_offset_sec + pos * stretch)
                            src_e = max(src_s, reg.source_offset_sec + (pos + seg_dur) * stretch)
                            sf0 = max(0, min(total_frames, int(round(src_s * sr))))
                            sf1 = max(sf0, min(total_frames, int(round(src_e * sr))))
                            if sf1 <= sf0:
                                pos += seg_dur
                                continue
                            f.seek(data_off + sf0 * ba)
                            chunk = f.read((sf1 - sf0) * ba)
                            dst_off = max(0, int(round(tl_s * canonical_sr)))
                            tgt_n = max(1, int(round(seg_dur * canonical_sr)))
                            resamp, p_cancel = decode_downmix_resample_chunk(
                                chunk, afmt, nch, ba, bps, sr, canonical_sr, target_n=tgt_n
                            )
                            if p_cancel:
                                any_phase_cancel = True
                            if resamp:
                                g = float(reg.gain_linear)
                                _add_into_stream(mix_stream, dst_off, resamp, gain=g)
                                _add_into_stream(r_stream, dst_off, resamp, gain=g)
                                h0 = dst_off // hop_canon
                                nh = max(1, (len(resamp) + hop_canon - 1) // hop_canon)
                                sqs = _chunk_100ms_sq(resamp, nh)
                                g2 = g * g
                                for k, sqv in enumerate(sqs):
                                    if sqv > 0.0:
                                        hop_sq_map[h0 + k] = hop_sq_map.get(h0 + k, 0.0) + sqv * g2
                            stem_max_samp = max(stem_max_samp, dst_off + tgt_n)
                            pos += seg_dur
                else:
                    dur_sec = total_frames / float(sr)
                    n_chunks = max(1, int(math.ceil(dur_sec / chunk_sec)))
                    for ci in range(n_chunks):
                        t0 = ci * chunk_sec
                        t1 = min(dur_sec, (ci + 1) * chunk_sec)
                        sf0 = max(0, min(total_frames, int(round(t0 * sr))))
                        sf1 = max(sf0, min(total_frames, int(round(t1 * sr))))
                        if sf1 <= sf0:
                            break
                        f.seek(data_off + sf0 * ba)
                        chunk = f.read((sf1 - sf0) * ba)
                        dst_off = int(round(t0 * canonical_sr))
                        tgt_n = max(1, int(round((t1 - t0) * canonical_sr)))
                        resamp, p_cancel = decode_downmix_resample_chunk(
                            chunk, afmt, nch, ba, bps, sr, canonical_sr, target_n=tgt_n
                        )
                        if p_cancel:
                            any_phase_cancel = True
                        if resamp:
                            _add_into_stream(mix_stream, dst_off, resamp, gain=1.0)
                            _add_into_stream(r_stream, dst_off, resamp, gain=1.0)
                            h0 = dst_off // hop_canon
                            nh = max(1, (len(resamp) + hop_canon - 1) // hop_canon)
                            sqs = _chunk_100ms_sq(resamp, nh)
                            for k, sqv in enumerate(sqs):
                                if sqv > 0.0:
                                    hop_sq_map[h0 + k] = hop_sq_map.get(h0 + k, 0.0) + sqv
                        stem_max_samp = max(stem_max_samp, dst_off + tgt_n)

                if any_phase_cancel:
                    w_msg = f"Phase-inverted stereo detected on {os.path.basename(wp)}; Side energy preserved."
                    if w_msg not in warnings:
                        warnings.append(w_msg)

                if stem_max_samp <= 0:
                    continue
                max_samples = max(max_samples, stem_max_samp)
                # Build exact 100ms-hop RMS dB envelope (no cross-bar energy bleed at barlines)
                n_env = max(1, (stem_max_samp + hop_canon - 1) // hop_canon)
                env_db = [-100.0] * n_env
                for k in range(n_env):
                    mean_sq = hop_sq_map.get(k, 0.0)
                    if mean_sq > 1e-12:
                        env_db[k] = 10.0 * math.log10(mean_sq)
                stem_env_100ms.append(env_db)
                stem_roles.append(role)
        except OSError:
            warnings.append(f"Could not read WAV file: {os.path.basename(wp)}")
            continue

    # Pad mix_stream and role_streams to max_samples
    if len(mix_stream) < max_samples:
        mix_stream.extend([0.0] * (max_samples - len(mix_stream)))
    for r_arr in role_streams.values():
        if len(r_arr) < max_samples:
            r_arr.extend([0.0] * (max_samples - len(r_arr)))

    if len(sample_rates_seen) > 1:
        warnings.append(f"Mixed sample rates ({sorted(sample_rates_seen)}) normalized to {canonical_sr} Hz.")

    return {
        "canonical_sr": canonical_sr,
        "mix_stream": mix_stream,
        "role_streams": role_streams,
        "stem_env_100ms": stem_env_100ms,
        "env_hop_sec": hop_s,
        "env_win_sec": 0.20,
        "stem_roles": stem_roles,
        "n_stems": len(stem_roles),
        "total_samples": max_samples,
        "total_duration_sec": max_samples / float(max(1, canonical_sr)),
        "sample_rates_seen": sample_rates_seen,
        "warnings": warnings,
    }


def slice_stream_by_spans(
    stream: array.array,
    spans: list[tuple[float, float]],
    sr: int = CANONICAL_SR,
) -> list[list[float]]:
    """Slice a canonical float stream into bar buffers along [(t_start, t_end), ...]."""
    n_tot = len(stream)
    out: list[list[float]] = []
    for t0, t1 in spans:
        i0 = max(0, min(n_tot, int(round(t0 * sr))))
        i1 = max(i0, min(n_tot, int(round(t1 * sr))))
        out.append(list(stream[i0:i1]) if i1 > i0 else [])
    return out


def extract_project_timeline(in_path: str, group_vocals: bool = True) -> dict[str, Any]:
    """
    Unified DAW arrangement timeline extractor.
    Returns:
    {
        "bpm": float,
        "time_sig_num": int,
        "time_sig_den": int,
        "stems": list[dict],   # {"wav_path", "bus", "name", "clip_spans", "regions"}
        "arrangement_mode": "timeline" | "source_audio_only",
        "warnings": list[str],
    }
    """
    from engine.core.inspector import inspect_daw_project

    insp = inspect_daw_project(in_path, group_vocals=group_vocals)
    bpm = float(insp.get("bpm") or 120.0)
    ts_str = str(insp.get("time_sig") or "4/4")
    parts = ts_str.split("/")
    ts_num = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 4
    ts_den = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 4

    _, ext = os.path.splitext(in_path)
    ext = ext.lower()

    extracted: list[dict[str, Any]] = []
    arrangement_mode = "source_audio_only"
    warnings: list[str] = []

    if ext in (".npr", ".cpr"):
        from engine.daws.cubase_nuendo import extract_nuendo_track_clips
        extracted = extract_nuendo_track_clips(in_path)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".als":
        from engine.daws.ableton import extract_ableton_track_clips
        extracted = extract_ableton_track_clips(in_path, bpm_override=bpm)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".dawproject":
        from engine.daws.dawproject import extract_dawproject_track_clips
        extracted = extract_dawproject_track_clips(in_path)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".rpp":
        from engine.daws.reaper import extract_reaper_track_clips
        extracted = extract_reaper_track_clips(in_path)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".ardour":
        from engine.daws.ardour import extract_ardour_track_clips
        extracted = extract_ardour_track_clips(in_path)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".tracktionedit":
        from engine.daws.waveform import extract_waveform_track_clips
        extracted = extract_waveform_track_clips(in_path)
        arrangement_mode = "timeline" if any(t.get("spans") for t in extracted) else "source_audio_only"
    elif ext == ".flp":
        from engine.daws.flstudio import extract_flp_track_clips
        extracted, arrangement_mode = extract_flp_track_clips(in_path, bpm_override=bpm)

    # Merge extracted regions with inspected track metadata
    by_wav: dict[str, dict[str, Any]] = {}
    for tc in extracted:
        wp = tc.get("wav_path")
        if not wp or not os.path.isfile(wp):
            continue
        key = os.path.normcase(os.path.abspath(wp))
        entry = by_wav.setdefault(key, {
            "wav_path": wp,
            "name": tc.get("track_name") or os.path.splitext(os.path.basename(wp))[0],
            "bus": tc.get("bus") or "",
            "spans": [],
            "regions": [],
        })
        if tc.get("spans"):
            entry["spans"].extend(tc["spans"])
        if tc.get("regions"):
            entry["regions"].extend(tc["regions"])

    stems: list[dict[str, Any]] = []
    seen_wavs: set[str] = set()
    for tr in insp.get("tracks") or []:
        wp = tr.get("wav_path")
        if not wp or not os.path.isfile(wp):
            continue
        norm_p = os.path.normcase(os.path.abspath(wp))
        if norm_p in seen_wavs:
            continue
        seen_wavs.add(norm_p)
        ext_entry = by_wav.get(norm_p)
        bus = tr.get("bus") or classify_track(tr["name"], group_vocals=group_vocals) or "FX BUS"
        item: dict[str, Any] = {
            "wav_path": wp,
            "bus": bus,
            "name": tr["name"],
        }
        if ext_entry:
            if ext_entry.get("spans"):
                item["clip_spans"] = ext_entry["spans"]
            if ext_entry.get("regions"):
                item["regions"] = ext_entry["regions"]
        stems.append(item)

    # Also include any multi-clip track wavs from extracted that inspector's clips[0] missed
    for norm_p, ext_entry in by_wav.items():
        if norm_p in seen_wavs:
            continue
        seen_wavs.add(norm_p)
        nm = ext_entry["name"]
        stems.append({
            "wav_path": ext_entry["wav_path"],
            "bus": ext_entry.get("bus") or classify_track(nm, group_vocals=group_vocals) or "FX BUS",
            "name": nm,
            "clip_spans": ext_entry.get("spans") or [],
            "regions": ext_entry.get("regions") or [],
        })

    if arrangement_mode == "source_audio_only":
        warnings.append(SOURCE_AUDIO_ONLY_WARNING)

    # Declare host meter-automation limitation explicitly if multiple time signatures exist
    try:
        has_multi_meter = False
        if ext == ".rpp":
            with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
                has_multi_meter = sum(1 for ln in f if "TEMPOENVEX" in ln or ln.lstrip().startswith("PT ")) > 2
                # Only warn when actual time-sig num/den varies across lines
                if has_multi_meter:
                    f.seek(0)
                    sigs = set()
                    for ln in f:
                        ls = ln.strip()
                        if ls.startswith("PT "):
                            toks = ls.split()
                            if len(toks) >= 6:
                                sigs.add((toks[4], toks[5]))
                    has_multi_meter = len(sigs) > 1
        elif ext == ".dawproject":
            import zipfile, xml.etree.ElementTree as ET
            with zipfile.ZipFile(in_path, "r") as zf:
                if "project.xml" in zf.namelist():
                    xroot = ET.fromstring(zf.read("project.xml"))
                    ts_pts = xroot.findall(".//TimeSignatureAutomation/*") + xroot.findall(".//Points[@unit='timeSignature']/*")
                    has_multi_meter = len(ts_pts) > 1
        if has_multi_meter:
            warnings.append("Host meter automation unsupported for full meter map; preserving initial meter.")
    except Exception:
        pass

    return {
        "bpm": bpm,
        "time_sig_num": ts_num,
        "time_sig_den": ts_den,
        "stems": stems,
        "arrangement_mode": arrangement_mode,
        "warnings": warnings,
    }
