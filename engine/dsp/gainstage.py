import array
from collections import deque
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

from engine.core.classifier import classify_track
from engine.dsp.beat_grid import (
    TempoMap,
    bar_beat_to_beat_position,
    beat_position_to_bar_beat,
    beat_position_to_time,
    build_constant_tempo_map,
    tempo_map_hash,
    time_to_beat_position,
)
from engine.dsp.silence import _parse_wav_header
from engine.dsp.structure import SongSection, StructureConfig, analyze_song_structure, detect_song_structure


@dataclass
class GainStageConfig:
    enabled: bool = True
    target_lufs: float = -18.0
    target_peak_db: float = -8.0
    peak_ceiling_db: float = -3.0
    window_bars: int = 8
    min_gain_diff_db: float = 1.5
    phrase_hold_diff_db: float = 5.5
    max_boost_db: float = 18.0
    max_cut_db: float = -24.0
    fade_ms: float = 10.0
    phrase_safe: bool = True
    round_step_db: float = 0.5


_SUSTAINED_EXCEPTION_WORDS = (
    "reverb",
    "verb",
    "room",
    "amb",
    "drone",
    "pad",
    "sub",
    "808",
    "tail",
    "swell",
)

_PERCUSSIVE_WORDS = (
    "kick",
    "bd",
    "snare",
    "sd",
    "rim",
    "clap",
    "hat",
    "hh",
    "tom",
    "cym",
    "crash",
    "ride",
    "perc",
    "shaker",
    "tamb",
    "conga",
    "bongo",
    "timbale",
    "cowbell",
    "click",
    "woodblock",
    "taiko",
    "drum",
)


def _k_weighting_coeffs(sr: float) -> tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float]]:
    """Compute ITU-R BS.1770-4 Stage-1 (high-shelf) and Stage-2 (RLB high-pass) biquad coeffs for any sr."""
    # Stage 1: +4 dB high-shelf
    f1 = 1681.974450955533
    q1 = 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    k1 = math.tan(math.pi * min(f1, sr * 0.45) / sr)
    a0_1 = 1.0 + k1 / q1 + k1 * k1
    s1 = (
        (vh + vb * k1 / q1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q1 + k1 * k1) / a0_1,
    )

    # Stage 2: RLB high-pass
    f2 = 38.13547087602444
    q2 = 0.5003270373238773
    k2 = math.tan(math.pi * min(f2, sr * 0.45) / sr)
    a0_2 = 1.0 + k2 / q2 + k2 * k2
    s2 = (
        1.0 / a0_2,
        -2.0 / a0_2,
        1.0 / a0_2,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q2 + k2 * k2) / a0_2,
    )
    return s1, s2


_K_IR_FFT_CACHE: dict[int, Any] = {}


def _k_weighting_ir_fft(
    c1: tuple[float, float, float, float, float],
    c2: tuple[float, float, float, float, float],
    np: Any,
    eff_sr: float,
    n_fft: int = 4096,
    ir_len: int = 1024,
) -> Any:
    key = int(round(eff_sr * 10.0))
    cached = _K_IR_FFT_CACHE.get(key)
    if cached is not None:
        return cached
    b0_1, b1_1, b2_1, a1_1, a2_1 = c1
    b0_2, b1_2, b2_2, a1_2, a2_2 = c2
    h = np.zeros(ir_len, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for n in range(ir_len):
        x = 1.0 if n == 0 else 0.0
        w = b0_1 * x + x1
        x1 = b1_1 * x - a1_1 * w + x2
        x2 = b2_1 * x - a2_1 * w
        y = b0_2 * w + y1
        y1 = b1_2 * w - a1_2 * y + y2
        y2 = b2_2 * w - a2_2 * y
        h[n] = y
    H_fft = np.fft.rfft(h, n=n_fft)
    _K_IR_FFT_CACHE[key] = H_fft
    return H_fft


def _biquad_energy_100ms(
    wav_path: str,
    hop_sec: float = 0.10,
    env_hop_sec: float = 0.02,
) -> Optional[dict[str, Any]]:
    """
    Single-pass pure-Python WAV scanner returning:
    - sr, channels, duration
    - block_k_energy_100ms: list of mean K-weighted power per 100ms hop (summed across channels)
    - block_peak_100ms: list of full-res sample peak (linear) per 100ms hop
    - env_rms_20ms_db: list of 20ms RMS (dBFS) for phrase-gap detection
    """
    if not wav_path or not os.path.isfile(wav_path):
        return None
    from engine.dsp.audio_convert import ensure_readable_wav

    target_path = ensure_readable_wav(wav_path) or wav_path
    try:
        with open(target_path, "rb") as f:
            parsed = _parse_wav_header(f)
            if parsed is None:
                return None
            afmt, nch, sr, ba, bps, data_off, data_sz = parsed
            total_frames = data_sz // ba
            if total_frames <= 0:
                return None
            duration = total_frames / float(sr)

            # Decimate to ~12-16 kHz for fast pure-Python K-weighting biquad
            stride = max(1, sr // 16000)
            eff_sr = sr / float(stride)
            (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2) = _k_weighting_coeffs(eff_sr)

            # Biquad state per channel (cap at 2 for stereo/mono speed, or nch)
            proc_ch = min(nch, 2)
            z1_1 = [0.0] * proc_ch
            z2_1 = [0.0] * proc_ch
            z1_2 = [0.0] * proc_ch
            z2_2 = [0.0] * proc_ch

            hop_frames = max(1, int(round(sr * hop_sec)))
            hop_bytes = hop_frames * ba
            env_frames_per_dec = max(1, int(round(eff_sr * env_hop_sec)))

            block_k_energy: list[float] = []
            block_peak: list[float] = []
            env_rms_db: list[float] = []

            try:
                import numpy as np  # type: ignore
            except Exception:
                np = None

            def _apply_k_and_env(ch_dec_blk: list[list[float]], n_dec_blk: int) -> None:
                if n_dec_blk == 0:
                    block_k_energy.append(0.0)
                    for _ in range(5):
                        env_rms_db.append(-100.0)
                    return
                k_sum_all_ch = 0.0
                for c in range(proc_ch):
                    s_list = ch_dec_blk[c]
                    x1 = z1_1[c]
                    x2 = z2_1[c]
                    y1 = z1_2[c]
                    y2 = z2_2[c]
                    c_sq = 0.0
                    for x in s_list:
                        w = b0_1 * x + x1
                        x1 = b1_1 * x - a1_1 * w + x2
                        x2 = b2_1 * x - a2_1 * w
                        y = b0_2 * w + y1
                        y1 = b1_2 * w - a1_2 * y + y2
                        y2 = b2_2 * w - a2_2 * y
                        c_sq += y * y
                    z1_1[c] = x1
                    z2_1[c] = x2
                    z1_2[c] = y1
                    z2_2[c] = y2
                    k_sum_all_ch += c_sq / float(n_dec_blk)
                block_k_energy.append(k_sum_all_ch)

                s0 = ch_dec_blk[0]
                for p0 in range(0, n_dec_blk, env_frames_per_dec):
                    sub = s0[p0 : p0 + env_frames_per_dec]
                    if not sub:
                        continue
                    sq = 0.0
                    for v in sub:
                        sq += v * v
                    rms = math.sqrt(sq / len(sub))
                    env_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))

            f.seek(data_off)
            rem_bytes = data_sz

            if np is not None and (afmt, bps) in ((3, 32), (3, 64), (1, 16), (1, 32), (1, 24)):
                n_fft = 4096
                ir_len = 1024
                ov = ir_len - 1
                blk_step = n_fft - ov
                H_fft = _k_weighting_ir_fft(
                    (b0_1, b1_1, b2_1, a1_1, a2_1),
                    (b0_2, b1_2, b2_2, a1_2, a2_2),
                    np,
                    eff_sr,
                    n_fft=n_fft,
                    ir_len=ir_len,
                )
                tail = np.zeros((proc_ch, ov), dtype=np.float64)
                blk_hops = 20
                big_bytes = hop_bytes * blk_hops

                while rem_bytes > 0:
                    big_chunk = f.read(min(rem_bytes, big_bytes))
                    if not big_chunk:
                        break
                    rem_bytes -= len(big_chunk)
                    usable_big = len(big_chunk) - (len(big_chunk) % ba)
                    if usable_big <= 0:
                        break
                    if len(big_chunk) != usable_big:
                        big_chunk = big_chunk[:usable_big]
                    if afmt == 3 and bps == 32:
                        flat = np.frombuffer(big_chunk, dtype="<f4").astype(np.float32, copy=False)
                    elif afmt == 3 and bps == 64:
                        flat = np.frombuffer(big_chunk, dtype="<f8").astype(np.float32)
                    elif afmt == 1 and bps == 16:
                        flat = np.frombuffer(big_chunk, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
                    elif afmt == 1 and bps == 32:
                        flat = np.frombuffer(big_chunk, dtype="<i4").astype(np.float32) * np.float32(1.0 / 2147483648.0)
                    else:
                        b = np.frombuffer(big_chunk, dtype=np.uint8).reshape(-1, 3)
                        packed = np.zeros((b.shape[0], 4), dtype=np.uint8)
                        packed[:, 1:4] = b
                        flat = packed.view("<i4").ravel().astype(np.float32) * np.float32(1.0 / 2147483648.0)

                    n_fr = flat.size // nch
                    if n_fr <= 0:
                        continue
                    arr = flat[: n_fr * nch].reshape(n_fr, nch)

                    # Collect decimated per-hop slices while preserving exact hop alignment
                    dec_parts: list[Any] = []
                    hop_dec_counts: list[int] = []
                    for h0 in range(0, n_fr, hop_frames):
                        sub = arr[h0 : h0 + hop_frames]
                        if sub.shape[0] == 0:
                            continue
                        block_peak.append(float(np.max(np.abs(sub))))
                        d_sub = sub[::stride, :proc_ch]
                        dec_parts.append(d_sub)
                        hop_dec_counts.append(int(d_sub.shape[0]))

                    if not dec_parts:
                        continue
                    dec_all = np.concatenate(dec_parts, axis=0).T.astype(np.float64, copy=False)  # (proc_ch, n_dec_total)
                    n_dec_total = int(dec_all.shape[1])
                    if n_dec_total <= 0:
                        for _ in hop_dec_counts:
                            block_k_energy.append(0.0)
                            for _ in range(5):
                                env_rms_db.append(-100.0)
                        continue

                    ext = np.concatenate((tail, dec_all), axis=1)
                    y_k = np.empty((proc_ch, n_dec_total), dtype=np.float64)
                    pos_x = 0
                    while pos_x < n_dec_total:
                        take = min(blk_step, n_dec_total - pos_x)
                        win = ext[:, pos_x : pos_x + ov + take]
                        if win.shape[1] < n_fft:
                            pad_w = n_fft - win.shape[1]
                            win = np.pad(win, ((0, 0), (0, pad_w)), mode="constant")
                        conv = np.fft.irfft(np.fft.rfft(win, n=n_fft, axis=1) * H_fft[None, :], n=n_fft, axis=1)
                        y_k[:, pos_x : pos_x + take] = conv[:, ov : ov + take]
                        pos_x += take
                    tail = ext[:, -ov:].copy()

                    cur_d = 0
                    for nd in hop_dec_counts:
                        if nd <= 0:
                            block_k_energy.append(0.0)
                            for _ in range(5):
                                env_rms_db.append(-100.0)
                            continue
                        yk_sub = y_k[:, cur_d : cur_d + nd]
                        block_k_energy.append(float(np.sum(np.mean(yk_sub * yk_sub, axis=1))))
                        d0 = dec_all[0, cur_d : cur_d + nd]
                        for p0 in range(0, nd, env_frames_per_dec):
                            s_env = d0[p0 : p0 + env_frames_per_dec]
                            if s_env.size == 0:
                                continue
                            rms = math.sqrt(float(np.mean(s_env * s_env)))
                            env_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))
                        cur_d += nd

                return {
                    "sr": sr,
                    "channels": nch,
                    "duration": duration,
                    "hop_sec": hop_sec,
                    "env_hop_sec": env_hop_sec,
                    "block_k_energy": block_k_energy,
                    "block_peak": block_peak,
                    "env_rms_db": env_rms_db,
                }

            while rem_bytes > 0:
                chunk = f.read(min(rem_bytes, hop_bytes))
                if not chunk:
                    break
                rem_bytes -= len(chunk)
                usable = len(chunk) - (len(chunk) % ba)
                if usable <= 0:
                    break
                if len(chunk) != usable:
                    chunk = chunk[:usable]

                # 1. Full-res sample peak for this 100ms block
                pk = 0.0
                ch_dec: list[list[float]] = [[] for _ in range(proc_ch)]
                elem_stride = stride * nch

                if afmt == 3 and bps == 32:
                    a = array.array("f")
                    a.frombytes(chunk)
                    pk = max(abs(min(a)), abs(max(a)))
                    for c in range(proc_ch):
                        ch_dec[c] = list(a[c::elem_stride])
                elif afmt == 3 and bps == 64:
                    a = array.array("d")
                    a.frombytes(chunk)
                    pk = max(abs(min(a)), abs(max(a)))
                    for c in range(proc_ch):
                        ch_dec[c] = list(a[c::elem_stride])
                elif afmt == 1 and bps == 16:
                    a = array.array("h")
                    a.frombytes(chunk)
                    pk = max(abs(min(a)), abs(max(a))) / 32768.0
                    inv = 1.0 / 32768.0
                    for c in range(proc_ch):
                        ch_dec[c] = [x * inv for x in a[c::elem_stride]]
                elif afmt == 1 and bps == 32:
                    a = array.array("i")
                    a.frombytes(chunk)
                    pk = max(abs(min(a)), abs(max(a))) / 2147483648.0
                    inv = 1.0 / 2147483648.0
                    for c in range(proc_ch):
                        ch_dec[c] = [x * inv for x in a[c::elem_stride]]
                elif afmt == 1 and bps == 24:
                    inv = 1.0 / 8388608.0
                    mv = memoryview(chunk)
                    # Fast strided scan for peak + decimated samples (~16 kHz)
                    step = 3 * elem_stride
                    mx = 0
                    for c in range(proc_ch):
                        c_off = c * 3
                        samples_c: list[float] = []
                        for idx in range(c_off, usable - 2, step):
                            val = int.from_bytes(mv[idx : idx + 3], "little", signed=True)
                            av = -val if val < 0 else val
                            if av > mx:
                                mx = av
                            samples_c.append(val * inv)
                        ch_dec[c] = samples_c
                    pk = mx * inv

                block_peak.append(pk)

                # 2. K-weighting biquad on decimated channels + 20ms raw RMS envelope
                n_dec = len(ch_dec[0]) if ch_dec[0] else 0
                if n_dec == 0:
                    block_k_energy.append(0.0)
                    for _ in range(5):
                        env_rms_db.append(-100.0)
                    continue

                k_sum_all_ch = 0.0
                for c in range(proc_ch):
                    s_list = ch_dec[c]
                    x1 = z1_1[c]
                    x2 = z2_1[c]
                    y1 = z1_2[c]
                    y2 = z2_2[c]
                    c_sq = 0.0
                    for x in s_list:
                        # Stage 1 DF-II transposed
                        w = b0_1 * x + x1
                        x1 = b1_1 * x - a1_1 * w + x2
                        x2 = b2_1 * x - a2_1 * w
                        # Stage 2 DF-II transposed
                        y = b0_2 * w + y1
                        y1 = b1_2 * w - a1_2 * y + y2
                        y2 = b2_2 * w - a2_2 * y
                        c_sq += y * y
                    z1_1[c] = x1
                    z2_1[c] = x2
                    z1_2[c] = y1
                    z2_2[c] = y2
                    k_sum_all_ch += c_sq / float(n_dec)

                # If mono, BS.1770 dual-mono / single channel still uses sum_ch G_c * z_c
                block_k_energy.append(k_sum_all_ch)

                # 20ms raw RMS envelope (5 slices per 100ms block)
                s0 = ch_dec[0]
                for p0 in range(0, n_dec, env_frames_per_dec):
                    sub = s0[p0 : p0 + env_frames_per_dec]
                    if not sub:
                        continue
                    sq = 0.0
                    for v in sub:
                        sq += v * v
                    rms = math.sqrt(sq / len(sub))
                    env_rms_db.append(20.0 * math.log10(max(rms, 1e-6)))

            return {
                "sr": sr,
                "channels": nch,
                "duration": duration,
                "hop_sec": hop_sec,
                "env_hop_sec": env_hop_sec,
                "block_k_energy": block_k_energy,
                "block_peak": block_peak,
                "env_rms_db": env_rms_db,
            }
    except OSError:
        return None


def measure_window_loudness(
    scan: dict[str, Any],
    start_sec: float,
    end_sec: float,
) -> tuple[float, float, float, bool]:
    """
    Compute ITU-R BS.1770-4 gated Integrated Loudness (LUFS), Sample Peak (dBFS),
    Crest Factor (dB), and is_silent flag over [start_sec, end_sec].
    """
    hop = scan["hop_sec"]
    b_e = scan["block_k_energy"]
    b_pk = scan["block_peak"]
    i0 = max(0, int(round(start_sec / hop)))
    i1 = min(len(b_e), int(round(end_sec / hop)))
    if i1 <= i0:
        return -100.0, -100.0, 0.0, True

    pk_lin = max(b_pk[i0:i1]) if i1 > i0 else 0.0
    peak_db = 20.0 * math.log10(max(pk_lin, 1e-6))

    # 400ms overlapping blocks (4 x 100ms sub-blocks)
    n_sub = i1 - i0
    if n_sub < 4:
        mean_e = sum(b_e[i0:i1]) / float(n_sub)
        lufs = -0.691 + 10.0 * math.log10(max(mean_e, 1e-12))
    else:
        win400_e: list[float] = []
        win400_l: list[float] = []
        for k in range(i0, i1 - 3):
            e4 = 0.25 * (b_e[k] + b_e[k + 1] + b_e[k + 2] + b_e[k + 3])
            l4 = -0.691 + 10.0 * math.log10(max(e4, 1e-12))
            if l4 > -70.0:
                win400_e.append(e4)
                win400_l.append(l4)
        if not win400_e:
            return -100.0, peak_db, 0.0, True
        mean_abs = sum(win400_e) / float(len(win400_e))
        gamma_r = -0.691 + 10.0 * math.log10(max(mean_abs, 1e-12)) - 10.0
        rel_e = [e for e, l in zip(win400_e, win400_l) if l > gamma_r]
        if not rel_e:
            rel_e = win400_e
        lufs = -0.691 + 10.0 * math.log10(max(sum(rel_e) / float(len(rel_e)), 1e-12))

    crest_db = max(0.0, peak_db - lufs)
    is_silent = (peak_db < -62.0) or (lufs < -66.0)
    return lufs, peak_db, crest_db, is_silent


def classify_metering_mode(
    track_name: str,
    bus_name: str,
    crest_factor_db: float,
    mode_override: Optional[str] = None,
) -> tuple[str, str]:
    """
    Decide between 'peak' (-8 dBFS) for transient drums/percussion vs 'lufs' (-18 LUFS)
    for sustained/melodic instruments.
    """
    if mode_override in ("peak", "lufs"):
        return mode_override, "Người dùng chọn thủ công"

    low_name = (track_name or "").lower()
    low_bus = (bus_name or "").upper()

    is_sustained_ex = any(w in low_name for w in _SUSTAINED_EXCEPTION_WORDS)
    if is_sustained_ex and crest_factor_db < 20.0:
        return "lufs", "Âm thanh ngân dài / tail (LUFS -18)"

    if "DRUM" in low_bus or "PERC" in low_bus:
        return "peak", f"Nhóm {bus_name} transient mạnh (Peak -8 dBFS)"

    if any(w in low_name for w in _PERCUSSIVE_WORDS):
        return "peak", "Nhạc cụ gõ / transient mạnh (Peak -8 dBFS)"

    if crest_factor_db >= 19.0:
        return "peak", f"Crest Factor cao ({crest_factor_db:.1f} dB -> Peak -8 dBFS)"

    return "lufs", "Nhạc cụ duy trì / giai điệu (0 VU = -18 LUFS)"


def build_gain_windows(
    sections: list[SongSection],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    window_bars: int = 8,
    tempo_map: Optional[TempoMap] = None,
) -> list[dict[str, Any]]:
    """
    Build pattern-aligned gain-staging windows strictly inside each SongSection.
    Uses TempoMap bar coordinates whenever available (no scalar BPM reconstruction).
    """
    if not sections or bpm <= 0.0:
        return []

    bar_sec = (60.0 / float(bpm)) * max(1, int(time_sig_num)) * (4.0 / max(1, int(time_sig_den)))
    eff_scale = 2 if bpm < 85.0 else 1
    windows: list[dict[str, Any]] = []

    def _bar_t(bar_1based: int) -> float:
        if tempo_map is not None:
            return float(beat_position_to_time(bar_beat_to_beat_position(max(1, int(bar_1based)), 1.0, tempo_map), tempo_map))
        return (max(1, int(bar_1based)) - 1) * bar_sec

    for sec in sections:
        sec_daw_bars = max(1, sec.end_bar - sec.start_bar)
        sec_eff_bars = sec_daw_bars * eff_scale
        if window_bars <= 0 or sec_eff_bars <= window_bars + 2:
            windows.append(
                {
                    "label": sec.label,
                    "start_bar": sec.start_bar,
                    "end_bar": sec.end_bar,
                    "start_sec": sec.start_sec,
                    "end_sec": sec.end_sec,
                }
            )
            continue

        step_daw = max(1, int(round(window_bars / float(eff_scale))))
        cur = sec.start_bar
        while cur < sec.end_bar:
            nxt = min(sec.end_bar, cur + step_daw)
            rem_eff = (sec.end_bar - nxt) * eff_scale
            if 0 < rem_eff <= 2:
                nxt = sec.end_bar
            windows.append(
                {
                    "label": sec.label,
                    "start_bar": cur,
                    "end_bar": nxt,
                    "start_sec": sec.start_sec if cur == sec.start_bar else _bar_t(cur),
                    "end_sec": sec.end_sec if nxt == sec.end_bar else _bar_t(nxt),
                }
            )
            cur = nxt

    return windows


def _round_gain(val: float, step: float, max_cut: float, max_boost: float) -> float:
    clamped = max(max_cut, min(max_boost, val))
    if step > 0.0:
        clamped = round(clamped / step) * step
    return round(clamped, 2)


def _compute_gain_for_span(
    scan: dict[str, Any],
    start_sec: float,
    end_sec: float,
    mode: str,
    cfg: GainStageConfig,
) -> tuple[float, float, float, bool]:
    lufs, peak_db, _, is_silent = measure_window_loudness(scan, start_sec, end_sec)
    if is_silent:
        return 0.0, lufs, peak_db, True
    if mode == "peak":
        raw = cfg.target_peak_db - peak_db
    else:
        raw = cfg.target_lufs - lufs
        if peak_db + raw > cfg.peak_ceiling_db:
            raw = cfg.peak_ceiling_db - peak_db
    g = _round_gain(raw, cfg.round_step_db, cfg.max_cut_db, cfg.max_boost_db)
    return g, lufs, peak_db, False


def _detect_track_phrases(scan: dict[str, Any]) -> list[tuple[float, float]]:
    """
    Detect whole musical phrases [(start_sec, end_sec), ...] on a single track
    from its 20ms RMS envelope, bridging micro-pauses < 0.45s.
    """
    env = scan["env_rms_db"]
    ehop = scan["env_hop_sec"]
    dur = scan["duration"]
    if not env or ehop <= 0.0:
        return [(0.0, dur)] if dur > 0.0 else []

    active_vals = sorted(v for v in env if v > -70.0)
    if not active_vals:
        return []
    p75_db = active_vals[int(0.75 * (len(active_vals) - 1))]
    act_db = max(-58.0, p75_db - 26.0)

    raw: list[list[float]] = []
    i = 0
    n = len(env)
    while i < n:
        if env[i] >= act_db:
            s = i
            while i < n and env[i] >= act_db:
                i += 1
            raw.append([s * ehop, min(dur, i * ehop)])
        else:
            i += 1

    if not raw:
        return []

    # Bridge micro-pauses / breaths < 0.45s so rhythmic grooves & legato notes stay one phrase
    merged: list[list[float]] = [list(raw[0])]
    for s, e in raw[1:]:
        if s - merged[-1][1] < 0.45:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    return [(s, e) for s, e in merged if (e - s) >= 0.08]


def _resolve_phrase_first_cut(
    scan: dict[str, Any],
    phrases: list[tuple[float, float]],
    t_grid: float,
    min_t: float,
    max_t: float,
    bar_sec: float,
) -> tuple[float, bool]:
    """
    Independently resolve a section/window cut for THIS track using Phrase-First rules:
    - Overhang tail (<= 1.5 bar past t_grid): shift cut AFTER phrase finishes.
    - Pickup / cymbal roll / strings swell (<= 1.5 bar before t_grid): shift cut BEFORE pickup starts.
    - Deep continuous phrase: snap to quietest breath/dip in +/-1 bar, or mark continuous sustain.
    Returns (resolved_cut_sec, is_continuous_sustain).
    """
    max_shift = min(1.5 * bar_sec, 4.5)
    spanning = None
    for ps, pe in phrases:
        if ps + 0.04 < t_grid < pe - 0.04:
            spanning = (ps, pe)
            break

    if spanning is None:
        return t_grid, False

    ps, pe = spanning
    overhang = pe - t_grid
    pickup = t_grid - ps

    # 1. Tail overhang: let phrase finish naturally
    if overhang <= max_shift and (pe + 0.06) <= max_t:
        return min(max_t, pe + 0.06), False

    # 2. Early pickup / cymbal roll / strings swell: include entire pickup with the upcoming section
    if pickup <= max_shift and (ps - 0.05) >= min_t:
        return max(min_t, ps - 0.05), False

    # 3. Deep continuous phrase: search +/-1 bar (max 3.5s) for a real dip / breath
    env = scan["env_rms_db"]
    ehop = scan["env_hop_sec"]
    if not env or ehop <= 0.0:
        return t_grid, True

    def _idx(t: float) -> int:
        return max(0, min(len(env) - 1, int(round(t / ehop))))

    search_w = min(bar_sec, 3.5)
    s0 = _idx(max(min_t, t_grid - search_w))
    s1 = _idx(min(max_t, t_grid + search_w)) + 1
    if s1 <= s0:
        return t_grid, True

    loc_vals = sorted(env[s0:s1])
    loc_p75 = loc_vals[int(0.75 * (len(loc_vals) - 1))]
    min_i = s0
    min_v = env[s0]
    for idx in range(s0 + 1, s1):
        if env[idx] < min_v:
            min_v = env[idx]
            min_i = idx

    snapped = max(min_t, min(max_t, min_i * ehop))
    if (loc_p75 - min_v >= 14.0) or (min_v < -48.0):
        return snapped, False

    # Unbroken continuous sustain (e.g. Piano chords, legato Strings): return softest point & flag continuous
    soft_w = min(0.75 * bar_sec, 2.5)
    q0 = _idx(max(min_t, t_grid - soft_w))
    q1 = _idx(min(max_t, t_grid + soft_w)) + 1
    q_min_i = q0
    for idx in range(q0 + 1, q1):
        if env[idx] < env[q_min_i]:
            q_min_i = idx
    return max(min_t, min(max_t, q_min_i * ehop)), True


def _phrase_overlap_sec(phrases: list[tuple[float, float]], s: float, e: float) -> float:
    tot = 0.0
    for ps, pe in phrases:
        ov = min(e, pe) - max(s, ps)
        if ov > 0.0:
            tot += ov
    return tot


def snap_cut_to_zero_crossing(wav_path: str, target_wav_sec: float, search_ms: float = 20.0) -> float:
    """
    Search +/- search_ms around target_wav_sec in wav_path for the cleanest
    zero-crossing (lowest local 2 ms peak + minimum sample amplitude, preferring
    just before a transient), returning the sample-exact time in seconds.
    """
    if not wav_path or not os.path.isfile(wav_path):
        return target_wav_sec
    from engine.dsp.audio_convert import ensure_readable_wav

    target_path = ensure_readable_wav(wav_path) or wav_path
    try:
        with open(target_path, "rb") as f:
            parsed = _parse_wav_header(f)
            if parsed is None:
                return target_wav_sec
            afmt, nch, sr, ba, bps, data_off, data_sz = parsed
            total_frames = data_sz // ba
            if total_frames < 4 or sr <= 0:
                return target_wav_sec

            c_idx = max(0, min(total_frames - 1, int(round(float(target_wav_sec) * sr))))
            half = max(4, int(round((float(search_ms) / 1000.0) * sr)))
            s_idx = max(0, c_idx - half)
            e_idx = min(total_frames, c_idx + half + 1)
            n = e_idx - s_idx
            if n < 3:
                return target_wav_sec

            f.seek(data_off + s_idx * ba)
            raw = f.read(n * ba)
            usable = len(raw) - (len(raw) % ba)
            n = usable // ba
            if n < 3:
                return target_wav_sec
            if len(raw) != usable:
                raw = raw[:usable]

            proc_ch = min(nch, 2)
            chs: list[list[float]] = []
            if afmt == 1 and bps == 16:
                a = array.array("h")
                a.frombytes(raw)
                inv = 1.0 / 32768.0
                for c in range(proc_ch):
                    chs.append([a[k] * inv for k in range(c, len(a), nch)])
            elif afmt == 1 and bps == 24:
                mv = memoryview(raw)
                inv = 1.0 / 8388608.0
                for c in range(proc_ch):
                    c_off = c * 3
                    chs.append([
                        int.from_bytes(mv[k : k + 3], "little", signed=True) * inv
                        for k in range(c_off, usable - 2, ba)
                    ])
            elif afmt == 1 and bps == 32:
                a = array.array("i")
                a.frombytes(raw)
                inv = 1.0 / 2147483648.0
                for c in range(proc_ch):
                    chs.append([a[k] * inv for k in range(c, len(a), nch)])
            elif afmt == 3 and bps == 32:
                a = array.array("f")
                a.frombytes(raw)
                for c in range(proc_ch):
                    chs.append([float(a[k]) for k in range(c, len(a), nch)])
            elif afmt == 3 and bps == 64:
                a = array.array("d")
                a.frombytes(raw)
                for c in range(proc_ch):
                    chs.append([float(a[k]) for k in range(c, len(a), nch)])
            else:
                return target_wav_sec
    except OSError:
        return target_wav_sec

    n = min(len(c) for c in chs)
    if n < 3:
        return target_wav_sec

    env = [sum(abs(ch[i]) for ch in chs) for i in range(n)]
    # O(n) sliding-window max over +/-1 ms (2 ms total)
    win_r = max(1, int(round(0.001 * sr)))
    loc_pk = [0.0] * n
    dq: deque[int] = deque()
    for j in range(n + win_r):
        if j < n:
            while dq and env[dq[-1]] <= env[j]:
                dq.pop()
            dq.append(j)
        center = j - win_r
        if center >= 0:
            while dq and dq[0] < center - win_r:
                dq.popleft()
            loc_pk[center] = env[dq[0]] if dq else 0.0

    best_i = c_idx - s_idx
    best_score = float("inf")
    inv_sr_ms = 1000.0 / float(sr)
    for i in range(1, n):
        is_zc = any((ch[i - 1] <= 0.0 <= ch[i]) or (ch[i] <= 0.0 <= ch[i - 1]) for ch in chs)
        amp = env[i]
        slope = sum(abs(ch[i] - ch[i - 1]) for ch in chs)
        dist_ms = abs((s_idx + i) - c_idx) * inv_sr_ms
        pre_bias = 0.0 if (s_idx + i) <= c_idx else 0.015
        score = (0.0 if is_zc else 0.5) + loc_pk[i] * 10.0 + amp * 25.0 + slope * 4.0 + dist_ms * 0.015 + pre_bias
        if score < best_score:
            best_score = score
            best_i = i

    return (s_idx + best_i) / float(sr)


def plan_track_gain_staging(
    wav_path: str,
    track_name: str,
    bus_name: str,
    windows: list[dict[str, Any]],
    cfg: GainStageConfig,
    bpm: float,
    clip_spans: Optional[list[tuple[float, float, float]]] = None,
    mode_override: Optional[str] = None,
    scan_cache: Optional[dict[str, dict[str, Any]]] = None,
    ts_num: int = 4,
    ts_den: int = 4,
) -> Optional[dict[str, Any]]:
    """
    Compute independent Phrase-First per-segment clip gain plan for one audio track.
    clip_spans: list of (timeline_start_sec, timeline_end_sec, wav_offset_sec).
    """
    norm_wp = os.path.normcase(os.path.abspath(wav_path))
    scan = scan_cache.get(norm_wp) if scan_cache is not None else None
    if scan is None:
        scan = _biquad_energy_100ms(wav_path)
        if scan is None:
            return None
        if scan_cache is not None:
            scan_cache[norm_wp] = scan

    dur = scan["duration"]
    if not clip_spans:
        clip_spans = [(0.0, dur, 0.0)]

    whole_lufs, whole_peak, whole_crest, whole_silent = measure_window_loudness(scan, 0.0, dur)
    mode, mode_reason = classify_metering_mode(track_name, bus_name, whole_crest, mode_override=mode_override)

    bar_sec = (60.0 / max(20.0, float(bpm))) * max(1, int(ts_num)) * (4.0 / max(1, int(ts_den)))
    fade_s = max(0.0, cfg.fade_ms) / 1000.0
    phrases = _detect_track_phrases(scan)
    all_segments: list[dict[str, Any]] = []

    def _window_meta_at(t_mid: float) -> tuple[str, int, int]:
        for w in windows:
            if float(w["start_sec"]) <= t_mid <= float(w["end_sec"]):
                return str(w["label"]), int(w["start_bar"]), int(w["end_bar"])
        if windows:
            return str(windows[0]["label"]), int(windows[0]["start_bar"]), int(windows[0]["end_bar"])
        return "FULL", 1, 1

    for cs, ce, coff in clip_spans:
        span_len = ce - cs
        if span_len <= 0.1:
            continue
        tl_to_wav = coff - cs

        # 1. Collect candidate window boundary times strictly inside [cs, ce]
        cand_cuts: list[tuple[float, bool]] = []
        for w in windows[1:]:
            t_grid = float(w["start_sec"])
            if cs + 0.8 < t_grid < ce - 0.8:
                if cfg.phrase_safe:
                    t_wav, is_cont = _resolve_phrase_first_cut(
                        scan,
                        phrases,
                        t_grid + tl_to_wav,
                        cs + tl_to_wav + 0.6,
                        ce + tl_to_wav - 0.6,
                        bar_sec,
                    )
                    t_res = t_wav - tl_to_wav
                else:
                    t_res = t_grid
                    is_cont = False
                cand_cuts.append((t_res, is_cont))

        # Deduplicate & enforce minimum 1.5s segment spacing
        cand_cuts.sort(key=lambda x: x[0])
        clean_cuts: list[tuple[float, bool]] = []
        for t_res, is_cont in cand_cuts:
            if t_res <= cs + 1.0 or t_res >= ce - 1.0:
                continue
            if clean_cuts and (t_res - clean_cuts[-1][0]) < 1.5:
                # Keep non-continuous cut preference if two boundaries collapse
                if clean_cuts[-1][1] and not is_cont:
                    clean_cuts[-1] = (t_res, is_cont)
                continue
            clean_cuts.append((t_res, is_cont))

        # 2. Build initial segments from [cs, *clean_cuts, ce]
        boundaries = [cs] + [t for t, _ in clean_cuts] + [ce]
        cont_flags = [is_c for _, is_c in clean_cuts] + [False]

        win_segs: list[dict[str, Any]] = []
        for idx in range(len(boundaries) - 1):
            s_tl = boundaries[idx]
            e_tl = boundaries[idx + 1]
            s_wav = max(0.0, s_tl + tl_to_wav)
            e_wav = min(dur, e_tl + tl_to_wav)
            lbl, sb, eb = _window_meta_at(0.5 * (s_tl + e_tl))
            g, lufs, pk, is_sil = _compute_gain_for_span(scan, s_wav, e_wav, mode, cfg)
            ov_sec = _phrase_overlap_sec(phrases, s_wav, e_wav)
            if (not whole_silent) and (ov_sec < 0.8 and lufs < whole_lufs - 12.0):
                is_sil = True
            win_segs.append(
                {
                    "label": lbl,
                    "start_bar": sb,
                    "end_bar": eb,
                    "start_sec": s_tl,
                    "end_sec": e_tl,
                    "offset_sec": s_wav,
                    "gain_db": g,
                    "lufs": lufs,
                    "peak_db": pk,
                    "is_silent": is_sil,
                    "right_cont": cont_flags[idx],
                    "fade_in_s": 0.0,
                    "fade_out_s": 0.0,
                }
            )

        # Fill silent / empty segments from nearest active neighbor
        for idx, seg in enumerate(win_segs):
            if seg["is_silent"]:
                if idx > 0 and not win_segs[idx - 1]["is_silent"]:
                    seg["gain_db"] = win_segs[idx - 1]["gain_db"]
                elif idx + 1 < len(win_segs) and not win_segs[idx + 1]["is_silent"]:
                    seg["gain_db"] = win_segs[idx + 1]["gain_db"]

        # 3. Converging Post-Merge Loop (never leaves sub-threshold or continuous-chord cuts)
        changed = True
        while changed and len(win_segs) > 1:
            changed = False
            next_segs: list[dict[str, Any]] = [win_segs[0]]
            for seg in win_segs[1:]:
                prev = next_segs[-1]
                diff = abs(seg["gain_db"] - prev["gain_db"])
                should_merge = (
                    (prev["is_silent"] and seg["is_silent"])
                    or (diff < cfg.min_gain_diff_db)
                    or (cfg.phrase_safe and prev["right_cont"] and diff < cfg.phrase_hold_diff_db)
                )
                if should_merge:
                    prev["end_sec"] = seg["end_sec"]
                    prev["end_bar"] = seg["end_bar"]
                    prev["right_cont"] = seg["right_cont"]
                    s_wav = max(0.0, prev["start_sec"] + tl_to_wav)
                    e_wav = min(dur, prev["end_sec"] + tl_to_wav)
                    g, lufs, pk, is_sil = _compute_gain_for_span(scan, s_wav, e_wav, mode, cfg)
                    prev["gain_db"] = g
                    prev["lufs"] = lufs
                    prev["peak_db"] = pk
                    prev["is_silent"] = is_sil
                    changed = True
                else:
                    next_segs.append(seg)
            win_segs = next_segs

        # 3b. Snap surviving internal split edges to clean zero-crossings
        if len(win_segs) > 1:
            for k in range(len(win_segs) - 1):
                target_wav = win_segs[k]["end_sec"] + tl_to_wav
                snapped_wav = snap_cut_to_zero_crossing(wav_path, target_wav, search_ms=20.0)
                min_w = win_segs[k]["start_sec"] + tl_to_wav + 0.05
                max_w = win_segs[k + 1]["end_sec"] + tl_to_wav - 0.05
                if min_w < max_w:
                    snapped_wav = max(min_w, min(max_w, snapped_wav))
                    snapped_tl = snapped_wav - tl_to_wav
                    win_segs[k]["end_sec"] = snapped_tl
                    win_segs[k + 1]["start_sec"] = snapped_tl
                    win_segs[k + 1]["offset_sec"] = snapped_wav

        # 4. Assign anti-click fades ONLY on surviving internal split edges
        if len(win_segs) > 1:
            for k in range(len(win_segs) - 1):
                f_dur = max(fade_s, 0.035) if win_segs[k]["right_cont"] else fade_s
                win_segs[k]["fade_out_s"] = f_dur
                win_segs[k + 1]["fade_in_s"] = f_dur

        all_segments.extend(win_segs)

    if not all_segments:
        return None

    # 5. Snap touching continuous clip boundaries (e.g. pre-existing splits) when clip gain changes
    for k in range(len(all_segments) - 1):
        a = all_segments[k]
        b = all_segments[k + 1]
        a_dur = a["end_sec"] - a["start_sec"]
        is_touching = (
            abs(a["end_sec"] - b["start_sec"]) <= 0.005
            and abs((a["offset_sec"] + a_dur) - b["offset_sec"]) <= 0.005
        )
        if is_touching and abs(a["gain_db"] - b["gain_db"]) >= 0.05:
            wav_cut = b["offset_sec"]
            snapped_wav = snap_cut_to_zero_crossing(wav_path, wav_cut, search_ms=20.0)
            delta = snapped_wav - wav_cut
            if (
                a["end_sec"] + delta > a["start_sec"] + 0.05
                and b["start_sec"] + delta < b["end_sec"] - 0.05
                and b["offset_sec"] + delta >= 0.0
            ):
                a["end_sec"] += delta
                b["start_sec"] += delta
                b["offset_sec"] += delta
            micro = min(fade_s, 0.005) if fade_s > 0.0 else 0.003
            if a["fade_out_s"] <= 0.0:
                a["fade_out_s"] = micro
            if b["fade_in_s"] <= 0.0:
                b["fade_in_s"] = micro

    avg_gain = sum(s["gain_db"] for s in all_segments) / len(all_segments)
    return {
        "track_name": track_name,
        "bus": bus_name,
        "wav_path": wav_path,
        "sr": scan["sr"],
        "duration_sec": round(dur, 4),
        "mode": mode,
        "mode_reason": mode_reason,
        "measured_lufs": round(whole_lufs, 2),
        "measured_peak_db": round(whole_peak, 2),
        "crest_factor_db": round(whole_crest, 2),
        "is_silent": whole_silent,
        "split_count": len(all_segments),
        "avg_gain_db": round(avg_gain, 2),
        "segments": [
            {
                "label": s["label"],
                "start_bar": int(s["start_bar"]),
                "end_bar": int(s["end_bar"]),
                "start_sec": round(float(s["start_sec"]), 7),
                "end_sec": round(float(s["end_sec"]), 7),
                "offset_sec": round(float(s["offset_sec"]), 7),
                "gain_db": round(float(s["gain_db"]), 2),
                "lufs": round(float(s["lufs"]), 2),
                "peak_db": round(float(s["peak_db"]), 2),
                "fade_in_s": round(float(s["fade_in_s"]), 4),
                "fade_out_s": round(float(s["fade_out_s"]), 4),
            }
            for s in all_segments
        ],
    }


def _sections_from_override(
    sections_override: list[dict[str, Any]],
    bpm: float,
    ts_num: int,
    ts_den: int,
    tempo_map: Optional[TempoMap] = None,
) -> list[SongSection]:
    from engine.dsp.structure import section_color_for

    bar_sec = (60.0 / max(20.0, float(bpm))) * max(1, int(ts_num)) * (4.0 / max(1, int(ts_den)))

    def _bar_t(bar_1based: int) -> float:
        if tempo_map is not None:
            return float(beat_position_to_time(bar_beat_to_beat_position(max(1, int(bar_1based)), 1.0, tempo_map), tempo_map))
        return (max(1, int(bar_1based)) - 1) * bar_sec

    out: list[SongSection] = []
    ordered = sorted(sections_override, key=lambda x: (float(x.get("start_sec", 0.0)), int(x.get("start_bar", 1))))
    for i, item in enumerate(ordered):
        sb = max(1, int(item.get("start_bar", 1)))
        eb = int(item.get("end_bar") or (ordered[i + 1].get("start_bar") if i + 1 < len(ordered) else sb + 8))
        eb = max(sb + 1, eb)
        ss = float(item["start_sec"]) if "start_sec" in item else _bar_t(sb)
        es = float(item["end_sec"]) if "end_sec" in item else _bar_t(eb)
        lbl = str(item.get("label") or "VERSE").strip().upper()
        q_s = float(item["start_beat_qn"]) if "start_beat_qn" in item else (time_to_beat_position(ss, tempo_map) if tempo_map is not None else 0.0)
        q_e = float(item["end_beat_qn"]) if "end_beat_qn" in item else (time_to_beat_position(es, tempo_map) if tempo_map is not None else 0.0)
        out.append(
            SongSection(
                label=lbl,
                start_bar=sb,
                end_bar=eb,
                start_sec=ss,
                end_sec=es,
                color_hex=str(item.get("color_hex") or section_color_for(lbl)),
                energy=float(item.get("energy", 0.5)),
                stem_density=float(item.get("stem_density", 0.5)),
                boundary_confidence=float(item.get("boundary_confidence", 1.0)),
                label_confidence=float(item.get("label_confidence", 1.0)),
                boundary_score=None if item.get("boundary_score") is None else float(item["boundary_score"]),
                boundary_probability=None if item.get("boundary_probability") is None else float(item["boundary_probability"]),
                label_score=None if item.get("label_score") is None else float(item["label_score"]),
                label_source=str(item.get("label_source") or "user_edited"),
                evidence=dict(item.get("evidence") or {}),
                warnings=list(item.get("warnings") or []),
                cluster_id=int(item.get("cluster_id", -1)),
                source=str(item.get("source") or "user_edited"),
                boundary_offset_sec=float(item.get("boundary_offset_sec", 0.0)),
                raw_start_sec=float(item.get("raw_start_sec", ss)),
                raw_end_sec=float(item.get("raw_end_sec", es)),
                snap_mode=str(item.get("snap_mode") or "bar"),
                snap_delta_ms=float(item.get("snap_delta_ms", 0.0)),
                start_beat_qn=q_s,
                end_beat_qn=q_e,
                offset_from_nearest_beat_ms=float(item.get("offset_from_nearest_beat_ms", 0.0)),
                tempo_map_confidence=float(item.get("tempo_map_confidence", tempo_map.global_confidence if tempo_map is not None else 1.0)),
            )
        )
    return out


def analyze_project_gain_staging(
    in_path: str,
    cfg: Optional[GainStageConfig] = None,
    sections_override: Optional[list[dict[str, Any]]] = None,
    mode_overrides: Optional[dict[str, str]] = None,
    tempo_map_override: Optional[dict[str, Any]] = None,
    ml_mode: str = "off",
    ml_model_dir: Optional[str] = None,
    allow_research_models: bool = False,
    progress_cb: Optional[Callable[[str, int, str], None]] = None,
) -> dict[str, Any]:
    """Inspect any supported DAW project and compute its full Gain-Staging + Marker plan."""
    from engine.core.inspector import inspect_daw_project

    if cfg is None:
        cfg = GainStageConfig()
    if mode_overrides is None:
        mode_overrides = {}

    if progress_cb:
        progress_cb("inspect", 15, "Đang đọc cấu trúc project & danh sách track...")
    insp = inspect_daw_project(in_path, group_vocals=True)
    bpm = float(insp.get("bpm") or 120.0)
    ts_str = str(insp.get("time_sig") or "4/4")
    parts = ts_str.split("/")
    ts_num = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 4
    ts_den = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 4

    tracks = insp.get("tracks") or []
    wav_items = [
        {
            "wav_path": t["wav_path"],
            "bus": t.get("bus") or classify_track(t["name"], group_vocals=True) or "FX BUS",
            "name": t["name"],
        }
        for t in tracks
        if t.get("wav_path") and os.path.isfile(t["wav_path"])
    ]

    # Extract existing clip spans/regions across ALL supported DAW adapters
    from engine.dsp.timeline import extract_project_timeline

    _, ext = os.path.splitext(in_path)
    ext = ext.lower()
    native_supported = ext in (".npr", ".cpr", ".rpp", ".als", ".dawproject", ".tracktionedit", ".ardour")

    tl_info = extract_project_timeline(in_path, group_vocals=True)
    arrangement_mode = tl_info["arrangement_mode"]
    structure_warnings = list(tl_info["warnings"])

    clip_spans_by_wav: dict[str, list[tuple[float, float, float]]] = {}
    regions_by_wav: dict[str, list[Any]] = {}
    for st in tl_info.get("stems") or []:
        wp = st.get("wav_path")
        if not wp:
            continue
        norm_p = os.path.normcase(os.path.abspath(wp))
        if st.get("clip_spans"):
            clip_spans_by_wav[norm_p] = st["clip_spans"]
        if st.get("regions"):
            regions_by_wav[norm_p] = st["regions"]

    for item in wav_items:
        norm_p = os.path.normcase(os.path.abspath(item["wav_path"]))
        sp = clip_spans_by_wav.get(norm_p)
        if sp:
            item["clip_spans"] = sp
        regs = regions_by_wav.get(norm_p)
        if regs:
            item["regions"] = regs
    used_timeline_spans = any(it.get("clip_spans") or it.get("regions") for it in wav_items)

    origins = [
        cs - coff
        for spans in clip_spans_by_wav.values()
        for cs, _ce, coff in spans
        if cs >= coff - 1e-4
    ]
    timeline_origin_sec = min(origins) if origins else 0.0
    if timeline_origin_sec < 0.05:
        timeline_origin_sec = 0.0

    tempo_map_obj: Optional[TempoMap] = None
    tempo_map_summary: dict[str, Any] = {}
    tmap_hash = ""
    struct_meta: dict[str, Any] = {
        "analysis_engine": "dsp",
        "ml_requested": False,
        "ml_status": "disabled",
        "ml_model_version": None,
        "ml_model_sha256": None,
        "ml_license_tier": None,
        "fusion_profile": None,
        "calibration_version": None,
        "fallback_reason": None,
    }
    if sections_override is not None and len(sections_override) > 0:
        if tempo_map_override and isinstance(tempo_map_override, dict):
            tempo_map_obj = TempoMap.from_dict(tempo_map_override)
            tempo_map_summary = tempo_map_obj.to_summary_dict()
            tmap_hash = tempo_map_hash(tempo_map_obj)
        else:
            est_dur = max((float(s.get("end_sec", 0.0)) for s in sections_override), default=60.0)
            tempo_map_obj = build_constant_tempo_map(bpm, max(1.0, est_dur), ts_num, ts_den, source="daw_map", confidence=0.85)
            tempo_map_summary = tempo_map_obj.to_summary_dict()
            tmap_hash = tempo_map_hash(tempo_map_obj)
        sections = _sections_from_override(sections_override, bpm, ts_num, ts_den, tempo_map=tempo_map_obj)
    else:
        if progress_cb:
            progress_cb("structure", 30, "Đang phân tích cấu trúc bài hát (DSP + Hybrid ML)...")
        st_cfg = StructureConfig(
            ml_mode=ml_mode if ml_mode in ("off", "shadow", "hybrid") else "off",
            ml_model_dir=ml_model_dir,
            allow_research_models=allow_research_models,
        )
        st_res = analyze_song_structure(
            wav_items,
            bpm,
            ts_num,
            ts_den,
            arrangement_mode=arrangement_mode,
            extra_warnings=structure_warnings,
            config=st_cfg,
        )
        sections = st_res.sections
        structure_warnings = list(st_res.warnings)
        tempo_map_obj = st_res.tempo_map
        tempo_map_summary = dict(st_res.tempo_map_summary or {})
        tmap_hash = st_res.tempo_map_hash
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
        }
        if not used_timeline_spans and timeline_origin_sec > 0.0:
            if tempo_map_obj is not None:
                tempo_map_obj = TempoMap.from_dict({
                    **tempo_map_obj.to_dict(),
                    "project_start_sec": float(tempo_map_obj.project_start_sec) + timeline_origin_sec,
                    "first_downbeat_sec": None if tempo_map_obj.first_downbeat_sec is None else float(tempo_map_obj.first_downbeat_sec) + timeline_origin_sec,
                    "duration_sec": float(tempo_map_obj.duration_sec) + timeline_origin_sec,
                })
                tempo_map_summary = tempo_map_obj.to_summary_dict()
                tmap_hash = tempo_map_hash(tempo_map_obj)
            for s in sections:
                s.start_sec = round(s.start_sec + timeline_origin_sec, 4)
                s.end_sec = round(s.end_sec + timeline_origin_sec, 4)
                if s.raw_start_sec is not None:
                    s.raw_start_sec = round(s.raw_start_sec + timeline_origin_sec, 4)
                if s.raw_end_sec is not None:
                    s.raw_end_sec = round(s.raw_end_sec + timeline_origin_sec, 4)
                if tempo_map_obj is not None:
                    qs = time_to_beat_position(s.start_sec, tempo_map_obj)
                    qe = time_to_beat_position(s.end_sec, tempo_map_obj)
                    sb_m, _ = beat_position_to_bar_beat(qs, tempo_map_obj)
                    eb_m, _ = beat_position_to_bar_beat(max(qs + 0.5, qe), tempo_map_obj)
                    s.start_bar = max(1, sb_m)
                    s.end_bar = max(s.start_bar + 1, eb_m)
                    s.start_beat_qn = qs
                    s.end_beat_qn = qe

    windows = build_gain_windows(sections, bpm, ts_num, ts_den, window_bars=cfg.window_bars, tempo_map=tempo_map_obj)

    scan_cache: dict[str, dict[str, Any]] = {}
    track_plans: list[dict[str, Any]] = []
    max_dur = 0.0
    valid_tracks = [t for t in tracks if t.get("wav_path") and os.path.isfile(t.get("wav_path"))]
    n_valid = max(1, len(valid_tracks))
    for idx_t, t in enumerate(valid_tracks):
        if progress_cb:
            pct = 60 + int(35 * idx_t / n_valid)
            progress_cb("measure", pct, f"Đang đo LUFS / Peak ({idx_t + 1}/{len(valid_tracks)}): {t['name']}")
        wp = t.get("wav_path")
        if not wp or not os.path.isfile(wp):
            continue
        tkey = t.get("id") or wp
        m_ov = mode_overrides.get(tkey) or mode_overrides.get(wp) or mode_overrides.get(t["name"])
        spans = clip_spans_by_wav.get(os.path.normcase(os.path.abspath(wp)))
        bus = t.get("bus") or classify_track(t["name"], group_vocals=True) or "FX BUS"
        plan = plan_track_gain_staging(
            wp,
            t["name"],
            bus,
            windows,
            cfg,
            bpm,
            clip_spans=spans,
            mode_override=m_ov,
            scan_cache=scan_cache,
            ts_num=ts_num,
            ts_den=ts_den,
        )
        if plan is not None:
            plan["track_id"] = tkey
            track_plans.append(plan)
            if plan["duration_sec"] > max_dur:
                max_dur = plan["duration_sec"]

    return {
        "daw": insp.get("daw") or ext,
        "ext": ext,
        "path": in_path,
        "project_name": insp.get("project_name") or os.path.splitext(os.path.basename(in_path))[0],
        "bpm": round(bpm, 2),
        "time_sig": ts_str,
        "duration_sec": round(max_dur, 4),
        "native_clip_gain_supported": native_supported,
        "arrangement_mode": arrangement_mode,
        "structure_warnings": structure_warnings,
        "tempo_map_summary": tempo_map_summary,
        "tempo_map": tempo_map_obj.to_compact_dict() if tempo_map_obj is not None else None,
        "tempo_map_hash": tmap_hash,
        **struct_meta,
        "sections": [s.to_dict() for s in sections],
        "windows": windows,
        "tracks": track_plans,
    }
