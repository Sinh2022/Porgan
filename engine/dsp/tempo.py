import math
import os
import re
from typing import Optional

from engine.core.classifier import classify_track
from engine.dsp.silence import read_wav_metadata, read_wav_peaks

_WET_RE = re.compile(
    r"\b(?:reverb|verb|delay|reverse|impact|sweep|riser|ambient|fx|sfx|noise|crowd)\b",
    re.IGNORECASE,
)


def _modal_duration(entries: list[tuple[str, float]]) -> Optional[float]:
    long_d = [d for _, d in entries if d >= 15.0]
    if not long_d:
        return None
    buckets: dict[int, int] = {}
    for d in long_d:
        k = int(round(d / 2.0)) * 2
        buckets[k] = buckets.get(k, 0) + 1
    return float(max(buckets.items(), key=lambda kv: (kv[1], kv[0]))[0])


def _fft_complex(a: list[complex], inverse: bool = False) -> list[complex]:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    ln = 2
    while ln <= n:
        ang = (2.0 if inverse else -2.0) * math.pi / ln
        wl = complex(math.cos(ang), math.sin(ang))
        half = ln >> 1
        for i in range(0, n, ln):
            w = 1.0 + 0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wl
        ln <<= 1
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            a[i] *= inv_n
    return a


def detect_bpm_detailed(
    wav_paths: list[str],
    min_bpm: float = 58.0,
    max_bpm: float = 185.0,
) -> dict:
    """
    High-precision BPM estimator using duration-consensus dry stem selection,
    5ms log-energy adaptive onset flux, FFT-accelerated unbiased autocorrelation,
    and harmonic-comb refinement.
    Returns {"bpm", "score", "confidence", "alt_bpm"}.
    """
    fallback = {"bpm": 120.0, "score": 0.0, "confidence": 0.0, "alt_bpm": 60.0}
    if not wav_paths:
        return fallback

    entries: list[tuple[str, float]] = []
    for p in wav_paths:
        if not p or not os.path.isfile(p):
            continue
        meta = read_wav_metadata(p)
        if meta and meta["duration"] >= 4.0:
            entries.append((p, meta["duration"]))
    if not entries:
        return fallback

    modal_dur = _modal_duration(entries)
    seen_lr: set[str] = set()
    scored: list[tuple[int, float, str]] = []

    for p, dur in entries:
        stem = os.path.splitext(os.path.basename(p))[0]
        low = stem.lower()
        base_lr = re.sub(r"([._\s-][lr])$", "", low)
        if base_lr in seen_lr:
            continue
        seen_lr.add(base_lr)

        bus = classify_track(stem) or "VOCAL"
        is_wet = bool(_WET_RE.search(re.sub(r"[-_]+", " ", stem)))
        if is_wet:
            prio = 1
        elif any(k in low for k in ("kick", "snare", "rimshot", "clap")):
            prio = 12
        elif any(k in low for k in ("hihat", "hat", "drum", "perc", "shaker", "tamb", "oh", "room", "tom")):
            prio = 10
        elif bus in ("DRUM BUS", "PERCUSSION BUS"):
            prio = 9
        elif bus == "BASS BUS":
            prio = 7
        elif bus in ("KEY BUS", "SYNTH BUS", "GUITAR BUS"):
            prio = 5
        else:
            prio = 2

        if modal_dur is not None:
            if abs(dur - modal_dur) / max(1.0, modal_dur) <= 0.06:
                prio += 15
            elif dur < 12.0:
                prio -= 10
            else:
                prio -= 5

        if low in ("kick", "snare", "drum", "drums", "hihat", "bass", "piano", "comp kick", "oh", "room"):
            prio += 4

        scored.append((prio, dur, p))

    if not scored:
        return fallback

    scored.sort(key=lambda x: (-x[0], -x[1]))
    chosen = scored[:8]

    hop = 0.005  # 5 ms = 200 Hz
    combined: Optional[list[float]] = None

    for prio, _dur, p in chosen:
        info = read_wav_peaks(p, hop_sec=hop, max_dur_sec=110.0)
        if not info or len(info["peaks"]) < 600:
            continue
        pks = info["peaks"]
        n = len(pks)
        log_e = [math.log1p(60.0 * x) for x in pks]
        onset = [0.0] * n
        for i in range(1, n):
            d = log_e[i] - log_e[i - 1]
            if d > 0.0:
                onset[i] = d

        win = 32  # +-160 ms local baseline subtraction
        ps = [0.0] * (n + 1)
        for i in range(n):
            ps[i + 1] = ps[i] + onset[i]
        sharp = [0.0] * n
        for i in range(n):
            lo = max(0, i - win)
            hi = min(n, i + win + 1)
            v = onset[i] - 0.9 * (ps[hi] - ps[lo]) / (hi - lo)
            if v > 0.0:
                sharp[i] = v

        nz = [v for v in sharp if v > 1e-6]
        if len(nz) < 15:
            continue
        rms = math.sqrt(sum(v * v for v in nz) / len(nz))
        if rms <= 1e-6:
            continue
        inv = 1.0 / rms
        w = 2.0 if prio >= 24 else (1.3 if prio >= 20 else 0.8)

        if combined is None:
            combined = [v * inv * w for v in sharp]
        else:
            if len(sharp) > len(combined):
                combined.extend([0.0] * (len(sharp) - len(combined)))
            for i in range(n):
                combined[i] += sharp[i] * inv * w

    if not combined:
        return fallback

    mx = max(combined)
    if mx <= 1e-6:
        return fallback
    nz_i = [i for i, v in enumerate(combined) if v > mx * 0.08]
    if len(nz_i) < 20:
        return fallback

    s_i = nz_i[0]
    e_i = min(nz_i[-1] + 1, s_i + int(65.0 / hop))
    seg = combined[s_i:e_i]
    m = len(seg)
    if m < 600:
        return fallback

    mu = sum(seg) / m
    z = [x - mu for x in seg]
    e0 = sum(x * x for x in z) + 1e-9

    nfft = 1
    while nfft < 2 * m:
        nfft <<= 1
    buf = [complex(z[i], 0.0) if i < m else 0j for i in range(nfft)]
    _fft_complex(buf, inverse=False)
    for i in range(nfft):
        c = buf[i]
        buf[i] = complex(c.real * c.real + c.imag * c.imag, 0.0)
    _fft_complex(buf, inverse=True)

    max_lag = min(m // 2, int(60.0 / (max(30.0, min_bpm - 3.0) * hop)) * 4 + 10)
    acf = [buf[k].real / (e0 * (1.0 - k / m) + 1e-9) if k < m else 0.0 for k in range(max_lag + 1)]

    def _interp(lf: float) -> float:
        lo = int(math.floor(lf))
        if lo < 1 or lo + 1 > max_lag:
            return 0.0
        f = lf - lo
        return acf[lo] * (1.0 - f) + acf[lo + 1] * f

    best_score = -1.0
    best_bpm = 120.0
    for b4 in range(int(min_bpm * 4), int(max_bpm * 4) + 1):
        bpm = b4 * 0.25
        lf = 60.0 / (bpm * hop)
        comb = (
            1.00 * _interp(lf)
            + 0.70 * _interp(lf * 2.0)
            + 0.35 * _interp(lf * 3.0)
            + 0.45 * _interp(lf * 4.0)
            + 0.12 * _interp(lf * 0.5)
        )
        prior = math.exp(-0.5 * ((math.log2(bpm / 108.0)) / 0.78) ** 2)
        sc = comb * (0.88 + 0.12 * prior)
        if sc > best_score:
            best_score = sc
            best_bpm = bpm

    fine_best = (-1.0, best_bpm)
    for step in range(-20, 21):
        bpm = best_bpm + step * 0.05
        if bpm < min_bpm or bpm > max_bpm:
            continue
        lf = 60.0 / (bpm * hop)
        comb = (
            1.00 * _interp(lf)
            + 0.70 * _interp(lf * 2.0)
            + 0.35 * _interp(lf * 3.0)
            + 0.45 * _interp(lf * 4.0)
            + 0.12 * _interp(lf * 0.5)
        )
        if comb > fine_best[0]:
            fine_best = (comb, bpm)

    fb = fine_best[1]
    # Octave disambiguation: if a slow tempo (< 82 BPM) has an equally strong 2x pulse
    # (ratio >= 0.90), prefer the 2x tempo (e.g. 128 BPM / 134 BPM over 64 / 67 BPM).
    if fb < 82.0 and fb * 2.0 <= max_bpm:
        lf_slow = 60.0 / (fb * hop)
        lf_fast = 60.0 / (fb * 2.0 * hop)
        a_slow = _interp(lf_slow)
        a_fast = _interp(lf_fast)
        if a_slow > 0.05 and a_fast >= 0.90 * a_slow:
            fb = fb * 2.0

    if abs(fb - round(fb)) <= 0.18:
        fb = float(round(fb))
    else:
        fb = round(fb * 2.0) / 2.0

    raw_score = max(0.0, float(fine_best[0]))
    if raw_score < 0.28 and chosen:
        rms_res = _detect_bpm_rms_fallback(chosen[0][2], min_bpm, max_bpm, fb)
        if rms_res and rms_res["score"] > raw_score:
            return rms_res

    conf = min(1.0, max(0.0, raw_score / 1.2))
    alt_bpm = round(fb * 2.0, 1) if fb < 95.0 else round(fb / 2.0, 1)

    return {
        "bpm": round(fb, 2),
        "score": round(raw_score, 4),
        "confidence": round(conf, 3),
        "alt_bpm": alt_bpm,
    }


def _detect_bpm_rms_fallback(
    wav_path: str,
    min_bpm: float,
    max_bpm: float,
    hint_bpm: float,
) -> Optional[dict]:
    """
    10ms-hop log-RMS + low-band (<250 Hz) onset flux autocorrelation fallback
    for heavily limited full-mix stereo tracks where broadband peak amplitude is flat.
    """
    import array
    from engine.dsp.audio_convert import ensure_readable_wav
    from engine.dsp.silence import _parse_wav_header

    resolved = ensure_readable_wav(wav_path) or wav_path
    try:
        with open(resolved, "rb") as f:
            parsed = _parse_wav_header(f)
            if not parsed:
                return None
            afmt, nch, sr, ba, bps, data_off, data_sz = parsed
            total_frames = data_sz // ba
            max_frames = min(total_frames, int(sr * 90.0))
            if max_frames < int(sr * 6.0):
                return None
            stride = max(1, int(round(sr / 8000.0)))
            elem_stride = stride * nch
            eff_sr = sr / float(stride)
            f.seek(data_off)
            raw = f.read(max_frames * ba)
    except OSError:
        return None

    mono: list[float] = []
    if afmt == 1 and bps == 16:
        a = array.array("h")
        a.frombytes(raw)
        inv = 1.0 / 32768.0
        mono = [x * inv for x in a[::elem_stride]]
    elif afmt == 3 and bps == 32:
        a = array.array("f")
        a.frombytes(raw)
        mono = list(a[::elem_stride])
    elif afmt == 3 and bps == 64:
        a = array.array("d")
        a.frombytes(raw)
        mono = list(a[::elem_stride])
    elif afmt == 1 and bps == 32:
        a = array.array("i")
        a.frombytes(raw)
        inv = 1.0 / 2147483648.0
        mono = [x * inv for x in a[::elem_stride]]
    elif afmt == 1 and bps == 24:
        step = 3 * elem_stride
        inv = 1.0 / 8388608.0
        mv = memoryview(raw)
        mono = [
            int.from_bytes(mv[idx : idx + 3], "little", signed=True) * inv
            for idx in range(0, len(raw) - 2, step)
        ]

    if len(mono) < 4000:
        return None

    hop_s = 0.01
    hop_n = max(1, int(round(eff_sr * hop_s)))
    a_lp = 1.0 - math.exp(-2.0 * math.pi * 250.0 / eff_sr)
    lp = 0.0
    env_full: list[float] = []
    env_low: list[float] = []
    n_hops = len(mono) // hop_n
    for h in range(n_hops):
        s0 = h * hop_n
        sq_f = 0.0
        sq_l = 0.0
        for x in mono[s0 : s0 + hop_n]:
            lp += a_lp * (x - lp)
            sq_f += x * x
            sq_l += lp * lp
        env_full.append(math.log1p(40.0 * math.sqrt(sq_f / hop_n)))
        env_low.append(math.log1p(40.0 * math.sqrt(sq_l / hop_n)))

    m = len(env_full)
    if m < 400:
        return None

    onset = [0.0] * m
    for i in range(1, m):
        df = max(0.0, env_full[i] - env_full[i - 1])
        dl = max(0.0, env_low[i] - env_low[i - 1])
        onset[i] = 0.65 * df + 0.35 * dl

    win = 16
    ps = [0.0] * (m + 1)
    for i in range(m):
        ps[i + 1] = ps[i] + onset[i]
    seg = [
        max(0.0, onset[i] - 0.9 * (ps[min(m, i + win + 1)] - ps[max(0, i - win)]) / max(1, min(m, i + win + 1) - max(0, i - win)))
        for i in range(m)
    ]

    mu = sum(seg) / m
    z = [x - mu for x in seg]
    e0 = sum(x * x for x in z) + 1e-9

    nfft = 1
    while nfft < 2 * m:
        nfft <<= 1
    buf = [complex(z[i], 0.0) if i < m else 0j for i in range(nfft)]
    _fft_complex(buf, inverse=False)
    for i in range(nfft):
        c = buf[i]
        buf[i] = complex(c.real * c.real + c.imag * c.imag, 0.0)
    _fft_complex(buf, inverse=True)

    fps = eff_sr / float(hop_n)
    max_lag = min(m // 2, int(60.0 / (max(30.0, min_bpm - 3.0)) * fps) * 4 + 10)
    acf = [buf[k].real / (e0 * (1.0 - k / m) + 1e-9) if k < m else 0.0 for k in range(max_lag + 1)]

    def _interp(lf: float) -> float:
        lo = int(math.floor(lf))
        if lo < 1 or lo + 1 > max_lag:
            return 0.0
        f = lf - lo
        return acf[lo] * (1.0 - f) + acf[lo + 1] * f

    best_score = -1.0
    best_bpm = 120.0
    for b4 in range(int(min_bpm * 4), int(max_bpm * 4) + 1):
        bpm = b4 * 0.25
        lf = (60.0 / bpm) * fps
        comb = (
            1.00 * _interp(lf)
            + 0.70 * _interp(lf * 2.0)
            + 0.35 * _interp(lf * 3.0)
            + 0.45 * _interp(lf * 4.0)
            + 0.12 * _interp(lf * 0.5)
        )
        prior = math.exp(-0.5 * ((math.log2(bpm / 108.0)) / 0.78) ** 2)
        sc = comb * (0.88 + 0.12 * prior)
        if sc > best_score:
            best_score = sc
            best_bpm = bpm

    fine_best = (-1.0, best_bpm)
    for step in range(-20, 21):
        bpm = best_bpm + step * 0.05
        if bpm < min_bpm or bpm > max_bpm:
            continue
        lf = (60.0 / bpm) * fps
        comb = (
            1.00 * _interp(lf)
            + 0.70 * _interp(lf * 2.0)
            + 0.35 * _interp(lf * 3.0)
            + 0.45 * _interp(lf * 4.0)
            + 0.12 * _interp(lf * 0.5)
        )
        if comb > fine_best[0]:
            fine_best = (comb, bpm)

    fb = fine_best[1]
    if fb < 82.0 and fb * 2.0 <= max_bpm:
        a_slow = _interp((60.0 / fb) * fps)
        a_fast = _interp((60.0 / (fb * 2.0)) * fps)
        matches_hint = abs(fb * 2.0 - hint_bpm) / max(1.0, hint_bpm) <= 0.04
        if (a_slow > 0.05 and a_fast >= 0.85 * a_slow) or matches_hint:
            fb = fb * 2.0

    if abs(fb - round(fb)) <= 0.18:
        fb = float(round(fb))
    else:
        fb = round(fb * 2.0) / 2.0

    raw_score = max(0.0, float(fine_best[0]))
    conf = min(1.0, max(0.0, raw_score / 1.2))
    alt_bpm = round(fb * 2.0, 1) if fb < 95.0 else round(fb / 2.0, 1)
    return {
        "bpm": round(fb, 2),
        "score": round(raw_score, 4),
        "confidence": round(conf, 3),
        "alt_bpm": alt_bpm,
    }


def detect_bpm_from_wavs(
    wav_paths: list[str],
    min_bpm: float = 58.0,
    max_bpm: float = 185.0,
) -> tuple[float, float]:
    """Estimate project BPM from a list of WAV stem paths. Returns (bpm, score)."""
    res = detect_bpm_detailed(wav_paths, min_bpm=min_bpm, max_bpm=max_bpm)
    return float(res["bpm"]), float(res["score"])


def is_default_daw_tempo(bpm: float, daw_ext: str) -> bool:
    ext = (daw_ext or "").lower()
    if ext == ".flp":
        return abs(bpm - 130.0) < 0.05
    return abs(bpm - 120.0) < 0.05


def resolve_project_tempo(
    current_bpm: float,
    daw_ext: str,
    wav_paths: list[str],
    auto_tempo: bool = True,
    bpm_override: Optional[float] = None,
) -> tuple[float, bool]:
    """Return (final_bpm, was_updated)."""
    if bpm_override is not None and 20.0 <= bpm_override <= 300.0:
        final_b = round(float(bpm_override), 2)
        return final_b, abs(final_b - current_bpm) > 0.05

    if auto_tempo and is_default_daw_tempo(current_bpm, daw_ext) and wav_paths:
        det, score = detect_bpm_from_wavs(wav_paths)
        if score > 0.18 and 20.0 <= det <= 300.0:
            return det, abs(det - current_bpm) > 0.05

    return current_bpm, False
