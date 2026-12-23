import array
import math
import os
import re
from typing import Optional

from engine.core.classifier import classify_track
from engine.dsp.silence import _parse_wav_header, read_wav_metadata

_NON_TONAL_RE = re.compile(
    r"\b(?:"
    r"reverb|verb|delay|reverse|impact|sweep|riser|ambient|fx|sfx|noise|"
    r"drum|drums|kick|snare|hat|hihat|cymbal|crash|ride|tom|toms|"
    r"perc|shaker|tamb|oh|room|rim|rimshot|clap"
    r")\b",
    re.IGNORECASE,
)

MAJ_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MIN_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
CAMELOT_MAJ = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MIN = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]

# Ensemble pitch-class profiles: Shaath (2011), Temperley (2005), Krumhansl-Kessler (1990)
_SHAATH_MAJ = [6.6, 2.0, 3.5, 2.3, 4.3, 4.0, 2.3, 5.2, 2.3, 3.7, 2.3, 3.4]
_SHAATH_MIN = [6.5, 2.8, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2]
_TEMP_MAJ = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
_TEMP_MIN = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]
_KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

_NFFT = 4096
_HANN = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (_NFFT - 1))) for i in range(_NFFT)]


def _fft_radix2(x: list[complex]) -> list[complex]:
    n = len(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]
    ln = 2
    while ln <= n:
        ang = -2.0 * math.pi / ln
        wl = complex(math.cos(ang), math.sin(ang))
        half = ln >> 1
        for i in range(0, n, ln):
            w = 1.0 + 0j
            for k in range(half):
                u = x[i + k]
                v = x[i + k + half] * w
                x[i + k] = u + v
                x[i + k + half] = u - v
                w *= wl
        ln <<= 1
    return x


def _pearson_corr(a: list[float], b: list[float]) -> float:
    ma = sum(a) / 12.0
    mb = sum(b) / 12.0
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db + 1e-12)


def _modal_duration(entries: list[tuple[str, float]]) -> Optional[float]:
    long_d = [d for _, d in entries if d >= 15.0]
    if not long_d:
        return None
    buckets: dict[int, int] = {}
    for d in long_d:
        k = int(round(d / 2.0)) * 2
        buckets[k] = buckets.get(k, 0) + 1
    return float(max(buckets.items(), key=lambda kv: (kv[1], kv[0]))[0])


def _sample_active_frames(path: str, target_sr: int = 5512, n_wins: int = 20) -> tuple[list[list[float]], float]:
    from engine.dsp.audio_convert import ensure_readable_wav

    target_path = ensure_readable_wav(path) or path
    try:
        with open(target_path, "rb") as f:
            parsed = _parse_wav_header(f)
            if not parsed:
                return [], 0.0
            afmt, nch, sr, ba, bps, doff, dsz = parsed
            total_frames = dsz // ba
            decim = max(1, sr // target_sr)
            eff_sr = sr / float(decim)
            win_raw = _NFFT * decim
            if total_frames < win_raw:
                return [], 0.0

            n_w = min(n_wins, max(1, total_frames // win_raw))
            start_f = int(total_frames * 0.05)
            end_f = max(start_f + win_raw, int(total_frames * 0.95) - win_raw)
            step_f = (end_f - start_f) // max(1, n_w - 1) if n_w > 1 else 0
            sub = min(4, decim)
            stride = max(1, decim // sub)

            out: list[list[float]] = []
            for wi in range(n_w):
                foff = min(total_frames - win_raw, start_f + wi * step_f)
                f.seek(doff + foff * ba)
                raw = f.read(win_raw * ba)
                if len(raw) < win_raw * ba:
                    continue

                buf = [0.0] * _NFFT
                if afmt == 3 and bps == 32:
                    vals = array.array("f")
                    vals.frombytes(raw)
                    for k in range(_NFFT):
                        base = k * decim * nch
                        acc = 0.0
                        for s in range(sub):
                            acc += vals[base + s * stride * nch]
                        buf[k] = acc / sub
                elif afmt == 3 and bps == 64:
                    vals = array.array("d")
                    vals.frombytes(raw)
                    for k in range(_NFFT):
                        base = k * decim * nch
                        acc = 0.0
                        for s in range(sub):
                            acc += vals[base + s * stride * nch]
                        buf[k] = acc / sub
                elif afmt == 1 and bps == 16:
                    vals = array.array("h")
                    vals.frombytes(raw)
                    inv = 1.0 / (32768.0 * sub)
                    for k in range(_NFFT):
                        base = k * decim * nch
                        acc = 0.0
                        for s in range(sub):
                            acc += vals[base + s * stride * nch]
                        buf[k] = acc * inv
                elif afmt == 1 and bps == 24:
                    mv = memoryview(raw)
                    inv = 1.0 / (8388608.0 * sub)
                    for k in range(_NFFT):
                        base = k * decim * ba
                        acc = 0.0
                        for s in range(sub):
                            pos = base + s * stride * ba
                            v = mv[pos] | (mv[pos + 1] << 8) | (mv[pos + 2] << 16)
                            if v & 0x800000:
                                v -= 0x1000000
                            acc += v
                        buf[k] = acc * inv
                elif afmt == 1 and bps == 32:
                    vals = array.array("i")
                    vals.frombytes(raw)
                    inv = 1.0 / (2147483648.0 * sub)
                    for k in range(_NFFT):
                        base = k * decim * nch
                        acc = 0.0
                        for s in range(sub):
                            acc += vals[base + s * stride * nch]
                        buf[k] = acc * inv

                rms = math.sqrt(sum(v * v for v in buf) / _NFFT)
                if rms > 0.002:
                    out.append(buf)
            return out, eff_sr
    except OSError:
        return [], 0.0


def detect_key_from_wavs(wav_paths: list[str]) -> dict:
    """
    Estimate musical key + Camelot code from tonal stems using multi-stem
    HPCP (Harmonic Pitch Class Profile), bass-register weighting, cadence
    weighting, and auto-calibrated A4 reference tuning.
    """
    empty = {
        "key": None,
        "short": None,
        "camelot": None,
        "confidence": 0.0,
        "a4_hz": None,
        "alt_key": None,
        "alt_short": None,
        "alt_camelot": None,
    }
    if not wav_paths:
        return empty

    entries: list[tuple[str, float]] = []
    for p in wav_paths:
        if not p or not os.path.isfile(p):
            continue
        m = read_wav_metadata(p)
        if m and m["duration"] >= 2.0:
            entries.append((p, m["duration"]))
    if not entries:
        return empty

    md = _modal_duration(entries)
    tonal: list[tuple[float, bool, str]] = []
    fallback: list[tuple[float, bool, str]] = []
    seen_lr: set[str] = set()

    for p, dur in entries:
        stem = os.path.splitext(os.path.basename(p))[0]
        low = stem.lower()
        base_lr = re.sub(r"([._\s-][lr])$", "", low)
        if base_lr in seen_lr:
            continue
        seen_lr.add(base_lr)

        dur_ok = (md is None) or (abs(dur - md) / max(1.0, md) <= 0.08)
        bus = classify_track(stem)
        is_nt = bool(_NON_TONAL_RE.search(re.sub(r"[-_]+", " ", stem)))
        if dur_ok and not is_nt and bus in (
            "BASS BUS",
            "KEY BUS",
            "SYNTH BUS",
            "GUITAR BUS",
            "STRINGS BUS",
            "BRASS BUS",
            "WOODWINDS BUS",
            "CHOIR BUS",
            "WORLD BUS",
        ):
            w = 2.2 if bus == "BASS BUS" else (2.0 if bus in ("KEY BUS", "SYNTH BUS") else 1.4)
            tonal.append((w, bus == "BASS BUS", p))
        elif dur_ok and not is_nt:
            fallback.append((1.0, False, p))

    if tonal:
        chosen = sorted(tonal, key=lambda x: -x[0])[:6]
    elif fallback:
        chosen = sorted(fallback, key=lambda x: -x[0])[:4]
    else:
        chosen = [(1.0, False, p) for p, _ in entries[:3]]

    all_peaks: list[tuple[bool, bool, float, list[tuple[float, float]]]] = []
    sin_dev = 0.0
    cos_dev = 0.0

    for w, is_bass, p in chosen:
        frames, sr = _sample_active_frames(p)
        if not frames or sr <= 0.0:
            continue
        df = sr / float(_NFFT)
        k_lo = max(2, int(45.0 / df))
        k_hi = min(_NFFT // 2 - 2, int(2200.0 / df))
        active_cnt = len(frames)

        for idx_a, buf in enumerate(frames):
            is_cad = idx_a <= 1 or idx_a >= active_cnt - 2
            xc = [complex(buf[i] * _HANN[i], 0.0) for i in range(_NFFT)]
            _fft_radix2(xc)
            mags = [abs(xc[k]) for k in range(k_hi + 2)]
            avg_m = sum(mags[k_lo:k_hi]) / max(1, k_hi - k_lo)
            thresh = avg_m * 1.8
            frame_pks: list[tuple[float, float]] = []

            for k in range(k_lo, k_hi):
                mk = mags[k]
                if mk > thresh and mk > mags[k - 1] and mk >= mags[k + 1]:
                    denom = mags[k - 1] - 2.0 * mk + mags[k + 1]
                    delta = 0.5 * (mags[k - 1] - mags[k + 1]) / denom if abs(denom) > 1e-12 else 0.0
                    delta = max(-0.5, min(0.5, delta))
                    freq = (k + delta) * df
                    if 130.0 <= freq <= 1400.0:
                        midi_raw = 69.0 + 12.0 * math.log2(freq / 440.0)
                        frac = midi_raw - round(midi_raw)
                        ang = frac * 2.0 * math.pi
                        pw = math.log1p(12.0 * mk)
                        sin_dev += math.sin(ang) * pw
                        cos_dev += math.cos(ang) * pw
                    frame_pks.append((freq, mk))

            if frame_pks:
                all_peaks.append((is_bass, is_cad, w, frame_pks))

    if not all_peaks:
        return empty

    tun_semi = math.atan2(sin_dev, cos_dev) / (2.0 * math.pi) if (sin_dev != 0.0 or cos_dev != 0.0) else 0.0
    tun_semi = max(-0.4, min(0.4, tun_semi))
    a4_hz = 440.0 * (2.0 ** (tun_semi / 12.0))

    hpcp = [0.0] * 12
    hpcp_bass = [0.0] * 12
    hpcp_cad = [0.0] * 12

    for is_bass, is_cad, w, frame_pks in all_peaks:
        lc = [0.0] * 12
        lb = [0.0] * 12
        for freq, mk in frame_pks:
            midi = 69.0 + 12.0 * math.log2(freq / a4_hz)
            pc = int(round(midi)) % 12
            dev = abs(midi - round(midi))
            if dev > 0.35:
                continue
            wt = math.cos(dev * math.pi / 0.7) ** 2
            oct_w = 1.35 if freq < 260.0 else (1.0 if freq <= 900.0 else 0.65)
            val = math.log1p(15.0 * mk) * wt * oct_w
            lc[pc] += val
            if freq <= 240.0:
                lb[pc] += val

        s_lc = sum(lc)
        if s_lc > 1e-6:
            for i in range(12):
                nv = lc[i] / s_lc
                hpcp[i] += w * nv
                if is_cad:
                    hpcp_cad[i] += w * nv
        s_lb = sum(lb)
        if s_lb > 1e-6:
            bw = w * (2.5 if is_bass else 0.7)
            for i in range(12):
                hpcp_bass[i] += bw * (lb[i] / s_lb)

    sh = sum(hpcp) or 1.0
    hpcp = [x / sh for x in hpcp]
    sb = sum(hpcp_bass) or 1.0
    hpcp_bass = [x / sb for x in hpcp_bass]
    sc_cad = sum(hpcp_cad) or 1.0
    hpcp_cad = [x / sc_cad for x in hpcp_cad]

    cands: list[tuple[float, str, str, str]] = []
    for root in range(12):
        rot = hpcp[root:] + hpcp[:root]
        bass_bonus = 0.12 * hpcp_bass[root] + 0.04 * hpcp_bass[(root + 7) % 12]
        cad_bonus = 0.08 * hpcp_cad[root]
        maj_corr = (
            0.45 * _pearson_corr(rot, _SHAATH_MAJ)
            + 0.35 * _pearson_corr(rot, _TEMP_MAJ)
            + 0.20 * _pearson_corr(rot, _KK_MAJ)
        )
        min_corr = (
            0.45 * _pearson_corr(rot, _SHAATH_MIN)
            + 0.35 * _pearson_corr(rot, _TEMP_MIN)
            + 0.20 * _pearson_corr(rot, _KK_MIN)
        )
        cands.append((maj_corr + bass_bonus + cad_bonus, f"{MAJ_NAMES[root]} major", MAJ_NAMES[root], CAMELOT_MAJ[root]))
        cands.append((min_corr + bass_bonus + cad_bonus, f"{MIN_NAMES[root]} minor", f"{MIN_NAMES[root]}m", CAMELOT_MIN[root]))

    cands.sort(reverse=True)
    top_sc, top_key, top_short, top_cam = cands[0]
    alt_sc, alt_key, alt_short, alt_cam = cands[1]
    margin = max(0.0, top_sc - alt_sc)
    conf = min(1.0, max(0.0, 0.55 * max(0.0, min(1.0, top_sc)) + 0.45 * min(1.0, margin / 0.15)))

    return {
        "key": top_key,
        "short": top_short,
        "camelot": top_cam,
        "confidence": round(conf, 3),
        "a4_hz": round(a4_hz, 2),
        "alt_key": alt_key,
        "alt_short": alt_short,
        "alt_camelot": alt_cam,
    }
