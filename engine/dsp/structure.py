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
        usable = len(chunk) - (len(chunk) % ba)
        if usable <= 0:
            break
        if len(chunk) != usable:
            chunk = chunk[:usable]

        mono: list[float] = []
        if afmt == 3 and bps == 32:
            a = array.array("f")
            a.frombytes(chunk)
            mono = list(a[::elem_stride])
        elif afmt == 3 and bps == 64:
            a = array.array("d")
            a.frombytes(chunk)
            mono = list(a[::elem_stride])
        elif afmt == 1 and bps == 16:
            a = array.array("h")
            a.frombytes(chunk)
            s = a[::elem_stride]
            inv = 1.0 / 32768.0
            mono = [x * inv for x in s]
        elif afmt == 1 and bps == 32:
            a = array.array("i")
            a.frombytes(chunk)
            s = a[::elem_stride]
            inv = 1.0 / 2147483648.0
            mono = [x * inv for x in s]
        elif afmt == 1 and bps == 24:
            # 24-bit PCM decimated: stride every frame_stride * nch * 3 bytes
            step = 3 * elem_stride
            inv = 1.0 / 8388608.0
            mv = memoryview(chunk)
            mono = [
                int.from_bytes(mv[idx : idx + 3], "little", signed=True) * inv
                for idx in range(0, usable - 2, step)
            ]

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


def detect_song_structure(
    wav_items: list[Any],
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> list[SongSection]:
    """
    Analyze multi-stem WAV tracks in pure Python and detect musical Song Structure
    markers (INTRO, VERSE, PRE, CHORUS, POST, BRIDGE, FINAL CHORUS, OUTRO)
    snapped to integer DAW bars.
    """
    if not wav_items or bpm <= 0.0:
        return []

    bar_sec = (60.0 / float(bpm)) * max(1, int(time_sig_num)) * (4.0 / max(1, int(time_sig_den)))
    if bar_sec <= 0.0:
        return []

    # Normalize inputs into [{"wav_path", "bus", "name"}]
    normalized_items: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for it in wav_items:
        if isinstance(it, str):
            wp = it
            nm = os.path.splitext(os.path.basename(wp))[0]
            bs = classify_track(nm, group_vocals=True) or "FX BUS"
        elif isinstance(it, dict):
            wp = str(it.get("wav_path") or it.get("path") or "")
            nm = str(it.get("name") or os.path.splitext(os.path.basename(wp))[0])
            bs = str(it.get("bus") or "")
        else:
            continue
        if not wp or not os.path.isfile(wp):
            continue
        norm_p = os.path.normcase(os.path.abspath(wp))
        if norm_p in seen_paths:
            continue
        seen_paths.add(norm_p)
        normalized_items.append({"wav_path": wp, "bus": bs, "name": nm})

    if not normalized_items:
        return []

    stem_bars_db: list[list[float]] = []
    stem_roles: list[str] = []
    mix_bars: list[list[float]] = []
    eff_sr_ref = 6000.0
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
                stride = max(1, int(round(sr / 6000.0)))
                eff_sr_ref = sr / float(stride)
                b_db, b_samp = _read_bar_decimated_mono(
                    f, afmt, nch, sr, ba, bps, data_off, data_sz, bar_sec, target_sr=6000.0
                )
        except OSError:
            continue

        if not b_db:
            continue
        stem_bars_db.append(b_db)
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
    for s_db in stem_bars_db:
        if len(s_db) < max_bars:
            s_db.extend([-100.0] * (max_bars - len(s_db)))

    # Per-stem active threshold based on its own 75th percentile (so quiet pads still register as active)
    stem_thresh: list[float] = []
    for s_db in stem_bars_db:
        active_vals = sorted([d for d in s_db if d > -65.0])
        if active_vals:
            p75 = active_vals[int(0.75 * (len(active_vals) - 1))]
            stem_thresh.append(max(-54.0, p75 - 16.0))
        else:
            stem_thresh.append(-54.0)

    # Trim trailing silent bars
    last_active_bar = 0
    for b in range(max_bars):
        if any(stem_bars_db[s][b] > -62.0 for s in range(n_stems)):
            last_active_bar = b
    n_bars = last_active_bar + 1

    # Detect leading silence / count-in bars
    first_active_bar = 0
    for b in range(n_bars):
        if any(stem_bars_db[s][b] > -58.0 for s in range(n_stems)):
            first_active_bar = b
            break
    # Snap start_bar to bar 1 if audio starts within bar 1..2, else start where audio enters
    song_start_bar = 0 if first_active_bar <= 1 else first_active_bar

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

    # Build per-bar features
    bar_active: list[list[float]] = []
    bar_energy_lin: list[float] = []
    bar_density: list[float] = []
    bar_role_curves: dict[str, list[float]] = {r: [] for r in ("drum", "bass", "vocal", "harmony", "fx")}
    bar_chroma: list[list[float]] = []
    bar_bright: list[float] = []
    bar_vecs: list[list[float]] = []

    has_vocal_stem = any(r == "vocal" for r in stem_roles)
    has_drum_stem = any(r == "drum" for r in stem_roles)

    for b in range(n_bars):
        act_row: list[float] = []
        role_sq: dict[str, float] = {r: 0.0 for r in bar_role_curves}
        tot_sq = 0.0
        act_cnt = 0
        for s in range(n_stems):
            db = stem_bars_db[s][b]
            is_act = 1.0 if db >= stem_thresh[s] else 0.0
            act_cnt += 1 if is_act > 0.5 else 0
            # Normalized soft activity 0..1
            soft = max(0.0, min(1.0, (db + 55.0) / 45.0))
            act_row.append(0.65 * is_act + 0.35 * soft)
            lin_sq = 10.0 ** (max(-90.0, db) / 10.0)
            tot_sq += lin_sq
            role_sq[stem_roles[s]] += lin_sq

        bar_active.append(act_row)
        bar_density.append(act_cnt / float(n_stems))
        tot_db = 10.0 * math.log10(max(tot_sq, 1e-10))
        bar_energy_lin.append(max(0.0, min(1.0, (tot_db + 48.0) / 42.0)))

        role_feat: list[float] = []
        for r in ("drum", "bass", "vocal", "harmony", "fx"):
            rdb = 10.0 * math.log10(max(role_sq[r], 1e-10))
            rn = max(0.0, min(1.0, (rdb + 50.0) / 44.0))
            bar_role_curves[r].append(rn)
            role_feat.append(rn)

        ch, br = _compute_bar_chroma_and_brightness(mix_bars[b] if b < len(mix_bars) else [], eff_sr_ref)
        bar_chroma.append(ch)
        bar_bright.append(br)

        # Combine weighted feature vector for SSM
        stem_w = 1.8 / math.sqrt(max(1, n_stems))
        role_w = 1.5 / math.sqrt(5.0)
        chroma_w = 1.1
        vec = (
            [x * stem_w for x in act_row]
            + [x * role_w for x in role_feat]
            + [bar_energy_lin[-1] * 0.9, br * 0.5]
            + [c * chroma_w for c in ch]
        )
        bar_vecs.append(_l2_normalize(vec))

    # Normalize global energy curve to 0..1 over active bars
    active_energies = sorted(bar_energy_lin[song_start_bar:n_bars])
    e_lo = active_energies[max(0, int(0.05 * len(active_energies)))]
    e_hi = active_energies[min(len(active_energies) - 1, int(0.95 * len(active_energies)))]
    e_span = max(0.08, e_hi - e_lo)
    norm_energy = [max(0.0, min(1.0, (e - e_lo) / e_span)) for e in bar_energy_lin]

    # Compute SSM
    ssm = [[0.0] * n_bars for _ in range(n_bars)]
    for i in range(n_bars):
        ssm[i][i] = 1.0
        vi = bar_vecs[i]
        for j in range(i + 1, n_bars):
            sim = max(0.0, _cosine_sim(vi, bar_vecs[j]))
            ssm[i][j] = sim
            ssm[j][i] = sim

    # Compute multi-scale boundary novelty at each bar b
    w_role = max(1, 2 // eff_scale)
    w_ch_short = max(2, 4 // eff_scale)
    w_ch_long = max(3, 8 // eff_scale)
    novelty = [0.0] * (n_bars + 1)

    role_weights = {"drum": 1.6, "bass": 1.5, "vocal": 1.6, "harmony": 1.0, "fx": 0.7}
    stem_denom = sum(role_weights[r] for r in stem_roles) or 1.0

    for b in range(song_start_bar + 1, n_bars):
        cb_s = _checkerboard_novelty(ssm, b, w_ch_short)
        cb_l = _checkerboard_novelty(ssm, b, w_ch_long)
        cb = 0.55 * cb_s + 0.45 * cb_l

        # Stem entry / exit change across boundary
        l0 = max(song_start_bar, b - w_role)
        r1 = min(n_bars, b + w_role)
        sc_sum = 0.0
        for s in range(n_stems):
            l_act = sum(1.0 for k in range(l0, b) if stem_bars_db[s][k] >= stem_thresh[s]) / float(b - l0)
            r_act = sum(1.0 for k in range(b, r1) if stem_bars_db[s][k] >= stem_thresh[s]) / float(r1 - b)
            sc_sum += abs(r_act - l_act) * role_weights[stem_roles[s]]
        stem_chg = sc_sum / stem_denom

        # Energy jump across boundary
        le = sum(norm_energy[k] for k in range(l0, b)) / float(b - l0)
        re = sum(norm_energy[k] for k in range(b, r1)) / float(r1 - b)
        e_jump = abs(re - le)

        # Chroma shift
        lc = [sum(bar_chroma[k][pc] for k in range(l0, b)) / float(b - l0) for pc in range(12)]
        rc = [sum(bar_chroma[k][pc] for k in range(b, r1)) / float(r1 - b) for pc in range(12)]
        c_jump = max(0.0, 1.0 - _cosine_sim(lc, rc))

        novelty[b] = 1.6 * cb + 1.5 * stem_chg + 0.9 * e_jump + 0.6 * c_jump

    # Normalize novelty to 0..1
    max_nov = max(novelty) if novelty else 1.0
    if max_nov > 1e-9:
        novelty = [v / max_nov for v in novelty]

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
        # Cosine variance = 1 - ||mean_v||^2 (since each bar_vec is unit norm)
        sq_norm = sum(x * x for x in mean_v)
        var = max(0.0, 1.0 - sq_norm)
        return var * (length * eff_scale)

    def _length_prior(len_eff: int) -> float:
        if len_eff in (8, 16):
            return 0.0
        if len_eff == 12:
            return 0.18
        if len_eff == 4:
            return 0.42
        if len_eff in (6, 10, 14):
            return 0.75
        if len_eff == 2:
            return 1.35
        if len_eff > 16:
            return 0.45 + 0.05 * (len_eff - 16)
        return 1.25

    # Global Optimal Dynamic Programming Segmentation
    min_daw = max(1, 4 // eff_scale)
    max_daw = max(min_daw + 1, 16 // eff_scale)
    if eff_bars_total <= 20:
        min_daw = max(1, 2 // eff_scale)

    inf = 1e18
    dp = [inf] * (n_bars + 1)
    back = [-1] * (n_bars + 1)
    dp[song_start_bar] = 0.0

    nov_bonus = 1.25
    seg_penalty = 0.95  # prefer 8-16 eff bar phrases unless novelty is strong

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

    # Reconstruct boundaries
    bounds: list[tuple[int, int]] = []
    cur = n_bars
    if back[cur] == -1:
        # Fallback uniform 8-eff-bar grid if DP couldn't reach exact end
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

    # Build segment descriptors for semantic labeling
    seg_infos: list[dict[str, Any]] = []
    for s_bar, e_bar in bounds:
        ln = max(1, e_bar - s_bar)
        mean_e = sum(norm_energy[s_bar:e_bar]) / float(ln)
        mean_d = sum(bar_density[s_bar:e_bar]) / float(ln)
        mean_v = sum(bar_role_curves["vocal"][s_bar:e_bar]) / float(ln)
        mean_dr = sum(bar_role_curves["drum"][s_bar:e_bar]) / float(ln)
        mean_bs = sum(bar_role_curves["bass"][s_bar:e_bar]) / float(ln)
        mean_vec = _l2_normalize([(pref[e_bar][d] - pref[s_bar][d]) / float(ln) for d in range(dim)])
        seg_infos.append(
            {
                "s": s_bar,
                "e": e_bar,
                "eff_len": ln * eff_scale,
                "energy": mean_e,
                "density": mean_d,
                "vocal": mean_v,
                "drum": mean_dr,
                "bass": mean_bs,
                "vec": mean_vec,
                "pos_ratio": (s_bar - song_start_bar) / float(max(1, n_bars - song_start_bar)),
                "label": "",
            }
        )

    n_segs = len(seg_infos)

    # Cluster repeating sections via strict cosine similarity >= 0.90
    clusters: list[list[int]] = []
    seg_cluster = [-1] * n_segs
    for idx in range(n_segs):
        best_c = -1
        best_sim = 0.90
        for cid, members in enumerate(clusters):
            sim = _cosine_sim(seg_infos[idx]["vec"], seg_infos[members[0]]["vec"])
            if sim >= best_sim:
                best_sim = sim
                best_c = cid
        if best_c == -1:
            best_c = len(clusters)
            clusters.append([])
        clusters[best_c].append(idx)
        seg_cluster[idx] = best_c

    # 1. Identify CHORUS cluster
    if n_segs >= 2:
        best_chorus_cluster = -1
        best_chorus_score = -1.0
        for cid, members in enumerate(clusters):
            mean_e = sum(seg_infos[m]["energy"] for m in members) / len(members)
            mean_d = sum(seg_infos[m]["density"] for m in members) / len(members)
            mean_dr = sum(seg_infos[m]["drum"] for m in members) / len(members)
            mean_v = sum(seg_infos[m]["vocal"] for m in members) / len(members)
            mean_len = sum(seg_infos[m]["eff_len"] for m in members) / len(members)
            rep_bonus = 0.16 if len(members) >= 2 else 0.0
            len_bonus = 0.10 if mean_len >= 8 else (-0.15 if mean_len <= 4 else 0.0)
            voc_bonus = 0.08 if (has_vocal_stem and mean_v >= 0.35) else 0.0
            sc = 0.46 * mean_e + 0.30 * mean_d + 0.16 * (mean_dr if has_drum_stem else mean_e) + rep_bonus + len_bonus + voc_bonus
            if len(members) == 1 and members[0] == 0 and n_segs >= 3:
                sc -= 0.30
            if sc > best_chorus_score:
                best_chorus_score = sc
                best_chorus_cluster = cid

        ch_members = clusters[best_chorus_cluster]
        ch_mean_e = sum(seg_infos[m]["energy"] for m in ch_members) / len(ch_members)
        ch_mean_d = sum(seg_infos[m]["density"] for m in ch_members) / len(ch_members)
        chorus_indices = [
            i for i in range(n_segs)
            if (
                seg_cluster[i] == best_chorus_cluster
                or (
                    _cosine_sim(seg_infos[i]["vec"], seg_infos[ch_members[0]]["vec"]) >= 0.87
                    and seg_infos[i]["energy"] >= max(0.60, ch_mean_e - 0.14)
                    and seg_infos[i]["density"] >= max(0.35, ch_mean_d - 0.16)
                    and seg_infos[i]["eff_len"] >= 6
                )
            )
            and seg_infos[i]["energy"] >= max(0.55, ch_mean_e - 0.18)
        ]
        # Avoid labeling index 0 as Chorus if it's short or low-density compared to later choruses
        if 0 in chorus_indices and len(chorus_indices) >= 2 and seg_infos[0]["energy"] < 0.72:
            chorus_indices.remove(0)

        for idx in chorus_indices:
            seg_infos[idx]["label"] = "CHORUS"

        # Mark FINAL CHORUS if there are >= 2 distinct chorus blocks and the last one is in the final 40% of the song
        distinct_ch_blocks = [
            idx for k, idx in enumerate(chorus_indices)
            if k == 0 or idx != chorus_indices[k - 1] + 1
        ]
        if len(distinct_ch_blocks) >= 2:
            last_ch_start = distinct_ch_blocks[-1]
            if seg_infos[last_ch_start]["pos_ratio"] >= 0.58:
                for k in range(last_ch_start, n_segs):
                    if seg_infos[k]["label"] == "CHORUS":
                        seg_infos[k]["label"] = "FINAL CHORUS"
                    else:
                        break

    # 2. Identify INTRO & OUTRO
    if not seg_infos[0]["label"]:
        s0 = seg_infos[0]
        if n_segs == 1 or s0["eff_len"] <= 8 or s0["energy"] < 0.72 or (has_vocal_stem and s0["vocal"] < 0.35):
            s0["label"] = "INTRO"
    if n_segs >= 2 and not seg_infos[-1]["label"]:
        sl = seg_infos[-1]
        if sl["eff_len"] <= 10 or sl["energy"] < 0.72 or any(
            seg_infos[k]["label"] in ("CHORUS", "FINAL CHORUS") for k in range(max(0, n_segs - 2), n_segs - 1)
        ):
            sl["label"] = "OUTRO"

    # 3. Identify PRE-CHORUS (PRE) and POST-CHORUS (POST)
    for i in range(n_segs):
        if seg_infos[i]["label"] in ("CHORUS", "FINAL CHORUS"):
            # Check segment immediately before Chorus
            if i - 1 >= 0 and not seg_infos[i - 1]["label"]:
                prev_s = seg_infos[i - 1]
                # Pre-chorus if <= 8 eff bars, or if rising energy / separated from an earlier Verse
                has_earlier_verse_cand = (
                    i - 2 >= 0 and seg_infos[i - 2]["label"] in ("", "VERSE", "POST")
                )
                if prev_s["eff_len"] <= 8 or has_earlier_verse_cand:
                    prev_s["label"] = "PRE"
            # Check segment immediately after non-final Chorus
            if seg_infos[i]["label"] == "CHORUS" and i + 1 < n_segs and not seg_infos[i + 1]["label"]:
                next_s = seg_infos[i + 1]
                if next_s["eff_len"] <= 8 and (
                    not has_vocal_stem or next_s["vocal"] < seg_infos[i]["vocal"] * 0.85 or next_s["energy"] < seg_infos[i]["energy"]
                ):
                    next_s["label"] = "POST"

    # 4. Identify BRIDGE (contrasting section in second half before final chorus / outro)
    first_chorus_idx = next(
        (i for i in range(n_segs) if seg_infos[i]["label"] in ("CHORUS", "FINAL CHORUS")),
        n_segs,
    )
    final_chorus_idx = next(
        (i for i in range(n_segs - 1, -1, -1) if seg_infos[i]["label"] == "FINAL CHORUS"),
        -1,
    )
    bridge_search_end = final_chorus_idx if final_chorus_idx != -1 else n_segs - 1
    for i in range(first_chorus_idx + 1, bridge_search_end):
        if seg_infos[i]["label"]:
            continue
        if seg_infos[i]["pos_ratio"] >= 0.48:
            # Check dissimilarity against early Verse candidates
            early_verses = [seg_infos[k] for k in range(0, first_chorus_idx) if seg_infos[k]["label"] in ("", "VERSE")]
            max_v_sim = max((_cosine_sim(seg_infos[i]["vec"], ev["vec"]) for ev in early_verses), default=0.0)
            if max_v_sim < 0.84 or (i == bridge_search_end - 1) or (i == bridge_search_end - 2 and seg_infos[i + 1]["label"] == "PRE"):
                seg_infos[i]["label"] = "BRIDGE"

    # 5. Remaining unlabeled sections -> VERSE
    for s in seg_infos:
        if not s["label"]:
            s["label"] = "VERSE"

    # 6. Merge consecutive identical labels (never merge CHORUS+FINAL CHORUS)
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
