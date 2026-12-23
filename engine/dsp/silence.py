import array
import math
import os
import re
import struct
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class SilenceConfig:
    enabled: bool = True
    threshold_db: float = -60.0
    min_silence_sec: float = 4.0
    pad_pre_sec: float = 0.05
    pad_post_sec: float = 0.15
    align_window_sec: float = 4.0
    fade_in_ms: float = 15.0
    fade_out_ms: float = 30.0
    hop_sec: float = 0.025
    grid_snap: str = "bar"  # "bar", "half_bar", "beat", "half_beat", "off"
    auto_tempo: bool = True
    bpm_override: Optional[float] = None


def compute_grid_step_sec(
    grid_snap: str,
    bpm: float,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> float:
    mode = (grid_snap or "off").strip().lower()
    if mode == "off" or bpm <= 0.0:
        return 0.0
    beat_sec = 60.0 / float(bpm)
    num = max(1, int(time_sig_num))
    den = max(1, int(time_sig_den))
    bar_sec = beat_sec * num * (4.0 / den)
    if mode == "bar":
        return bar_sec
    if mode == "half_bar":
        return bar_sec * 0.5
    if mode == "beat":
        return beat_sec
    if mode == "half_beat":
        return beat_sec * 0.5
    return 0.0


_GENERIC_NAME_RE = re.compile(
    r"^(?:"
    r"track(?:\s*\d+)?|"
    r"audio(?:\s*(?:track|clip))?(?:\s*\d+)?|"
    r"\d+\s*[-_]\s*audio(?:\s*\d+)?|"
    r"midi(?:\s*(?:track|clip))?(?:\s*\d+)?|"
    r"sampler(?:\s*\d+)?|"
    r"route(?:\s*\d+)?|"
    r"insert\s*\d+|"
    r"untitled(?:\s*\d+)?"
    r")$",
    re.IGNORECASE,
)


def is_generic_track_name(name: str) -> bool:
    s = (name or "").strip()
    if not s:
        return True
    return bool(_GENERIC_NAME_RE.match(s))


def _parse_wav_header(f) -> Optional[tuple[int, int, int, int, int, int, int]]:
    """Return (afmt, nch, sr, block_align, bps, data_off, data_sz) or None."""
    f.seek(0, 2)
    fsz = f.tell()
    if fsz < 44:
        return None
    f.seek(0)
    riff = f.read(12)
    if riff[0:4] not in (b"RIFF", b"RF64") or riff[8:12] != b"WAVE":
        return None

    is_rf64 = riff[0:4] == b"RF64"
    ds64_data_sz = None
    fmt_tuple = None
    data_off = None
    data_sz = None

    pos = 12
    while pos + 8 <= fsz:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        cid, csz = struct.unpack("<4sI", hdr)
        if cid == b"ds64" and csz >= 16:
            ds_raw = f.read(16)
            _, ds64_data_sz = struct.unpack("<QQ", ds_raw)
        elif cid == b"fmt " and csz >= 16:
            fmt_raw = f.read(min(csz, 40))
            afmt, nch, sr, _br, ba, bps = struct.unpack("<HHIIHH", fmt_raw[:16])
            if afmt == 0xFFFE and len(fmt_raw) >= 26:
                afmt = struct.unpack("<H", fmt_raw[24:26])[0]
            fmt_tuple = (afmt, nch, sr, ba, bps)
        elif cid == b"data":
            data_off = pos + 8
            data_sz = ds64_data_sz if (is_rf64 and csz == 0xFFFFFFFF and ds64_data_sz is not None) else csz
            data_sz = min(data_sz, fsz - data_off)
            break
        pos += 8 + csz + (csz & 1)

    if fmt_tuple is None or data_off is None or data_sz is None:
        return None
    afmt, nch, sr, ba, bps = fmt_tuple
    if sr <= 0 or nch <= 0 or ba <= 0 or afmt not in (1, 3):
        return None
    if bps not in (16, 24, 32, 64):
        return None
    return afmt, nch, sr, ba, bps, data_off, data_sz


def read_wav_metadata(path: str) -> Optional[dict]:
    """Fast header-only WAV metadata reader with fallback for AIFF/compressed audio."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            parsed = _parse_wav_header(f)
            if parsed is not None:
                afmt, nch, sr, ba, bps, _doff, data_sz = parsed
                total_frames = data_sz // ba
                if total_frames > 0:
                    return {
                        "afmt": afmt,
                        "channels": nch,
                        "sr": sr,
                        "block_align": ba,
                        "bps": bps,
                        "total_frames": total_frames,
                        "duration": total_frames / float(sr),
                    }
    except OSError:
        return None
    from engine.dsp.audio_convert import read_audio_metadata

    return read_audio_metadata(path)


def read_wav_peaks(
    path: str,
    hop_sec: float = 0.025,
    offset_sec: float = 0.0,
    max_dur_sec: Optional[float] = None,
) -> Optional[dict]:
    if not path or not os.path.isfile(path):
        return None
    target_path = path
    try:
        with open(target_path, "rb") as f:
            parsed = _parse_wav_header(f)
    except OSError:
        return None
    if parsed is None:
        from engine.dsp.audio_convert import ensure_readable_wav

        resolved = ensure_readable_wav(path)
        if not resolved:
            return None
        target_path = resolved
    try:
        with open(target_path, "rb") as f:
            parsed = _parse_wav_header(f)
            if parsed is None:
                return None
            afmt, nch, sr, ba, bps, data_off, data_sz = parsed
            total_frames = data_sz // ba
            if total_frames <= 0:
                return None
            file_dur = total_frames / float(sr)

            start_frame = max(0, int(round(max(0.0, offset_sec) * sr)))
            if start_frame >= total_frames:
                return None
            rem_frames = total_frames - start_frame
            if max_dur_sec is not None and max_dur_sec > 0:
                rem_frames = min(rem_frames, int(round(max_dur_sec * sr)))
            if rem_frames <= 0:
                return None

            actual_dur = rem_frames / float(sr)
            hop_frames = max(1, int(round(sr * hop_sec)))
            hop_bytes = hop_frames * ba
            # Subsample high sample rates (~16 kHz effective scan) for speed
            frame_stride = max(1, sr // 16000)
            elem_stride = frame_stride * nch

            f.seek(data_off + start_frame * ba)
            rem_bytes = rem_frames * ba
            peaks: list[float] = []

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

                pk = 0.0
                if afmt == 3 and bps == 32:
                    a = array.array("f")
                    a.frombytes(chunk)
                    s = a[::elem_stride]
                    if s:
                        pk = max(abs(min(s)), abs(max(s)))
                elif afmt == 3 and bps == 64:
                    a = array.array("d")
                    a.frombytes(chunk)
                    s = a[::elem_stride]
                    if s:
                        pk = max(abs(min(s)), abs(max(s)))
                elif afmt == 1 and bps == 16:
                    a = array.array("h")
                    a.frombytes(chunk)
                    s = a[::elem_stride]
                    if s:
                        pk = max(abs(min(s)), abs(max(s))) / 32768.0
                elif afmt == 1 and bps == 32:
                    a = array.array("i")
                    a.frombytes(chunk)
                    s = a[::elem_stride]
                    if s:
                        pk = max(abs(min(s)), abs(max(s))) / 2147483648.0
                elif afmt == 1 and bps == 24:
                    step = 3 * elem_stride
                    mx = 0
                    for idx in range(0, usable - 2, step):
                        val = int.from_bytes(chunk[idx : idx + 3], "little", signed=True)
                        av = -val if val < 0 else val
                        if av > mx:
                            mx = av
                    pk = mx / 8388608.0
                peaks.append(pk)

            return {
                "sr": sr,
                "channels": nch,
                "duration": actual_dur,
                "total_duration": file_dur,
                "peaks": peaks,
                "hop_sec": hop_sec,
            }
    except OSError:
        return None


_SWELL_OR_FILL_RE = re.compile(
    r"(?:^|[\s_\-.])(?:cym|cymbal|crash|splash|china|ride|swell|roll|rev(?:erse)?|riser|sweep|impact|fx|tom|toms|fill|timp|gong|chime|bell|perc|shaker|tamb)(?:[\s_\-.0-9]|$)",
    re.IGNORECASE,
)

_SUSTAINED_BUSES = {
    "STRINGS BUS",
    "WOODWINDS BUS",
    "BRASS BUS",
    "KEY BUS",
    "SYNTH BUS",
    "CHOIR BUS",
    "GUITAR BUS",
    "VOCAL BUS",
    "VOCAL",
    "FX BUS",
}


def _is_independent_drum_track(name: str) -> bool:
    return bool(_SWELL_OR_FILL_RE.search(name or ""))


def detect_active_intervals(
    peaks: list[float],
    hop_sec: float,
    duration: float,
    cfg: SilenceConfig,
    is_sustained: bool = False,
) -> list[tuple[float, float]]:
    if not peaks or duration <= 0.0:
        return []

    # Adaptive quiet-track guard: never chop soft pianissimo phrasing on quiet melodic tracks
    active_pks = sorted(p for p in peaks if p > 10.0 ** (-75.0 / 20.0))
    eff_thresh_db = cfg.threshold_db
    if active_pks:
        p75_db = 20.0 * math.log10(max(active_pks[int(0.75 * (len(active_pks) - 1))], 1e-6))
        eff_thresh_db = max(-72.0, min(cfg.threshold_db, p75_db - 34.0))
    thresh = 10.0 ** (eff_thresh_db / 20.0)
    tail_thresh = 10.0 ** ((eff_thresh_db - 8.0) / 20.0)

    raw: list[list[float]] = []
    i = 0
    n = len(peaks)
    while i < n:
        if peaks[i] >= thresh:
            s = i
            while i < n and peaks[i] >= thresh:
                i += 1
            raw.append([s * hop_sec, min(duration, i * hop_sec)])
        else:
            i += 1

    if not raw:
        return []

    # Merge gaps shorter than min_silence_sec OR gaps whose inner 60% is not cleanly silent
    merged: list[list[float]] = [list(raw[0])]
    for s, e in raw[1:]:
        prev_e = merged[-1][1]
        gap = s - prev_e
        if gap < cfg.min_silence_sec:
            merged[-1][1] = e
            continue
        i0 = max(0, min(n - 1, int(round((prev_e + gap * 0.20) / hop_sec))))
        i1 = max(i0 + 1, min(n, int(round((s - gap * 0.20) / hop_sec))))
        inner = sorted(peaks[i0:i1])
        p90_inner = inner[int(0.90 * (len(inner) - 1))] if inner else 0.0
        if p90_inner >= thresh * 0.85:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    base_post = max(cfg.pad_post_sec, 0.35) if is_sustained else cfg.pad_post_sec
    padded: list[list[float]] = []
    for s, e in merged:
        ps = max(0.0, s - cfg.pad_pre_sec)
        pe = min(duration, e + base_post)
        if is_sustained:
            # Extend tail up to +0.60s while natural decay/reverb is still above tail_thresh
            end_i = min(n, int(round((e + 0.60) / hop_sec)))
            cur_i = min(n - 1, int(round(pe / hop_sec)))
            while cur_i < end_i and peaks[cur_i] >= tail_thresh:
                cur_i += 1
            pe = max(pe, min(duration, cur_i * hop_sec + 0.05))
        if padded and ps <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], pe)
        else:
            padded.append([ps, pe])

    return [(s, e) for s, e in padded if (e - s) >= 0.05]


def _cluster_edges(vals: list[float], window: float, pick_min: bool) -> dict[float, float]:
    if not vals:
        return {}
    svals = sorted(vals)
    clusters: list[list[float]] = [[svals[0]]]
    for v in svals[1:]:
        if v - clusters[-1][0] <= window:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    mapping: dict[float, float] = {}
    for cl in clusters:
        target = cl[0] if pick_min else cl[-1]
        for v in cl:
            mapping[v] = target
    return mapping


def compute_group_aligned_segments(
    track_items: list[dict[str, Any]],
    cfg: SilenceConfig,
    bpm: float = 0.0,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> tuple[dict[Any, dict], dict[str, Any]]:
    """
    Scan WAVs for `track_items`, align segment start/end boundaries within each Bus,
    snap IN/OUT to the project's tempo grid (if enabled), and compute fade-in / fade-out durations.

    Each item in `track_items`:
      {
        "key": unique key,
        "bus": bus name (e.g. "DRUM BUS" or "VOCAL"),
        "wav_path": path to .wav,
        "clip_start_sec": float,
        "clip_offset_sec": float,
        "clip_dur_sec": Optional[float],
      }
    """
    grid_sec = compute_grid_step_sec(cfg.grid_snap, bpm, time_sig_num, time_sig_den)
    empty_stats = {
        "tracks_split": 0,
        "total_segments": 0,
        "silence_removed_sec": 0.0,
        "grid_snap": cfg.grid_snap,
        "grid_sec": round(grid_sec, 4),
        "bpm": round(bpm, 2),
        "time_sig": f"{time_sig_num}/{time_sig_den}",
    }
    if not cfg or not cfg.enabled or not track_items:
        return {}, empty_stats

    scanned: list[dict[str, Any]] = []
    for item in track_items:
        off = max(0.0, float(item.get("clip_offset_sec", 0.0) or 0.0))
        cdur = item.get("clip_dur_sec")
        info = read_wav_peaks(item["wav_path"], hop_sec=cfg.hop_sec, offset_sec=off, max_dur_sec=cdur)
        if info is None:
            continue
        dur = float(cdur) if (cdur is not None and cdur > 0) else info["duration"]
        dur = min(dur, info["duration"])
        bus_name = item.get("bus") or "FX BUS"
        tname = str(item.get("name") or os.path.splitext(os.path.basename(item["wav_path"]))[0])
        is_indep = (bus_name == "DRUM BUS") and _is_independent_drum_track(tname)
        is_sust = (bus_name in _SUSTAINED_BUSES) or is_indep
        segs = detect_active_intervals(info["peaks"], cfg.hop_sec, dur, cfg, is_sustained=is_sust)
        if not segs:
            # Never erase a track that appears completely silent; leave untouched
            continue
        scanned.append(
            {
                "key": item["key"],
                "bus": bus_name,
                "name": tname,
                "is_independent": is_indep,
                "sr": info["sr"],
                "clip_start_sec": float(item.get("clip_start_sec", 0.0) or 0.0),
                "clip_dur_sec": dur,
                "segs": segs,
            }
        )

    by_bus: dict[str, list[dict[str, Any]]] = {}
    for sc in scanned:
        by_bus.setdefault(sc["bus"], []).append(sc)

    bar_sec = (
        (60.0 / float(bpm)) * max(1, int(time_sig_num)) * (4.0 / max(1, int(time_sig_den)))
        if bpm > 0.0
        else 0.0
    )

    results: dict[Any, dict] = {}
    tracks_split = 0
    total_segments = 0
    silence_removed = 0.0

    for bus, items in by_bus.items():
        if bus == "DRUM BUS":
            # Separate Cymbal/Swell/Fill tracks from Core Rhythm (Kick/Snare/Hihat/OH)
            core_items = [it for it in items if not it["is_independent"]] or items
            win = (
                min(max(cfg.align_window_sec, bar_sec * 1.25), max(cfg.align_window_sec, 4.6))
                if bar_sec > 0.0
                else max(cfg.align_window_sec, 4.6)
            )
        else:
            core_items = items
            win = cfg.align_window_sec

        all_starts: list[float] = []
        all_ends: list[float] = []
        for it in core_items:
            cstart = it["clip_start_sec"]
            for s, e in it["segs"]:
                all_starts.append(cstart + s)
                all_ends.append(cstart + e)

        smap = _cluster_edges(all_starts, win, pick_min=True)
        emap = _cluster_edges(all_ends, win, pick_min=False)

        for it in items:
            cstart = it["clip_start_sec"]
            cdur = it["clip_dur_sec"]
            cend = cstart + cdur
            use_cluster = not (bus == "DRUM BUS" and it["is_independent"])

            raw_segs = it["segs"]
            mapped_segs: list[list[float]] = []
            for s, e in raw_segs:
                raw_ns = cstart + s
                raw_ne = cstart + e
                ns = max(cstart, smap.get(raw_ns, raw_ns) if use_cluster else raw_ns)
                ne = min(cend, emap.get(raw_ne, raw_ne) if use_cluster else raw_ne)
                if grid_sec > 0.0:
                    ns = max(cstart, math.floor((ns + 1e-6) / grid_sec) * grid_sec)
                    ne = min(cend, math.ceil((ne - 1e-6) / grid_sec) * grid_sec)
                if ne - ns < 0.05:
                    continue
                mapped_segs.append([ns, ne])

            # Anti-Gap-Bridging Guard: never let another track's cluster bridge a genuine >= min_silence_sec gap
            snapped: list[list[float]] = []
            for idx_seg, (ns, ne) in enumerate(mapped_segs):
                if snapped:
                    raw_gap = raw_segs[idx_seg][0] - raw_segs[idx_seg - 1][1]
                    merge_tol = 1e-4 if grid_sec > 0.0 else 0.1
                    if raw_gap >= cfg.min_silence_sec and ns <= snapped[-1][1] + 0.5:
                        # Revert both sides of this real gap to THIS track's own grid-snapped edges
                        own_prev_e = cstart + raw_segs[idx_seg - 1][1]
                        own_cur_s = cstart + raw_segs[idx_seg][0]
                        if grid_sec > 0.0:
                            own_prev_e = min(cend, math.ceil((own_prev_e - 1e-6) / grid_sec) * grid_sec)
                            own_cur_s = max(cstart, math.floor((own_cur_s + 1e-6) / grid_sec) * grid_sec)
                        if own_cur_s > own_prev_e + 0.25:
                            snapped[-1][1] = max(snapped[-1][0] + 0.05, own_prev_e)
                            ns = min(ne - 0.05, own_cur_s)
                    if ns <= snapped[-1][1] + merge_tol:
                        snapped[-1][1] = max(snapped[-1][1], ne)
                        continue
                snapped.append([ns, ne])

            if not snapped:
                continue

            rel_segs = [(max(0.0, ns - cstart), min(cdur, ne - cstart)) for ns, ne in snapped]
            if len(rel_segs) == 1 and rel_segs[0][0] <= 0.05 and rel_segs[0][1] >= (cdur - 0.05):
                continue

            out_segs: list[tuple[float, float, float, float]] = []
            active_sum = 0.0
            for rs, re_ in rel_segs:
                slen = re_ - rs
                if slen < 0.05:
                    continue
                fi = min(cfg.fade_in_ms / 1000.0, slen * 0.25)
                fo = min(cfg.fade_out_ms / 1000.0, slen * 0.25)
                out_segs.append((rs, re_, fi, fo))
                active_sum += slen

            if not out_segs:
                continue

            results[it["key"]] = {
                "sr": it["sr"],
                "dur": cdur,
                "segments": out_segs,
            }
            tracks_split += 1
            total_segments += len(out_segs)
            silence_removed += max(0.0, cdur - active_sum)

    stats = {
        "tracks_split": tracks_split,
        "total_segments": total_segments,
        "silence_removed_sec": round(silence_removed, 2),
        "grid_snap": cfg.grid_snap,
        "grid_sec": round(grid_sec, 4),
        "bpm": round(bpm, 2),
        "time_sig": f"{time_sig_num}/{time_sig_den}",
    }
    return results, stats
