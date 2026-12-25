import math
import os
import re
import struct
from collections import Counter
from typing import Optional

from engine.dsp.silence import SilenceConfig, compute_group_aligned_segments, is_generic_track_name, read_wav_metadata
from engine.dsp.structure import detect_song_structure
from engine.dsp.tempo import resolve_project_tempo
from engine.core.classifier import (
    classify_track,
    get_active_bus_definitions,
    get_active_bus_map,
    get_all_known_bus_names,
)

_EV_CHANNEL_NEW = 64
_EV_CHANNEL_TYPE = 21
_EV_CHANNEL_COLOR = 128
_EV_CHANNEL_TARGET_INSERT = 104
_EV_CHANNEL_SAMPLE_PATH = 196
_EV_CHANNEL_NAME = 203
_EV_BPM = 156
_EV_TIME_SIG_NUM = 17
_EV_TIME_SIG_STEP = 18

_EV_PATTERN_NEW = 65
_EV_PATTERN_NAME = 193

_EV_PLAYLIST_ITEMS = 233
_EV_TRACK_DATA = 238
_EV_TRACK_NAME = 239
_EV_TRACK_CUSTOM_FLAG = 43
_DEFAULT_TRACK_COLOR = b"\x48\x51\x56\x00"

_EV_MIXER_COUNT = 103
_EV_INSERT_FLAGS = 236
_EV_INSERT_SLOT = 98
_EV_INSERT_ROUTING = 235
_EV_INSERT_OUTPUT = 147
_EV_INSERT_INPUT = 154
_EV_INSERT_COLOR = 149
_EV_INSERT_COLOR_FLAG = 42
_EV_INSERT_ICON = 95
_EV_INSERT_NAME = 204
_EV_MIXER_PARAMS = 225

_INSERT_HEADER_IDS = {_EV_INSERT_COLOR, _EV_INSERT_COLOR_FLAG, _EV_INSERT_ICON, _EV_INSERT_NAME}
_PLAYLIST_BOUNDARY_IDS = {238, 233, _EV_INSERT_FLAGS, _EV_MIXER_COUNT}


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _parse_flp_events(data: bytes) -> tuple[bytes, list[list]]:
    if data[0:4] != b"FLhd":
        raise ValueError("File .flp không hợp lệ: thiếu header FLhd.")
    hd_len = struct.unpack("<I", data[4:8])[0]
    header = data[: 8 + hd_len]
    pos = 8 + hd_len
    if data[pos : pos + 4] != b"FLdt":
        raise ValueError("File .flp không hợp lệ: thiếu chunk FLdt.")
    dt_len = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
    pos += 8
    end = pos + dt_len
    events: list[list] = []
    while pos < end:
        ev_id = data[pos]
        pos += 1
        if ev_id < 64:
            payload = data[pos : pos + 1]
            pos += 1
        elif ev_id < 128:
            payload = data[pos : pos + 2]
            pos += 2
        elif ev_id < 192:
            payload = data[pos : pos + 4]
            pos += 4
        else:
            vlen, pos = _read_varint(data, pos)
            payload = data[pos : pos + vlen]
            pos += vlen
        events.append([ev_id, payload])
    return header, events


def _serialize_flp(header: bytes, events: list[list]) -> bytes:
    body = bytearray()
    for ev_id, payload in events:
        body.append(ev_id)
        if ev_id < 192:
            body += payload
        else:
            body += _encode_varint(len(payload))
            body += payload
    return header + b"FLdt" + struct.pack("<I", len(body)) + bytes(body)


def _decode_fl_str(payload: bytes) -> str:
    if len(payload) >= 2 and len(payload) % 2 == 0 and payload.endswith(b"\x00\x00"):
        return payload[:-2].decode("utf-16-le", errors="replace").strip()
    return payload.rstrip(b"\x00").decode("utf-8", errors="replace").strip()


def _encode_fl_str(s: str, use_utf16: bool = True) -> bytes:
    if use_utf16:
        return s.encode("utf-16-le") + b"\x00\x00"
    return s.encode("utf-8") + b"\x00"


def _make_clean_insert_body(flags_u32: int, route_targets: set[int], max_route_idx: int = 0) -> list[list]:
    """Create a clean 17-event Mixer Insert body (id=236 .. id=147)."""
    flags_bytes = struct.pack("<III", 0, flags_u32, 0)
    rlen = max(1, (max(route_targets) + 1) if route_targets else 1)
    route_bytes = bytes([1 if j in route_targets else 0 for j in range(rlen)])
    evs: list[list] = [[_EV_INSERT_FLAGS, flags_bytes]]
    for slot in range(10):
        evs.append([_EV_INSERT_SLOT, struct.pack("<H", slot)])
    evs.append([_EV_INSERT_ROUTING, route_bytes])
    evs.append([165, struct.pack("<I", 3)])
    evs.append([166, struct.pack("<I", 1)])
    evs.append([49, b"\x00"])
    evs.append([_EV_INSERT_INPUT, struct.pack("<i", -1)])
    evs.append([_EV_INSERT_OUTPUT, struct.pack("<i", -1)])
    return evs


def _make_insert_header(name: str | None, rgb: tuple[int, int, int] | None, use_utf16: bool = True) -> list[list]:
    hdr: list[list] = []
    if rgb is not None:
        r, g, b = rgb
        hdr.append([_EV_INSERT_COLOR, struct.pack("<BBBB", r, g, b, 0)])
        hdr.append([_EV_INSERT_COLOR_FLAG, b"\x01"])
    else:
        hdr.append([_EV_INSERT_COLOR_FLAG, b"\x00"])
    if name:
        hdr.append([_EV_INSERT_NAME, _encode_fl_str(name, use_utf16=use_utf16)])
    return hdr


def _default_mixer_param_records(insert_idx: int) -> bytes:
    """Build the 32 default 12-byte MixerParams records for regular insert `insert_idx`."""
    base = 0x7000 + insert_idx * 0x40
    out = bytearray()
    for slot in range(10):
        out += struct.pack("<4sBBHi", b"\x00" * 4, 0, 31, base + slot, 1)
        out += struct.pack("<4sBBHi", b"\x00" * 4, 1, 31, base + slot, 12800)
    defaults = [
        (192, 12800),
        (193, 0),
        (194, 0),
        (208, 0),
        (209, 0),
        (210, 0),
        (216, 5777),
        (217, 33145),
        (218, 55825),
        (224, 17500),
        (225, 17500),
        (226, 17500),
    ]
    for mid, msg in defaults:
        out += struct.pack("<4sBBHi", b"\x00" * 4, mid, 31, base, msg)
    return bytes(out)


def _rebuild_mixer_params(old_pl: bytes, new_regular_count: int, old_iid_for_new_iid: dict[int, int | None]) -> bytes:
    """Rebuild id=225 MixerParams for Master (0), regular inserts (1..new_regular_count), and Current (0xed40..)."""
    recs = [old_pl[i * 12 : (i + 1) * 12] for i in range(len(old_pl) // 12)]
    header_rec = []
    by_old_ins: dict[int, list[bytes]] = {}
    current_recs: list[bytes] = []

    for r in recs:
        u4, mid, u1, cdata, msg = struct.unpack("<4sBBHi", r)
        if u1 == 0:
            header_rec.append(r)
        elif 0xED40 <= cdata <= 0xED7F:
            current_recs.append(r)
        elif 0x7000 <= cdata < 0xED40:
            if u1 == 32:
                continue  # skip stale send-volume records tied to old routing
            old_ins = (cdata - 0x7000) // 0x40
            by_old_ins.setdefault(old_ins, []).append(r)

    out = bytearray()
    for r in header_rec:
        out += r
    # Master (0)
    if 0 in by_old_ins:
        for r in by_old_ins[0]:
            out += r
    else:
        out += _default_mixer_param_records(0)

    # Regular inserts 1..new_regular_count
    for k in range(1, new_regular_count + 1):
        old_i = old_iid_for_new_iid.get(k)
        if old_i is not None and old_i in by_old_ins:
            old_base = 0x7000 + old_i * 0x40
            new_base = 0x7000 + k * 0x40
            for r in by_old_ins[old_i]:
                u4, mid, u1, cdata, msg = struct.unpack("<4sBBHi", r)
                slot_off = cdata - old_base
                out += struct.pack("<4sBBHi", u4, mid, u1, new_base + slot_off, msg)
        else:
            out += _default_mixer_param_records(k)

    # Current insert (0xed40..)
    for r in current_recs:
        out += r
    return bytes(out)


def _extract_channels(events: list[list]) -> list[dict]:
    ch_starts = [i for i, (eid, _) in enumerate(events) if eid == _EV_CHANNEL_NEW]
    channels = []
    for ci, s in enumerate(ch_starts):
        e = ch_starts[ci + 1] if ci + 1 < len(ch_starts) else len(events)
        for k in range(s + 1, e):
            if events[k][0] in _PLAYLIST_BOUNDARY_IDS:
                e = k
                break
        name = ""
        ctype = 0
        tgt_ins = 0
        tgt_ev_idx = None
        col_ev_idx = None
        sample_path = ""
        for idx in range(s, e):
            eid, pl = events[idx]
            if eid == _EV_CHANNEL_NAME:
                name = _decode_fl_str(pl)
            elif eid == _EV_CHANNEL_TYPE:
                ctype = pl[0]
            elif eid == _EV_CHANNEL_TARGET_INSERT:
                tgt_ins = struct.unpack("<h", pl)[0]
                tgt_ev_idx = idx
            elif eid == _EV_CHANNEL_COLOR:
                col_ev_idx = idx
            elif eid == _EV_CHANNEL_SAMPLE_PATH:
                sample_path = _decode_fl_str(pl)
        if is_generic_track_name(name) and sample_path:
            name = os.path.splitext(os.path.basename(sample_path))[0]
        channels.append(
            {
                "idx": ci,
                "name": name,
                "type": ctype,
                "tgt_ins": tgt_ins,
                "tgt_ev_idx": tgt_ev_idx,
                "col_ev_idx": col_ev_idx,
                "sample_path": sample_path,
            }
        )
    return channels


def _resolve_fl_sample_path(raw_path: str, project_path: str) -> Optional[str]:
    if not raw_path or raw_path.startswith("%"):
        return None
    if os.path.isfile(raw_path):
        return raw_path
    proj_dir = os.path.dirname(os.path.abspath(project_path))
    bname = os.path.basename(raw_path)
    for cand in (os.path.join(proj_dir, "Audio", bname), os.path.join(proj_dir, bname)):
        if os.path.isfile(cand):
            return cand
    return None


def _extract_patterns(events: list[list]) -> dict[int, str]:
    patterns: dict[int, str] = {}
    cur_pat: int | None = None
    for eid, pl in events:
        if eid in (_EV_PLAYLIST_ITEMS, _EV_TRACK_DATA, _EV_INSERT_FLAGS):
            break
        if eid == _EV_PATTERN_NEW and len(pl) >= 2:
            cur_pat = struct.unpack("<H", pl[:2])[0]
        elif eid == _EV_PATTERN_NAME and cur_pat is not None:
            patterns[cur_pat] = _decode_fl_str(pl)
    return patterns


def _find_arrangements(events: list[list]) -> list[dict]:
    arrs: list[dict] = []
    n_evs = len(events)
    for idx_233, (eid, _) in enumerate(events):
        if eid != _EV_PLAYLIST_ITEMS:
            continue
        first_238 = None
        for p in range(idx_233 + 1, min(n_evs, idx_233 + 600)):
            peid = events[p][0]
            if peid == _EV_TRACK_DATA:
                first_238 = p
                break
            if peid in (_EV_PLAYLIST_ITEMS, 99, _EV_MIXER_COUNT, _EV_INSERT_FLAGS):
                break
        if first_238 is None:
            continue

        tracks_end = first_238
        while tracks_end < n_evs and events[tracks_end][0] in (_EV_TRACK_DATA, _EV_TRACK_CUSTOM_FLAG, _EV_TRACK_NAME):
            tracks_end += 1

        tracks: list[dict] = []
        has_id43 = False
        p = first_238
        while p < tracks_end:
            if events[p][0] == _EV_TRACK_DATA:
                tdata = events[p][1]
                tname = ""
                p += 1
                while p < tracks_end and events[p][0] != _EV_TRACK_DATA:
                    if events[p][0] == _EV_TRACK_CUSTOM_FLAG:
                        has_id43 = True
                    elif events[p][0] == _EV_TRACK_NAME:
                        tname = _decode_fl_str(events[p][1])
                    p += 1
                tracks.append({"data": tdata, "name": tname})
            else:
                p += 1

        arrs.append(
            {
                "idx_233": idx_233,
                "tracks_start": first_238,
                "tracks_end": tracks_end,
                "tracks": tracks,
                "has_id43": has_id43,
            }
        )
    return arrs


def _detect_playlist_stride(pl_bytes: bytes, num_tracks: int) -> int | None:
    if not pl_bytes:
        return None
    for stride in (80, 60, 32):
        if len(pl_bytes) % stride != 0:
            continue
        n = len(pl_bytes) // stride
        ok = True
        for r in range(n):
            pat_base = struct.unpack_from("<H", pl_bytes, r * stride + 4)[0]
            rvidx = struct.unpack_from("<H", pl_bytes, r * stride + 12)[0]
            if pat_base != 20480 or not (0 <= rvidx < num_tracks):
                ok = False
                break
        if ok:
            return stride
    return None


def _build_track_data(
    template_bytes: bytes,
    track_num: int,
    rgb: tuple[int, int, int] | None,
    grouped: bool,
) -> bytes:
    buf = bytearray(template_bytes)
    buf[0:4] = struct.pack("<I", track_num)
    if rgb is not None:
        r, g, b = rgb
        buf[4:8] = struct.pack("<BBBB", r, g, b, 0)
    else:
        buf[4:8] = _DEFAULT_TRACK_COLOR
    buf[8:12] = b"\x00\x00\x00\x00"
    buf[12] = 1
    buf[13:17] = struct.pack("<f", 1.0)
    if len(buf) > 21:
        buf[21] = 0
    if len(buf) > 46:
        buf[46] = 1 if grouped else 0
    if len(buf) > 47:
        buf[47] = 0
    if len(buf) >= 61:
        buf[49:61] = struct.pack("<Iii", 0, -1, -1)
    if len(buf) >= 62:
        buf[61] = 1
    return bytes(buf)


def _organize_playlist_arrangements(
    events: list[list],
    channels: list[dict],
    patterns: dict[int, str],
    bus_order: list,
    color_children: bool,
    group_vocals: bool,
    use_utf16: bool,
    ppq: int = 96,
    bpm: float = 130.0,
    ts_num: int = 4,
    ts_den: int = 4,
    in_path: str = "",
    silence_cfg: Optional[SilenceConfig] = None,
) -> tuple[int, dict]:
    arrs = _find_arrangements(events)
    total_named_tracks = 0
    total_stats = {
        "tracks_split": 0,
        "total_segments": 0,
        "silence_removed_sec": 0.0,
        "grid_snap": silence_cfg.grid_snap if silence_cfg else "off",
        "grid_sec": 0.0,
        "bpm": round(bpm, 2),
        "time_sig": f"{ts_num}/{ts_den}",
    }
    all_bus_names = get_all_known_bus_names()

    for arr in reversed(arrs):
        tracks = arr["tracks"]
        num_tracks = len(tracks)
        if num_tracks < 10:
            continue
        pl_bytes = events[arr["idx_233"]][1]
        stride = _detect_playlist_stride(pl_bytes, num_tracks)
        if stride is None:
            continue
        n_items = len(pl_bytes) // stride
        if n_items == 0:
            continue

        by_old_tnum: dict[int, list[tuple[int, int, int]]] = {}
        for r in range(n_items):
            pat_base = struct.unpack_from("<H", pl_bytes, r * stride + 4)[0]
            item_idx = struct.unpack_from("<H", pl_bytes, r * stride + 6)[0]
            rvidx = struct.unpack_from("<H", pl_bytes, r * stride + 12)[0]
            old_tnum = num_tracks - rvidx
            by_old_tnum.setdefault(old_tnum, []).append((r, item_idx, pat_base))

        pl_buckets: dict[str, list[dict]] = {b.name: [] for b in bus_order}
        pl_ungrouped_vocals: list[dict] = []

        for old_tnum in sorted(by_old_tnum.keys()):
            items_here = by_old_tnum[old_tnum]
            old_name = tracks[old_tnum - 1]["name"].strip()
            is_meaningful_old = (
                bool(old_name)
                and old_name not in all_bus_names
                and not is_generic_track_name(old_name)
            )
            ch_counts: Counter[str] = Counter()
            pat_counts: Counter[str] = Counter()
            ch_idx_primary = None
            for _, item_idx, pat_base in items_here:
                if item_idx <= pat_base and item_idx < len(channels) and channels[item_idx]["name"]:
                    ch_counts[channels[item_idx]["name"]] += 1
                    if ch_idx_primary is None:
                        ch_idx_primary = item_idx
                elif item_idx > pat_base:
                    pname = patterns.get(item_idx - pat_base, "")
                    if pname:
                        pat_counts[pname] += 1

            if is_meaningful_old:
                lane_name = old_name
            elif ch_counts:
                lane_name = ch_counts.most_common(1)[0][0]
            elif pat_counts:
                lane_name = pat_counts.most_common(1)[0][0]
            else:
                lane_name = f"Track {old_tnum}"

            bname = classify_track(lane_name, group_vocals=group_vocals)
            lane = {
                "name": lane_name,
                "bus": bname or "VOCAL",
                "ch_idx": ch_idx_primary,
                "items_here": items_here,
                "item_indices": [x[0] for x in items_here],
            }
            if bname is None:
                pl_ungrouped_vocals.append(lane)
            else:
                pl_buckets[bname].append(lane)

        plan_tracks: list[tuple[str, tuple[int, int, int] | None, bool, Optional[dict]]] = []
        for bdef in bus_order:
            lanes = pl_buckets[bdef.name]
            if not lanes:
                continue
            plan_tracks.append((bdef.name, bdef.reaper_rgb, False, None))
            for lane in lanes:
                rgb = bdef.reaper_rgb if color_children else None
                plan_tracks.append((lane["name"], rgb, True, lane))
        for lane in pl_ungrouped_vocals:
            plan_tracks.append((lane["name"], None, False, lane))

        if not plan_tracks or len(plan_tracks) > num_tracks:
            continue

        # Optional group-aligned silence splitting for 80B FL 25 Audio Clips
        split_by_tnum: dict[int, dict] = {}
        if silence_cfg and silence_cfg.enabled and stride == 80 and in_path:
            sc_items = []
            for new_tnum, (_, _, _, lane) in enumerate(plan_tracks, start=1):
                if not lane or len(lane["items_here"]) != 1:
                    continue
                r, item_idx, pat_base = lane["items_here"][0]
                if item_idx > pat_base or item_idx >= len(channels):
                    continue
                ch = channels[item_idx]
                if ch["type"] != 4:
                    continue
                wav_path = _resolve_fl_sample_path(ch.get("sample_path", ""), in_path)
                if not wav_path:
                    continue
                rec = pl_bytes[r * 80 : (r + 1) * 80]
                pos_ticks = struct.unpack_from("<I", rec, 0)[0]
                so_ms = struct.unpack_from("<f", rec, 24)[0]
                if so_ms > 1.0:
                    continue
                sc_items.append(
                    {
                        "key": new_tnum,
                        "bus": lane["bus"],
                        "wav_path": wav_path,
                        "clip_start_sec": pos_ticks * 60.0 / (bpm * ppq),
                        "clip_offset_sec": 0.0,
                        "clip_dur_sec": None,
                    }
                )
            split_by_tnum, arr_stats = compute_group_aligned_segments(
                sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
            )
            total_stats["tracks_split"] += arr_stats["tracks_split"]
            total_stats["total_segments"] += arr_stats["total_segments"]
            total_stats["silence_removed_sec"] = round(
                total_stats["silence_removed_sec"] + arr_stats["silence_removed_sec"], 2
            )
            total_stats["grid_sec"] = arr_stats.get("grid_sec", 0.0)

        # Rebuild id=233
        if split_by_tnum or (silence_cfg and getattr(silence_cfg, "_tempo_updated", False)):
            out_records: list[bytearray] = []
            ticks_per_sec = (bpm * ppq) / 60.0
            for new_tnum, (_, _, _, lane) in enumerate(plan_tracks, start=1):
                if not lane:
                    continue
                new_rvidx = num_tracks - new_tnum
                if new_tnum in split_by_tnum:
                    r = lane["item_indices"][0]
                    base_rec = pl_bytes[r * 80 : (r + 1) * 80]
                    orig_pos = struct.unpack_from("<I", base_rec, 0)[0]
                    for seg_s, seg_e, fi_s, fo_s in split_by_tnum[new_tnum]["segments"]:
                        mrec = bytearray(base_rec)
                        p_t = orig_pos + int(round(seg_s * ticks_per_sec))
                        e_t = orig_pos + int(round(seg_e * ticks_per_sec))
                        l_t = max(1, e_t - p_t)
                        struct.pack_into("<I", mrec, 0, p_t)
                        struct.pack_into("<I", mrec, 8, l_t)
                        struct.pack_into("<H", mrec, 12, new_rvidx)
                        struct.pack_into("<ff", mrec, 24, float(seg_s * 1000.0), float(seg_e * 1000.0))
                        struct.pack_into("<f", mrec, 36, float(fi_s * 1000.0))
                        struct.pack_into("<f", mrec, 44, float(fo_s * 1000.0))
                        out_records.append(mrec)
                else:
                    for r in lane["item_indices"]:
                        mrec = bytearray(pl_bytes[r * stride : (r + 1) * stride])
                        struct.pack_into("<H", mrec, 12, new_rvidx)
                        if stride == 80 and getattr(silence_cfg, "_tempo_updated", False):
                            item_idx = struct.unpack_from("<H", mrec, 6)[0]
                            pat_base = struct.unpack_from("<H", mrec, 4)[0]
                            if item_idx <= pat_base and item_idx < len(channels):
                                wp = _resolve_fl_sample_path(channels[item_idx].get("sample_path", ""), in_path)
                                so_ms = struct.unpack_from("<f", mrec, 24)[0]
                                if wp and so_ms <= 0.0:
                                    meta = read_wav_metadata(wp)
                                    if meta:
                                        struct.pack_into("<I", mrec, 8, max(1, int(round(meta["duration"] * ticks_per_sec))))
                        out_records.append(mrec)
            if stride == 80:
                for cid_seq, mrec in enumerate(out_records, start=1):
                    struct.pack_into("<I", mrec, 32, cid_seq)
            events[arr["idx_233"]][1] = b"".join(bytes(x) for x in out_records)
        else:
            new_pl = bytearray(pl_bytes)
            for new_tnum, (_, _, _, lane) in enumerate(plan_tracks, start=1):
                if not lane:
                    continue
                new_rvidx = num_tracks - new_tnum
                for r in lane["item_indices"]:
                    struct.pack_into("<H", new_pl, r * stride + 12, new_rvidx)
            events[arr["idx_233"]][1] = bytes(new_pl)

        template_data = tracks[-1]["data"]
        has_id43 = arr["has_id43"]
        new_track_evs: list[list] = []
        for tnum in range(1, num_tracks + 1):
            if tnum <= len(plan_tracks):
                tname, trgb, tgrp, _ = plan_tracks[tnum - 1]
                tdata = _build_track_data(template_data, tnum, trgb, grouped=tgrp)
                new_track_evs.append([_EV_TRACK_DATA, tdata])
                if has_id43:
                    new_track_evs.append([_EV_TRACK_CUSTOM_FLAG, b"\x01"])
                new_track_evs.append([_EV_TRACK_NAME, _encode_fl_str(tname, use_utf16=use_utf16)])
            else:
                tdata = _build_track_data(template_data, tnum, None, grouped=False)
                new_track_evs.append([_EV_TRACK_DATA, tdata])
                if has_id43:
                    new_track_evs.append([_EV_TRACK_CUSTOM_FLAG, b"\x00"])

        events[arr["tracks_start"] : arr["tracks_end"]] = new_track_evs
        total_named_tracks += len(plan_tracks)

    return total_named_tracks, total_stats


def _inject_fl_markers(
    events: list[list],
    idx_233: int,
    markers: list[dict],
    bpm: float,
    ppq: int,
    use_utf16: bool,
) -> int:
    """Insert native FL Studio Playlist Time Markers immediately after id=233."""
    if idx_233 < 0 or idx_233 >= len(events):
        return 0
    # Strip existing time marker blocks (148, 33, 34, 46, 45, 168, 101, 205) right after idx_233
    del_end = idx_233 + 1
    while del_end + 7 < len(events) and events[del_end][0] == 148 and events[del_end + 7][0] == 205:
        del_end += 8
    del events[idx_233 + 1 : del_end]

    ticks_per_sec = (bpm * ppq) / 60.0
    ins_evs: list[list] = []
    for m in markers:
        tick_pos = max(0, int(round(float(m.get("start_sec", 0.0)) * ticks_per_sec))) & 0x00FFFFFF
        name = str(m.get("label") or "MARKER")
        ins_evs.extend(
            [
                [148, struct.pack("<I", tick_pos)],
                [33, b"\x04"],
                [34, b"\x04"],
                [46, b"\x00"],
                [45, b"\x00"],
                [168, struct.pack("<I", 0)],
                [101, b"\x00\x00"],
                [205, _encode_fl_str(name, use_utf16=use_utf16)],
            ]
        )
    events[idx_233 + 1 : idx_233 + 1] = ins_evs
    return len(markers)


def organize_flstudio(
    in_path: str,
    out_path: str,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
) -> dict:
    with open(in_path, "rb") as f:
        raw = f.read()

    header, events = _parse_flp_events(raw)

    # 1. Parse Mixer Insert boundaries (id=236 .. id=147) and their pre-236 headers
    f236 = [i for i, (eid, _) in enumerate(events) if eid == _EV_INSERT_FLAGS]
    if len(f236) < 4:
        raise ValueError("File .flp không có đủ Mixer Insert để phân nhóm.")

    # Find first event belonging to Insert 0's header (immediately before f236[0])
    m0_hdr_start = f236[0]
    while m0_hdr_start > 0 and events[m0_hdr_start - 1][0] in _INSERT_HEADER_IDS:
        m0_hdr_start -= 1

    # Find end of last insert (id=147 after f236[-1])
    last_out_idx = f236[-1]
    while last_out_idx < len(events) and events[last_out_idx][0] != _EV_INSERT_OUTPUT:
        last_out_idx += 1
    if last_out_idx >= len(events):
        raise ValueError("Cấu trúc Mixer Insert trong file .flp không hợp lệ (thiếu id=147).")

    # Split each insert k (0..N-1) into (header_evs, body_evs)
    old_inserts = []
    use_utf16 = True
    prev_body_end = m0_hdr_start
    for k, s236 in enumerate(f236):
        e147 = s236
        while e147 < len(events) and events[e147][0] != _EV_INSERT_OUTPUT:
            e147 += 1
        hdr_evs = [list(events[i]) for i in range(prev_body_end, s236)]
        body_evs = [list(events[i]) for i in range(s236, e147 + 1)]
        ins_name = ""
        for eid, pl in hdr_evs:
            if eid == _EV_INSERT_NAME:
                ins_name = _decode_fl_str(pl)
                use_utf16 = len(pl) >= 2 and len(pl) % 2 == 0 and pl.endswith(b"\x00\x00")
        old_inserts.append({"iid": k, "name": ins_name, "hdr": hdr_evs, "body": body_evs})
        prev_body_end = e147 + 1

    # Locate id=103 (FL 25 dynamic mixer count) and id=225 (MixerParams)
    idx_103 = next((i for i in range(m0_hdr_start - 1, -1, -1) if events[i][0] == _EV_MIXER_COUNT), None)
    idx_225 = next((i for i in range(last_out_idx + 1, len(events)) if events[i][0] == _EV_MIXER_PARAMS), None)

    orig_track_238_count = sum(1 for eid, _ in events if eid == _EV_TRACK_DATA)
    channels = _extract_channels(events)
    named_channels = [ch for ch in channels if ch["name"]]
    patterns = _extract_patterns(events)

    # Scan first arrangement to align Mixer channel order with Playlist order
    playlist_ch_order: dict[int, int] = {}
    arrs_preview = _find_arrangements(events)
    if arrs_preview:
        first_arr = arrs_preview[0]
        num_t = len(first_arr["tracks"])
        pl_b = events[first_arr["idx_233"]][1]
        st = _detect_playlist_stride(pl_b, num_t) if num_t >= 10 else None
        if st is not None:
            for r in range(len(pl_b) // st):
                pat_base = struct.unpack_from("<H", pl_b, r * st + 4)[0]
                item_idx = struct.unpack_from("<H", pl_b, r * st + 6)[0]
                rvidx = struct.unpack_from("<H", pl_b, r * st + 12)[0]
                tnum = num_t - rvidx
                if item_idx <= pat_base:
                    if item_idx not in playlist_ch_order or tnum < playlist_ch_order[item_idx]:
                        playlist_ch_order[item_idx] = tnum

    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    bus_names_set = {b.name for b in bus_order}
    old_bus_by_name = {
        ins["name"]: ins["iid"]
        for ins in old_inserts[1:-1]
        if ins["name"] in bus_names_set
    }

    # Map existing regular inserts by how many channels target them
    channels_by_old_ins: dict[int, list[dict]] = {}
    for ch in named_channels:
        if ch["tgt_ins"] > 0:
            channels_by_old_ins.setdefault(ch["tgt_ins"], []).append(ch)

    # Decide source of items: Channels (preferred when present) or named Mixer Inserts
    if named_channels:
        buckets: dict[str, list[dict]] = {b.name: [] for b in bus_order}
        ungrouped_vocals: list[dict] = []
        for ch in named_channels:
            bname = classify_track(ch["name"], group_vocals=group_vocals)
            if bname is None:
                ungrouped_vocals.append(ch)
            else:
                if bname not in buckets:
                    buckets[bname] = []
                    if bname in active_bus_map:
                        bus_order.append(active_bus_map[bname])
                buckets[bname].append(ch)

        for bname in buckets:
            buckets[bname].sort(
                key=lambda ch: (0, playlist_ch_order[ch["idx"]]) if ch["idx"] in playlist_ch_order else (1, ch["idx"])
            )
        ungrouped_vocals.sort(
            key=lambda ch: (0, playlist_ch_order[ch["idx"]]) if ch["idx"] in playlist_ch_order else (1, ch["idx"])
        )

        non_empty_buses = [b for b in bus_order if buckets[b.name]]
        if not non_empty_buses and not ungrouped_vocals:
            raise ValueError("Không tìm thấy track nào trong Channel Rack để sắp xếp.")

        # Build new regular inserts list: (hdr_evs, body_evs, old_iid_or_None)
        new_regular: list[tuple[list[list], list[list], int | None]] = []
        old_iid_for_new_iid: dict[int, int | None] = {}
        groups_report: dict[str, list[str]] = {}

        for bdef in non_empty_buses:
            bus_iid = 1 + len(new_regular)
            bus_hdr = _make_insert_header(bdef.name, bdef.reaper_rgb, use_utf16=use_utf16)
            old_bus_i = old_bus_by_name.get(bdef.name)
            if old_bus_i is not None:
                bus_body = [list(e) for e in old_inserts[old_bus_i]["body"]]
                for ev in bus_body:
                    if ev[0] == _EV_INSERT_FLAGS and len(ev[1]) >= 12:
                        u0, flg, u2 = struct.unpack("<III", ev[1][:12])
                        ev[1] = struct.pack("<III", u0, flg | 0x00000400, u2)
                    elif ev[0] == _EV_INSERT_ROUTING:
                        ev[1] = b"\x01"
                old_iid_for_new_iid[bus_iid] = old_bus_i
            else:
                # SeparatorShown (1<<10 = 0x400) on bus insert for clean visual grouping
                bus_body = _make_clean_insert_body(0x0000044C, {0})
                old_iid_for_new_iid[bus_iid] = None
            new_regular.append((bus_hdr, bus_body, old_bus_i))

            groups_report[bdef.name] = []
            for ch in buckets[bdef.name]:
                child_iid = 1 + len(new_regular)
                rgb = bdef.reaper_rgb if color_children else None
                ch_hdr = _make_insert_header(ch["name"], rgb, use_utf16=use_utf16)

                # Carry over old insert body if this channel was the sole owner of an existing regular insert
                old_i = ch["tgt_ins"] if (0 < ch["tgt_ins"] < len(old_inserts) - 1 and len(channels_by_old_ins.get(ch["tgt_ins"], [])) == 1) else None
                if old_i is not None:
                    ch_body = [list(e) for e in old_inserts[old_i]["body"]]
                    # Update id=235 Routing inside carried-over body
                    rlen = max(bus_iid + 1, 1)
                    rbytes = bytes([1 if j == bus_iid else 0 for j in range(rlen)])
                    for ev in ch_body:
                        if ev[0] == _EV_INSERT_ROUTING:
                            ev[1] = rbytes
                    old_iid_for_new_iid[child_iid] = old_i
                else:
                    ch_body = _make_clean_insert_body(0x0000004C, {bus_iid})
                    old_iid_for_new_iid[child_iid] = None

                new_regular.append((ch_hdr, ch_body, old_i))

                # Update Channel Rack TargetInsert (id=104) & Color (id=128)
                if ch["tgt_ev_idx"] is not None:
                    events[ch["tgt_ev_idx"]][1] = struct.pack("<h", child_iid)
                if color_children and ch["col_ev_idx"] is not None:
                    r, g, b = bdef.reaper_rgb
                    events[ch["col_ev_idx"]][1] = struct.pack("<BBBB", r, g, b, 0)

                groups_report[bdef.name].append(f"{ch['name']} (Insert {child_iid} -> {bus_iid})")

        if ungrouped_vocals:
            groups_report["Top-Level (Master)"] = []
            for idx_v, ch in enumerate(ungrouped_vocals):
                v_iid = 1 + len(new_regular)
                v_hdr = _make_insert_header(ch["name"], None, use_utf16=use_utf16)
                flags = 0x0000044C if idx_v == 0 else 0x0000004C
                v_body = _make_clean_insert_body(flags, {0})
                new_regular.append((v_hdr, v_body, None))
                old_iid_for_new_iid[v_iid] = None
                if ch["tgt_ev_idx"] is not None:
                    events[ch["tgt_ev_idx"]][1] = struct.pack("<h", v_iid)
                groups_report["Top-Level (Master)"].append(f"{ch['name']} (Insert {v_iid} -> Master)")

        # Add spare empty inserts (at least 4, or preserve fixed count if no id=103)
        old_regular_count = len(old_inserts) - 2
        target_regular_count = max(len(new_regular) + 4, old_regular_count) if idx_103 is not None else max(len(new_regular), old_regular_count)
        while len(new_regular) < target_regular_count:
            sp_iid = 1 + len(new_regular)
            sp_hdr = _make_insert_header(None, None, use_utf16=use_utf16)
            sp_body = _make_clean_insert_body(0x0000004C, {0})
            new_regular.append((sp_hdr, sp_body, None))
            old_iid_for_new_iid[sp_iid] = None

        # Reassemble mixer region: Master (0) + new_regular + Current (last)
        new_mixer_events: list[list] = []
        new_mixer_events.extend(old_inserts[0]["hdr"])
        new_mixer_events.extend(old_inserts[0]["body"])
        for h_evs, b_evs, _ in new_regular:
            new_mixer_events.extend(h_evs)
            new_mixer_events.extend(b_evs)
        new_mixer_events.extend(old_inserts[-1]["hdr"])
        new_mixer_events.extend(old_inserts[-1]["body"])

        new_total_inserts = 1 + len(new_regular) + 1
        if idx_103 is not None:
            events[idx_103][1] = struct.pack("<H", new_total_inserts)
        if idx_225 is not None:
            events[idx_225][1] = _rebuild_mixer_params(events[idx_225][1], len(new_regular), old_iid_for_new_iid)

        events = events[:m0_hdr_start] + new_mixer_events + events[last_out_idx + 1 :]
    else:
        raise ValueError("Không tìm thấy Channel hoặc Mixer Insert nào đã đặt tên trong file .flp.")

    ppq = struct.unpack("<H", header[12:14])[0] if len(header) >= 14 else 96
    bpm_ev_idx = next((i for i, (eid, pl) in enumerate(events) if eid == _EV_BPM and len(pl) == 4), None)
    bpm_raw = struct.unpack("<I", events[bpm_ev_idx][1])[0] if bpm_ev_idx is not None else None
    bpm_old = (bpm_raw / 1000.0) if (bpm_raw and bpm_raw > 0) else 130.0
    ts_num_raw = next((pl[0] for eid, pl in events if eid == _EV_TIME_SIG_NUM and len(pl) >= 1), 4)
    ts_step_raw = next((pl[0] for eid, pl in events if eid == _EV_TIME_SIG_STEP and len(pl) >= 1), 4)
    ts_num = ts_num_raw if 1 <= ts_num_raw <= 16 else 4
    ts_den = {2: 8, 4: 4, 8: 2}.get(ts_step_raw, 4)

    wav_paths_all = [
        wp
        for ch in channels
        if (wp := _resolve_fl_sample_path(ch.get("sample_path", ""), in_path)) is not None
    ]
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".flp",
        wav_paths_all,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    if tempo_updated and bpm_ev_idx is not None:
        events[bpm_ev_idx][1] = struct.pack("<I", int(round(bpm * 1000.0)))
    if silence_cfg is not None:
        setattr(silence_cfg, "_tempo_updated", tempo_updated)

    playlist_tracks_organized, silence_stats = _organize_playlist_arrangements(
        events,
        channels,
        patterns,
        bus_order,
        color_children=color_children,
        group_vocals=group_vocals,
        use_utf16=use_utf16,
        ppq=ppq,
        bpm=bpm,
        ts_num=ts_num,
        ts_den=ts_den,
        in_path=in_path,
        silence_cfg=silence_cfg,
    )
    silence_stats["tempo_updated"] = tempo_updated
    silence_stats["bpm_old"] = round(bpm_old, 2)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and wav_paths_all:
        wav_items_fl = []
        for ch in channels:
            wp = _resolve_fl_sample_path(ch.get("sample_path", ""), in_path)
            if wp:
                nm = ch.get("name") or os.path.splitext(os.path.basename(wp))[0]
                wav_items_fl.append({"wav_path": wp, "bus": classify_track(nm, group_vocals=group_vocals) or "FX BUS", "name": nm})
        if wav_items_fl:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_fl, bpm, ts_num, ts_den)]

    if markers_list:
        arrs_now = _find_arrangements(events)
        for arr in reversed(arrs_now):
            _inject_fl_markers(events, arr["idx_233"], markers_list, bpm, ppq, use_utf16)

    out_bytes = _serialize_flp(header, events)
    with open(out_path, "wb") as f:
        f.write(out_bytes)

    # Verify round-trip
    _, chk_evs = _parse_flp_events(out_bytes)
    chk_236 = sum(1 for eid, _ in chk_evs if eid == _EV_INSERT_FLAGS)
    if idx_103 is not None:
        chk_103 = struct.unpack("<H", next(pl for eid, pl in chk_evs if eid == _EV_MIXER_COUNT))[0]
        assert chk_103 == chk_236, f"FL103 mismatch: {chk_103} != {chk_236}"
    chk_238 = sum(1 for eid, _ in chk_evs if eid == _EV_TRACK_DATA)
    assert chk_238 == orig_track_238_count, f"FL238 count mismatch: {chk_238} != {orig_track_238_count}"

    note = (
        f"Đã sắp xếp {playlist_tracks_organized} Playlist Track vào Folder Bus, "
        f"gán Mixer Insert cho {len(named_channels)} track, tạo {len(non_empty_buses)} Bus Insert, route và tô màu đồng bộ."
    )
    if silence_stats["tracks_split"] > 0:
        grid_info = f", Grid {silence_stats['grid_snap']} @ {silence_stats['bpm']} BPM" if silence_stats.get("grid_sec", 0) > 0 else ""
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s{grid_info}) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "FL Studio (.flp)",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def apply_gain_staging_flstudio(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    """Write native Playlist Time Markers to .flp and return Gain-Staging report."""
    with open(in_path, "rb") as f:
        header, events = _parse_flp_events(f.read())
    ppq = struct.unpack("<H", header[12:14])[0] if len(header) >= 14 else 96
    bpm_raw = next((struct.unpack("<I", pl)[0] for eid, pl in events if eid == _EV_BPM and len(pl) == 4), None)
    bpm = (bpm_raw / 1000.0) if (bpm_raw and bpm_raw > 0) else 130.0
    use_utf16 = any(
        eid == _EV_INSERT_NAME and len(pl) >= 2 and len(pl) % 2 == 0 and pl.endswith(b"\x00\x00")
        for eid, pl in events
    )
    markers_written = 0
    if update_markers and markers:
        arrs = _find_arrangements(events)
        for arr in reversed(arrs):
            markers_written = _inject_fl_markers(events, arr["idx_233"], markers, bpm, ppq, use_utf16)
    with open(out_path, "wb") as f:
        f.write(_serialize_flp(header, events))

    note = "FL Studio lưu Clip Gain trong trường nội bộ riêng; đã ghi Marker cấu trúc vào Playlist và xuất bảng thông số Gain-Staging chi tiết."
    return {
        "daw": "FL Studio (.flp)",
        "output_path": out_path,
        "tracks_processed": len(track_plans),
        "total_clips": sum(tp.get("split_count", 1) for tp in track_plans),
        "markers_written": markers_written,
        "native_clip_gain_supported": False,
        "note": note,
    }


def extract_flp_track_clips(in_path: str, bpm_override: Optional[float] = None) -> tuple[list[dict], str]:
    """
    Extract audio clip timeline spans from FL Studio Playlist (_EV_PLAYLIST_ITEMS).
    Returns (extracted_tracks, arrangement_mode) where arrangement_mode is
    "timeline" if playlist audio clip placements were resolved, else "source_audio_only".
    """
    from engine.dsp.timeline import AudioRegion

    with open(in_path, "rb") as f:
        header, events = _parse_flp_events(f.read())
    ppq = struct.unpack("<H", header[12:14])[0] if len(header) >= 14 else 96
    bpm_raw = next((struct.unpack("<I", pl)[0] for eid, pl in events if eid == _EV_BPM and len(pl) == 4), None)
    bpm = float(bpm_override) if (bpm_override and bpm_override > 0) else ((bpm_raw / 1000.0) if (bpm_raw and bpm_raw > 0) else 130.0)
    sec_per_tick = 60.0 / max(1.0, bpm * max(1, ppq))

    channels = _extract_channels(events)
    arrs = _find_arrangements(events)
    by_wav: dict[str, dict] = {}
    has_playlist_clips = False

    for arr in arrs:
        pl_bytes = events[arr["idx_233"]][1]
        stride = 80
        n_rec = len(pl_bytes) // stride
        for r in range(n_rec):
            rec = pl_bytes[r * stride : (r + 1) * stride]
            pos_ticks = struct.unpack_from("<I", rec, 0)[0]
            pat_base = struct.unpack_from("<H", rec, 4)[0]
            item_idx = struct.unpack_from("<H", rec, 6)[0]
            len_ticks = struct.unpack_from("<I", rec, 8)[0]
            so_ms = struct.unpack_from("<f", rec, 24)[0]
            if item_idx > pat_base or item_idx >= len(channels):
                continue
            ch = channels[item_idx]
            if ch.get("type") != 4:
                continue
            wp = _resolve_fl_sample_path(ch.get("sample_path", ""), in_path)
            if not wp:
                continue
            st_s = max(0.0, pos_ticks * sec_per_tick)
            dur_s = len_ticks * sec_per_tick
            if dur_s <= 0.01:
                meta = read_wav_metadata(wp)
                dur_s = float(meta["duration"]) if meta else 0.0
            if dur_s <= 0.01:
                continue
            off_s = max(0.0, (so_ms / 1000.0) if math.isfinite(so_ms) and so_ms > 0.0 else 0.0)
            norm_w = os.path.normcase(os.path.abspath(wp))
            nm = ch.get("name") or os.path.splitext(os.path.basename(wp))[0]
            entry = by_wav.setdefault(norm_w, {
                "track_name": nm,
                "wav_path": wp,
                "spans": [],
                "regions": [],
            })
            entry["spans"].append((st_s, st_s + dur_s, off_s))
            entry["regions"].append(
                AudioRegion(
                    wav_path=wp,
                    start_sec=st_s,
                    end_sec=st_s + dur_s,
                    source_offset_sec=off_s,
                )
            )
            has_playlist_clips = True

    if has_playlist_clips:
        return list(by_wav.values()), "timeline"

    # Fallback: source channel WAVs without playlist arrangement placement
    fallback: list[dict] = []
    seen: set[str] = set()
    for ch in channels:
        wp = _resolve_fl_sample_path(ch.get("sample_path", ""), in_path)
        if not wp:
            continue
        norm_w = os.path.normcase(os.path.abspath(wp))
        if norm_w in seen:
            continue
        seen.add(norm_w)
        fallback.append({
            "track_name": ch.get("name") or os.path.splitext(os.path.basename(wp))[0],
            "wav_path": wp,
            "spans": [],
            "regions": [],
        })
    return fallback, "source_audio_only"
