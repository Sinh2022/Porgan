import os
import re
import uuid
from typing import Optional

from engine.dsp.silence import SilenceConfig, compute_group_aligned_segments, is_generic_track_name
from engine.dsp.structure import detect_song_structure
from engine.dsp.tempo import resolve_project_tempo
from engine.core.classifier import (
    classify_track,
    get_active_bus_definitions,
    get_active_bus_map,
    get_all_known_bus_names,
    hex_to_rgb,
    reaper_color_int,
)


def _get_rpp_tempo_sig(prefix: list[str]) -> tuple[float, int, int]:
    for ln in prefix:
        s = ln.strip()
        if s.startswith("TEMPO "):
            parts = s.split()
            try:
                bpm = float(parts[1]) if len(parts) > 1 else 120.0
                num = int(parts[2]) if len(parts) > 2 else 4
                den = int(parts[3]) if len(parts) > 3 else 4
                if 20.0 <= bpm <= 300.0 and 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32):
                    return bpm, num, den
            except ValueError:
                pass
    return 120.0, 4, 4


def _split_rpp_tracks(lines: list[str]):
    """Split an .rpp file into (prefix_lines, list_of_track_blocks, suffix_lines)."""
    prefix = []
    tracks = []
    suffix = []
    i = 0
    n = len(lines)
    in_project = False
    while i < n:
        stripped = lines[i].lstrip()
        if stripped.startswith("<REAPER_PROJECT"):
            in_project = True
            prefix.append(lines[i])
            i += 1
            continue
        if in_project and stripped.startswith("<TRACK"):
            block = [lines[i]]
            depth = 1
            i += 1
            while i < n and depth > 0:
                s = lines[i].lstrip()
                if s.startswith("<"):
                    depth += 1
                elif s.startswith(">"):
                    depth -= 1
                block.append(lines[i])
                i += 1
            tracks.append(block)
            continue
        if not tracks:
            prefix.append(lines[i])
        else:
            suffix.append(lines[i])
        i += 1
    return prefix, tracks, suffix


def _get_rpp_track_name(block: list[str]) -> str:
    depth = 0
    for ln in block:
        s = ln.strip()
        if s.startswith("<"):
            depth += 1
            continue
        if s.startswith(">"):
            depth -= 1
            continue
        if depth == 1 and s.startswith("NAME "):
            rest = s[5:].strip()
            if rest.startswith('"') and rest.endswith('"'):
                return rest[1:-1]
            return rest
    return ""


def _set_rpp_field(block: list[str], key: str, value_str: str) -> list[str]:
    indent = "    "
    out = []
    replaced = False
    depth = 0
    first_subblock_idx = None
    for idx, ln in enumerate(block):
        s = ln.lstrip()
        if s.startswith("<"):
            if depth == 1 and first_subblock_idx is None:
                first_subblock_idx = len(out)
            depth += 1
            out.append(ln)
            continue
        if s.startswith(">"):
            depth -= 1
            out.append(ln)
            continue
        if depth == 1 and (s.startswith(key + " ") or s.strip() == key):
            lead = ln[: len(ln) - len(s)]
            out.append(f"{lead}{key} {value_str}\n")
            replaced = True
        else:
            out.append(ln)
    if not replaced:
        ins_at = first_subblock_idx if first_subblock_idx is not None else len(out) - 1
        out.insert(ins_at, f"{indent}{key} {value_str}\n")
    return out


def _extract_rpp_items(block: list[str]) -> list[tuple[int, int, list[str]]]:
    """Return list of (start_idx, end_idx_excl, item_lines) for direct <ITEM> children of <TRACK>."""
    items = []
    depth = 0
    i = 0
    n = len(block)
    while i < n:
        s = block[i].lstrip()
        if s.startswith("<ITEM") and depth == 1:
            start = i
            d2 = 1
            i += 1
            while i < n and d2 > 0:
                s2 = block[i].lstrip()
                if s2.startswith("<"):
                    d2 += 1
                elif s2.startswith(">"):
                    d2 -= 1
                i += 1
            items.append((start, i, block[start:i]))
            continue
        if s.startswith("<"):
            depth += 1
        elif s.startswith(">"):
            depth -= 1
        i += 1
    return items


def _parse_item_meta(item_lines: list[str], project_path: str) -> tuple[str, Optional[str], float, float]:
    """Return (stem_name, wav_path, position_sec, soffs_sec)."""
    item_name = ""
    src_file = ""
    pos_sec = 0.0
    soffs_sec = 0.0
    for ln in item_lines:
        s = ln.strip()
        if s.startswith("NAME ") and not item_name:
            item_name = s[5:].strip().strip('"')
        elif s.startswith("POSITION "):
            try:
                pos_sec = float(s.split()[1])
            except (IndexError, ValueError):
                pass
        elif s.startswith("SOFFS "):
            try:
                soffs_sec = float(s.split()[1])
            except (IndexError, ValueError):
                pass
        elif s.startswith("FILE ") and not src_file:
            src_file = s[5:].strip().strip('"')
    stem = item_name or (os.path.splitext(os.path.basename(src_file))[0] if src_file else "")
    wav_path = None
    if src_file:
        if os.path.isfile(src_file):
            wav_path = src_file
        else:
            cand = os.path.join(os.path.dirname(os.path.abspath(project_path)), src_file)
            if os.path.isfile(cand):
                wav_path = cand
    return stem, wav_path, pos_sec, soffs_sec


def _extract_rpp_track_regions(block: list[str], project_path: str) -> list[dict]:
    """Extract all non-muted <ITEM> regions from a REAPER <TRACK> block."""
    from engine.dsp.timeline import AudioRegion

    tname = _get_rpp_track_name(block)
    for ln in block:
        s = ln.strip()
        if s.startswith("MUTESOLO "):
            parts = s.split()
            if len(parts) >= 2 and parts[1] == "1":
                return []
            break

    by_wav: dict[str, dict] = {}
    for _, _, ilines in _extract_rpp_items(block):
        stem, wp, pos_s, soffs_s = _parse_item_meta(ilines, project_path)
        if not wp:
            continue
        length_s = 0.0
        playrate = 1.0
        gain_lin = 1.0
        is_muted = False
        for ln in ilines:
            s = ln.strip()
            if s.startswith("LENGTH "):
                try:
                    length_s = float(s.split()[1])
                except (IndexError, ValueError):
                    pass
            elif s.startswith("PLAYRATE "):
                try:
                    playrate = float(s.split()[1])
                except (IndexError, ValueError):
                    pass
            elif s.startswith("VOLPAN "):
                try:
                    gain_lin = max(0.0, float(s.split()[1]))
                except (IndexError, ValueError):
                    pass
            elif s.startswith("MUTE "):
                parts = s.split()
                if len(parts) >= 2 and parts[1] == "1":
                    is_muted = True
        if is_muted or length_s <= 0.01:
            continue
        st_s = max(0.0, pos_s)
        en_s = st_s + length_s
        off_s = max(0.0, soffs_s)
        norm_w = os.path.normcase(os.path.abspath(wp))
        entry = by_wav.setdefault(norm_w, {
            "track_name": tname or stem,
            "wav_path": wp,
            "spans": [],
            "regions": [],
        })
        entry["spans"].append((st_s, en_s, off_s))
        entry["regions"].append(
            AudioRegion(
                wav_path=wp,
                start_sec=st_s,
                end_sec=en_s,
                source_offset_sec=off_s,
                gain_linear=gain_lin,
                stretch_ratio=playrate if playrate > 0.05 else 1.0,
            )
        )
    return list(by_wav.values())


def extract_reaper_track_clips(in_path: str) -> list[dict]:
    with open(in_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    _, tracks, _ = _split_rpp_tracks(lines)
    out: list[dict] = []
    for blk in tracks:
        out.extend(_extract_rpp_track_regions(blk, in_path))
    return out


def _strip_item_color(block: list[str]) -> list[str]:
    out = []
    depth = 0
    for ln in block:
        s = ln.lstrip()
        if s.startswith("<"):
            depth += 1
        elif s.startswith(">"):
            depth -= 1
        elif depth >= 2 and s.startswith("COLOR "):
            continue
        out.append(ln)
    return out


def _split_rpp_item_block(
    block: list[str],
    item_start: int,
    item_end: int,
    item_lines: list[str],
    orig_pos: float,
    orig_soffs: float,
    segments: list[tuple],
    absolute_times: bool = False,
) -> list[str]:
    new_items: list[str] = []
    for seg in segments:
        if len(seg) >= 6:
            seg_s, seg_e, fi_s, fo_s, gain_db, explicit_off = seg[:6]
        elif len(seg) == 5:
            seg_s, seg_e, fi_s, fo_s, gain_db = seg
            explicit_off = None
        else:
            seg_s, seg_e, fi_s, fo_s = seg
            gain_db = None
            explicit_off = None

        pos_s = float(seg_s) if absolute_times else (orig_pos + float(seg_s))
        len_s = max(0.01, float(seg_e) - float(seg_s))
        soffs_s = (float(explicit_off) if explicit_off is not None else float(seg_s)) if absolute_times else (orig_soffs + float(seg_s))

        clone = []
        has_fi = False
        has_fo = False
        has_vp = False
        for ln in item_lines:
            s = ln.lstrip()
            lead = ln[: len(ln) - len(s)]
            if s.startswith("POSITION "):
                clone.append(f"{lead}POSITION {pos_s:.6f}\n")
            elif s.startswith("LENGTH "):
                clone.append(f"{lead}LENGTH {len_s:.6f}\n")
            elif s.startswith("SOFFS "):
                clone.append(f"{lead}SOFFS {soffs_s:.6f}\n")
            elif s.startswith("FADEIN "):
                clone.append(f"{lead}FADEIN 1 {fi_s:.6f} 0 1 0 0 0\n")
                has_fi = True
            elif s.startswith("FADEOUT "):
                clone.append(f"{lead}FADEOUT 1 {fo_s:.6f} 0 1 0 0 0\n")
                has_fo = True
            elif gain_db is not None and s.startswith("VOLPAN "):
                lin_g = 10.0 ** (float(gain_db) / 20.0)
                clone.append(f"{lead}VOLPAN {lin_g:.6f} 0 1 -1\n")
                has_vp = True
            elif s.startswith("IGUID "):
                clone.append(f"{lead}IGUID {{{str(uuid.uuid4()).upper()}}}\n")
            elif s.startswith("GUID "):
                clone.append(f"{lead}GUID {{{str(uuid.uuid4()).upper()}}}\n")
            else:
                clone.append(ln)
        if not has_fi:
            clone.insert(-1, f"      FADEIN 1 {fi_s:.6f} 0 1 0 0 0\n")
        if not has_fo:
            clone.insert(-1, f"      FADEOUT 1 {fo_s:.6f} 0 1 0 0 0\n")
        if gain_db is not None and not has_vp:
            lin_g = 10.0 ** (float(gain_db) / 20.0)
            clone.insert(-1, f"      VOLPAN {lin_g:.6f} 0 1 -1\n")
        new_items.extend(clone)
    return block[:item_start] + new_items + block[item_end:]


def _inject_rpp_markers(prefix: list[str], markers: list[dict]) -> list[str]:
    cleaned = [ln for ln in prefix if not ln.lstrip().startswith("MARKER ")]
    marker_lines: list[str] = []
    for idx, m in enumerate(markers, start=1):
        sec = max(0.0, float(m.get("start_sec", 0.0)))
        lbl = str(m.get("label") or f"M{idx}").replace('"', "'")
        cint = reaper_color_int(hex_to_rgb(str(m.get("color_hex") or "#64748B")))
        marker_lines.append(f'  MARKER {idx} {sec:.6f} "{lbl}" 0 {cint} 1 R\n')
    return cleaned + marker_lines


def _make_rpp_folder_track(name: str, color_int: int) -> list[str]:
    guid = "{" + str(uuid.uuid4()).upper() + "}"
    return [
        f"  <TRACK {guid}\n",
        f'    NAME "{name}"\n',
        f"    PEAKCOL {color_int}\n",
        "    VOLPAN 1 0 -1 -1 1\n",
        "    MUTESOLO 0 0 0\n",
        "    IPHASE 0\n",
        "    ISBUS 1 1\n",
        "    BUSCOMP 0 0 0 0 0\n",
        "    SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0\n",
        "    MAINSEND 1 0\n",
        "  >\n",
    ]


def organize_reaper(
    in_path: str,
    out_path: str,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
) -> dict:
    with open(in_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    prefix, tracks, suffix = _split_rpp_tracks(lines)
    if not tracks:
        raise ValueError("Không tìm thấy <TRACK> nào trong file .rpp.")

    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    known_bus_names = get_all_known_bus_names()
    buckets: dict[str, list[tuple[int, str, list[str]]]] = {b.name: [] for b in bus_order}
    ungrouped_vocals: list[tuple[int, str, list[str]]] = []

    for tidx, blk in enumerate(tracks):
        items_in_trk = _extract_rpp_items(blk)
        tname = _get_rpp_track_name(blk)
        # Skip already-created empty BUS folder tracks if re-running
        if tname in known_bus_names and any(ln.strip().startswith("ISBUS 1 1") for ln in blk) and not items_in_trk:
            continue
        if is_generic_track_name(tname) and items_in_trk:
            stem, _, _, _ = _parse_item_meta(items_in_trk[0][2], in_path)
            if stem:
                tname = stem
                blk = _set_rpp_field(blk, "NAME", f'"{tname}"')
        if not tname:
            tname = f"Track {tidx + 1}"
        bname = classify_track(tname, group_vocals=group_vocals)
        if bname is None:
            ungrouped_vocals.append((tidx, tname, blk))
        else:
            if bname not in buckets:
                buckets[bname] = []
                if bname in active_bus_map:
                    bus_order.append(active_bus_map[bname])
            buckets[bname].append((tidx, tname, blk))

    # Optional group-aligned silence splitting for single-ITEM tracks + auto-tempo
    bpm_old, ts_num, ts_den = _get_rpp_tempo_sig(prefix)
    all_grouped = [(b.name, it) for b in bus_order for it in buckets[b.name]] + [("VOCAL", it) for it in ungrouped_vocals]
    all_wavs = []
    for _, (_, _, blk) in all_grouped:
        for _, _, ilines in _extract_rpp_items(blk):
            _, wp, _, _ = _parse_item_meta(ilines, in_path)
            if wp:
                all_wavs.append(wp)
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".rpp",
        all_wavs,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    if tempo_updated:
        new_tempo_ln = f"  TEMPO {bpm:.3f} {ts_num} {ts_den}\n"
        replaced_t = False
        for pi, ln in enumerate(prefix):
            if ln.strip().startswith("TEMPO "):
                prefix[pi] = new_tempo_ln
                replaced_t = True
                break
        if not replaced_t:
            ins_pos = next((pi + 1 for pi, ln in enumerate(prefix) if ln.lstrip().startswith("<REAPER_PROJECT")), len(prefix))
            prefix.insert(ins_pos, new_tempo_ln)

    split_res: dict = {}
    item_meta_by_key: dict[int, tuple[int, int, list[str], float, float]] = {}
    silence_stats = {"tracks_split": 0, "total_segments": 0, "silence_removed_sec": 0.0, "tempo_updated": tempo_updated, "bpm_old": round(bpm_old, 2), "bpm": round(bpm, 2)}
    if silence_cfg and silence_cfg.enabled:
        sc_items = []
        for bname, (tidx, _, blk) in all_grouped:
            items_in_trk = _extract_rpp_items(blk)
            if len(items_in_trk) != 1:
                continue
            istart, iend, ilines = items_in_trk[0]
            _, wav_path, pos_s, soffs_s = _parse_item_meta(ilines, in_path)
            if not wav_path:
                continue
            sc_items.append(
                {
                    "key": tidx,
                    "bus": bname,
                    "wav_path": wav_path,
                    "clip_start_sec": pos_s,
                    "clip_offset_sec": soffs_s,
                    "clip_dur_sec": None,
                }
            )
            item_meta_by_key[tidx] = (istart, iend, ilines, pos_s, soffs_s)
        split_res, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)

    out_tracks: list[list[str]] = []
    groups_report: dict[str, list[str]] = {}

    for bdef in bus_order:
        items = buckets[bdef.name]
        if not items:
            continue
        cint = reaper_color_int(bdef.reaper_rgb)
        out_tracks.append(_make_rpp_folder_track(bdef.name, cint))
        groups_report[bdef.name] = []
        for idx, (tidx, tname, blk) in enumerate(items):
            b2 = blk
            if tidx in split_res:
                istart, iend, ilines, pos_s, soffs_s = item_meta_by_key[tidx]
                b2 = _split_rpp_item_block(b2, istart, iend, ilines, pos_s, soffs_s, split_res[tidx]["segments"])
            is_last = idx == len(items) - 1
            b2 = _set_rpp_field(b2, "ISBUS", "2 -1" if is_last else "0 0")
            b2 = _set_rpp_field(b2, "MAINSEND", "1 0")
            if color_children:
                b2 = _set_rpp_field(b2, "PEAKCOL", str(cint))
                b2 = _strip_item_color(b2)
            out_tracks.append(b2)
            groups_report[bdef.name].append(tname)

    if ungrouped_vocals:
        groups_report["Top-Level (Master)"] = []
        for tidx, tname, blk in ungrouped_vocals:
            b2 = blk
            if tidx in split_res:
                istart, iend, ilines, pos_s, soffs_s = item_meta_by_key[tidx]
                b2 = _split_rpp_item_block(b2, istart, iend, ilines, pos_s, soffs_s, split_res[tidx]["segments"])
            b2 = _set_rpp_field(b2, "ISBUS", "0 0")
            b2 = _set_rpp_field(b2, "MAINSEND", "1 0")
            out_tracks.append(b2)
            groups_report["Top-Level (Master)"].append(tname)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and all_wavs:
        wav_items_rpp = []
        for bname, (_, tname, blk) in all_grouped:
            for reg_entry in _extract_rpp_track_regions(blk, in_path):
                wav_items_rpp.append({
                    "wav_path": reg_entry["wav_path"],
                    "bus": bname,
                    "name": tname,
                    "clip_spans": reg_entry["spans"],
                    "regions": reg_entry["regions"],
                })
        if wav_items_rpp:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_rpp, bpm, ts_num, ts_den)]

    if markers_list:
        prefix = _inject_rpp_markers(prefix, markers_list)

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(prefix)
        for blk in out_tracks:
            f.writelines(blk)
        f.writelines(suffix)

    note = "Đã tạo Folder Track (ISBUS), route vào Folder Bus và tô màu PEAKCOL."
    if silence_stats["tracks_split"] > 0:
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "REAPER",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def apply_gain_staging_reaper(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    with open(in_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    prefix, tracks, suffix = _split_rpp_tracks(lines)

    plan_by_wav = {
        os.path.normcase(os.path.abspath(tp["wav_path"])): tp
        for tp in track_plans
        if tp.get("wav_path")
    }
    plan_by_name = {tp["track_name"].strip().lower(): tp for tp in track_plans if tp.get("track_name")}

    tracks_processed = 0
    total_clips = 0
    out_tracks: list[list[str]] = []
    for blk in tracks:
        items_in_trk = _extract_rpp_items(blk)
        tname = _get_rpp_track_name(blk)
        if not items_in_trk:
            out_tracks.append(blk)
            continue
        first_s, _, first_lines = items_in_trk[0]
        last_e = items_in_trk[-1][1]
        stem, wp, pos_s, soffs_s = _parse_item_meta(first_lines, in_path)
        tp = plan_by_wav.get(os.path.normcase(os.path.abspath(wp))) if wp else None
        if tp is None and tname:
            tp = plan_by_name.get(tname.strip().lower())
        if tp is None and stem:
            tp = plan_by_name.get(stem.strip().lower())
        if tp is None or not tp.get("segments"):
            out_tracks.append(blk)
            continue
        segs = [
            (s["start_sec"], s["end_sec"], s["fade_in_s"], s["fade_out_s"], s["gain_db"], s["offset_sec"])
            for s in tp["segments"]
        ]
        b2 = _split_rpp_item_block(blk, first_s, last_e, first_lines, pos_s, soffs_s, segs, absolute_times=True)
        out_tracks.append(b2)
        tracks_processed += 1
        total_clips += len(segs)

    markers_written = 0
    if update_markers and markers:
        prefix = _inject_rpp_markers(prefix, markers)
        markers_written = len(markers)

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(prefix)
        for blk in out_tracks:
            f.writelines(blk)
        f.writelines(suffix)

    return {
        "daw": "REAPER",
        "output_path": out_path,
        "tracks_processed": tracks_processed,
        "total_clips": total_clips,
        "markers_written": markers_written,
        "native_clip_gain_supported": True,
        "note": f"Đã Gain-Stage {tracks_processed} track ({total_clips} clip) REAPER (VOLPAN).",
    }
