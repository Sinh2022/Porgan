import copy
import os
import xml.etree.ElementTree as ET
from typing import Optional

from engine.dsp.silence import SilenceConfig, compute_group_aligned_segments, is_generic_track_name
from engine.dsp.structure import detect_song_structure
from engine.dsp.tempo import resolve_project_tempo
from engine.core.classifier import (
    classify_track,
    get_active_bus_definitions,
    get_active_bus_map,
    get_all_known_bus_names,
)


def _argb_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"ff{r:02x}{g:02x}{b:02x}"


def _get_waveform_tempo_sig(root: ET.Element) -> tuple[float, int, int]:
    bpm = 120.0
    ts_num, ts_den = 4, 4
    ts = root.find("TEMPOSEQUENCE")
    if ts is not None:
        t_el = ts.find("TEMPO")
        if t_el is not None:
            try:
                v = float(t_el.attrib.get("bpm", "120"))
                if 20.0 <= v <= 300.0:
                    bpm = v
            except ValueError:
                pass
        s_el = ts.find("TIMESIG")
        if s_el is not None:
            try:
                n = int(s_el.attrib.get("numerator", "4"))
                d = int(s_el.attrib.get("denominator", "4"))
                if 1 <= n <= 32 and d in (1, 2, 4, 8, 16, 32):
                    ts_num, ts_den = n, d
            except ValueError:
                pass
    return bpm, ts_num, ts_den


def _resolve_wf_source(src: str, project_path: str) -> Optional[str]:
    if not src:
        return None
    if os.path.isfile(src):
        return src
    cand = os.path.join(os.path.dirname(os.path.abspath(project_path)), src)
    return cand if os.path.isfile(cand) else None


def _extract_waveform_track_regions(tr: ET.Element, project_path: str) -> list[dict]:
    from engine.dsp.timeline import AudioRegion

    if str(tr.attrib.get("mute", "0")) == "1":
        return []
    tname = tr.attrib.get("name", "")
    by_wav: dict[str, dict] = {}
    for c in tr:
        if c.tag != "AUDIOCLIP" or str(c.attrib.get("mute", "0")) == "1":
            continue
        wp = _resolve_wf_source(c.attrib.get("source", ""), project_path)
        if not wp:
            continue
        try:
            st_s = max(0.0, float(c.attrib.get("start", "0") or "0"))
            len_s = float(c.attrib.get("length", "0") or "0")
            off_s = max(0.0, float(c.attrib.get("offset", "0") or "0"))
            speed = float(c.attrib.get("speed", "1") or "1")
            gain_db = float(c.attrib.get("gain", "0") or "0")
        except ValueError:
            continue
        if len_s <= 0.01:
            continue
        norm_w = os.path.normcase(os.path.abspath(wp))
        entry = by_wav.setdefault(norm_w, {
            "track_name": tname or c.attrib.get("name", ""),
            "wav_path": wp,
            "spans": [],
            "regions": [],
        })
        entry["spans"].append((st_s, st_s + len_s, off_s))
        entry["regions"].append(
            AudioRegion(
                wav_path=wp,
                start_sec=st_s,
                end_sec=st_s + len_s,
                source_offset_sec=off_s,
                gain_linear=10.0 ** (gain_db / 20.0),
                stretch_ratio=speed if speed > 0.05 else 1.0,
            )
        )
    return list(by_wav.values())


def extract_waveform_track_clips(in_path: str) -> list[dict]:
    tree = ET.parse(in_path)
    root = tree.getroot()
    out: list[dict] = []
    for tr in root.iter("TRACK"):
        out.extend(_extract_waveform_track_regions(tr, in_path))
    return out


def _inject_waveform_markers(root: ET.Element, markers: list[dict], next_id: int) -> int:
    for old_mt in [c for c in list(root) if c.tag == "MARKERTRACK" and c.attrib.get("name") == "SONG STRUCTURE"]:
        root.remove(old_mt)
    mt = ET.Element("MARKERTRACK", {"id": str(next_id), "name": "SONG STRUCTURE"})
    next_id += 1
    for idx, m in enumerate(markers):
        ET.SubElement(
            mt,
            "MARKERCLIP",
            {
                "id": str(next_id),
                "name": str(m.get("label") or f"M{idx + 1}"),
                "start": f"{max(0.0, float(m.get('start_sec', 0.0))):.6f}",
                "length": "0.0",
                "colour": "ff64748b",
            },
        )
        next_id += 1
    root.insert(0, mt)
    return next_id


def organize_waveform(
    in_path: str,
    out_path: str,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
) -> dict:
    tree = ET.parse(in_path)
    root = tree.getroot()
    if root.tag != "EDIT":
        raise ValueError("File .tracktionedit không hợp lệ: thiếu root <EDIT>.")

    max_id = 1000
    for el in root.iter():
        eid = el.attrib.get("id")
        if eid and eid.isdigit():
            max_id = max(max_id, int(eid))
    next_id = max_id + 1

    all_children = list(root)
    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    known_bus_names = get_all_known_bus_names()
    buckets: dict[str, list[tuple[int, str, ET.Element]]] = {b.name: [] for b in bus_order}
    ungrouped_vocals: list[tuple[int, str, ET.Element]] = []
    other_nodes: list[ET.Element] = []

    def _add_track(tidx: int, tr: ET.Element):
        tname = tr.attrib.get("name", "")
        clips = [c for c in tr if c.tag == "AUDIOCLIP"]
        if is_generic_track_name(tname) and clips:
            c0 = clips[0]
            stem = c0.attrib.get("name") or (os.path.splitext(os.path.basename(c0.attrib.get("source", "")))[0])
            if stem:
                tname = stem
                tr.set("name", tname)
        if not tname:
            tname = f"Track {tidx + 1}"
        bname = classify_track(tname, group_vocals=group_vocals)
        if bname is None:
            ungrouped_vocals.append((tidx, tname, tr))
        else:
            if bname not in buckets:
                buckets[bname] = []
                if bname in active_bus_map:
                    bus_order.append(active_bus_map[bname])
            buckets[bname].append((tidx, tname, tr))

    t_counter = 0
    for el in all_children:
        if el.tag == "TRACK":
            _add_track(t_counter, el)
            t_counter += 1
        elif el.tag == "FOLDERTRACK":
            sub_tracks = [c for c in list(el) if c.tag == "TRACK"]
            if sub_tracks:
                for sub in sub_tracks:
                    _add_track(t_counter, sub)
                    t_counter += 1
            elif el.attrib.get("name") not in known_bus_names:
                other_nodes.append(el)
        else:
            other_nodes.append(el)

    # Optional group-aligned silence splitting for <AUDIOCLIP> + auto-tempo
    bpm_old, ts_num, ts_den = _get_waveform_tempo_sig(root)
    all_grouped = [(b.name, it) for b in bus_order for it in buckets[b.name]] + [("VOCAL", it) for it in ungrouped_vocals]
    all_wavs = []
    for _, (_, _, tr) in all_grouped:
        for c in tr:
            if c.tag == "AUDIOCLIP":
                wp = _resolve_wf_source(c.attrib.get("source", ""), in_path)
                if wp:
                    all_wavs.append(wp)
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".tracktionedit",
        all_wavs,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    if tempo_updated:
        ts_el = root.find("TEMPOSEQUENCE")
        if ts_el is None:
            ts_el = ET.SubElement(root, "TEMPOSEQUENCE")
        t_el = ts_el.find("TEMPO")
        if t_el is None:
            t_el = ET.SubElement(ts_el, "TEMPO", {"startBeat": "0.0"})
        t_el.set("bpm", f"{bpm:.3f}")

    silence_stats = {"tracks_split": 0, "total_segments": 0, "silence_removed_sec": 0.0, "tempo_updated": tempo_updated, "bpm_old": round(bpm_old, 2), "bpm": round(bpm, 2)}
    if silence_cfg and silence_cfg.enabled:
        sc_items = []
        clip_ctx: dict[int, tuple[ET.Element, ET.Element, float, float]] = {}
        for bname, (tidx, _, tr) in all_grouped:
            clips = [c for c in tr if c.tag == "AUDIOCLIP"]
            if len(clips) != 1:
                continue
            c0 = clips[0]
            wav_path = _resolve_wf_source(c0.attrib.get("source", ""), in_path)
            if not wav_path:
                continue
            st_s = float(c0.attrib.get("start", "0") or "0")
            off_s = float(c0.attrib.get("offset", "0") or "0")
            sc_items.append(
                {
                    "key": tidx,
                    "bus": bname,
                    "wav_path": wav_path,
                    "clip_start_sec": st_s,
                    "clip_offset_sec": off_s,
                    "clip_dur_sec": None,
                }
            )
            clip_ctx[tidx] = (tr, c0, st_s, off_s)

        split_res, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)
        for tidx, sinfo in split_res.items():
            tr, c0, base_st, base_off = clip_ctx[tidx]
            tr.remove(c0)
            for seg_s, seg_e, fi_s, fo_s in sinfo["segments"]:
                nc = copy.deepcopy(c0)
                nc.set("id", str(next_id))
                next_id += 1
                nc.set("start", f"{base_st + seg_s:.6f}")
                nc.set("length", f"{seg_e - seg_s:.6f}")
                nc.set("offset", f"{base_off + seg_s:.6f}")
                nc.set("fadeIn", f"{fi_s:.6f}")
                nc.set("fadeOut", f"{fo_s:.6f}")
                tr.append(nc)

    for el in all_children:
        root.remove(el)

    for el in other_nodes:
        root.append(el)

    groups_report: dict[str, list[str]] = {}
    for bdef in bus_order:
        items = buckets[bdef.name]
        if not items:
            continue
        col_str = _argb_hex(bdef.reaper_rgb)
        ft = ET.Element("FOLDERTRACK", {"id": str(next_id), "name": bdef.name, "colour": col_str})
        next_id += 1
        groups_report[bdef.name] = []
        for _, tname, tr in items:
            if color_children:
                tr.set("colour", col_str)
                for ac in tr.iter("AUDIOCLIP"):
                    ac.set("colour", col_str)
            ft.append(tr)
            groups_report[bdef.name].append(tname)
        root.append(ft)

    if ungrouped_vocals:
        groups_report["Top-Level (Master)"] = []
        for _, tname, tr in ungrouped_vocals:
            root.append(tr)
            groups_report["Top-Level (Master)"].append(tname)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and all_wavs:
        wav_items_wf = []
        for bname, (_, tname, tr) in all_grouped:
            for reg_entry in _extract_waveform_track_regions(tr, in_path):
                wav_items_wf.append({
                    "wav_path": reg_entry["wav_path"],
                    "bus": bname,
                    "name": tname,
                    "clip_spans": reg_entry["spans"],
                    "regions": reg_entry["regions"],
                })
        if wav_items_wf:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_wf, bpm, ts_num, ts_den)]

    if markers_list:
        next_id = _inject_waveform_markers(root, markers_list, next_id)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    ET.parse(out_path)

    note = "Đã gom vào <FOLDERTRACK> và tô màu colour đồng bộ."
    if silence_stats["tracks_split"] > 0:
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "Tracktion Waveform",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def apply_gain_staging_waveform(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    tree = ET.parse(in_path)
    root = tree.getroot()
    max_id = 1000
    for el in root.iter():
        if "id" in el.attrib:
            try:
                max_id = max(max_id, int(el.attrib["id"]))
            except ValueError:
                pass
    next_id = max_id + 1

    plan_by_wav = {
        os.path.normcase(os.path.abspath(tp["wav_path"])): tp
        for tp in track_plans
        if tp.get("wav_path")
    }
    plan_by_name = {tp["track_name"].strip().lower(): tp for tp in track_plans if tp.get("track_name")}

    tracks_processed = 0
    total_clips = 0
    for tr in root.iter("TRACK"):
        tname = (tr.attrib.get("name") or "").strip().lower()
        clips = [c for c in tr if c.tag == "AUDIOCLIP"]
        if not clips:
            continue
        c0 = clips[0]
        wp = _resolve_wf_source(c0.attrib.get("source", ""), in_path)
        tp = plan_by_wav.get(os.path.normcase(os.path.abspath(wp))) if wp else None
        if tp is None and tname:
            tp = plan_by_name.get(tname)
        if tp is None or not tp.get("segments"):
            continue
        for c in clips:
            tr.remove(c)
        for seg in tp["segments"]:
            nc = copy.deepcopy(c0)
            nc.set("id", str(next_id))
            next_id += 1
            nc.set("start", f"{float(seg['start_sec']):.6f}")
            nc.set("length", f"{float(seg['end_sec']) - float(seg['start_sec']):.6f}")
            nc.set("offset", f"{float(seg['offset_sec']):.6f}")
            nc.set("fadeIn", f"{float(seg['fade_in_s']):.6f}")
            nc.set("fadeOut", f"{float(seg['fade_out_s']):.6f}")
            nc.set("gain", f"{float(seg['gain_db']):.2f}")
            tr.append(nc)
        tracks_processed += 1
        total_clips += len(tp["segments"])

    markers_written = 0
    if update_markers and markers:
        next_id = _inject_waveform_markers(root, markers, next_id)
        markers_written = len(markers)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return {
        "daw": "Tracktion Waveform",
        "output_path": out_path,
        "tracks_processed": tracks_processed,
        "total_clips": total_clips,
        "markers_written": markers_written,
        "native_clip_gain_supported": True,
        "note": f"Đã Gain-Stage {tracks_processed} track ({total_clips} clip) Tracktion Waveform.",
    }
