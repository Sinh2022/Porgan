import copy
import gzip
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


def _get_track_name(track_el: ET.Element) -> str:
    name_el = track_el.find("Name")
    if name_el is not None:
        for tag in ("EffectiveName", "UserName", "MemorizedFirstClipName"):
            el = name_el.find(tag)
            if el is not None and el.attrib.get("Value"):
                return el.attrib["Value"]
    return track_el.attrib.get("Id", "Track")


def _set_track_name(track_el: ET.Element, name: str):
    name_el = track_el.find("Name")
    if name_el is None:
        name_el = ET.SubElement(track_el, "Name")
    for tag in ("EffectiveName", "UserName"):
        el = name_el.find(tag)
        if el is None:
            el = ET.SubElement(name_el, tag, {"Value": name})
        else:
            el.set("Value", name)


def _resolve_clip_wav_path(clip_el: ET.Element, project_path: str) -> tuple[str, Optional[str]]:
    stem = ""
    nm_el = clip_el.find("Name")
    if nm_el is not None and nm_el.attrib.get("Value"):
        stem = nm_el.attrib["Value"]
    fref = clip_el.find("SampleRef/FileRef")
    wav_path = None
    if fref is not None:
        if not stem:
            fn_el = fref.find("Name")
            if fn_el is not None and fn_el.attrib.get("Value"):
                stem = os.path.splitext(os.path.basename(fn_el.attrib["Value"]))[0]
        p_el = fref.find("Path")
        rp_el = fref.find("RelativePath")
        proj_dir = os.path.dirname(os.path.abspath(project_path))
        cands = []
        if p_el is not None and p_el.attrib.get("Value"):
            cands.append(p_el.attrib["Value"])
        if rp_el is not None and rp_el.attrib.get("Value"):
            cands.append(os.path.join(proj_dir, rp_el.attrib["Value"]))
        for c in cands:
            if c and os.path.isfile(c):
                wav_path = c
                if not stem:
                    stem = os.path.splitext(os.path.basename(c))[0]
                break
    return stem, wav_path


def _get_first_audioclip_info(track_el: ET.Element, project_path: str) -> tuple[str, Optional[str]]:
    events_el = track_el.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
    if events_el is None:
        return "", None
    clips = [c for c in events_el if c.tag == "AudioClip"]
    if not clips:
        return "", None
    return _resolve_clip_wav_path(clips[0], project_path)


def _extract_ableton_track_regions(
    live_set: ET.Element,
    project_path: str,
    bpm: float,
) -> list[dict]:
    """Extract all non-muted AudioClip timeline spans across all AudioTracks."""
    from engine.dsp.timeline import AudioRegion

    bps = max(0.1, float(bpm) / 60.0)
    out: list[dict] = []
    for tr in live_set.findall(".//Tracks/AudioTrack"):
        spk_el = tr.find("DeviceChain/Mixer/Speaker/Manual")
        if spk_el is not None and str(spk_el.attrib.get("Value", "true")).lower() == "false":
            continue
        tname = _get_track_name(tr)
        events_el = tr.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
        if events_el is None:
            continue
        clips = [c for c in events_el if c.tag == "AudioClip"]
        if not clips:
            continue
        by_wav: dict[str, dict] = {}
        for c in clips:
            dis_el = c.find("Disabled")
            if dis_el is not None and str(dis_el.attrib.get("Value", "false")).lower() == "true":
                continue
            stem, wp = _resolve_clip_wav_path(c, project_path)
            if not wp:
                continue
            cs_el = c.find("CurrentStart")
            ce_el = c.find("CurrentEnd")
            try:
                st_b = float(cs_el.attrib.get("Value") if cs_el is not None else c.attrib.get("Time", "0"))
                en_b = float(ce_el.attrib.get("Value")) if ce_el is not None else st_b
            except (TypeError, ValueError):
                continue
            if en_b <= st_b:
                continue
            loop_el = c.find("Loop")
            off_b = 0.0
            if loop_el is not None:
                sr_el = loop_el.find("StartRelative") or loop_el.find("LoopStart")
                if sr_el is not None:
                    try:
                        off_b = max(0.0, float(sr_el.attrib.get("Value", "0")))
                    except ValueError:
                        off_b = 0.0
            gain_lin = 1.0
            sv_el = c.find("SampleVolume")
            if sv_el is not None:
                try:
                    gain_lin = max(0.0, float(sv_el.attrib.get("Value", "1")))
                except ValueError:
                    gain_lin = 1.0
            st_s = max(0.0, st_b / bps)
            en_s = max(st_s, en_b / bps)
            off_s = max(0.0, off_b / bps)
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
                )
            )
        out.extend(by_wav.values())
    return out


def extract_ableton_track_clips(in_path: str, bpm_override: Optional[float] = None) -> list[dict]:
    with gzip.open(in_path, "rb") as f:
        root = ET.fromstring(f.read())
    live_set = root.find("LiveSet")
    if live_set is None:
        return []
    bpm = float(bpm_override) if (bpm_override and bpm_override > 0) else _get_ableton_bpm(live_set)
    return _extract_ableton_track_regions(live_set, in_path, bpm)


def _set_track_color(track_el: ET.Element, color_val: int):
    for tag in ("Color", "ColorIndex"):
        color_el = track_el.find(tag)
        if color_el is not None:
            color_el.set("Value", str(color_val))
    if track_el.find("Color") is None:
        ET.SubElement(track_el, "Color", {"Value": str(color_val)})
    # Sync AudioClip & MidiClip colors inside track
    for clip in track_el.iter("AudioClip"):
        for tag in ("Color", "ColorIndex"):
            cel = clip.find(tag)
            if cel is not None:
                cel.set("Value", str(color_val))
        if clip.find("Color") is None:
            ET.SubElement(clip, "Color", {"Value": str(color_val)})
    for clip in track_el.iter("MidiClip"):
        for tag in ("Color", "ColorIndex"):
            cel = clip.find(tag)
            if cel is not None:
                cel.set("Value", str(color_val))


def _set_track_group_id(track_el: ET.Element, group_id: int):
    tg_el = track_el.find("TrackGroupId")
    if tg_el is None:
        tg_el = ET.SubElement(track_el, "TrackGroupId")
    tg_el.set("Value", str(group_id))


def _set_audio_output_routing(track_el: ET.Element, target_val: str, upper_display: str = ""):
    dc = track_el.find("DeviceChain")
    if dc is None:
        return
    aor = dc.find("AudioOutputRouting")
    if aor is None:
        aor = ET.SubElement(dc, "AudioOutputRouting")
    tgt = aor.find("Target")
    if tgt is None:
        tgt = ET.SubElement(aor, "Target")
    tgt.set("Value", target_val)
    if upper_display:
        uds = aor.find("UpperDisplayString")
        if uds is None:
            uds = ET.SubElement(aor, "UpperDisplayString")
        uds.set("Value", upper_display)
        lds = aor.find("LowerDisplayString")
        if lds is None:
            lds = ET.SubElement(aor, "LowerDisplayString")
        lds.set("Value", "")


def _make_group_track(group_id: int, name: str, color_val: int, next_lom_id: int) -> ET.Element:
    gt = ET.Element("GroupTrack", {"Id": str(group_id)})
    ET.SubElement(gt, "LomId", {"Value": "0"})
    ET.SubElement(gt, "LomIdView", {"Value": "0"})
    ET.SubElement(gt, "IsContentSelectedInDocument", {"Value": "false"})
    ET.SubElement(gt, "PreferredContentViewMode", {"Value": "0"})
    nm = ET.SubElement(gt, "Name")
    ET.SubElement(nm, "EffectiveName", {"Value": name})
    ET.SubElement(nm, "UserName", {"Value": name})
    ET.SubElement(nm, "Annotation", {"Value": ""})
    ET.SubElement(nm, "MemorizedFirstClipName", {"Value": ""})
    ET.SubElement(gt, "Color", {"Value": str(color_val)})
    ET.SubElement(gt, "AutomationEnvelopes").append(ET.Element("Envelopes"))
    ET.SubElement(gt, "TrackGroupId", {"Value": "-1"})
    ET.SubElement(gt, "TrackUnfolded", {"Value": "true"})
    ET.SubElement(gt, "DevicesListWrapper", {"LomId": "0"})
    ET.SubElement(gt, "ClipSlotsListWrapper", {"LomId": "0"})
    ET.SubElement(gt, "ViewData", {"Value": "{}"})
    ET.SubElement(gt, "TakeLanes")
    ET.SubElement(gt, "LinkedTrackGroupId", {"Value": "-1"})
    dc = ET.SubElement(gt, "DeviceChain")
    air = ET.SubElement(dc, "AudioInputRouting")
    ET.SubElement(air, "Target", {"Value": "AudioIn/External/S0"})
    ET.SubElement(air, "UpperDisplayString", {"Value": "Ext. In"})
    ET.SubElement(air, "LowerDisplayString", {"Value": "1/2"})
    aor = ET.SubElement(dc, "AudioOutputRouting")
    ET.SubElement(aor, "Target", {"Value": "AudioOut/Master"})
    ET.SubElement(aor, "UpperDisplayString", {"Value": "Master"})
    ET.SubElement(aor, "LowerDisplayString", {"Value": ""})
    mixer = ET.SubElement(dc, "Mixer")
    ET.SubElement(mixer, "LomId", {"Value": "0"})
    ET.SubElement(mixer, "LomIdView", {"Value": "0"})
    ET.SubElement(mixer, "IsExpanded", {"Value": "true"})
    spk = ET.SubElement(mixer, "Speaker")
    ET.SubElement(spk, "LomId", {"Value": "0"})
    ET.SubElement(spk, "Manual", {"Value": "true"})
    ET.SubElement(mixer, "SoloSink", {"Value": "false"})
    ET.SubElement(mixer, "Sends")
    vol = ET.SubElement(mixer, "Volume")
    ET.SubElement(vol, "LomId", {"Value": "0"})
    ET.SubElement(vol, "Manual", {"Value": "1"})
    pan = ET.SubElement(mixer, "Pan")
    ET.SubElement(pan, "LomId", {"Value": "0"})
    ET.SubElement(pan, "Manual", {"Value": "0"})
    ET.SubElement(dc, "MainSequencer")
    ET.SubElement(dc, "DeviceChain")
    return gt


def _get_ableton_bpm(live_set: ET.Element) -> float:
    for tag in ("MasterTrack", "MainTrack"):
        mt = live_set.find(tag)
        if mt is not None:
            t_el = mt.find(".//Tempo/Manual")
            if t_el is not None:
                try:
                    val = float(t_el.attrib.get("Value", "120"))
                    if val > 0:
                        return val
                except ValueError:
                    pass
    return 120.0


def _get_ableton_time_sig(live_set: ET.Element) -> tuple[int, int]:
    for tag in ("MasterTrack", "MainTrack"):
        mt = live_set.find(tag)
        if mt is not None:
            sig = mt.find(".//RemoteableTimeSignature")
            if sig is not None:
                n_el = sig.find("Numerator")
                d_el = sig.find("Denominator")
                try:
                    n = int(n_el.attrib.get("Value", "4")) if n_el is not None else 4
                    d = int(d_el.attrib.get("Value", "4")) if d_el is not None else 4
                    if 1 <= n <= 32 and d in (1, 2, 4, 8, 16, 32):
                        return n, d
                except ValueError:
                    pass
    return 4, 4


def _set_sub_val(parent: ET.Element, tag: str, val: str):
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.set("Value", val)


def _inject_ableton_markers(live_set: ET.Element, markers: list[dict], bpm: float, next_id: int) -> int:
    locs_outer = live_set.find("Locators")
    if locs_outer is None:
        locs_outer = ET.SubElement(live_set, "Locators")
    locs_inner = locs_outer.find("Locators")
    if locs_inner is None:
        locs_inner = ET.SubElement(locs_outer, "Locators")
    for ch in list(locs_inner):
        locs_inner.remove(ch)

    bps = float(bpm) / 60.0
    for idx, m in enumerate(markers):
        loc = ET.SubElement(locs_inner, "Locator", {"Id": str(next_id + idx)})
        beats = max(0.0, float(m.get("start_sec", 0.0)) * bps)
        ET.SubElement(loc, "LomId", {"Value": "0"})
        ET.SubElement(loc, "Time", {"Value": f"{beats:.6f}"})
        ET.SubElement(loc, "Name", {"Value": str(m.get("label") or f"M{idx + 1}")})
        ET.SubElement(loc, "Annotation", {"Value": ""})
        ET.SubElement(loc, "IsSongStart", {"Value": "true" if idx == 0 and beats == 0.0 else "false"})
    return next_id + len(markers)


def organize_ableton(
    in_path: str,
    out_path: str,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
) -> dict:
    with gzip.open(in_path, "rb") as f:
        xml_bytes = f.read()

    root = ET.fromstring(xml_bytes)
    live_set = root.find("LiveSet")
    if live_set is None:
        raise ValueError("File .als không hợp lệ: thiếu <LiveSet>.")
    tracks_el = live_set.find("Tracks")
    if tracks_el is None:
        raise ValueError("File .als không hợp lệ: thiếu <Tracks>.")

    all_children = list(tracks_el)
    max_id = 0
    for el in live_set.iter():
        tid = el.attrib.get("Id")
        if tid and tid.isdigit():
            max_id = max(max_id, int(tid))

    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    known_bus_names = get_all_known_bus_names()
    buckets: dict[str, list[tuple[int, str, ET.Element, Optional[str]]]] = {b.name: [] for b in bus_order}
    ungrouped_vocals: list[tuple[int, str, ET.Element, Optional[str]]] = []
    other_tracks: list[ET.Element] = []

    for tidx, tr in enumerate(all_children):
        if tr.tag in ("AudioTrack", "MidiTrack"):
            tname = _get_track_name(tr)
            stem, wav_path = _get_first_audioclip_info(tr, in_path)
            if is_generic_track_name(tname) and stem:
                tname = stem
                _set_track_name(tr, tname)
            bname = classify_track(tname, group_vocals=group_vocals)
            item = (tidx, tname, tr, wav_path)
            if bname is None:
                ungrouped_vocals.append(item)
            else:
                if bname not in buckets:
                    buckets[bname] = []
                    if bname in active_bus_map:
                        bus_order.append(active_bus_map[bname])
                buckets[bname].append(item)
        elif tr.tag == "GroupTrack":
            gname = _get_track_name(tr)
            if gname not in known_bus_names:
                other_tracks.append(tr)
        else:
            other_tracks.append(tr)

    # Optional group-aligned silence splitting for single-AudioClip tracks
    next_id = max_id + 1
    bpm_old = _get_ableton_bpm(live_set)
    ts_num, ts_den = _get_ableton_time_sig(live_set)
    all_wavs = [wp for b in bus_order for _, _, _, wp in buckets[b.name] if wp] + [wp for _, _, _, wp in ungrouped_vocals if wp]
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".als",
        all_wavs,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    if tempo_updated:
        for tag in ("MasterTrack", "MainTrack"):
            mt = live_set.find(tag)
            if mt is not None:
                t_el = mt.find(".//Tempo/Manual")
                if t_el is not None:
                    t_el.set("Value", f"{bpm:.2f}")
                    break
    bps_old = bpm_old / 60.0
    bps = bpm / 60.0
    silence_stats = {"tracks_split": 0, "total_segments": 0, "silence_removed_sec": 0.0, "tempo_updated": tempo_updated, "bpm_old": round(bpm_old, 2), "bpm": round(bpm, 2)}
    if silence_cfg and silence_cfg.enabled:
        sc_items = []
        track_by_key: dict[int, tuple[ET.Element, ET.Element, ET.Element]] = {}
        all_grouped = [(b.name, it) for b in bus_order for it in buckets[b.name]] + [("VOCAL", it) for it in ungrouped_vocals]
        for bname, (tidx, _, tr, wav_path) in all_grouped:
            if not wav_path:
                continue
            ev_el = tr.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
            if ev_el is None:
                continue
            clips = [c for c in ev_el if c.tag == "AudioClip"]
            if len(clips) != 1:
                continue
            c0 = clips[0]
            try:
                c_start_beats = float(c0.attrib.get("Time") or (c0.find("CurrentStart").attrib.get("Value") if c0.find("CurrentStart") is not None else "0"))
            except ValueError:
                c_start_beats = 0.0
            sc_items.append(
                {
                    "key": tidx,
                    "bus": bname,
                    "wav_path": wav_path,
                    "clip_start_sec": c_start_beats / bps_old,
                    "clip_offset_sec": 0.0,
                    "clip_dur_sec": None,
                }
            )
            track_by_key[tidx] = (tr, ev_el, c0)

        split_res, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)
        for tidx, sinfo in split_res.items():
            _tr, ev_el, c0 = track_by_key[tidx]
            try:
                base_beats_old = float(c0.attrib.get("Time") or (c0.find("CurrentStart").attrib.get("Value") if c0.find("CurrentStart") is not None else "0"))
            except ValueError:
                base_beats_old = 0.0
            base_sec = base_beats_old / bps_old
            ev_el.remove(c0)
            for seg_s, seg_e, fi_s, fo_s in sinfo["segments"]:
                nc = copy.deepcopy(c0)
                nc.set("Id", str(next_id))
                next_id += 1
                st_b = (base_sec + seg_s) * bps
                en_b = (base_sec + seg_e) * bps
                off_b = seg_s * bps
                nc.set("Time", f"{st_b:.6f}")
                _set_sub_val(nc, "CurrentStart", f"{st_b:.6f}")
                _set_sub_val(nc, "CurrentEnd", f"{en_b:.6f}")
                loop_el = nc.find("Loop")
                if loop_el is None:
                    loop_el = ET.SubElement(nc, "Loop")
                _set_sub_val(loop_el, "LoopStart", f"{off_b:.6f}")
                _set_sub_val(loop_el, "LoopEnd", f"{off_b + (en_b - st_b):.6f}")
                _set_sub_val(loop_el, "StartRelative", f"{off_b:.6f}")
                _set_sub_val(nc, "Fade", "true")
                _set_sub_val(nc, "FadeInLength", f"{fi_s * bps:.6f}")
                _set_sub_val(nc, "FadeOutLength", f"{fo_s * bps:.6f}")
                ev_el.append(nc)

    # Clear and rebuild <Tracks>
    for ch in all_children:
        tracks_el.remove(ch)

    groups_report: dict[str, list[str]] = {}
    for bdef in bus_order:
        items = buckets[bdef.name]
        if not items:
            continue
        gid = next_id
        next_id += 1
        gt_el = _make_group_track(gid, bdef.name, bdef.ableton_color, next_id)
        tracks_el.append(gt_el)
        groups_report[bdef.name] = []
        for _, tname, tr, _ in items:
            _set_track_group_id(tr, gid)
            _set_audio_output_routing(tr, "AudioOut/GroupTrack", "Group")
            if color_children:
                _set_track_color(tr, bdef.ableton_color)
            tracks_el.append(tr)
            groups_report[bdef.name].append(tname)

    if ungrouped_vocals:
        groups_report["Top-Level (Master)"] = []
        for _, tname, tr, _ in ungrouped_vocals:
            _set_track_group_id(tr, -1)
            _set_audio_output_routing(tr, "AudioOut/Master", "Master")
            tracks_el.append(tr)
            groups_report["Top-Level (Master)"].append(tname)

    for tr in other_tracks:
        tracks_el.append(tr)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and all_wavs:
        reg_by_wav = {
            os.path.normcase(os.path.abspath(r["wav_path"])): r
            for r in _extract_ableton_track_regions(live_set, in_path, bpm)
            if r.get("wav_path")
        }
        wav_items_als = []
        for b in bus_order:
            for _, nm, _, wp in buckets[b.name]:
                if wp:
                    r_entry = reg_by_wav.get(os.path.normcase(os.path.abspath(wp)))
                    item_als = {"wav_path": wp, "bus": b.name, "name": nm}
                    if r_entry:
                        item_als["clip_spans"] = r_entry["spans"]
                        item_als["regions"] = r_entry["regions"]
                    wav_items_als.append(item_als)
        for _, nm, _, wp in ungrouped_vocals:
            if wp:
                r_entry = reg_by_wav.get(os.path.normcase(os.path.abspath(wp)))
                item_als = {"wav_path": wp, "bus": "VOCAL BUS", "name": nm}
                if r_entry:
                    item_als["clip_spans"] = r_entry["spans"]
                    item_als["regions"] = r_entry["regions"]
                wav_items_als.append(item_als)
        if wav_items_als:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_als, bpm, ts_num, ts_den)]

    if markers_list:
        next_id = _inject_ableton_markers(live_set, markers_list, bpm, next_id)

    np_el = live_set.find("NextPointeeId")
    if np_el is not None:
        cur_np = int(np_el.attrib.get("Value", "0"))
        if cur_np <= next_id + 10:
            np_el.set("Value", str(next_id + 100))

    out_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with gzip.open(out_path, "wb") as f:
        f.write(out_xml)

    note = "Đã tạo Group Track, route vào GroupTrack và tô màu track con."
    if silence_stats["tracks_split"] > 0:
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "Ableton Live",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def apply_gain_staging_ableton(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    with gzip.open(in_path, "rb") as f:
        root = ET.fromstring(f.read())
    live_set = root.find("LiveSet")
    if live_set is None:
        raise ValueError("File .als không hợp lệ: thiếu <LiveSet>.")
    bpm = _get_ableton_bpm(live_set)
    bps = bpm / 60.0

    max_id = 100
    for el in root.iter():
        if "Id" in el.attrib:
            try:
                max_id = max(max_id, int(el.attrib["Id"]))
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
    for tr in live_set.findall("Tracks/AudioTrack"):
        tname = _get_track_name(tr)
        stem, wp = _get_first_audioclip_info(tr, in_path)
        tp = plan_by_wav.get(os.path.normcase(os.path.abspath(wp))) if wp else None
        if tp is None and tname:
            tp = plan_by_name.get(tname.strip().lower())
        if tp is None and stem:
            tp = plan_by_name.get(stem.strip().lower())
        if tp is None or not tp.get("segments"):
            continue
        ev_el = tr.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
        if ev_el is None:
            continue
        clips = [c for c in ev_el if c.tag == "AudioClip"]
        if not clips:
            continue
        c0 = clips[0]
        for c in clips:
            ev_el.remove(c)
        for seg in tp["segments"]:
            nc = copy.deepcopy(c0)
            nc.set("Id", str(next_id))
            next_id += 1
            st_b = float(seg["start_sec"]) * bps
            en_b = float(seg["end_sec"]) * bps
            off_b = float(seg["offset_sec"]) * bps
            nc.set("Time", f"{st_b:.6f}")
            _set_sub_val(nc, "CurrentStart", f"{st_b:.6f}")
            _set_sub_val(nc, "CurrentEnd", f"{en_b:.6f}")
            loop_el = nc.find("Loop")
            if loop_el is None:
                loop_el = ET.SubElement(nc, "Loop")
            _set_sub_val(loop_el, "LoopStart", f"{off_b:.6f}")
            _set_sub_val(loop_el, "LoopEnd", f"{off_b + (en_b - st_b):.6f}")
            _set_sub_val(loop_el, "StartRelative", f"{off_b:.6f}")
            _set_sub_val(nc, "Fade", "true")
            _set_sub_val(nc, "FadeInLength", f"{float(seg['fade_in_s']) * bps:.6f}")
            _set_sub_val(nc, "FadeOutLength", f"{float(seg['fade_out_s']) * bps:.6f}")
            lin_g = 10.0 ** (float(seg["gain_db"]) / 20.0)
            _set_sub_val(nc, "SampleVolume", f"{lin_g:.6f}")
            ev_el.append(nc)
        tracks_processed += 1
        total_clips += len(tp["segments"])

    markers_written = 0
    if update_markers and markers:
        next_id = _inject_ableton_markers(live_set, markers, bpm, next_id)
        markers_written = len(markers)

    np_el = live_set.find("NextPointeeId")
    if np_el is not None:
        cur_np = int(np_el.attrib.get("Value", "0"))
        if cur_np <= next_id + 10:
            np_el.set("Value", str(next_id + 100))

    out_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with gzip.open(out_path, "wb") as f:
        f.write(out_xml)

    return {
        "daw": "Ableton Live",
        "output_path": out_path,
        "tracks_processed": tracks_processed,
        "total_clips": total_clips,
        "markers_written": markers_written,
        "native_clip_gain_supported": True,
        "note": f"Đã Gain-Stage {tracks_processed} track ({total_clips} clip) Ableton Live (SampleVolume).",
    }
