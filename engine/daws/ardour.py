import copy
import glob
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


def _packed_rgba(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    val = (r << 24) | (g << 16) | (b << 8) | 0xFF
    return str(val)


def _get_ardour_tempo_sig(root: ET.Element) -> tuple[float, int, int]:
    bpm = 120.0
    ts_num, ts_den = 4, 4
    tm = root.find("TempoMap")
    if tm is not None:
        t_el = tm.find(".//Tempo")
        if t_el is not None:
            try:
                v = float(t_el.attrib.get("beats-per-minute") or t_el.attrib.get("npm") or "120")
                if 20.0 <= v <= 300.0:
                    bpm = v
            except ValueError:
                pass
        m_el = tm.find(".//Meter")
        if m_el is not None:
            try:
                n = int(float(m_el.attrib.get("divisions-per-bar", "4")))
                d = int(float(m_el.attrib.get("note-type", "4")))
                if 1 <= n <= 32 and d in (1, 2, 4, 8, 16, 32):
                    ts_num, ts_den = n, d
            except ValueError:
                pass
    return bpm, ts_num, ts_den


def _resolve_ardour_source(src_name: str, project_path: str) -> Optional[str]:
    if not src_name:
        return None
    if os.path.isfile(src_name):
        return src_name
    proj_dir = os.path.dirname(os.path.abspath(project_path))
    bname = os.path.basename(src_name)
    for cand in [os.path.join(proj_dir, src_name), os.path.join(proj_dir, bname)]:
        if os.path.isfile(cand):
            return cand
    for hit in glob.glob(os.path.join(proj_dir, "interchange", "*", "audiofiles", bname)):
        if os.path.isfile(hit):
            return hit
    return None


def _extract_ardour_playlist_regions(
    pl_el: ET.Element,
    sources_map: dict[str, str],
    project_path: str,
    sr: int,
    track_name: str,
) -> list[dict]:
    from engine.dsp.timeline import AudioRegion

    by_wav: dict[str, dict] = {}
    fsr = float(max(1, sr))
    for c in pl_el:
        if c.tag != "Region" or str(c.attrib.get("muted", "0")) == "1":
            continue
        sid = c.attrib.get("source-0") or c.attrib.get("master-source-0") or ""
        wp = _resolve_ardour_source(sources_map.get(sid, ""), project_path)
        if not wp:
            continue
        try:
            pos_s = max(0.0, float(c.attrib.get("position", "0") or "0") / fsr)
            len_s = float(c.attrib.get("length", "0") or "0") / fsr
            off_s = max(0.0, float(c.attrib.get("start", "0") or "0") / fsr)
            gain_lin = max(0.0, float(c.attrib.get("scale-amplitude", "1") or "1"))
        except ValueError:
            continue
        if len_s <= 0.01:
            continue
        norm_w = os.path.normcase(os.path.abspath(wp))
        entry = by_wav.setdefault(norm_w, {
            "track_name": track_name or c.attrib.get("name", ""),
            "wav_path": wp,
            "spans": [],
            "regions": [],
        })
        entry["spans"].append((pos_s, pos_s + len_s, off_s))
        entry["regions"].append(
            AudioRegion(
                wav_path=wp,
                start_sec=pos_s,
                end_sec=pos_s + len_s,
                source_offset_sec=off_s,
                gain_linear=gain_lin,
            )
        )
    return list(by_wav.values())


def extract_ardour_track_clips(in_path: str) -> list[dict]:
    tree = ET.parse(in_path)
    root = tree.getroot()
    sr = int(float(root.attrib.get("sample-rate", "48000") or "48000"))
    sources_map = {
        s.attrib.get("id", ""): s.attrib.get("name", "")
        for s in root.findall("./Sources/Source")
    }
    pl_by_id = {pl.attrib.get("id", ""): pl for pl in root.findall("./Playlists/Playlist") if pl.attrib.get("id")}
    pl_by_name = {pl.attrib.get("name", ""): pl for pl in root.findall("./Playlists/Playlist") if pl.attrib.get("name")}
    out: list[dict] = []
    for r_el in root.findall(".//Routes/Route"):
        rname = r_el.attrib.get("name", "")
        pid = r_el.attrib.get("playlist-id") or ""
        pl_el = pl_by_id.get(pid) or pl_by_name.get(rname)
        if pl_el is not None:
            out.extend(_extract_ardour_playlist_regions(pl_el, sources_map, in_path, sr, rname))
    return out


def _inject_ardour_markers(root: ET.Element, markers: list[dict], sr: int, next_id: int) -> int:
    locs_el = root.find("Locations")
    if locs_el is None:
        locs_el = ET.SubElement(root, "Locations")
    else:
        for ch in [c for c in list(locs_el) if "IsMark" in c.attrib.get("flags", "")]:
            locs_el.remove(ch)
    for idx, m in enumerate(markers):
        pos_samp = max(0, int(round(float(m.get("start_sec", 0.0)) * sr)))
        ET.SubElement(
            locs_el,
            "Location",
            {
                "id": str(next_id),
                "name": str(m.get("label") or f"M{idx + 1}"),
                "start": str(pos_samp),
                "end": str(pos_samp),
                "flags": "IsMark",
                "locked": "0",
            },
        )
        next_id += 1
    return next_id


def organize_ardour(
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
    if root.tag != "Session":
        raise ValueError("File .ardour không hợp lệ: thiếu root <Session>.")

    routes_el = root.find("Routes")
    if routes_el is None:
        raise ValueError("File .ardour không hợp lệ: thiếu <Routes>.")

    route_groups_el = root.find("RouteGroups")
    if route_groups_el is None:
        route_groups_el = ET.SubElement(root, "RouteGroups")

    sr = int(float(root.attrib.get("sample-rate", "48000") or "48000"))
    max_id = 1000
    for el in root.iter():
        eid = el.attrib.get("id")
        if eid and eid.isdigit():
            max_id = max(max_id, int(eid))
    next_id = max_id + 1

    # Map Source id -> filename, and Playlist id -> Playlist element
    sources_map: dict[str, str] = {}
    sources_el = root.find("Sources")
    if sources_el is not None:
        for s_el in sources_el:
            if s_el.tag == "Source" and s_el.attrib.get("id"):
                sources_map[s_el.attrib["id"]] = s_el.attrib.get("name", "")

    playlists_by_id: dict[str, ET.Element] = {}
    playlists_by_name: dict[str, ET.Element] = {}
    pl_root = root.find("Playlists")
    if pl_root is not None:
        for pl_el in pl_root:
            if pl_el.tag == "Playlist":
                if pl_el.attrib.get("id"):
                    playlists_by_id[pl_el.attrib["id"]] = pl_el
                if pl_el.attrib.get("name"):
                    playlists_by_name[pl_el.attrib["name"]] = pl_el

    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    known_bus_names = get_all_known_bus_names()
    buckets: dict[str, list[tuple[int, str, ET.Element]]] = {b.name: [] for b in bus_order}
    ungrouped_vocals: list[tuple[int, str, ET.Element]] = []
    system_routes: list[ET.Element] = []

    def _find_route_playlist(r_el: ET.Element) -> Optional[ET.Element]:
        pid = r_el.attrib.get("playlist-id") or ""
        if pid in playlists_by_id:
            return playlists_by_id[pid]
        rname = r_el.attrib.get("name", "")
        if rname in playlists_by_name:
            return playlists_by_name[rname]
        return None

    for ridx, r_el in enumerate(list(routes_el)):
        if r_el.tag != "Route":
            continue
        pi = r_el.find("PresentationInfo")
        flags = pi.attrib.get("flags", "") if pi is not None else ""
        rname = r_el.attrib.get("name", "")
        if "MasterOut" in flags or "MonitorOut" in flags or "Bus" in flags or rname in known_bus_names:
            system_routes.append(r_el)
            continue
        if is_generic_track_name(rname):
            pl_el = _find_route_playlist(r_el)
            if pl_el is not None:
                regs = [c for c in pl_el if c.tag == "Region"]
                if regs:
                    stem = regs[0].attrib.get("name") or os.path.splitext(os.path.basename(sources_map.get(regs[0].attrib.get("source-0", ""), "")))[0]
                    if stem:
                        rname = stem
                        r_el.set("name", rname)
        if not rname:
            rname = f"Route {ridx + 1}"
        bname = classify_track(rname, group_vocals=group_vocals)
        if bname is None:
            ungrouped_vocals.append((ridx, rname, r_el))
        else:
            if bname not in buckets:
                buckets[bname] = []
                if bname in active_bus_map:
                    bus_order.append(active_bus_map[bname])
            buckets[bname].append((ridx, rname, r_el))

    # Optional group-aligned silence splitting for <Region> inside <Playlist> + auto-tempo
    bpm_old, ts_num, ts_den = _get_ardour_tempo_sig(root)
    all_grouped = [(b.name, it) for b in bus_order for it in buckets[b.name]] + [("VOCAL", it) for it in ungrouped_vocals]
    all_wavs = []
    for _, (_, _, r_el) in all_grouped:
        pl_el = _find_route_playlist(r_el)
        if pl_el is not None:
            for c in pl_el:
                if c.tag == "Region":
                    sid = c.attrib.get("source-0") or c.attrib.get("master-source-0") or ""
                    wp = _resolve_ardour_source(sources_map.get(sid, ""), in_path)
                    if wp:
                        all_wavs.append(wp)
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".ardour",
        all_wavs,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    if tempo_updated:
        tm_el = root.find("TempoMap")
        if tm_el is None:
            tm_el = ET.SubElement(root, "TempoMap")
        t_el = tm_el.find(".//Tempo")
        if t_el is None:
            t_el = ET.SubElement(tm_el, "Tempo", {"note-type": "4"})
        t_el.set("beats-per-minute", f"{bpm:.3f}")

    silence_stats = {"tracks_split": 0, "total_segments": 0, "silence_removed_sec": 0.0, "tempo_updated": tempo_updated, "bpm_old": round(bpm_old, 2), "bpm": round(bpm, 2)}
    if silence_cfg and silence_cfg.enabled:
        sc_items = []
        reg_ctx: dict[int, tuple[ET.Element, ET.Element, float, float]] = {}
        for bname, (ridx, _, r_el) in all_grouped:
            pl_el = _find_route_playlist(r_el)
            if pl_el is None:
                continue
            regs = [c for c in pl_el if c.tag == "Region"]
            if len(regs) != 1:
                continue
            reg0 = regs[0]
            src_id = reg0.attrib.get("source-0") or reg0.attrib.get("master-source-0") or ""
            wav_path = _resolve_ardour_source(sources_map.get(src_id, ""), in_path)
            if not wav_path:
                continue
            pos_s = float(reg0.attrib.get("position", "0") or "0") / float(sr)
            off_s = float(reg0.attrib.get("start", "0") or "0") / float(sr)
            sc_items.append(
                {
                    "key": ridx,
                    "bus": bname,
                    "wav_path": wav_path,
                    "clip_start_sec": pos_s,
                    "clip_offset_sec": off_s,
                    "clip_dur_sec": None,
                }
            )
            reg_ctx[ridx] = (pl_el, reg0, pos_s, off_s)

        split_res, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)
        for ridx, sinfo in split_res.items():
            pl_el, reg0, base_pos_s, base_off_s = reg_ctx[ridx]
            pl_el.remove(reg0)
            for seg_s, seg_e, fi_s, fo_s in sinfo["segments"]:
                nr = copy.deepcopy(reg0)
                nr.set("id", str(next_id))
                next_id += 1
                nr.set("position", str(int(round((base_pos_s + seg_s) * sr))))
                nr.set("start", str(int(round((base_off_s + seg_s) * sr))))
                nr.set("length", str(max(1, int(round((seg_e - seg_s) * sr)))))
                nr.set("fade-in-active", "1")
                nr.set("fade-out-active", "1")
                nr.set("fade-in-length", str(max(1, int(round(fi_s * sr)))))
                nr.set("fade-out-length", str(max(1, int(round(fo_s * sr)))))
                pl_el.append(nr)

    # Remove old BUS RouteGroups with same names
    bus_names_set = {b.name for b in bus_order}
    for rg in list(route_groups_el):
        if rg.attrib.get("name") in bus_names_set:
            route_groups_el.remove(rg)

    groups_report: dict[str, list[str]] = {}
    ordered_routes: list[ET.Element] = []
    order_idx = 0

    for sr_el in system_routes:
        pi = sr_el.find("PresentationInfo")
        if pi is not None:
            pi.set("order", str(order_idx))
            order_idx += 1
        ordered_routes.append(sr_el)

    for bdef in bus_order:
        items = buckets[bdef.name]
        if not items:
            continue
        rgba_str = _packed_rgba(bdef.reaper_rgb)
        route_ids = []
        groups_report[bdef.name] = []
        for _, rname, r_el in items:
            rid = r_el.attrib.get("id", "")
            if rid:
                route_ids.append(rid)
            pi = r_el.find("PresentationInfo")
            if pi is None:
                pi = ET.SubElement(r_el, "PresentationInfo")
            pi.set("order", str(order_idx))
            order_idx += 1
            if color_children:
                pi.set("color", rgba_str)
            ordered_routes.append(r_el)
            groups_report[bdef.name].append(rname)

        ET.SubElement(
            route_groups_el,
            "RouteGroup",
            {
                "name": bdef.name,
                "color": rgba_str,
                "active": "1",
                "group-gain": "1",
                "group-mute": "1",
                "group-solo": "1",
                "group-color": "1",
                "group-select": "1",
                "routes": " ".join(route_ids),
            },
        )

    if ungrouped_vocals:
        groups_report["Top-Level (Master)"] = []
        for _, rname, r_el in ungrouped_vocals:
            pi = r_el.find("PresentationInfo")
            if pi is not None:
                pi.set("order", str(order_idx))
                order_idx += 1
            ordered_routes.append(r_el)
            groups_report["Top-Level (Master)"].append(rname)

    # Reorder <Route> elements inside <Routes> to match PresentationInfo/@order
    for old_r in list(routes_el):
        routes_el.remove(old_r)
    for r_el in ordered_routes:
        routes_el.append(r_el)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and all_wavs:
        wav_items_ard = []
        for bname, (_, rname, r_el) in all_grouped:
            pl_el = _find_route_playlist(r_el)
            if pl_el is not None:
                for reg_entry in _extract_ardour_playlist_regions(pl_el, sources_map, in_path, sr, rname):
                    wav_items_ard.append({
                        "wav_path": reg_entry["wav_path"],
                        "bus": bname,
                        "name": rname,
                        "clip_spans": reg_entry["spans"],
                        "regions": reg_entry["regions"],
                    })
        if wav_items_ard:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_ard, bpm, ts_num, ts_den)]

    if markers_list:
        next_id = _inject_ardour_markers(root, markers_list, sr, next_id)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    ET.parse(out_path)

    note = "Đã tạo <RouteGroup>, sắp xếp thứ tự và tô màu <PresentationInfo>."
    if silence_stats["tracks_split"] > 0:
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "Ardour / Harrison Mixbus",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def apply_gain_staging_ardour(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    tree = ET.parse(in_path)
    root = tree.getroot()
    sr = int(float(root.attrib.get("sample-rate", "48000")))
    max_id = 5000
    for el in root.iter():
        if "id" in el.attrib:
            try:
                max_id = max(max_id, int(el.attrib["id"]))
            except ValueError:
                pass
    next_id = max_id + 1

    sources_map = {
        s.attrib.get("id", ""): s.attrib.get("name", "")
        for s in root.findall("./Sources/Source")
    }
    plan_by_wav = {
        os.path.normcase(os.path.abspath(tp["wav_path"])): tp
        for tp in track_plans
        if tp.get("wav_path")
    }
    plan_by_name = {tp["track_name"].strip().lower(): tp for tp in track_plans if tp.get("track_name")}

    tracks_processed = 0
    total_clips = 0
    for pl_el in root.findall("./Playlists/Playlist"):
        pl_name = (pl_el.attrib.get("name") or "").strip().lower()
        regs = [c for c in pl_el if c.tag == "Region"]
        if not regs:
            continue
        reg0 = regs[0]
        src_id = reg0.attrib.get("source-0") or reg0.attrib.get("master-source-0") or ""
        wp = _resolve_ardour_source(sources_map.get(src_id, ""), in_path)
        tp = plan_by_wav.get(os.path.normcase(os.path.abspath(wp))) if wp else None
        if tp is None and pl_name:
            tp = plan_by_name.get(pl_name)
        if tp is None or not tp.get("segments"):
            continue
        for r in regs:
            pl_el.remove(r)
        for seg in tp["segments"]:
            nr = copy.deepcopy(reg0)
            nr.set("id", str(next_id))
            next_id += 1
            nr.set("position", str(int(round(float(seg["start_sec"]) * sr))))
            nr.set("start", str(int(round(float(seg["offset_sec"]) * sr))))
            nr.set("length", str(max(1, int(round((float(seg["end_sec"]) - float(seg["start_sec"])) * sr)))))
            nr.set("fade-in-active", "1")
            nr.set("fade-out-active", "1")
            nr.set("fade-in-length", str(max(1, int(round(float(seg["fade_in_s"]) * sr)))))
            nr.set("fade-out-length", str(max(1, int(round(float(seg["fade_out_s"]) * sr)))))
            lin_g = 10.0 ** (float(seg["gain_db"]) / 20.0)
            nr.set("scale-amplitude", f"{lin_g:.6f}")
            pl_el.append(nr)
        tracks_processed += 1
        total_clips += len(tp["segments"])

    markers_written = 0
    if update_markers and markers:
        next_id = _inject_ardour_markers(root, markers, sr, next_id)
        markers_written = len(markers)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return {
        "daw": "Ardour / Harrison Mixbus",
        "output_path": out_path,
        "tracks_processed": tracks_processed,
        "total_clips": total_clips,
        "markers_written": markers_written,
        "native_clip_gain_supported": True,
        "note": f"Đã Gain-Stage {tracks_processed} track ({total_clips} clip) Ardour.",
    }
