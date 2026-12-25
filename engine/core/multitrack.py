import glob
import gzip
import os
import pickle
import re
import shutil
import struct
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from typing import Optional

from engine.core.classifier import classify_track
from engine.dsp.audio_convert import (
    convert_audio_to_wav,
    is_supported_audio_file,
    needs_wav_conversion,
    read_audio_metadata,
)
from engine.dsp.silence import SilenceConfig, read_wav_metadata
from engine.dsp.structure import analyze_song_structure, detect_song_structure
from engine.dsp.tempo import detect_bpm_from_wavs
from engine.daws.ableton import organize_ableton
from engine.daws.ardour import organize_ardour
from engine.daws.cubase_nuendo import (
    _find_chunk_indices,
    _find_mroot_track_table,
    _resolve_structural_pointers,
    apply_replacements_with_sizes,
    collect_u64_attr_values,
    load_rif2_chunks,
    organize_cubase_nuendo,
    parse_arch_objects,
    resource_path,
    validate_nuendo_arch,
)
from engine.daws.dawproject import organize_dawproject
from engine.daws.flstudio import _decode_fl_str, _encode_fl_str, _parse_flp_events, _serialize_flp, organize_flstudio
from engine.daws.reaper import organize_reaper
from engine.daws.waveform import organize_waveform

TARGET_DAWS: dict[str, tuple[str, str]] = {
    "nuendo": ("Nuendo (.npr)", ".npr"),
    "cubase": ("Cubase (.cpr)", ".cpr"),
    "flstudio": ("FL Studio (.flp)", ".flp"),
    "dawproject": ("DAWproject (Studio One / Bitwig)", ".dawproject"),
    "reaper": ("REAPER (.rpp)", ".rpp"),
    "ableton": ("Ableton Live (.als)", ".als"),
    "waveform": ("Tracktion Waveform (.tracktionedit)", ".tracktionedit"),
    "ardour": ("Ardour / Harrison Mixbus (.ardour)", ".ardour"),
}


def get_default_projects_dir() -> str:
    """Return a clean default folder for newly created projects, separate from raw audio stems."""
    home = os.path.expanduser("~")
    docs = os.path.join(home, "Documents")
    base = docs if os.path.isdir(docs) else home
    return os.path.join(base, "Porgan Projects")


def sanitize_project_name(name: str) -> str:
    """Strip Windows-illegal filename characters from a project name."""
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", (name or "").strip()).rstrip(". ")
    return cleaned or "NewProject"


def resolve_multitrack_output_dir(
    out_dir: Optional[str],
    default_out_dir: str,
    project_name: str,
    create_subfolder: bool = False,
) -> str:
    """Resolve the destination folder for multitrack projects, optionally nesting by project_name."""
    base = os.path.abspath(out_dir.strip()) if (out_dir and out_dir.strip()) else os.path.abspath(default_out_dir)
    safe_name = sanitize_project_name(project_name)
    if create_subfolder and os.path.basename(os.path.normpath(base)).lower() != safe_name.lower():
        return os.path.join(base, safe_name)
    return base


def collect_multitrack_wavs(inputs: list[str]) -> tuple[list[dict], str, str]:
    """
    Collect supported audio stems (WAV, AIFF, FLAC, MP3, etc.) from any mix of folders and/or files.
    Returns (audio_infos, default_out_dir, default_project_name).
    """
    if not inputs:
        raise ValueError("Chưa chọn thư mục hoặc file audio multitrack.")

    seen_norm: set[str] = set()
    wav_files: list[str] = []
    first_dir_hint: Optional[str] = None

    def _add_wav(path_str: str):
        ap = os.path.abspath(path_str)
        nk = os.path.normcase(ap)
        if nk not in seen_norm:
            seen_norm.add(nk)
            wav_files.append(ap)

    for raw in inputs:
        if not raw:
            continue
        p = os.path.abspath(raw)
        if os.path.isdir(p):
            if first_dir_hint is None:
                first_dir_hint = p
            found = sorted(
                os.path.join(p, fn)
                for fn in os.listdir(p)
                if is_supported_audio_file(os.path.join(p, fn))
            )
            if not found and os.path.isdir(os.path.join(p, "Audio")):
                aud_dir = os.path.join(p, "Audio")
                found = sorted(
                    os.path.join(aud_dir, fn)
                    for fn in os.listdir(aud_dir)
                    if is_supported_audio_file(os.path.join(aud_dir, fn))
                )
            for wp in found:
                _add_wav(wp)
        elif is_supported_audio_file(p):
            if first_dir_hint is None:
                first_dir_hint = os.path.dirname(p)
            _add_wav(p)

    if not wav_files:
        raise ValueError("Không tìm thấy file audio hợp lệ nào trong lựa chọn (WAV, AIFF, FLAC, MP3, M4A, OGG...).")

    wav_files.sort(key=lambda s: os.path.basename(s).lower())
    base_dir = first_dir_hint or os.path.dirname(wav_files[0])
    default_out_dir = os.path.dirname(base_dir) if os.path.basename(base_dir).lower() == "audio" else base_dir
    default_proj_name = os.path.basename(default_out_dir) or "NewProject"

    used_stems: dict[str, int] = {}
    infos: list[dict] = []
    for wp in wav_files:
        meta = read_audio_metadata(wp)
        if meta is None:
            continue
        raw_stem = os.path.splitext(os.path.basename(wp))[0].strip() or "Track"
        cnt = used_stems.get(raw_stem, 0) + 1
        used_stems[raw_stem] = cnt
        stem = raw_stem if cnt == 1 else f"{raw_stem} ({cnt})"
        infos.append(
            {
                "path": wp,
                "filename": os.path.basename(wp),
                "stem": stem,
                "needs_conversion": needs_wav_conversion(wp),
                "source_ext": os.path.splitext(wp)[1].lower(),
                **meta,
            }
        )

    if not infos:
        raise ValueError("Không đọc được file audio nào hợp lệ (WAV PCM/Float, AIFF/AIFC, hoặc định dạng qua ffmpeg).")

    return infos, default_out_dir, default_proj_name


def _build_flp_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, template_path: Optional[str] = None):
    if template_path and os.path.isfile(template_path):
        with open(template_path, "rb") as f:
            header, events = _parse_flp_events(f.read())
    else:
        empty_path = resource_path(os.path.join("assets", "fl_empty_template.flp"))
        with open(empty_path, "rb") as f:
            header, events = _parse_flp_events(f.read())
    ac_path = resource_path(os.path.join("assets", "fl_audioclip_template.bin"))
    with open(ac_path, "rb") as f:
        tmpl = pickle.load(f)

    ch_tmpl: list[tuple[int, bytes]] = tmpl["channel_events"]
    rec_tmpl: bytes = tmpl["pl_record_80"]

    ppq = struct.unpack("<H", header[12:14])[0] if len(header) >= 14 else 96
    ticks_per_sec = (bpm * ppq) / 60.0

    ch_starts = [i for i, (eid, _) in enumerate(events) if eid == 64]
    if template_path and ch_starts:
        # Preserve existing channels in user template and append new AudioClips right after last channel
        last_ch = ch_starts[-1]
        insert_ch_pos = last_ch + 1
        while insert_ch_pos < len(events) and events[insert_ch_pos][0] not in (238, 233, 236, 103, 99):
            insert_ch_pos += 1
        existing_ch_nums = [
            struct.unpack("<H", events[idx][1][:2])[0]
            for idx in ch_starts
            if len(events[idx][1]) >= 2
        ]
        base_ch_idx = (max(existing_ch_nums) + 1) if existing_ch_nums else 0
        existing_pl_recs = bytearray()
        for eid, pl in events:
            if eid == 233:
                existing_pl_recs += pl
        max_lane_used = 0
        for off in range(0, len(existing_pl_recs) - 15, 80):
            lane_raw = struct.unpack("<H", existing_pl_recs[off + 12 : off + 14])[0]
            used = 500 - lane_raw
            if 0 < used < 500 and used > max_lane_used:
                max_lane_used = used

        new_ch_evs: list[list] = []
        pl_recs = bytearray(existing_pl_recs)
        for i, info in enumerate(wav_infos):
            ch_id = base_ch_idx + i
            for eid, pl in ch_tmpl:
                if eid == 64:
                    new_ch_evs.append([64, struct.pack("<H", ch_id)])
                elif eid == 203:
                    new_ch_evs.append([203, _encode_fl_str(info["stem"], use_utf16=True)])
                elif eid == 196:
                    new_ch_evs.append([196, _encode_fl_str(info["path"], use_utf16=True)])
                elif eid == 104:
                    new_ch_evs.append([104, struct.pack("<h", 0)])
                else:
                    new_ch_evs.append([eid, pl])

            mrec = bytearray(rec_tmpl)
            struct.pack_into("<I", mrec, 0, 0)
            struct.pack_into("<H", mrec, 6, ch_id)
            struct.pack_into("<I", mrec, 8, max(1, int(round(info["duration"] * ticks_per_sec))))
            struct.pack_into("<H", mrec, 12, max(1, 500 - (max_lane_used + i + 1)))
            struct.pack_into("<I", mrec, 32, max_lane_used + i + 1)
            pl_recs += mrec

        events = events[:insert_ch_pos] + new_ch_evs + events[insert_ch_pos:]
    else:
        first_ch = ch_starts[0]
        end_ch = first_ch + 1
        while end_ch < len(events) and events[end_ch][0] not in (238, 233, 236, 103, 99):
            end_ch += 1

        new_ch_evs = []
        pl_recs = bytearray()
        for i, info in enumerate(wav_infos):
            for eid, pl in ch_tmpl:
                if eid == 64:
                    new_ch_evs.append([64, struct.pack("<H", i)])
                elif eid == 203:
                    new_ch_evs.append([203, _encode_fl_str(info["stem"], use_utf16=True)])
                elif eid == 196:
                    new_ch_evs.append([196, _encode_fl_str(info["path"], use_utf16=True)])
                elif eid == 104:
                    new_ch_evs.append([104, struct.pack("<h", 0)])
                else:
                    new_ch_evs.append([eid, pl])

            mrec = bytearray(rec_tmpl)
            struct.pack_into("<I", mrec, 0, 0)
            struct.pack_into("<H", mrec, 6, i)
            struct.pack_into("<I", mrec, 8, max(1, int(round(info["duration"] * ticks_per_sec))))
            struct.pack_into("<H", mrec, 12, 500 - (i + 1))
            struct.pack_into("<I", mrec, 32, i + 1)
            pl_recs += mrec

        events = events[:first_ch] + new_ch_evs + events[end_ch:]

    has_233 = False
    for idx, (eid, pl) in enumerate(events):
        if eid == 156 and len(pl) == 4:
            events[idx][1] = struct.pack("<I", int(round(bpm * 1000.0)))
        elif eid == 17:
            events[idx][1] = bytes([max(1, min(16, ts_num))])
        elif eid == 18:
            events[idx][1] = bytes([4])
        elif eid == 233:
            events[idx][1] = bytes(pl_recs)
            has_233 = True
    if not has_233 and pl_recs:
        events.append([233, bytes(pl_recs)])

    with open(out_path, "wb") as f:
        f.write(_serialize_flp(header, events))


def _pack_nuendo_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">I", len(b) + 4) + b + b"\x00\xef\xbb\xbf"


def _parse_nuendo_packed_strings(blob: bytes) -> list[tuple[int, int, str]]:
    """Scan >I len + utf-8 + \\x00\\xef\\xbb\\xbf packed strings inside a Nuendo/Cubase object body."""
    strs: list[tuple[int, int, str]] = []
    i = 0
    n = len(blob)
    while i + 4 < n:
        ln = struct.unpack(">I", blob[i : i + 4])[0]
        if 4 <= ln <= 4096 and i + 4 + ln <= n and blob[i + 4 + ln - 4 : i + 4 + ln] == b"\x00\xef\xbb\xbf":
            txt = blob[i + 4 : i + 4 + ln - 4].decode("utf-8", errors="replace")
            strs.append((i, i + 4 + ln, txt))
            i += 4 + ln
        else:
            i += 1
    return strs


def _build_nuendo_base(
    wav_infos: list[dict],
    out_path: str,
    bpm: float,
    ts_num: int,
    ts_den: int,
    project_doc_path: Optional[str] = None,
):
    tmpl_gz = resource_path(os.path.join("assets", "nuendo_base_template.npr.gz"))
    with gzip.open(tmpl_gz, "rb") as f:
        d_raw = f.read()

    # Load chunks from bytes
    with tempfile.NamedTemporaryFile(suffix=".npr", delete=False) as tf:
        tf.write(d_raw)
        tmp_t = tf.name
    try:
        d, cs = load_rif2_chunks(tmp_t)
    finally:
        if os.path.exists(tmp_t):
            os.remove(tmp_t)

    arch1_idx, dev_idx = _find_chunk_indices(cs)
    a_tgt = cs[arch1_idx][3]
    dev_tgt = cs[dev_idx][3]
    tags, objs, cr = parse_arch_objects(a_tgt)
    assert cr == 0

    mtl_top = [o for o in objs if o[4] == "MTrackList"][0]
    old_mtl_end = mtl_top[3]
    m0 = [o for o in objs if o[4] == "MAudioTrackEvent" and mtl_top[2] <= o[0] < old_mtl_end][0]
    m0_blob = a_tgt[m0[0] : m0[3]]
    m0_rel_objs = [
        (o[0] - m0[0], o[1] - m0[0], o[2] - m0[0], o[3] - m0[0], o[4], o[5], o[6])
        for o in objs
        if m0[0] <= o[0] and o[3] <= m0[3]
    ]
    m0_def_pos_to_name = {o[6]: o[4] for o in objs if m0[0] <= o[0] < m0[3] and o[5] == "DEF"}
    m0_def_order = [o[4] for o in m0_rel_objs if o[5] == "DEF" and o[4] != "ElastiquePreset"]
    ph_by_name = {cname: struct.pack(">Q", 0x8000000000000000 | (0x777700 + idx)) for idx, cname in enumerate(m0_def_order)}
    ep_ph_bytes = struct.pack(">Q", 0x8888888888888888)
    gte_ref_ph = struct.pack(">Q", 0x80000000007777E1)

    existing_rtids = collect_u64_attr_values(a_tgt, b"RuntimeID") | collect_u64_attr_values(dev_tgt, b"RuntimeID")
    rtid_cursor = max(4000, (max(existing_rtids) + 100) if existing_rtids else 4000)
    existing_cv = collect_u64_attr_values(a_tgt, b"CVPortID")
    cv_cursor = 0x7000000000000001
    qc_cursor = 0x7100000000000001

    def _alloc_rt():
        nonlocal rtid_cursor
        rtid_cursor += 1
        return rtid_cursor

    def _alloc_cv():
        nonlocal cv_cursor
        while cv_cursor in existing_cv:
            cv_cursor += 1
        v = cv_cursor
        cv_cursor += 1
        return v

    def _alloc_qc():
        nonlocal qc_cursor
        qc_cursor += 1
        return qc_cursor

    old_kick_str = b"\x00\x00\x00\x08KICK\x00\xef\xbb\xbf"
    old_wav_str = b"\x00\x00\x00\x0cKICK.wav\x00\xef\xbb\xbf"
    old_dir_str = b"\x00\x00\x00+C:\\MIX\\180 Degree Vitagen Remake\\Audio\\\x00\xef\xbb\xbf"
    old_uid = b"C4ABF6952F64456A44E113AE9649F13"

    track_blobs: list[bytes] = []
    for idx, info in enumerate(wav_infos):
        stem_b = info["stem"].encode("utf-8")
        new_name_str = struct.pack(">I", len(stem_b) + 4) + stem_b + b"\x00\xef\xbb\xbf"
        fn_b = info["filename"].encode("utf-8")
        new_wav_str = struct.pack(">I", len(fn_b) + 4) + fn_b + b"\x00\xef\xbb\xbf"
        dir_str = os.path.dirname(info["path"]) + os.sep
        dir_b = dir_str.encode("utf-8")
        new_dir_str = struct.pack(">I", len(dir_b) + 4) + dir_b + b"\x00\xef\xbb\xbf"

        reps: list[tuple[int, int, bytes]] = []
        # Demote DEFs on cloned tracks idx >= 1, and convert internal REFs to m0 DEFs into placeholders on ALL tracks
        for ro in m0_rel_objs:
            if idx >= 1 and ro[5] == "DEF" and ro[4] != "ElastiquePreset":
                reps.append((ro[0], ro[1], ph_by_name[ro[4]]))
            elif idx >= 1 and ro[4] == "ElastiquePreset":
                reps.append((ro[0], ro[3], ep_ph_bytes))
            elif ro[5] == "REF" and ro[6] in m0_def_pos_to_name:
                reps.append((ro[0], ro[0] + 8, ph_by_name[m0_def_pos_to_name[ro[6]]]))

        # Replace all KICK name strings, KICK.wav, and directory strings
        for old_pat, new_pat in [(old_kick_str, new_name_str), (old_wav_str, new_wav_str), (old_dir_str, new_dir_str)]:
            p = 0
            while True:
                hit = m0_blob.find(old_pat, p)
                if hit == -1:
                    break
                reps.append((hit, hit + len(old_pat), new_pat))
                p = hit + len(old_pat)

        cur = bytearray(apply_replacements_with_sizes(m0_blob, m0_rel_objs, reps))

        # Patch UID (same 31-byte length), durations, sample rate, channels, bit depth
        new_uid = uuid.uuid4().hex[: len(old_uid)].upper().encode("ascii")
        cur = bytearray(bytes(cur).replace(old_uid, new_uid))

        _, cur_objs, _ = parse_arch_objects(bytes(cur))
        # Patch MAudioEvent [2:26]
        maes = [o for o in cur_objs if o[4] == "MAudioEvent"]
        if maes:
            cur[maes[0][2] + 2 : maes[0][2] + 26] = struct.pack(">ddd", 0.0, float(info["total_frames"]), 0.0)
        # Fallback if MAudioEvent was demoted to placeholder in idx >= 1: find MLN -> start of MAudioEvent body
        else:
            mlns = [o for o in cur_objs if o[4] == "MListNode"]
            # Actually find b"\x00\x00" + old MAudioEvent Start(0.0) inside cur:
            p_mae_ph = bytes(cur).find(ph_by_name["MAudioEvent"])
            if p_mae_ph != -1:
                cur[p_mae_ph + 16 + 2 : p_mae_ph + 16 + 26] = struct.pack(">ddd", 0.0, float(info["total_frames"]), 0.0)

        # Patch AudioCluster / AudioFile / AClusterSegment
        p_ac = bytes(cur).find(b"\x00\x00\x00\x0cAudioCluster" if b"AudioCluster" in cur else b"AudioCluster")
        # Use exact object search or placeholder search
        for cname, ph in [("AudioCluster", ph_by_name.get("AudioCluster")), ("AudioFile", ph_by_name.get("AudioFile")), ("AClusterSegment", ph_by_name.get("AClusterSegment"))]:
            hits = [o for o in cur_objs if o[4] == cname]
            bstart = hits[0][2] if hits else None
            if bstart is None and idx >= 1 and ph is not None:
                hp = bytes(cur).find(ph)
                if hp != -1:
                    bstart = hp + 16
            if bstart is not None:
                if cname == "AudioCluster":
                    cur[bstart + 8 : bstart + 10] = struct.pack(">H", info["channels"])
                elif cname == "AudioFile":
                    cur[bstart : bstart + 18] = struct.pack(
                        ">QHHHf",
                        info["total_frames"],
                        info["bps"],
                        info["block_align"],
                        info["channels"],
                        float(info["sr"]),
                    )
                elif cname == "AClusterSegment":
                    cur[bstart + 16 : bstart + 24] = struct.pack(">Q", info["total_frames"])

        if idx >= 1:
            # Unique RuntimeID, CVPortID, CmArray/QCDestinationValue
            for pat, fn in [
                (b"\x00\x00\x00\nRuntimeID\x00\x00\x01", _alloc_rt),
                (b"\x00\x00\x00\tCVPortID\x00\x00\x01", _alloc_cv),
                (b"\x00\x00\x00\x08CmArray\x00", _alloc_qc),
                (b"\x00\x00\x00\x13QCDestinationValue\x00", _alloc_qc),
            ]:
                p = 0
                while True:
                    hit = bytes(cur).find(pat, p)
                    if hit == -1:
                        break
                    cur[hit + len(pat) : hit + len(pat) + 8] = struct.pack(">Q", fn())
                    p = hit + len(pat) + 8

        track_blobs.append(bytes(cur))

    prefix = a_tgt[: m0[0]]
    mtl_after_tracks = a_tgt[m0[3] : old_mtl_end]
    tail = a_tgt[old_mtl_end:]

    new_tracks_bytes = b"".join(track_blobs)
    new_mtl_end = len(prefix) + len(new_tracks_bytes) + len(mtl_after_tracks)
    delta_mtl = new_mtl_end - old_mtl_end

    prefix_mut = bytearray(prefix)
    prefix_mut[mtl_top[2] + 18 : mtl_top[2] + 22] = struct.pack(">I", 1 + len(wav_infos))
    prefix_mut[mtl_top[1] : mtl_top[1] + 8] = struct.pack(">Q", new_mtl_end - mtl_top[2])

    # Rebuild PPool -> Audio GTreeEntry with N leaf GTreeEntry entries
    ppool = [o for o in objs if o[4] == "PPool"][0]
    gtes = [o for o in objs if ppool[2] <= o[0] and o[3] <= ppool[3] and o[4] == "GTreeEntry"]
    gte_audio = gtes[1]
    kick_gte = gtes[2]
    kick_gte_blob = a_tgt[kick_gte[0] : kick_gte[3]]
    kick_gte_rel = [(o[0] - kick_gte[0], o[1] - kick_gte[0], o[2] - kick_gte[0], o[3] - kick_gte[0], o[4], o[5], o[6]) for o in objs if kick_gte[0] <= o[0] and o[3] <= kick_gte[3]]

    new_leaves = bytearray()
    for info in wav_infos:
        stem_b = info["stem"].encode("utf-8")
        new_name_str = struct.pack(">I", len(stem_b) + 4) + stem_b + b"\x00\xef\xbb\xbf"
        p_k = kick_gte_blob.find(old_kick_str)
        leaf = bytearray(apply_replacements_with_sizes(kick_gte_blob, kick_gte_rel, [(p_k, p_k + len(old_kick_str), new_name_str)]))
        # Replace GTreeEntry REF header with placeholder and mark PAudioClip ptr non-zero for _resolve_structural_pointers
        leaf[0:8] = gte_ref_ph
        leaf[16:24] = struct.pack(">Q", 1)
        new_leaves += leaf

    tail_rel_objs = [
        (o[0] - old_mtl_end, o[1] - old_mtl_end, o[2] - old_mtl_end, o[3] - old_mtl_end, o[4], o[5], o[6])
        for o in objs
        if o[0] >= old_mtl_end
    ]
    ga_rel0 = gte_audio[2] - old_mtl_end
    leaf_start_rel = kick_gte[0] - old_mtl_end
    leaf_end_rel = kick_gte[3] - old_mtl_end

    # Resolve target project working directory & document FNPath strings
    final_doc = os.path.abspath(project_doc_path or out_path)
    proj_dir = os.path.dirname(final_doc)
    proj_dir_with_sep = proj_dir if proj_dir.endswith(os.sep) else proj_dir + os.sep
    parent_dir, folder_name = os.path.split(proj_dir)
    if not folder_name:
        folder_name = proj_dir
        parent_dir_with_sep = ""
    else:
        parent_dir_with_sep = parent_dir if parent_dir.endswith(os.sep) else parent_dir + os.sep
    doc_filename = os.path.basename(final_doc)

    tail_reps: list[tuple[int, int, bytes]] = [
        (ga_rel0 + 10, ga_rel0 + 14, struct.pack(">I", len(wav_infos))),
        (leaf_start_rel, leaf_end_rel, bytes(new_leaves)),
    ]
    for old_pat, new_val in [
        (b"\x00\x00\x00\x1d180 Degree Vitagen Remake\x00\xef\xbb\xbf", folder_name),
        (b"\x00\x00\x00\x0bC:\\MIX\\\x00\xef\xbb\xbf", parent_dir_with_sep),
        (b"\x00\x00\x00!180 Degree Vitagen Remake.npr\x00\xef\xbb\xbf", doc_filename),
        (b"\x00\x00\x00%C:\\MIX\\180 Degree Vitagen Remake\\\x00\xef\xbb\xbf", proj_dir_with_sep),
    ]:
        hit = tail.find(old_pat)
        assert hit != -1, f"Template tail path pattern not found: {old_pat!r}"
        assert tail.find(old_pat, hit + 1) == -1, f"Duplicate template tail path pattern: {old_pat!r}"
        tail_reps.append((hit, hit + len(old_pat), _pack_nuendo_str(new_val)))

    tail_reps.sort(key=lambda r: r[0])
    tail_reps_abs = [(old_mtl_end + rs, old_mtl_end + re_, rb) for rs, re_, rb in tail_reps]
    tail_work = apply_replacements_with_sizes(tail, tail_rel_objs, tail_reps)

    # Expand MRoot track table from 3 to 2 + N
    p_ml_in_tail = tail_work.find(b"MLoudnessTrackEvent") - 12
    old_tbl_cnt = 3
    old_table_start = p_ml_in_tail - old_tbl_cnt * 10
    assert struct.unpack(">H", tail_work[old_table_start - 2 : old_table_start])[0] == old_tbl_cnt
    new_tbl_cnt = 2 + len(wav_infos)
    tail_delta = (len(tail_work) - len(tail)) + (new_tbl_cnt - old_tbl_cnt) * 10
    tail_mut = bytearray(
        tail_work[: old_table_start - 2]
        + struct.pack(">H", new_tbl_cnt)
        + b"".join(struct.pack(">HQ", k + 1, 0) for k in range(new_tbl_cnt))
        + tail_work[p_ml_in_tail:]
    )

    mroot_obj = [o for o in objs if o[4] == "MRoot"][0]
    parr_obj = [o for o in objs if o[4] == "PArrangement"][0]
    total_arch_delta = delta_mtl + tail_delta
    prefix_mut[mroot_obj[1] : mroot_obj[1] + 8] = struct.pack(">Q", (mroot_obj[3] - mroot_obj[2]) + total_arch_delta)
    prefix_mut[parr_obj[1] : parr_obj[1] + 8] = struct.pack(">Q", (parr_obj[3] - parr_obj[2]) + total_arch_delta)

    assembled = bytearray(bytes(prefix_mut) + new_tracks_bytes + mtl_after_tracks + bytes(tail_mut))

    tags_now, objs_now, cross_now = parse_arch_objects(bytes(assembled))
    assert cross_now == 0, f"Base template crossings: {cross_now}"

    new_first_conc = {}
    new_ep_sz_off = None
    for o in objs_now:
        if o[5] == "DEF" and o[4] in m0_def_pos_to_name.values():
            new_first_conc[o[4]] = o[6]
            if o[4] == "ElastiquePreset":
                new_ep_sz_off = o[1]

    for cname, ph_pat in ph_by_name.items():
        rep_pat = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
        pos_s = 0
        while True:
            hit = assembled.find(ph_pat, pos_s)
            if hit == -1:
                break
            assembled[hit : hit + 8] = rep_pat
            pos_s = hit + 8

    if new_ep_sz_off is not None:
        pos_s = 0
        rep_ep = struct.pack(">Q", new_ep_sz_off)
        while True:
            hit = assembled.find(ep_ph_bytes, pos_s)
            if hit == -1:
                break
            assembled[hit : hit + 8] = rep_ep
            pos_s = hit + 8

    # Shift tail REFs (both tail->tail and tail->m0 DEFs, skipping replaced kick_gte leaves)
    old_p_ml = tail.find(b"MLoudnessTrackEvent") - 12
    tbl_grow = (new_tbl_cnt - old_tbl_cnt) * 10

    def _shift_tail_abs(abs_pos: int) -> int:
        s = abs_pos + delta_mtl
        for rs_a, re_a, rb_a in tail_reps_abs:
            if abs_pos >= re_a:
                s += len(rb_a) - (re_a - rs_a)
        if abs_pos >= old_mtl_end + old_p_ml:
            s += tbl_grow
        return s

    for o in objs:
        if o[0] >= old_mtl_end and o[5] == "REF":
            rel_t = o[0] - old_mtl_end
            if leaf_start_rel <= rel_t < leaf_end_rel:
                continue
            new_pos = _shift_tail_abs(o[0])

            if o[6] in m0_def_pos_to_name:
                cname = m0_def_pos_to_name[o[6]]
                assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
            elif o[6] >= old_mtl_end:
                new_tgt = _shift_tail_abs(o[6])
                assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_tgt)

    # Patch GTreeEntry leaf REF headers to point to GTreeEntry DEF in PPool
    gte_root_def = [o for o in objs_now if o[4] == "GTreeEntry" and o[5] == "DEF"]
    assert gte_root_def, "Missing GTreeEntry DEF in PPool"
    gte_ref_rep = struct.pack(">Q", 0x8000000000000000 | gte_root_def[0][6])
    pos_g = 0
    while True:
        hit = assembled.find(gte_ref_ph, pos_g)
        if hit == -1:
            break
        assembled[hit : hit + 8] = gte_ref_rep
        pos_g = hit + 8

    tags_f, objs_f, cr_f = parse_arch_objects(bytes(assembled))
    assert cr_f == 0, f"Base final crossings: {cr_f}"
    for o in objs_f:
        if o[5] == "REF":
            assert o[6] < o[0], f"Forward REF {o[4]} @{o[0]:#x} -> {o[6]:#x}"

    ep_finals = [o for o in objs_f if o[4] == "ElastiquePreset"]
    _resolve_structural_pointers(assembled, objs_f, tags_f, ep_finals[0][1] if ep_finals else None)

    # Patch Tempo & Time Signature
    mt = [o for o in objs_f if o[4] == "MTempoTrackEvent"]
    if mt:
        b = mt[0][2]
        assembled[b + 4 : b + 8] = struct.pack(">f", 60.0 / float(bpm))
        assembled[b + 26 : b + 30] = struct.pack(">f", float(bpm))
        assembled[b + 30 : b + 34] = struct.pack(">I", 65536)
    ms = [o for o in objs_f if o[4] == "MSignatureTrackEvent"]
    if ms:
        sb = ms[0][2]
        assembled[sb + 8 : sb + 12] = struct.pack(">HH", ts_num, ts_den)

    # Patch project sample rate in PArrangeSetup (first wav sr)
    sr0 = float(wav_infos[0]["sr"])
    p_as = [o for o in objs_f if o[4] == "PArrangeSetup"]
    if p_as:
        old_sr_b = struct.pack(">f", 96000.0)
        new_sr_b = struct.pack(">f", sr0)
        pos_sr = bytes(assembled).find(old_sr_b, p_as[0][2], p_as[0][3])
        if pos_sr != -1:
            assembled[pos_sr : pos_sr + 4] = new_sr_b

    new_arch = bytes(assembled)
    validate_nuendo_arch(new_arch, expected_clips=len(wav_infos))
    arch1_pos = cs[arch1_idx][1]
    out = bytearray()
    out += b"RIF2"
    out += struct.pack(">Q", len(d) - len(a_tgt) + len(new_arch) - 16)
    out += d[12:16]
    out += d[16 : arch1_pos + 4]
    out += struct.pack(">Q", len(new_arch))
    out += new_arch
    out += d[arch1_pos + 12 + len(a_tgt) :]
    with open(out_path, "wb") as f:
        f.write(out)


def _build_nuendo_from_template(
    template_path: str,
    wav_infos: list[dict],
    out_path: str,
    bpm: float,
    ts_num: int,
    ts_den: int,
    project_doc_path: Optional[str] = None,
):
    """Inject new WAV tracks into a user's Nuendo/Cubase template while preserving all template tracks, routing, and FX."""
    tmpl_gz = resource_path(os.path.join("assets", "nuendo_base_template.npr.gz"))
    with gzip.open(tmpl_gz, "rb") as f:
        d_donor = f.read()
    with tempfile.NamedTemporaryFile(suffix=".npr", delete=False) as tf:
        tf.write(d_donor)
        tmp_t = tf.name
    try:
        _, cs0 = load_rif2_chunks(tmp_t)
    finally:
        if os.path.exists(tmp_t):
            os.remove(tmp_t)

    a0 = cs0[_find_chunk_indices(cs0)[0]][3]
    _, objs0, _ = parse_arch_objects(a0)
    mtl0 = [o for o in objs0 if o[4] == "MTrackList"][0]
    m0 = [o for o in objs0 if o[4] == "MAudioTrackEvent" and mtl0[2] <= o[0] < mtl0[3]][0]
    m0_blob = a0[m0[0] : m0[3]]
    m0_rel_objs = [
        (o[0] - m0[0], o[1] - m0[0], o[2] - m0[0], o[3] - m0[0], o[4], o[5], o[6])
        for o in objs0
        if m0[0] <= o[0] and o[3] <= m0[3]
    ]
    m0_def_pos_to_name = {o[6]: o[4] for o in objs0 if m0[0] <= o[0] < m0[3] and o[5] == "DEF"}
    donor_def_hdr: dict[str, bytes] = {}
    for o in objs0:
        if o[5] == "DEF" and o[4] not in donor_def_hdr:
            donor_def_hdr[o[4]] = a0[o[0] : o[1]]

    ppool0 = [o for o in objs0 if o[4] == "PPool"][0]
    gtes0 = [o for o in objs0 if ppool0[2] <= o[0] and o[3] <= ppool0[3] and o[4] == "GTreeEntry"]
    kick_gte0 = gtes0[2]
    kick_gte_blob = a0[kick_gte0[0] : kick_gte0[3]]
    kick_gte_rel = [
        (o[0] - kick_gte0[0], o[1] - kick_gte0[0], o[2] - kick_gte0[0], o[3] - kick_gte0[0], o[4], o[5], o[6])
        for o in objs0
        if kick_gte0[0] <= o[0] and o[3] <= kick_gte0[3]
    ]

    d_t, cs_t = load_rif2_chunks(template_path)
    arch1_idx, dev_idx = _find_chunk_indices(cs_t)
    a_t = cs_t[arch1_idx][3]
    dev_t = cs_t[dev_idx][3]
    tags_t, objs_t, cr_t = parse_arch_objects(a_t)
    assert cr_t == 0, f"Template ARCH1 crossings={cr_t}"

    mtl_t = [o for o in objs_t if o[4] == "MTrackList"][0]
    old_mtl_end = mtl_t[3]
    old_top_cnt = struct.unpack(">I", a_t[mtl_t[2] + 18 : mtl_t[2] + 22])[0]

    defs_before: dict[str, int] = {}
    for pos, (kind, name, ver, np) in sorted(tags_t.items()):
        if pos < old_mtl_end and name not in defs_before:
            defs_before[name] = pos
    for o in objs_t:
        if o[0] < old_mtl_end and o[5] == "DEF" and o[4] not in defs_before:
            defs_before[o[4]] = o[6]
    ep_sz_before = next((o[1] for o in objs_t if o[0] < old_mtl_end and o[4] == "ElastiquePreset"), None)

    # Collect classes that m0 needs to emit as DEF on idx==0 (either m0 DEF not yet in defs_before, or m0 REF not in defs_before)
    m0_native_defs = {ro[4] for ro in m0_rel_objs if ro[5] == "DEF" and ro[4] != "ElastiquePreset"}
    m0_ref_classes = {ro[4] for ro in m0_rel_objs if ro[5] == "REF"}
    emitted_classes: set[str] = (m0_native_defs - set(defs_before.keys())) | (
        (m0_ref_classes - set(defs_before.keys()) - m0_native_defs)
    )
    ph_by_name = {
        cname: struct.pack(">Q", 0x8000000000000000 | (0x777700 + idx))
        for idx, cname in enumerate(sorted(emitted_classes))
    }
    ep_ph_bytes = struct.pack(">Q", 0x8888888888888888)
    gte_ref_ph = struct.pack(">Q", 0x80000000007777E1)

    existing_rtids = collect_u64_attr_values(a_t, b"RuntimeID") | collect_u64_attr_values(dev_t, b"RuntimeID")
    rtid_cursor = max(4000, (max(existing_rtids) + 100) if existing_rtids else 4000)
    existing_cv = collect_u64_attr_values(a_t, b"CVPortID")
    cv_cursor = 0x7000000000000001
    qc_cursor = 0x7100000000000001

    def _alloc_rt():
        nonlocal rtid_cursor
        rtid_cursor += 1
        return rtid_cursor

    def _alloc_cv():
        nonlocal cv_cursor
        while cv_cursor in existing_cv:
            cv_cursor += 1
        v = cv_cursor
        cv_cursor += 1
        return v

    def _alloc_qc():
        nonlocal qc_cursor
        qc_cursor += 1
        return qc_cursor

    old_kick_str = b"\x00\x00\x00\x08KICK\x00\xef\xbb\xbf"
    old_wav_str = b"\x00\x00\x00\x0cKICK.wav\x00\xef\xbb\xbf"
    old_dir_str = b"\x00\x00\x00+C:\\MIX\\180 Degree Vitagen Remake\\Audio\\\x00\xef\xbb\xbf"
    old_uid = b"C4ABF6952F64456A44E113AE9649F13"

    track_blobs: list[bytes] = []
    for idx, info in enumerate(wav_infos):
        stem_b = info["stem"].encode("utf-8")
        new_name_str = struct.pack(">I", len(stem_b) + 4) + stem_b + b"\x00\xef\xbb\xbf"
        fn_b = info["filename"].encode("utf-8")
        new_wav_str = struct.pack(">I", len(fn_b) + 4) + fn_b + b"\x00\xef\xbb\xbf"
        dir_str = os.path.dirname(info["path"]) + os.sep
        dir_b = dir_str.encode("utf-8")
        new_dir_str = struct.pack(">I", len(dir_b) + 4) + dir_b + b"\x00\xef\xbb\xbf"

        reps: list[tuple[int, int, bytes]] = []
        seen_in_idx0: set[str] = set()
        for ro in m0_rel_objs:
            cname = ro[4]
            if ro[5] == "DEF":
                if cname == "ElastiquePreset":
                    if ep_sz_before is not None:
                        reps.append((ro[0], ro[3], struct.pack(">Q", ep_sz_before)))
                    elif idx >= 1:
                        reps.append((ro[0], ro[3], ep_ph_bytes))
                    continue
                if cname in defs_before:
                    reps.append((ro[0], ro[1], struct.pack(">Q", 0x8000000000000000 | defs_before[cname])))
                elif idx == 0 and cname not in seen_in_idx0:
                    seen_in_idx0.add(cname)
                else:
                    reps.append((ro[0], ro[1], ph_by_name[cname]))
            elif ro[5] == "REF":
                if cname in defs_before:
                    reps.append((ro[0], ro[0] + 8, struct.pack(">Q", 0x8000000000000000 | defs_before[cname])))
                elif idx == 0 and cname in emitted_classes and cname not in seen_in_idx0 and cname in donor_def_hdr:
                    seen_in_idx0.add(cname)
                    reps.append((ro[0], ro[0] + 8, donor_def_hdr[cname]))
                elif cname in ph_by_name:
                    reps.append((ro[0], ro[0] + 8, ph_by_name[cname]))

        for old_pat, new_pat in [(old_kick_str, new_name_str), (old_wav_str, new_wav_str), (old_dir_str, new_dir_str)]:
            p = 0
            while True:
                hit = m0_blob.find(old_pat, p)
                if hit == -1:
                    break
                reps.append((hit, hit + len(old_pat), new_pat))
                p = hit + len(old_pat)

        cur = bytearray(apply_replacements_with_sizes(m0_blob, m0_rel_objs, reps))

        new_uid = uuid.uuid4().hex[: len(old_uid)].upper().encode("ascii")
        cur = bytearray(bytes(cur).replace(old_uid, new_uid))

        _, cur_objs, _ = parse_arch_objects(bytes(cur))
        maes = [o for o in cur_objs if o[4] == "MAudioEvent"]
        if maes:
            cur[maes[0][2] + 2 : maes[0][2] + 26] = struct.pack(">ddd", 0.0, float(info["total_frames"]), 0.0)
        else:
            mae_pat = ph_by_name.get("MAudioEvent") or (
                struct.pack(">Q", 0x8000000000000000 | defs_before["MAudioEvent"])
                if "MAudioEvent" in defs_before
                else None
            )
            p_mae_ph = bytes(cur).find(mae_pat) if mae_pat else -1
            if p_mae_ph != -1:
                cur[p_mae_ph + 16 + 2 : p_mae_ph + 16 + 26] = struct.pack(">ddd", 0.0, float(info["total_frames"]), 0.0)

        for cname, ph in [
            ("AudioCluster", ph_by_name.get("AudioCluster")),
            ("AudioFile", ph_by_name.get("AudioFile")),
            ("AClusterSegment", ph_by_name.get("AClusterSegment")),
        ]:
            hits = [o for o in cur_objs if o[4] == cname]
            bstart = hits[0][2] if hits else None
            if bstart is None and ph is not None:
                hp = bytes(cur).find(ph)
                if hp != -1:
                    bstart = hp + 16
            if bstart is not None:
                if cname == "AudioCluster":
                    cur[bstart + 8 : bstart + 10] = struct.pack(">H", info["channels"])
                elif cname == "AudioFile":
                    cur[bstart : bstart + 18] = struct.pack(
                        ">QHHHf",
                        info["total_frames"],
                        info["bps"],
                        info["block_align"],
                        info["channels"],
                        float(info["sr"]),
                    )
                elif cname == "AClusterSegment":
                    cur[bstart + 16 : bstart + 24] = struct.pack(">Q", info["total_frames"])

        for pat, fn in [
            (b"\x00\x00\x00\nRuntimeID\x00\x00\x01", _alloc_rt),
            (b"\x00\x00\x00\tCVPortID\x00\x00\x01", _alloc_cv),
            (b"\x00\x00\x00\x08CmArray\x00", _alloc_qc),
            (b"\x00\x00\x00\x13QCDestinationValue\x00", _alloc_qc),
        ]:
            p = 0
            while True:
                hit = bytes(cur).find(pat, p)
                if hit == -1:
                    break
                cur[hit + len(pat) : hit + len(pat) + 8] = struct.pack(">Q", fn())
                p = hit + len(pat) + 8

        track_blobs.append(bytes(cur))

    prefix = a_t[:old_mtl_end]
    tail = a_t[old_mtl_end:]
    new_tracks_bytes = b"".join(track_blobs)
    new_mtl_end = len(prefix) + len(new_tracks_bytes)
    delta_mtl = new_mtl_end - old_mtl_end

    prefix_mut = bytearray(prefix)
    prefix_mut[mtl_t[2] + 18 : mtl_t[2] + 22] = struct.pack(">I", old_top_cnt + len(wav_infos))
    prefix_mut[mtl_t[1] : mtl_t[1] + 8] = struct.pack(">Q", new_mtl_end - mtl_t[2])

    # Build GTreeEntry leaves for PPool -> Audio
    ppool = [o for o in objs_t if o[4] == "PPool"][0]
    gtes = [o for o in objs_t if ppool[2] <= o[0] and o[3] <= ppool[3] and o[4] == "GTreeEntry"]
    gte_audio = gtes[1]
    old_audio_cnt = struct.unpack(">I", a_t[gte_audio[2] + 10 : gte_audio[2] + 14])[0]
    new_leaves = bytearray()
    for info in wav_infos:
        stem_b = info["stem"].encode("utf-8")
        new_name_str = struct.pack(">I", len(stem_b) + 4) + stem_b + b"\x00\xef\xbb\xbf"
        p_k = kick_gte_blob.find(old_kick_str)
        leaf = bytearray(
            apply_replacements_with_sizes(kick_gte_blob, kick_gte_rel, [(p_k, p_k + len(old_kick_str), new_name_str)])
        )
        leaf[0:8] = gte_ref_ph
        leaf[16:24] = struct.pack(">Q", 1)
        new_leaves += leaf

    tail_rel_objs = [
        (o[0] - old_mtl_end, o[1] - old_mtl_end, o[2] - old_mtl_end, o[3] - old_mtl_end, o[4], o[5], o[6])
        for o in objs_t
        if o[0] >= old_mtl_end
    ]
    ga_rel0 = gte_audio[2] - old_mtl_end
    ga_rel_end = gte_audio[3] - old_mtl_end

    # Demote any tail DEFs whose class was newly emitted in idx==0, insert GTreeEntry leaves,
    # and rewrite tail FNPath entries to point to the target output directory/document.
    final_doc = os.path.abspath(project_doc_path or out_path)
    proj_dir = os.path.dirname(final_doc)
    proj_dir_with_sep = proj_dir if proj_dir.endswith(os.sep) else proj_dir + os.sep
    parent_dir, folder_name = os.path.split(proj_dir)
    if not folder_name:
        folder_name = proj_dir
        parent_dir_with_sep = ""
    else:
        parent_dir_with_sep = parent_dir if parent_dir.endswith(os.sep) else parent_dir + os.sep
    doc_filename = os.path.basename(final_doc)
    doc_ext = os.path.splitext(doc_filename)[1].lstrip(".").lower() or "npr"

    tail_demoted_pos_to_name: dict[int, str] = {}
    tail_reps: list[tuple[int, int, bytes]] = [
        (ga_rel0 + 10, ga_rel0 + 14, struct.pack(">I", old_audio_cnt + len(wav_infos))),
        (ga_rel_end, ga_rel_end, bytes(new_leaves)),
    ]
    for ro in tail_rel_objs:
        if ro[5] == "DEF" and ro[4] in emitted_classes:
            tail_demoted_pos_to_name[ro[6]] = ro[4]
            tail_reps.append((ro[0], ro[1], ph_by_name[ro[4]]))
    for o in objs_t:
        if o[4] == "FNPath" and o[0] >= old_mtl_end:
            strs = _parse_nuendo_packed_strings(a_t[o[2] : o[3]])
            body_rel = o[2] - old_mtl_end
            if len(strs) == 2 and (strs[1][2].endswith("\\") or strs[1][2].endswith("/") or ":" in strs[1][2]):
                tail_reps.append((body_rel + strs[0][0], body_rel + strs[0][1], _pack_nuendo_str(folder_name)))
                tail_reps.append((body_rel + strs[1][0], body_rel + strs[1][1], _pack_nuendo_str(parent_dir_with_sep)))
            elif (
                len(strs) >= 4
                and strs[0][2].lower().endswith((".npr", ".cpr"))
                and (strs[3][2].endswith("\\") or strs[3][2].endswith("/") or ":" in strs[3][2])
            ):
                tail_reps.append((body_rel + strs[0][0], body_rel + strs[0][1], _pack_nuendo_str(doc_filename)))
                tail_reps.append((body_rel + strs[1][0], body_rel + strs[1][1], _pack_nuendo_str(doc_ext)))
                tail_reps.append((body_rel + strs[3][0], body_rel + strs[3][1], _pack_nuendo_str(proj_dir_with_sep)))
    tail_reps.sort(key=lambda r: r[0])
    for idx_r in range(1, len(tail_reps)):
        assert tail_reps[idx_r - 1][1] <= tail_reps[idx_r][0], f"Overlapping tail replacements: {tail_reps[idx_r - 1]} vs {tail_reps[idx_r]}"
    tail_reps_abs = [(old_mtl_end + rs, old_mtl_end + re_, rb) for rs, re_, rb in tail_reps]
    tail_work = apply_replacements_with_sizes(tail, tail_rel_objs, tail_reps)

    mroot_obj = [o for o in objs_t if o[4] == "MRoot"][0]
    mroot_end_rel_orig = mroot_obj[3] - old_mtl_end
    mroot_end_rel_work = mroot_end_rel_orig + (len(tail_work) - len(tail))
    old_table_start, p_ml_in_tail, old_tbl_cnt = _find_mroot_track_table(tail_work, mroot_end_rel_work)
    new_tbl_cnt = old_tbl_cnt + len(wav_infos)
    tail_delta = (len(tail_work) - len(tail)) + len(wav_infos) * 10
    tail_mut = bytearray(
        tail_work[: old_table_start - 2]
        + struct.pack(">H", new_tbl_cnt)
        + b"".join(struct.pack(">HQ", k + 1, 0) for k in range(new_tbl_cnt))
        + tail_work[p_ml_in_tail:]
    )

    parr_obj = [o for o in objs_t if o[4] == "PArrangement"][0]
    total_arch_delta = delta_mtl + tail_delta
    prefix_mut[mroot_obj[1] : mroot_obj[1] + 8] = struct.pack(">Q", (mroot_obj[3] - mroot_obj[2]) + total_arch_delta)
    prefix_mut[parr_obj[1] : parr_obj[1] + 8] = struct.pack(">Q", (parr_obj[3] - parr_obj[2]) + total_arch_delta)

    assembled = bytearray(bytes(prefix_mut) + new_tracks_bytes + bytes(tail_mut))
    _, objs_now, cross_now = parse_arch_objects(bytes(assembled))
    assert cross_now == 0, f"Template build crossings: {cross_now}"

    new_first_conc = {}
    new_ep_sz_off = None
    for o in objs_now:
        if o[5] == "DEF" and o[4] in emitted_classes and o[4] not in new_first_conc:
            new_first_conc[o[4]] = o[6]
        if o[4] == "ElastiquePreset" and o[5] == "DEF" and new_ep_sz_off is None:
            new_ep_sz_off = o[1]

    for cname, ph_pat in ph_by_name.items():
        if cname not in new_first_conc:
            continue
        rep_pat = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
        pos_s = 0
        while True:
            hit = assembled.find(ph_pat, pos_s)
            if hit == -1:
                break
            assembled[hit : hit + 8] = rep_pat
            pos_s = hit + 8

    if new_ep_sz_off is not None:
        pos_s = 0
        rep_ep = struct.pack(">Q", new_ep_sz_off)
        while True:
            hit = assembled.find(ep_ph_bytes, pos_s)
            if hit == -1:
                break
            assembled[hit : hit + 8] = rep_ep
            pos_s = hit + 8

    _, old_p_ml_rel, _ = _find_mroot_track_table(tail, mroot_end_rel_orig)
    tbl_grow = len(wav_infos) * 10

    def _shift_tail_abs(abs_pos: int) -> int:
        s = abs_pos + delta_mtl
        for rs_a, re_a, rb_a in tail_reps_abs:
            if abs_pos >= re_a:
                s += len(rb_a) - (re_a - rs_a)
        if abs_pos >= old_mtl_end + old_p_ml_rel:
            s += tbl_grow
        return s

    for o in objs_t:
        if o[0] >= old_mtl_end and o[5] == "REF":
            if any(rs_a <= o[0] and o[3] <= re_a for rs_a, re_a, _ in tail_reps_abs):
                continue
            new_pos = _shift_tail_abs(o[0])
            if o[6] in tail_demoted_pos_to_name:
                cname = tail_demoted_pos_to_name[o[6]]
                assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
            elif o[6] >= old_mtl_end:
                new_tgt = _shift_tail_abs(o[6])
                assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_tgt)

    gte_root_def = [o for o in objs_now if o[4] == "GTreeEntry" and o[5] == "DEF"]
    assert gte_root_def, "Missing GTreeEntry DEF in PPool"
    gte_ref_rep = struct.pack(">Q", 0x8000000000000000 | gte_root_def[0][6])
    pos_g = 0
    while True:
        hit = assembled.find(gte_ref_ph, pos_g)
        if hit == -1:
            break
        assembled[hit : hit + 8] = gte_ref_rep
        pos_g = hit + 8

    tags_f, objs_f, cr_f = parse_arch_objects(bytes(assembled))
    assert cr_f == 0, f"Template final crossings: {cr_f}"
    for o in objs_f:
        if o[5] == "REF":
            assert o[6] < o[0], f"Forward REF {o[4]} @{o[0]:#x} -> {o[6]:#x}"

    ep_finals = [o for o in objs_f if o[4] == "ElastiquePreset"]
    _resolve_structural_pointers(assembled, objs_f, tags_f, ep_finals[0][1] if ep_finals else None)

    mt = [o for o in objs_f if o[4] == "MTempoTrackEvent"]
    if mt:
        b = mt[0][2]
        assembled[b + 4 : b + 8] = struct.pack(">f", 60.0 / float(bpm))
        assembled[b + 26 : b + 30] = struct.pack(">f", float(bpm))
        assembled[b + 30 : b + 34] = struct.pack(">I", 65536)
    ms = [o for o in objs_f if o[4] == "MSignatureTrackEvent"]
    if ms:
        sb = ms[0][2]
        assembled[sb + 8 : sb + 12] = struct.pack(">HH", ts_num, ts_den)

    sr0 = float(wav_infos[0]["sr"])
    p_as = [o for o in objs_f if o[4] == "PArrangeSetup"]
    if p_as:
        for cand_sr in (96000.0, 48000.0, 44100.0):
            old_sr_b = struct.pack(">f", cand_sr)
            pos_sr = bytes(assembled).find(old_sr_b, p_as[0][2], p_as[0][3])
            if pos_sr != -1:
                assembled[pos_sr : pos_sr + 4] = struct.pack(">f", sr0)
                break

    new_arch = bytes(assembled)
    validate_nuendo_arch(new_arch)
    arch1_pos = cs_t[arch1_idx][1]
    out = bytearray()
    out += b"RIF2"
    out += struct.pack(">Q", len(d_t) - len(a_t) + len(new_arch) - 16)
    out += d_t[12:16]
    out += d_t[16 : arch1_pos + 4]
    out += struct.pack(">Q", len(new_arch))
    out += new_arch
    out += d_t[arch1_pos + 12 + len(a_t) :]
    with open(out_path, "wb") as f:
        f.write(out)


def _build_reaper_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, ts_den: int, template_path: Optional[str] = None):
    sr = wav_infos[0]["sr"]
    new_tracks: list[str] = []
    for info in wav_infos:
        guid = "{" + str(uuid.uuid4()).upper() + "}"
        iguid = "{" + str(uuid.uuid4()).upper() + "}"
        pguid = "{" + str(uuid.uuid4()).upper() + "}"
        new_tracks += [
            f"  <TRACK {guid}\n",
            f'    NAME "{info["stem"]}"\n',
            "    PEAKCOL 16576\n",
            "    VOLPAN 1 0 -1 -1 1\n",
            "    MUTESOLO 0 0 0\n",
            "    IPHASE 0\n",
            "    ISBUS 0 0\n",
            "    MAINSEND 1 0\n",
            "    <ITEM\n",
            "      POSITION 0\n",
            f"      LENGTH {info['duration']:.6f}\n",
            "      SOFFS 0\n",
            f'      NAME "{info["stem"]}"\n',
            f"      IGUID {iguid}\n",
            f"      GUID {pguid}\n",
            "      <SOURCE WAVE\n",
            f'        FILE "{info["path"]}"\n',
            "      >\n",
            "    >\n",
            "  >\n",
        ]

    if template_path and os.path.isfile(template_path):
        with open(template_path, "r", encoding="utf-8", errors="replace") as f:
            raw_lines = f.readlines()
        out_lines: list[str] = []
        tempo_done = False
        sr_done = False
        last_close = -1
        for i, ln in enumerate(raw_lines):
            if ln.strip() == ">":
                last_close = i
        for i, ln in enumerate(raw_lines):
            if not tempo_done and re.match(r"^\s*TEMPO\s+", ln):
                out_lines.append(f"  TEMPO {bpm:.3f} {ts_num} {ts_den}\n")
                tempo_done = True
                continue
            if not sr_done and re.match(r"^\s*SAMPLERATE\s+", ln):
                out_lines.append(f"  SAMPLERATE {sr} 0 0\n")
                sr_done = True
                continue
            if i == last_close:
                out_lines.extend(new_tracks)
            out_lines.append(ln)
        if last_close == -1:
            out_lines.extend(new_tracks)
            out_lines.append(">\n")
        with open(out_path, "w", encoding="utf-8") as f:
            f.writelines(out_lines)
        return

    lines = [
        '<REAPER_PROJECT 0.1 "7.0" 1700000000\n',
        f"  SAMPLERATE {sr} 0 0\n",
        f"  TEMPO {bpm:.3f} {ts_num} {ts_den}\n",
    ] + new_tracks + [">\n"]
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _build_dawproject_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, ts_den: int, template_path: Optional[str] = None):
    extra_entries: list[tuple[str, bytes]] = []
    if template_path and os.path.isfile(template_path):
        with zipfile.ZipFile(template_path, "r") as zin:
            root = ET.fromstring(zin.read("project.xml"))
            for item in zin.infolist():
                if item.filename != "project.xml":
                    extra_entries.append((item.filename, zin.read(item.filename)))
        tr_el = root.find("Transport")
        if tr_el is None:
            tr_el = ET.SubElement(root, "Transport")
        t_node = tr_el.find("Tempo")
        if t_node is None:
            t_node = ET.SubElement(tr_el, "Tempo")
        t_node.set("value", f"{bpm:.3f}")
        t_node.set("unit", "bpm")
        ts_node = tr_el.find("TimeSignature")
        if ts_node is None:
            ts_node = ET.SubElement(tr_el, "TimeSignature")
        ts_node.set("numerator", str(ts_num))
        ts_node.set("denominator", str(ts_den))
        struct_el = root.find("Structure")
        if struct_el is None:
            struct_el = ET.SubElement(root, "Structure")
        master_ch = struct_el.find("./Channel[@role='master']")
        master_id = master_ch.get("id") if master_ch is not None and master_ch.get("id") else "id0"
        arr_el = root.find("Arrangement")
        if arr_el is None:
            arr_el = ET.SubElement(root, "Arrangement", {"id": "arr0", "timeUnit": "seconds"})
        lanes_root = arr_el.find("Lanes")
        if lanes_root is None:
            lanes_root = ET.SubElement(arr_el, "Lanes", {"id": "lanes0"})
        id_prefix = f"pg_{uuid.uuid4().hex[:6]}_"
    else:
        root = ET.Element("Project", {"version": "1.0"})
        ET.SubElement(root, "Application", {"name": "Porgan", "version": "2.2"})
        tr_el = ET.SubElement(root, "Transport")
        ET.SubElement(tr_el, "Tempo", {"value": f"{bpm:.3f}", "unit": "bpm"})
        ET.SubElement(tr_el, "TimeSignature", {"numerator": str(ts_num), "denominator": str(ts_den)})
        struct_el = ET.SubElement(root, "Structure")
        ET.SubElement(struct_el, "Channel", {"role": "master", "audioChannels": "2", "id": "id0", "name": "Master"})
        arr_el = ET.SubElement(root, "Arrangement", {"id": "arr0", "timeUnit": "seconds"})
        lanes_root = ET.SubElement(arr_el, "Lanes", {"id": "lanes0"})
        master_id = "id0"
        id_prefix = ""
        extra_entries = [("metadata.xml", b"<MetaData/>")]

    for idx, info in enumerate(wav_infos, start=1):
        tr_id = f"{id_prefix}tr{idx}"
        ch_id = f"{id_prefix}ch{idx}"
        tr = ET.SubElement(struct_el, "Track", {"contentType": "audio", "loaded": "true", "id": tr_id, "name": info["stem"]})
        ET.SubElement(tr, "Channel", {"role": "regular", "audioChannels": str(info["channels"]), "destination": master_id, "id": ch_id, "name": info["stem"]})
        ln = ET.SubElement(lanes_root, "Lanes", {"track": tr_id, "id": f"{id_prefix}ln{idx}"})
        cls = ET.SubElement(ln, "Clips", {"id": f"{id_prefix}cls{idx}"})
        cl = ET.SubElement(cls, "Clip", {"id": f"{id_prefix}cl{idx}", "name": info["stem"], "time": "0.0", "duration": f"{info['duration']:.6f}", "playStart": "0.0"})
        au = ET.SubElement(cl, "Audio", {"id": f"{id_prefix}au{idx}", "sampleRate": str(info["sr"]), "channels": str(info["channels"]), "duration": f"{info['duration']:.6f}"})
        ET.SubElement(au, "File", {"path": info["path"]})

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
        for fname, content in extra_entries:
            zf.writestr(fname, content)


def _build_ableton_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, ts_den: int, template_path: Optional[str] = None):
    if template_path and os.path.isfile(template_path):
        with gzip.open(template_path, "rb") as f:
            root = ET.fromstring(f.read())
        ls = root.find("LiveSet")
        if ls is None:
            ls = ET.SubElement(root, "LiveSet")
        mt = ls.find("MasterTrack")
        if mt is None:
            mt = ET.SubElement(ls, "MasterTrack")
        dc_m = mt.find("DeviceChain") or ET.SubElement(mt, "DeviceChain")
        mx = dc_m.find("Mixer") or ET.SubElement(dc_m, "Mixer")
        tmp_el = mx.find("Tempo") or ET.SubElement(mx, "Tempo")
        man_el = tmp_el.find("Manual") or ET.SubElement(tmp_el, "Manual")
        man_el.set("Value", f"{bpm:.2f}")
        tr_el = ls.find("Tracks")
        if tr_el is None:
            tr_el = ET.SubElement(ls, "Tracks")
        max_id = 100
        for el in root.iter():
            vid = el.get("Id")
            if vid and vid.isdigit():
                max_id = max(max_id, int(vid))
        np_el = ls.find("NextPointeeId")
        if np_el is not None and (np_el.get("Value") or "").isdigit():
            max_id = max(max_id, int(np_el.get("Value")))
        else:
            np_el = ET.SubElement(ls, "NextPointeeId")
        base_id = max_id + 10
        np_el.set("Value", str(base_id + len(wav_infos) * 10 + 100))
    else:
        root = ET.Element("Ableton", {"MajorVersion": "5", "MinorVersion": "11.0_433"})
        ls = ET.SubElement(root, "LiveSet")
        ET.SubElement(ls, "NextPointeeId", {"Value": str(len(wav_infos) * 10 + 100)})
        mt = ET.SubElement(ls, "MasterTrack")
        mx = ET.SubElement(ET.SubElement(mt, "DeviceChain"), "Mixer")
        ET.SubElement(ET.SubElement(mx, "Tempo"), "Manual", {"Value": f"{bpm:.2f}"})
        rts = ET.SubElement(ET.SubElement(ET.SubElement(mx, "TimeSignature"), "TimeSignatures"), "RemoteableTimeSignature")
        ET.SubElement(rts, "Numerator", {"Value": str(ts_num)})
        ET.SubElement(rts, "Denominator", {"Value": str(ts_den)})
        tr_el = ET.SubElement(ls, "Tracks")
        base_id = 0

    bps = bpm / 60.0
    for idx, info in enumerate(wav_infos, start=1):
        at = ET.SubElement(tr_el, "AudioTrack", {"Id": str(base_id + idx)})
        nm = ET.SubElement(at, "Name")
        ET.SubElement(nm, "EffectiveName", {"Value": info["stem"]})
        ET.SubElement(nm, "UserName", {"Value": info["stem"]})
        ET.SubElement(at, "Color", {"Value": "0"})
        ET.SubElement(at, "TrackGroupId", {"Value": "-1"})
        dc = ET.SubElement(at, "DeviceChain")
        aor = ET.SubElement(dc, "AudioOutputRouting")
        ET.SubElement(aor, "Target", {"Value": "AudioOut/Master"})
        evs = ET.SubElement(ET.SubElement(ET.SubElement(ET.SubElement(dc, "MainSequencer"), "Sample"), "ArrangerAutomation"), "Events")
        ac = ET.SubElement(evs, "AudioClip", {"Id": str(base_id + len(wav_infos) + idx + 10), "Time": "0"})
        ET.SubElement(ac, "Name", {"Value": info["stem"]})
        ET.SubElement(ac, "CurrentStart", {"Value": "0"})
        ET.SubElement(ac, "CurrentEnd", {"Value": f"{info['duration'] * bps:.6f}"})
        ET.SubElement(ac, "Color", {"Value": "0"})
        fref = ET.SubElement(ET.SubElement(ac, "SampleRef"), "FileRef")
        ET.SubElement(fref, "Name", {"Value": info["filename"]})
        ET.SubElement(fref, "Path", {"Value": info["path"]})

    with gzip.open(out_path, "wb") as f:
        f.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def _build_waveform_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, ts_den: int, template_path: Optional[str] = None):
    if template_path and os.path.isfile(template_path):
        root = ET.parse(template_path).getroot()
        ts = root.find("TEMPOSEQUENCE") or ET.SubElement(root, "TEMPOSEQUENCE")
        t_el = ts.find("TEMPO") or ET.SubElement(ts, "TEMPO", {"startBeat": "0.0"})
        t_el.set("bpm", f"{bpm:.3f}")
        s_el = ts.find("TIMESIG") or ET.SubElement(ts, "TIMESIG", {"startBeat": "0.0"})
        s_el.set("numerator", str(ts_num))
        s_el.set("denominator", str(ts_den))
        max_id = 100
        for el in root.iter():
            vid = el.get("id")
            if vid and vid.isdigit():
                max_id = max(max_id, int(vid))
        nid = max_id + 10
    else:
        root = ET.Element("EDIT")
        ts = ET.SubElement(root, "TEMPOSEQUENCE")
        ET.SubElement(ts, "TEMPO", {"startBeat": "0.0", "bpm": f"{bpm:.3f}"})
        ET.SubElement(ts, "TIMESIG", {"numerator": str(ts_num), "denominator": str(ts_den), "startBeat": "0.0"})
        nid = 100
    for info in wav_infos:
        tr = ET.SubElement(root, "TRACK", {"id": str(nid), "name": info["stem"]})
        nid += 1
        ET.SubElement(
            tr,
            "AUDIOCLIP",
            {
                "id": str(nid),
                "name": info["stem"],
                "source": info["path"],
                "start": "0",
                "length": f"{info['duration']:.6f}",
                "offset": "0",
            },
        )
        nid += 1
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def _build_ardour_base(wav_infos: list[dict], out_path: str, bpm: float, ts_num: int, ts_den: int, template_path: Optional[str] = None):
    sr = wav_infos[0]["sr"]
    if template_path and os.path.isfile(template_path):
        root = ET.parse(template_path).getroot()
        root.set("name", os.path.splitext(os.path.basename(out_path))[0])
        tm = root.find("TempoMap") or ET.SubElement(root, "TempoMap")
        t_el = tm.find("Tempo") or ET.SubElement(tm, "Tempo", {"note-type": "4"})
        t_el.set("beats-per-minute", f"{bpm:.3f}")
        m_el = tm.find("Meter") or ET.SubElement(tm, "Meter")
        m_el.set("divisions-per-bar", str(ts_num))
        m_el.set("note-type", str(ts_den))
        srcs = root.find("Sources") or ET.SubElement(root, "Sources")
        pls = root.find("Playlists") or ET.SubElement(root, "Playlists")
        routes = root.find("Routes") or ET.SubElement(root, "Routes")
        max_id = 100
        for el in root.iter():
            vid = el.get("id")
            if vid and vid.isdigit():
                max_id = max(max_id, int(vid))
        start_idx = max_id + 10
    else:
        root = ET.Element("Session", {"sample-rate": str(sr), "name": os.path.splitext(os.path.basename(out_path))[0]})
        tm = ET.SubElement(root, "TempoMap")
        ET.SubElement(tm, "Tempo", {"beats-per-minute": f"{bpm:.3f}", "note-type": "4"})
        ET.SubElement(tm, "Meter", {"divisions-per-bar": str(ts_num), "note-type": str(ts_den)})
        srcs = ET.SubElement(root, "Sources")
        pls = ET.SubElement(root, "Playlists")
        routes = ET.SubElement(root, "Routes")
        m = ET.SubElement(routes, "Route", {"id": "1", "name": "Master"})
        ET.SubElement(m, "PresentationInfo", {"order": "0", "flags": "MasterOut"})
        start_idx = 2

    for offset, info in enumerate(wav_infos):
        idx = start_idx + offset
        sid = f"src_{idx}"
        pid = f"pl_{idx}"
        ET.SubElement(srcs, "Source", {"id": sid, "name": info["path"]})
        ET.SubElement(routes, "Route", {"id": str(idx), "name": info["stem"], "playlist-id": pid}).append(
            ET.Element("PresentationInfo", {"order": str(idx - 1), "color": "0"})
        )
        pl = ET.SubElement(pls, "Playlist", {"id": pid, "name": info["stem"]})
        ET.SubElement(
            pl,
            "Region",
            {
                "id": str(1000 + idx),
                "name": info["stem"],
                "source-0": sid,
                "position": "0",
                "start": "0",
                "length": str(info["total_frames"]),
            },
        )
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)


def create_projects_from_multitrack(
    inputs: list[str],
    target_daws: list[str],
    out_dir: Optional[str] = None,
    project_name: Optional[str] = None,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    bpm_override: Optional[float] = None,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
    create_subfolder: bool = False,
    copy_audio: bool = False,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
    template_paths: Optional[dict[str, str]] = None,
) -> dict:
    if not target_daws:
        raise ValueError("Chưa chọn DAW đích nào để tạo project.")

    wav_infos, def_out_dir, def_proj_name = collect_multitrack_wavs(inputs)
    final_proj_name = sanitize_project_name(project_name or def_proj_name)
    final_out_dir = resolve_multitrack_output_dir(
        out_dir,
        def_out_dir,
        final_proj_name,
        create_subfolder=create_subfolder,
    )
    os.makedirs(final_out_dir, exist_ok=True)

    any_convert = any(bool(info.get("needs_conversion")) or needs_wav_conversion(info["path"]) for info in wav_infos)
    audio_dst_dir: Optional[str] = None
    copy_verified: Optional[dict] = None
    converted_count = 0
    if copy_audio or any_convert:
        audio_dst_dir = os.path.join(final_out_dir, "Audio")
        os.makedirs(audio_dst_dir, exist_ok=True)
        used_dst_names: set[str] = set()
        copied_count = 0
        copied_bytes = 0
        for info in wav_infos:
            src = os.path.abspath(info["path"])
            needs_conv = bool(info.get("needs_conversion")) or needs_wav_conversion(src)
            if needs_conv:
                base_stem = sanitize_project_name(info["stem"])
                dst_name = f"{base_stem}.wav"
                idx_dup = 2
                while dst_name.lower() in used_dst_names:
                    dst_name = f"{base_stem}_{idx_dup}.wav"
                    idx_dup += 1
                used_dst_names.add(dst_name.lower())
                dst = os.path.abspath(os.path.join(audio_dst_dir, dst_name))
                convert_audio_to_wav(src, dst)
                meta = read_wav_metadata(dst)
                if meta is None:
                    raise RuntimeError(f"Converted WAV header unreadable for '{dst_name}'.")
                info.update(meta)
                info["path"] = dst
                info["filename"] = dst_name
                info["needs_conversion"] = False
                converted_count += 1
                if copy_audio:
                    copied_count += 1
                    copied_bytes += os.path.getsize(dst)
            elif copy_audio:
                src_bytes = os.path.getsize(src)
                dst_name = info["filename"]
                if dst_name.lower() in used_dst_names:
                    dst_name = f"{sanitize_project_name(info['stem'])}.wav"
                used_dst_names.add(dst_name.lower())
                dst = os.path.abspath(os.path.join(audio_dst_dir, dst_name))
                if os.path.normcase(src) != os.path.normcase(dst):
                    shutil.copy2(src, dst)
                if not os.path.isfile(dst) or os.path.getsize(dst) != src_bytes:
                    raise RuntimeError(f"Audio copy verification failed for '{dst_name}'.")
                copied_count += 1
                copied_bytes += src_bytes
                info["path"] = dst
                info["filename"] = dst_name
        if copy_audio:
            copy_verified = {"files": copied_count, "bytes": copied_bytes}

    wav_paths = [w["path"] for w in wav_infos]
    if bpm_override is not None and 20.0 <= bpm_override <= 300.0:
        bpm = round(float(bpm_override), 2)
        bpm_source = "manual"
    else:
        bpm, score = detect_bpm_from_wavs(wav_paths)
        bpm_source = f"auto (score={score:.2f})" if score > 0.02 else "default"

    cfg = silence_cfg or SilenceConfig(enabled=True)
    # Disable re-detection inside organize_* since BPM is already resolved here
    cfg_run = SilenceConfig(
        enabled=cfg.enabled,
        threshold_db=cfg.threshold_db,
        min_silence_sec=cfg.min_silence_sec,
        pad_pre_sec=cfg.pad_pre_sec,
        pad_post_sec=cfg.pad_post_sec,
        align_window_sec=cfg.align_window_sec,
        fade_in_ms=cfg.fade_in_ms,
        fade_out_ms=cfg.fade_out_ms,
        hop_sec=cfg.hop_sec,
        grid_snap=cfg.grid_snap,
        auto_tempo=False,
        bpm_override=None,
    )

    # Compute Song Structure markers ONCE for all target DAWs
    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers:
        wav_items_mt = [
            {"wav_path": w["path"], "bus": classify_track(w["stem"], group_vocals=group_vocals) or "FX BUS", "name": w["stem"]}
            for w in wav_infos
        ]
        markers_list = [
            s.to_dict()
            for s in analyze_song_structure(
                wav_items_mt, bpm, time_sig_num, time_sig_den, arrangement_mode="aligned_stems"
            ).sections
        ]

    tmpl_map = {str(k).strip().lower(): str(v).strip() for k, v in (template_paths or {}).items() if v}
    outputs: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for key in target_daws:
            k = key.strip().lower()
            if k not in TARGET_DAWS:
                raise ValueError(f"DAW đích không hỗ trợ: {key}")
            label, ext = TARGET_DAWS[k]
            tmp_base = os.path.join(tmp, f"{final_proj_name}{ext}")
            out_path = os.path.join(final_out_dir, f"{final_proj_name}_Organized{ext}")
            tmpl_path = tmpl_map.get(k)
            if tmpl_path and not os.path.isfile(tmpl_path):
                tmpl_path = None

            if k in ("nuendo", "cubase"):
                for sub in ("Audio", "Images"):
                    os.makedirs(os.path.join(final_out_dir, sub), exist_ok=True)
                if tmpl_path:
                    _build_nuendo_from_template(
                        tmpl_path,
                        wav_infos,
                        tmp_base,
                        bpm,
                        time_sig_num,
                        time_sig_den,
                        project_doc_path=out_path,
                    )
                else:
                    _build_nuendo_base(
                        wav_infos,
                        tmp_base,
                        bpm,
                        time_sig_num,
                        time_sig_den,
                        project_doc_path=out_path,
                    )
                res = organize_cubase_nuendo(
                    tmp_base,
                    out_path,
                    color_children=color_children,
                    group_vocals=group_vocals,
                    silence_cfg=cfg_run,
                    detect_markers=detect_markers,
                    markers_override=markers_list,
                    preserve_empty_tracks=bool(tmpl_path),
                )
                if k == "cubase":
                    res["daw"] = "Cubase (.cpr)"
            elif k == "flstudio":
                _build_flp_base(wav_infos, tmp_base, bpm, time_sig_num, template_path=tmpl_path)
                res = organize_flstudio(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)
            elif k == "reaper":
                _build_reaper_base(wav_infos, tmp_base, bpm, time_sig_num, time_sig_den, template_path=tmpl_path)
                res = organize_reaper(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)
            elif k == "dawproject":
                _build_dawproject_base(wav_infos, tmp_base, bpm, time_sig_num, time_sig_den, template_path=tmpl_path)
                res = organize_dawproject(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)
            elif k == "ableton":
                _build_ableton_base(wav_infos, tmp_base, bpm, time_sig_num, time_sig_den, template_path=tmpl_path)
                res = organize_ableton(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)
            elif k == "waveform":
                _build_waveform_base(wav_infos, tmp_base, bpm, time_sig_num, time_sig_den, template_path=tmpl_path)
                res = organize_waveform(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)
            elif k == "ardour":
                _build_ardour_base(wav_infos, tmp_base, bpm, time_sig_num, time_sig_den, template_path=tmpl_path)
                res = organize_ardour(tmp_base, out_path, color_children=color_children, group_vocals=group_vocals, silence_cfg=cfg_run, detect_markers=detect_markers, markers_override=markers_list)

            if tmpl_path:
                res["template_used"] = tmpl_path
            outputs.append(res)

    return {
        "bpm": bpm,
        "bpm_source": bpm_source,
        "wav_count": len(wav_infos),
        "converted_count": converted_count,
        "out_dir": final_out_dir,
        "project_name": final_proj_name,
        "audio_copied": copy_audio,
        "copy_verified": copy_verified,
        "audio_dir": audio_dst_dir if audio_dst_dir else os.path.dirname(wav_infos[0]["path"]),
        "markers": markers_list,
        "outputs": outputs,
    }
