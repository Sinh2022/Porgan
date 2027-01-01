import math
import os
import re
import shutil
import struct
import sys
from collections import Counter
from typing import Any, Optional

from engine.dsp.silence import SilenceConfig, compute_group_aligned_segments, is_generic_track_name
from engine.dsp.structure import detect_song_structure
from engine.dsp.tempo import resolve_project_tempo
from engine.core.classifier import (
    classify_track,
    get_active_bus_definitions,
    get_active_bus_map,
    is_track_excluded,
)
from engine.core.resources import resource_path

# Offsets of the 9 base class tags inside the reference grp_template.bin
_REF_BASE_MAP = {
    0x0001DB: "MDeviceTrackEvent",
    0x0000E7: "MListNode",
    0x000270: "UTextEditorBuffer",
    0x0002CB: "PTrackIconData",
    0x0003C5: "MTrack",
    0x000419: "MAutomationNode",
    0x000463: "MAutomationTrackEvent",
    0x0004A9: "MAutoListNode",
    0x0004E5: "MAutomationTrack",
}


# resource_path imported & re-exported from engine.core.resources


def load_rif2_chunks(path: str):
    with open(path, "rb") as f:
        data = f.read()
    if data[0:4] != b"RIF2" or data[12:16] not in (b"NUND", b"CPRS"):
        raise ValueError("File không đúng định dạng Nuendo/Cubase RIF2 (.npr / .cpr).")
    rif_sz = struct.unpack(">Q", data[4:12])[0]
    if rif_sz != len(data) - 16:
        raise ValueError(f"Header RIF2 size không khớp ({rif_sz} != {len(data) - 16}).")
    pos = 16
    chunks = []
    while pos < len(data):
        tag = data[pos : pos + 4]
        sz = struct.unpack(">Q", data[pos + 4 : pos + 12])[0]
        chunks.append((tag, pos, sz, data[pos + 12 : pos + 12 + sz]))
        pos += 12 + sz
    if pos != len(data):
        raise ValueError("Cấu trúc chunk RIF2 bị lệch EOF.")
    return data, chunks


def parse_arch_tags(arch: bytes):
    base_tags = {}
    i = 0
    while True:
        idx = arch.find(b"\xff\xff\xff\xff\xff\xff\xff\xfe", i)
        if idx == -1:
            break
        if idx + 14 <= len(arch):
            nlen = struct.unpack(">I", arch[idx + 8 : idx + 12])[0]
            if 2 <= nlen <= 100 and idx + 12 + nlen + 2 <= len(arch):
                raw = arch[idx + 12 : idx + 12 + nlen]
                if raw[-1] == 0 and all(33 <= b <= 126 for b in raw[:-1]):
                    name = raw[:-1].decode("ascii")
                    ver = struct.unpack(">H", arch[idx + 12 + nlen : idx + 14 + nlen])[0]
                    base_tags[idx] = ("BASE", name, ver, idx + 14 + nlen)
        i = idx + 1

    base_nexts = {v[3]: k for k, v in base_tags.items()}
    tags = dict(base_tags)

    i = 0
    while True:
        idx = arch.find(b"\xff\xff\xff\xff\xff\xff\xff\xff", i)
        if idx == -1:
            break
        if idx + 14 <= len(arch):
            nlen = struct.unpack(">I", arch[idx + 8 : idx + 12])[0]
            if 2 <= nlen <= 100 and idx + 12 + nlen + 2 <= len(arch):
                raw = arch[idx + 12 : idx + 12 + nlen]
                if raw[-1] == 0 and all(33 <= b <= 126 for b in raw[:-1]):
                    name = raw[:-1].decode("ascii")
                    ver = struct.unpack(">H", arch[idx + 12 + nlen : idx + 14 + nlen])[0]
                    is_fp = (
                        idx not in base_nexts
                        and idx >= 4
                        and arch[idx - 3 : idx] == b"\x00\x00\x01"
                        and 32 <= arch[idx - 4] <= 126
                    )
                    if not is_fp:
                        tags[idx] = ("CONC", name, ver, idx + 14 + nlen)
        i = idx + 1
    return base_nexts, tags


def parse_arch_objects(arch: bytes):
    base_nexts, tags = parse_arch_tags(arch)

    objs = []
    for pos in sorted(tags):
        k, nm, v, np = tags[pos]
        if k == "CONC":
            start = pos
            while start in base_nexts:
                start = base_nexts[start]
            sz = struct.unpack(">Q", arch[np : np + 8])[0]
            if np + 8 + sz <= len(arch):
                objs.append((start, np, np + 8, np + 8 + sz, nm, "DEF", pos))

    i = 0
    while True:
        idx = arch.find(b"\x80\x00\x00\x00\x00", i)
        if idx == -1:
            break
        if idx + 16 <= len(arch):
            val = struct.unpack(">Q", arch[idx : idx + 8])[0]
            target = val & 0x7FFFFFFFFFFFFFFF
            if target != 0 and target in tags:
                sz = struct.unpack(">Q", arch[idx + 8 : idx + 16])[0]
                bend = idx + 16 + sz
                if bend <= len(arch):
                    objs.append((idx, idx + 8, idx + 16, bend, tags[target][1], "REF", target))
        i = idx + 1

    objs.sort(key=lambda x: (x[0], -x[3]))

    stack = []
    crossings = 0
    for o in objs:
        start, sz_off, bstart, bend, nm, kind, tgt = o
        while stack and stack[-1][3] <= start:
            stack.pop()
        if stack:
            p = stack[-1]
            if not (p[2] <= start and bend <= p[3]):
                crossings += 1
        stack.append(o)

    return tags, objs, crossings


def apply_replacements_with_sizes(blob: bytes, objs_rel, replacements):
    reps = sorted(replacements, key=lambda r: r[0])
    for idx in range(len(reps) - 1):
        assert reps[idx][1] <= reps[idx + 1][0], f"Overlapping replacements: {reps[idx]} vs {reps[idx+1]}"

    buf = bytearray(blob)
    for start, sz_off, bstart, bend, nm, kind, tgt in objs_rel:
        delta = 0
        removed = False
        for rs, re_, rb in reps:
            if rs <= start and bend <= re_:
                removed = True
                break
            if (rs == re_ and bstart <= rs < bend) or (rs < re_ and bstart <= rs and re_ <= bend):
                delta += len(rb) - (re_ - rs)
            elif rs < bend and re_ > bstart and not (rs <= start and re_ <= bstart):
                assert (re_ <= bstart) or (rs >= bend), (
                    f"Replacement [{rs:#x},{re_:#x}) crosses {nm} [{bstart:#x},{bend:#x})"
                )
        if not removed and delta != 0:
            old_sz = struct.unpack(">Q", buf[sz_off : sz_off + 8])[0]
            assert old_sz == bend - bstart
            buf[sz_off : sz_off + 8] = struct.pack(">Q", old_sz + delta)

    parts = []
    cur = 0
    for rs, re_, rb in reps:
        parts.append(buf[cur:rs])
        parts.append(rb)
        cur = re_
    parts.append(buf[cur:])
    return b"".join(parts)


def get_track_name(arch: bytes, objs, track_obj) -> str:
    bs, be = track_obj[2], track_obj[3]
    mlns = [o for o in objs if bs <= o[0] and o[3] <= be and o[4] == "MListNode"]
    assert mlns, f"No MListNode in {track_obj[4]} @{track_obj[0]:#x}"
    mln = mlns[0]
    slen = struct.unpack(">I", arch[mln[2] : mln[2] + 4])[0]
    raw = arch[mln[2] + 4 : mln[2] + 4 + slen]
    if raw.endswith(b"\x00\xef\xbb\xbf"):
        return raw[:-4].decode("utf-8", errors="replace")
    return raw.rstrip(b"\x00").decode("utf-8", errors="replace")


def collect_u64_attr_values(buf: bytes, key: bytes) -> set[int]:
    pat = struct.pack(">I", len(key) + 1) + key + b"\x00\x00\x01"
    vals = set()
    i = 0
    while True:
        p = buf.find(pat, i)
        if p == -1:
            break
        vals.add(struct.unpack(">Q", buf[p + len(pat) : p + len(pat) + 8])[0])
        i = p + 1
    return vals


def apply_track_color(track_blob: bytes, track_rel_objs, color_idx: int) -> bytes:
    """Set or insert braF color attribute on an MAudioTrackEvent."""
    mln = [o for o in track_rel_objs if o[4] == "MListNode"][0]
    mat_list = [o for o in track_rel_objs if o[4] == "MAudioTrack"]
    search_end = mat_list[0][0] if mat_list else len(track_blob)

    p_braf = track_blob.find(b"braF\x00\x01", mln[3], search_end)
    if p_braf != -1:
        mut = bytearray(track_blob)
        mut[p_braf + 6 : p_braf + 14] = struct.pack(">Q", color_idx)
        return bytes(mut)

    # Insert braF after attr_count (4 bytes at mln[3])
    attr_cnt = struct.unpack(">I", track_blob[mln[3] : mln[3] + 4])[0]
    ins_pos = mln[3] + 4
    ins_bytes = b"braF\x00\x01" + struct.pack(">Q", color_idx)
    reps = [
        (mln[3], mln[3] + 4, struct.pack(">I", attr_cnt + 1)),
        (ins_pos, ins_pos, ins_bytes),
    ]
    return apply_replacements_with_sizes(track_blob, track_rel_objs, reps)


def discover_base_offsets(tags: dict, objs: list) -> dict[str, int]:
    """Locate base class tag offsets in the target project's ARCH1."""
    wanted = {
        "MFolderTrack",
        "MTrackList",
        "MDeviceTrackEvent",
        "MListNode",
        "UTextEditorBuffer",
        "PTrackIconData",
        "MTrack",
        "MAutomationNode",
        "MAutomationTrackEvent",
        "MAutoListNode",
        "MAutomationTrack",
    }
    found: dict[str, int] = {}
    for pos, (kind, name, ver, np) in sorted(tags.items()):
        if name in wanted and name not in found:
            found[name] = pos
    missing = wanted - set(found.keys())
    if missing:
        raise ValueError(f"Thiếu base class trong project Cubase/Nuendo: {sorted(missing)}")
    return found


def remap_template_class_refs(tmpl: bytes, ref_map: dict[int, str], target_base_offs: dict[str, int]) -> bytes:
    """Remap class REF offsets in a binary template to match the target project's base offsets."""
    mut = bytearray(tmpl)
    for old_off, cname in ref_map.items():
        new_off = target_base_offs[cname]
        if old_off == new_off:
            continue
        old_pat = struct.pack(">Q", 0x8000000000000000 | old_off)
        new_pat = struct.pack(">Q", 0x8000000000000000 | new_off)
        i = 0
        while True:
            p = mut.find(old_pat, i)
            if p == -1:
                break
            mut[p : p + 8] = new_pat
            i = p + 8
    return bytes(mut)


def build_group_channel(
    grp_tmpl_remapped: bytes,
    target_base_offs: dict[str, int],
    folder_name: str,
    id_string: str,
    color_idx: int,
    own_input_bus_uid: int,
    recorder_bus_uid: int,
    stereo_out_uid: int,
    alloc_rtid,
    alloc_cvport,
    alloc_qc,
) -> bytes:
    valid_targets = set(target_base_offs.values())
    grp_objs = []
    i = 0
    while True:
        idx = grp_tmpl_remapped.find(b"\x80\x00\x00\x00\x00", i)
        if idx == -1:
            break
        val = struct.unpack(">Q", grp_tmpl_remapped[idx : idx + 8])[0]
        tgt = val & 0x7FFFFFFFFFFFFFFF
        if tgt in valid_targets and idx + 16 <= len(grp_tmpl_remapped):
            sz = struct.unpack(">Q", grp_tmpl_remapped[idx + 8 : idx + 16])[0]
            if idx + 16 + sz <= len(grp_tmpl_remapped):
                cname = next(k for k, v in target_base_offs.items() if v == tgt)
                grp_objs.append((idx, idx + 8, idx + 16, idx + 16 + sz, cname, "REF", tgt))
        i = idx + 1
    grp_objs.sort(key=lambda x: (x[0], -x[3]))
    assert len(grp_objs) == 9, f"Expected 9 objects in GRP_TEMPLATE, got {len(grp_objs)}"

    replacements = []
    old_str = b"\x00\x00\x00\x0cBASS BUS\x00\xef\xbb\xbf"
    nb = folder_name.encode("utf-8")
    new_str = struct.pack(">I", len(nb) + 4) + nb + b"\x00\xef\xbb\xbf"
    i = 0
    str_cnt = 0
    while True:
        p = grp_tmpl_remapped.find(old_str, i)
        if p == -1:
            break
        replacements.append((p, p + len(old_str), new_str))
        str_cnt += 1
        i = p + 1
    assert str_cnt == 4

    old_id = b"\x00\x00\x00\x0fGroupChannel 8\x00"
    ib = id_string.encode("ascii")
    new_id = struct.pack(">I", len(ib) + 1) + ib + b"\x00"
    p_id = grp_tmpl_remapped.find(old_id)
    assert p_id != -1 and grp_tmpl_remapped.count(old_id) == 1
    replacements.append((p_id, p_id + len(old_id), new_id))

    buf = apply_replacements_with_sizes(grp_tmpl_remapped, grp_objs, replacements)
    mut = bytearray(buf)

    p_braf = mut.find(b"braF\x00\x01")
    assert p_braf != -1
    mut[p_braf + 6 : p_braf + 14] = struct.pack(">Q", color_idx)

    p_own = mut.find(b"OwnInputBus")
    p_own_uid = mut.find(b"Bus UID\x00\x00\x01", p_own, p_own + 120)
    mut[p_own_uid + 10 : p_own_uid + 18] = struct.pack(">Q", own_input_bus_uid)

    p_rec = mut.find(b"RecorderBus")
    p_rec_uid = mut.find(b"Bus UID\x00\x00\x01", p_rec, p_rec + 120)
    mut[p_rec_uid + 10 : p_rec_uid + 18] = struct.pack(">Q", recorder_bus_uid)

    obv_prefix = b"OutputBusValue\x00\x00\x02\x00\x06\x00\x00\x00\x01\x00\x00\x00\x06Value\x00\x00\x01"
    p_obv = mut.find(obv_prefix)
    assert p_obv != -1
    v_off = p_obv + len(obv_prefix)
    mut[v_off : v_off + 8] = struct.pack(">Q", stereo_out_uid)

    rt_pat = b"\x00\x00\x00\nRuntimeID\x00\x00\x01"
    i = 0
    while True:
        p = mut.find(rt_pat, i)
        if p == -1:
            break
        mut[p + len(rt_pat) : p + len(rt_pat) + 8] = struct.pack(">Q", alloc_rtid())
        i = p + len(rt_pat) + 8

    cv_pat = b"\x00\x00\x00\tCVPortID\x00\x00\x01"
    i = 0
    while True:
        p = mut.find(cv_pat, i)
        if p == -1:
            break
        mut[p + len(cv_pat) : p + len(cv_pat) + 8] = struct.pack(">Q", alloc_cvport())
        i = p + len(cv_pat) + 8

    cma_pat = b"\x00\x00\x00\x08CmArray\x00"
    p_cma = mut.find(cma_pat)
    mut[p_cma + len(cma_pat) : p_cma + len(cma_pat) + 8] = struct.pack(">Q", alloc_qc())

    qc_pat = b"\x00\x00\x00\x13QCDestinationValue\x00"
    i = 0
    while True:
        p = mut.find(qc_pat, i)
        if p == -1:
            break
        mut[p + len(qc_pat) : p + len(qc_pat) + 8] = struct.pack(">Q", alloc_qc())
        i = p + len(qc_pat) + 8

    matrk_ref = struct.pack(">Q", 0x8000000000000000 | target_base_offs["MAutomationTrack"])
    p_matrk = mut.find(matrk_ref)
    assert p_matrk != -1
    mut[p_matrk + 17] = 0

    return bytes(mut)


def _find_chunk_indices(chunks):
    arch1_idx = None
    dev_idx = None
    for i in range(0, len(chunks) - 1, 2):
        root_payload = chunks[i][3]
        if b"Arrangement1" in root_payload or b"PArrangement" in root_payload:
            arch1_idx = i + 1
        elif b"Devices" in root_payload:
            dev_idx = i + 1
    if arch1_idx is None or dev_idx is None:
        raise ValueError("Không tìm thấy chunk Arrangement1 hoặc Devices trong file .npr/.cpr.")
    return arch1_idx, dev_idx


def _discover_stereo_out_uid(dev: bytes, arch: bytes, objs: list) -> int:
    p_so = dev.find(b"Stereo Out\x00\xef\xbb\xbf")
    if p_so != -1:
        pu = dev.find(b"Bus UID\x00\x00\x01", p_so, p_so + 80)
        if pu != -1:
            return struct.unpack(">Q", dev[pu + 10 : pu + 18])[0]
    obv_prefix = b"OutputBusValue\x00\x00\x02\x00\x06\x00\x00\x00\x01\x00\x00\x00\x06Value\x00\x00\x01"
    vals = []
    for o in objs:
        if o[4] == "MAudioTrackEvent":
            p = arch.find(obv_prefix, o[2], o[3])
            if p != -1:
                vals.append(struct.unpack(">Q", arch[p + len(obv_prefix) : p + len(obv_prefix) + 8])[0])
    if vals:
        return Counter(vals).most_common(1)[0][0]
    return 6


_PH_FADE_IN = struct.pack(">Q", 0x80000000007777A1)
_PH_FADE_OUT = struct.pack(">Q", 0x80000000007777A2)
_PH_LIN_INTERP = struct.pack(">Q", 0x80000000007777A3)
_PH_PAC_PTR = struct.pack(">Q", 0x80000000007777A4)
_PH_MAE_PTR = struct.pack(">Q", 0x80000000007777A5)
_PH_VCN_PTR = struct.pack(">Q", 0x80000000007777A6)
_PH_MARKER_EV = struct.pack(">Q", 0x80000000007777B1)
_PH_FATTR_REF = struct.pack(">Q", 0x80000000007777B2)
_PH_MARKER_TRK_SZ = struct.pack(">Q", 0x99999999997777B3)
_PH_MAN_LANE_PREFIX = 0x99999999

_TAG_MFADE_BASE = b"\xff\xff\xff\xff\xff\xff\xff\xfe\x00\x00\x00\x06MFade\x00\x00\x03"
_TAG_MFADE_IN = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x08MFadeIn\x00\x00\x00"
_TAG_MFADE_OUT = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x09MFadeOut\x00\x00\x00"
_TAG_MINTERP_BASE = b"\xff\xff\xff\xff\xff\xff\xff\xfe\x00\x00\x00\x0eMInterpolator\x00\x00\x00"
_TAG_MLIN_INTERP = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x14MLinearInterpolator\x00\x00\x00"
_TAG_MMARKER_TRK = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x12MMarkerTrackEvent\x00\x00\x00"
_TAG_MMARKER_EV = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0dMMarkerEvent\x00\x00\x00"
_TAG_FATTR = b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0cFAttributes\x00\x00\x00"


def _pack_nuendo_str(s: str) -> bytes:
    b = (s or "").encode("utf-8")
    return struct.pack(">I", len(b) + 4) + b + b"\x00\xef\xbb\xbf"


def _build_marker_track_blob(
    markers: list[dict],
    target_base_offs: dict[str, int],
    prefix_defs: dict[str, int],
    fattr_use_placeholder: bool = False,
) -> tuple[bytes, bool]:
    """
    Build a visible Nuendo/Cubase MMarkerTrackEvent ("SONG STRUCTURE") for MTrackList.
    Returns (blob, emitted_fattr_def).
    """
    mln_ref = struct.pack(">Q", 0x8000000000000000 | target_base_offs["MListNode"])
    mtrk_ref = struct.pack(">Q", 0x8000000000000000 | target_base_offs["MTrack"])
    fattr_in_prefix = "FAttributes" in prefix_defs
    mtrk_in_prefix = "MMarkerTrackEvent" in prefix_defs
    mev_in_prefix = "MMarkerEvent" in prefix_defs

    ev_blobs: list[bytes] = []
    for idx, m in enumerate(markers):
        mid = idx + 1
        label = str(m.get("label") or f"Marker {mid}")
        start_sec = max(0.0, float(m.get("start_sec", 0.0)))
        if idx == 0:
            ev_hdr = (
                struct.pack(">Q", 0x8000000000000000 | prefix_defs["MMarkerEvent"])
                if mev_in_prefix
                else _TAG_MMARKER_EV
            )
            fattr_obj = (
                struct.pack(">Q", 0x8000000000000000 | prefix_defs["FAttributes"])
                if fattr_in_prefix
                else (_PH_FATTR_REF if fattr_use_placeholder else _TAG_FATTR)
            ) + struct.pack(">Q", 4) + b"\x00\x00\x00\x00"
        else:
            ev_hdr = _PH_MARKER_EV
            fattr_obj = (
                struct.pack(">Q", 0x8000000000000000 | prefix_defs["FAttributes"])
                if fattr_in_prefix
                else _PH_FATTR_REF
            ) + struct.pack(">Q", 4) + b"\x00\x00\x00\x00"

        ev_body = (
            _pack_nuendo_str(label)
            + struct.pack(">I", mid)
            + b"\x00\x00"
            + struct.pack(">d", start_sec)
            + (b"\x00" * 24)
            + b"\x00\x00\x00\x01AMAt\x00\x22"
            + fattr_obj
        )
        ev_blobs.append(ev_hdr + struct.pack(">Q", len(ev_body)) + ev_body)

    mln_body = (
        _pack_nuendo_str("SONG STRUCTURE")
        + b"\x00\x00\x00\x01"
        + struct.pack(">d", 1.0)
        + struct.pack(">I", len(ev_blobs))
        + b"".join(ev_blobs)
    )
    mln_obj = mln_ref + struct.pack(">Q", len(mln_body)) + mln_body
    mt_tail = (
        b"\x00\x00\x00\x01braF\x00\x01"
        + struct.pack(">Q", 8)
        + mtrk_ref
        + struct.pack(">Q", 10)
        + b"\x00\x02"
        + (b"\x00" * 8)
        + b"\x00\x00\x00\x2e"
        + (b"\x00" * 16)
    )
    mt_body = (b"\x00" * 10 + b"\x40\x92\xc0" + b"\x00" * 13) + mln_obj + mt_tail
    mt_hdr = (
        struct.pack(">Q", 0x8000000000000000 | prefix_defs["MMarkerTrackEvent"])
        if mtrk_in_prefix
        else _TAG_MMARKER_TRK
    )
    return mt_hdr + struct.pack(">Q", len(mt_body)) + mt_body, (not fattr_in_prefix and not fattr_use_placeholder)


def _extract_nuendo_tempo_sig(arch: bytes, objs: list) -> tuple[float, int, int]:
    """Extract (bpm, time_sig_num, time_sig_den) from MTempoTrackEvent and MSignatureTrackEvent."""
    bpm = 120.0
    mt = [o for o in objs if o[4] == "MTempoTrackEvent"]
    if mt:
        b = arch[mt[0][2] : mt[0][3]]
        if len(b) >= 34:
            flag = struct.unpack(">I", b[30:34])[0]
            if flag != 0:
                cand = struct.unpack(">f", b[26:30])[0]
                if 20.0 <= cand <= 300.0:
                    bpm = float(cand)
            else:
                spb = struct.unpack(">f", b[4:8])[0]
                if spb > 0.0:
                    cand = 60.0 / float(spb)
                    if 20.0 <= cand <= 300.0:
                        bpm = cand
    ts_num, ts_den = 4, 4
    ms = [o for o in objs if o[4] == "MSignatureTrackEvent"]
    if ms:
        sb = arch[ms[0][2] : ms[0][3]]
        if len(sb) >= 12:
            n, d = struct.unpack(">HH", sb[8:12])
            if 1 <= n <= 32 and d in (1, 2, 4, 8, 16, 32):
                ts_num, ts_den = n, d
    return bpm, ts_num, ts_den


def _patch_nuendo_tempo(arch_mut: bytearray, objs: list, new_bpm: float):
    mt = [o for o in objs if o[4] == "MTempoTrackEvent"]
    if not mt:
        return
    bstart = mt[0][2]
    bend = mt[0][3]
    if bend - bstart >= 34:
        arch_mut[bstart + 4 : bstart + 8] = struct.pack(">f", 60.0 / float(new_bpm))
        arch_mut[bstart + 26 : bstart + 30] = struct.pack(">f", float(new_bpm))
        arch_mut[bstart + 30 : bstart + 34] = struct.pack(">I", 65536)


def _extract_clip_info_from_track(arch: bytes, objs: list, track_obj, project_path: str) -> tuple[str, Optional[str]]:
    """Return (stem_name, resolved_wav_path) from the first FNPath inside PAudioClip, if any."""
    pacs = [o for o in objs if track_obj[2] <= o[0] and o[3] <= track_obj[3] and o[4] == "PAudioClip"]
    if not pacs:
        return "", None
    pac = pacs[0]
    fns = [o for o in objs if pac[2] <= o[0] and o[3] <= pac[3] and o[4] == "FNPath"]
    if not fns:
        return "", None
    fb = arch[fns[0][2] : fns[0][3]]
    if len(fb) < 8:
        return "", None
    slen0 = struct.unpack(">I", fb[:4])[0]
    fname = ""
    if 4 <= slen0 < len(fb) and fb[4 + slen0 - 4 : 4 + slen0] == b"\x00\xef\xbb\xbf":
        fname = fb[4 : 4 + slen0 - 4].decode("utf-8", errors="replace")
    if not fname:
        return "", None
    stem = os.path.splitext(os.path.basename(fname))[0]

    proj_dir = os.path.dirname(os.path.abspath(project_path))
    candidates = []
    sep = fb.find(b"\x00\x00\x00\x01\x00\x00")
    if sep != -1 and sep + 10 <= len(fb):
        dlen = struct.unpack(">I", fb[sep + 6 : sep + 10])[0]
        if 4 <= dlen <= len(fb) - (sep + 10):
            raw_d = fb[sep + 10 : sep + 10 + dlen - 4].decode("utf-8", errors="replace")
            candidates.append(os.path.join(raw_d, fname))
    candidates.append(os.path.join(proj_dir, "Audio", fname))
    candidates.append(os.path.join(proj_dir, fname))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return stem, cand
    return stem, None


def _make_fade_obj(is_fade_in: bool, fade_samples: float, fade_state: dict) -> bytes:
    if fade_samples <= 0.0:
        return b"\x00" * 8
    interp_body = (
        struct.pack(">I8d", 2, 0.0, 0.0, fade_samples, 1.0, 0.0, fade_samples, 0.0, 1.0)
        if is_fade_in
        else struct.pack(">I8d", 2, 0.0, 1.0, fade_samples, 0.0, 0.0, fade_samples, 0.0, 1.0)
    )
    if not fade_state["lin_interp_defined"]:
        fade_state["lin_interp_defined"] = True
        fade_state["emitted_defs"].add("MLinearInterpolator")
        interp_obj = _TAG_MINTERP_BASE + _TAG_MLIN_INTERP + struct.pack(">Q", len(interp_body)) + interp_body
    else:
        interp_obj = _PH_LIN_INTERP + struct.pack(">Q", len(interp_body)) + interp_body

    fade_body = interp_obj + struct.pack(">d", 0.5)
    cname = "MFadeIn" if is_fade_in else "MFadeOut"
    flag_key = "fade_in_defined" if is_fade_in else "fade_out_defined"
    if not fade_state[flag_key]:
        fade_state[flag_key] = True
        fade_state["emitted_defs"].add(cname)
        hdr = b""
        if not fade_state["mfade_base_defined"]:
            fade_state["mfade_base_defined"] = True
            hdr += _TAG_MFADE_BASE
        hdr += _TAG_MFADE_IN if is_fade_in else _TAG_MFADE_OUT
        return hdr + struct.pack(">Q", len(fade_body)) + fade_body
    ph = _PH_FADE_IN if is_fade_in else _PH_FADE_OUT
    return ph + struct.pack(">Q", len(fade_body)) + fade_body


def _extract_track_clip_spans(arch: bytes, objs: list, m_obj, wav_path: Optional[str]) -> list[tuple[float, float, float]]:
    if not wav_path:
        return []
    from engine.dsp.silence import read_wav_metadata

    meta = read_wav_metadata(wav_path)
    sr = meta["sr"] if meta else 48000
    maes = [o for o in objs if m_obj[2] <= o[0] and o[3] <= m_obj[3] and o[4] == "MAudioEvent"]
    spans: list[tuple[float, float, float]] = []
    for mae in maes:
        st_sec, ln_samp, off_samp = struct.unpack(">ddd", arch[mae[2] + 2 : mae[2] + 26])
        dur_s = max(0.0, ln_samp / float(sr))
        off_s = max(0.0, off_samp / float(sr))
        if dur_s > 0.05:
            spans.append((st_sec, st_sec + dur_s, off_s))
    return spans


_FADE_CLASS_META = {
    "MFadeIn": ("fade_in_defined", _PH_FADE_IN),
    "MFadeOut": ("fade_out_defined", _PH_FADE_OUT),
    "MLinearInterpolator": ("lin_interp_defined", _PH_LIN_INTERP),
}


def _track_unreplaced_fade_defs(
    a_tgt: bytes,
    objs: list,
    m_obj,
    fade_state: dict,
    reps: list[tuple[int, int, bytes]],
    tail_old_defs: dict[int, str],
) -> None:
    """Record or demote fade DEFs on an un-replaced MAudioTrackEvent."""
    for o in sorted(
        (o for o in objs if m_obj[0] <= o[0] and o[3] <= m_obj[3] and o[5] == "DEF" and o[4] in _FADE_CLASS_META),
        key=lambda x: x[0],
    ):
        flag_key, ph = _FADE_CLASS_META[o[4]]
        if not fade_state[flag_key]:
            if (
                o[4] in ("MFadeIn", "MFadeOut")
                and fade_state["mfade_base_defined"]
                and a_tgt[o[0] : o[0] + len(_TAG_MFADE_BASE)] == _TAG_MFADE_BASE
            ):
                reps.append((o[0], o[0] + len(_TAG_MFADE_BASE), b""))
            fade_state[flag_key] = True
            if o[4] in ("MFadeIn", "MFadeOut"):
                fade_state["mfade_base_defined"] = True
        else:
            reps.append((o[0], o[1], ph))
            tail_old_defs[o[6]] = o[4]


def _promote_orphaned_fade_defs(
    objs: list,
    mate_def_conc_to_name: dict[int, str],
    fade_state: dict,
    reps: list[tuple[int, int, bytes]],
    skip_ranges: list[tuple[int, int]] = (),
) -> set[int]:
    """Promote the earliest surviving REF to DEF when a fade DEF track was replaced without re-emitting it."""
    promoted_ref_starts: set[int] = set()
    promo_cands = []
    for orig_conc, cname in mate_def_conc_to_name.items():
        if cname in _FADE_CLASS_META and not fade_state[_FADE_CLASS_META[cname][0]]:
            surv = [
                o
                for o in objs
                if o[5] == "REF"
                and o[6] == orig_conc
                and not any(rs <= o[0] and o[3] <= re_ for rs, re_, _ in reps)
                and not any(ss <= o[0] and o[3] <= se for ss, se in skip_ranges)
            ]
            if surv:
                ro0 = min(surv, key=lambda x: x[0])
                promo_cands.append((ro0[0], cname, ro0))
    for _, cname, ro0 in sorted(promo_cands, key=lambda x: x[0]):
        flag_key, _ = _FADE_CLASS_META[cname]
        if cname == "MLinearInterpolator":
            def_hdr = _TAG_MINTERP_BASE + _TAG_MLIN_INTERP
        else:
            base = b"" if fade_state["mfade_base_defined"] else _TAG_MFADE_BASE
            def_hdr = base + (_TAG_MFADE_IN if cname == "MFadeIn" else _TAG_MFADE_OUT)
            fade_state["mfade_base_defined"] = True
        reps.append((ro0[0], ro0[0] + 8, def_hdr))
        promoted_ref_starts.add(ro0[0])
        fade_state[flag_key] = True
    return promoted_ref_starts


def _split_track_audio_events(
    track_blob: bytes,
    track_rel_objs: list,
    segments: list[tuple],
    sr: int,
    fade_state: dict,
    mae_ref_bytes: bytes,
    vcn_ref_bytes: bytes,
    absolute_times: bool = False,
) -> tuple[bytes, bool]:
    maes = [o for o in track_rel_objs if o[4] == "MAudioEvent"]
    if not maes or not segments:
        return track_blob, False
    mae = maes[0]
    mae_last = maes[-1]
    sub = [o for o in track_rel_objs if mae[2] <= o[0] and o[3] <= mae[3]]
    pacs = [o for o in sub if o[4] == "PAudioClip"]
    vcns = [o for o in sub if o[4] == "VolumeCurveDataNode"]
    if len(pacs) != 1 or len(vcns) != 1:
        return track_blob, False

    pac = pacs[0]
    vcn = vcns[0]
    if mae[2] < 4:
        return track_blob, False
    ev_cnt_off = mae[0] - 4
    old_cnt = struct.unpack(">I", track_blob[ev_cnt_off : mae[0]])[0]
    if old_cnt != len(maes):
        return track_blob, False

    orig_start_sec, _orig_len_samp, orig_off_samp = struct.unpack(">ddd", track_blob[mae[2] + 2 : mae[2] + 26])
    # Layout between pac[3] and vcn[0]: 8B seq_num + 3 slots (each either an 8B null or a fade/event sub-object) + event_tail_after_nulls
    if vcn[0] - pac[3] < 32:
        return track_blob, False
    seq_bytes = track_blob[pac[3] : pac[3] + 8]
    slot_objs = [o for o in sub if o[0] >= pac[3] + 8 and o[3] <= vcn[0]]
    pos = pac[3] + 8
    for _ in range(3):
        hit = next((fo for fo in slot_objs if fo[0] == pos), None)
        if hit is not None:
            pos = hit[3]
        else:
            pos += 8
    if pos >= vcn[0]:
        return track_blob, False
    if any(pos <= o[0] and o[3] <= vcn[0] for o in slot_objs):
        return track_blob, False
    event_tail_after_nulls = track_blob[pos : vcn[0]]
    if len(event_tail_after_nulls) < 14 or event_tail_after_nulls[-6:] != b"\x00" * 6:
        return track_blob, False

    pac_full_bytes = track_blob[pac[0] : pac[3]]
    vcn_body_bytes = track_blob[vcn[2] : vcn[3]]

    new_maes = bytearray()
    for idx, seg in enumerate(segments):
        if len(seg) >= 6:
            seg_s, seg_e, fi_s, fo_s, gain_db, explicit_off = seg[:6]
        elif len(seg) == 5:
            seg_s, seg_e, fi_s, fo_s, gain_db = seg
            explicit_off = None
        else:
            seg_s, seg_e, fi_s, fo_s = seg
            gain_db = None
            explicit_off = None

        if absolute_times:
            st_sec = float(seg_s)
            off_samp = (float(explicit_off) if explicit_off is not None else float(seg_s)) * float(sr)
        else:
            st_sec = orig_start_sec + float(seg_s)
            off_samp = orig_off_samp + float(seg_s) * float(sr)
        ln_samp = max(1.0, (float(seg_e) - float(seg_s)) * float(sr))
        fi_obj = _make_fade_obj(True, float(fi_s) * float(sr), fade_state)
        fo_obj = _make_fade_obj(False, float(fo_s) * float(sr), fade_state)

        seg_tail = bytearray(event_tail_after_nulls)
        if gain_db is not None and len(seg_tail) >= 10 and seg_tail[-6:] == b"\x00" * 6:
            lin_gain = 10.0 ** (float(gain_db) / 20.0)
            seg_tail[-10:-6] = struct.pack(">f", lin_gain)

        if idx == 0:
            vcn_hdr = _PH_VCN_PTR if vcn[5] == "REF" else track_blob[vcn[0] : vcn[1]]
            body = (
                b"\x00\x00"
                + struct.pack(">ddd", st_sec, ln_samp, off_samp)
                + pac_full_bytes
                + seq_bytes
                + fi_obj
                + fo_obj
                + (b"\x00" * 8)
                + bytes(seg_tail)
                + vcn_hdr
                + struct.pack(">Q", len(vcn_body_bytes))
                + vcn_body_bytes
            )
            mae_hdr = track_blob[mae[0] : mae[1]]
            new_maes += mae_hdr + struct.pack(">Q", len(body)) + body
        else:
            body = (
                b"\x00\x00"
                + struct.pack(">ddd", st_sec, ln_samp, off_samp)
                + _PH_PAC_PTR
                + struct.pack(">Q", idx + 1)
                + fi_obj
                + fo_obj
                + (b"\x00" * 8)
                + bytes(seg_tail)
                + vcn_ref_bytes
                + struct.pack(">Q", len(vcn_body_bytes))
                + vcn_body_bytes
            )
            new_maes += mae_ref_bytes + struct.pack(">Q", len(body)) + body

    reps = [
        (ev_cnt_off, mae[0], struct.pack(">I", len(segments))),
        (mae[0], mae_last[3], bytes(new_maes)),
    ]
    return apply_replacements_with_sizes(track_blob, track_rel_objs, reps), True


def _find_mroot_track_table(buf: bytes, mroot_end: Optional[int] = None) -> tuple[int, int, int]:
    """Locate MRoot's trailing track pointer table as (table_start, table_end, count)."""
    p_ml_hit = buf.find(b"MLoudnessTrackEvent")
    if p_ml_hit != -1 and (mroot_end is None or p_ml_hit < mroot_end):
        end_anchor = p_ml_hit - 12
    else:
        if mroot_end is None:
            raise AssertionError("Missing MLoudnessTrackEvent and mroot_end")
        end_anchor = mroot_end - 8
    for cand in range(1, 4096):
        ts = end_anchor - cand * 10
        if ts < 2:
            break
        if struct.unpack(">H", buf[ts - 2 : ts])[0] != cand:
            continue
        prev_id = 0
        ok = True
        for k in range(cand):
            id_k, ptr_k = struct.unpack(">HQ", buf[ts + k * 10 : ts + (k + 1) * 10])
            if id_k <= prev_id or ptr_k >= 0x100000000:
                ok = False
                break
            if cand == 1 and not (ptr_k == 0 or ptr_k >= 0x40):
                ok = False
                break
            prev_id = id_k
        if ok:
            return ts, end_anchor, cand
    raise AssertionError("Không tìm thấy bảng track MRoot")


def _resolve_structural_pointers(
    assembled: bytearray,
    objs_final: list,
    tags_final: dict,
    ep_sz_off: Optional[int],
    shift_fn=None,
):
    by_name = {}
    sz_to_obj = {}
    for o in objs_final:
        by_name.setdefault(o[4], []).append(o)
        sz_to_obj[o[1]] = o

    sp_marker = b"StretchPreset\x00\x00\x12"
    auid_marker = b"AUID\x00\x00\xa2"
    ep_all = by_name.get("ElastiquePreset", [])
    for pac in by_name.get("PAudioClip", []):
        pac_sub = [o for o in objs_final if pac[2] <= o[0] and o[3] <= pac[3]]
        fn_clips = [o for o in pac_sub if o[4] == "FNPath"]
        acs = [o for o in pac_sub if o[4] == "AudioCluster"]
        afs = [o for o in pac_sub if o[4] == "AudioFile"]
        acss = [o for o in pac_sub if o[4] == "AClusterSegment"]
        if fn_clips and acs and afs and acss:
            fn_clip = fn_clips[0]
            assembled[acs[0][2] : acs[0][2] + 8] = struct.pack(">Q", fn_clip[1])
            assembled[afs[0][2] + 18 : afs[0][2] + 26] = struct.pack(">Q", fn_clip[1])
            assembled[acss[0][2] : acss[0][2] + 8] = struct.pack(">Q", afs[0][1])

        p_sp = assembled.find(sp_marker, pac[2], pac[3])
        if p_sp != -1 and p_sp + len(sp_marker) + 8 <= pac[3]:
            cur_sp = struct.unpack(">Q", assembled[p_sp + len(sp_marker) : p_sp + len(sp_marker) + 8])[0]
            if cur_sp != 0 and (cur_sp & 0x8000000000000000) == 0:
                new_ep = None
                if shift_fn is not None:
                    cand = shift_fn(cur_sp)
                    if cand in sz_to_obj and sz_to_obj[cand][4] == "ElastiquePreset":
                        new_ep = cand
                if new_ep is None:
                    if cur_sp in sz_to_obj and sz_to_obj[cur_sp][4] == "ElastiquePreset":
                        new_ep = cur_sp
                    else:
                        prec = [e[1] for e in ep_all if e[0] < pac[0]]
                        new_ep = prec[-1] if prec else ep_sz_off
                if new_ep is not None:
                    assembled[p_sp + len(sp_marker) : p_sp + len(sp_marker) + 8] = struct.pack(">Q", new_ep)

        p_auid = assembled.find(auid_marker, pac[2], pac[3])
        if p_auid != -1 and p_auid + len(auid_marker) + 8 <= pac[3]:
            cur_auid = struct.unpack(">Q", assembled[p_auid + len(auid_marker) : p_auid + len(auid_marker) + 8])[0]
            if cur_auid != 0 and (cur_auid & 0x8000000000000000) == 0 and shift_fn is not None:
                cand = shift_fn(cur_auid)
                if cand in sz_to_obj and sz_to_obj[cand][4] == "FAttributes":
                    assembled[p_auid + len(auid_marker) : p_auid + len(auid_marker) + 8] = struct.pack(">Q", cand)

    for m in by_name.get("MAudioTrackEvent", []):
        sub = [o for o in objs_final if m[2] <= o[0] and o[3] <= m[3]]
        pacs = [o for o in sub if o[4] == "PAudioClip"]
        if pacs:
            maes = [o for o in sub if o[4] == "MAudioEvent"]
            for mae in maes[1:]:
                assembled[mae[2] + 26 : mae[2] + 34] = struct.pack(">Q", pacs[0][1])

    matrk_list = by_name.get("MAutomationTrack", [])
    for man in by_name.get("MAutomationNode", []):
        enc = [t for t in matrk_list if man[2] <= t[0] and t[3] <= man[3]]
        if not enc:
            continue
        if len(enc) == 1:
            assembled[man[3] - 10 : man[3] - 2] = struct.pack(">Q", enc[0][1])
        else:
            enc_szs = {t[1] for t in enc}
            cur_ptr = struct.unpack(">Q", assembled[man[3] - 10 : man[3] - 2])[0]
            if (cur_ptr >> 32) == _PH_MAN_LANE_PREFIX:
                lane_idx = cur_ptr & 0xFFFFFFFF
                target_sz = enc[lane_idx][1] if lane_idx < len(enc) else enc[0][1]
                assembled[man[3] - 10 : man[3] - 2] = struct.pack(">Q", target_sz)
            elif shift_fn is not None and shift_fn(cur_ptr) in enc_szs:
                assembled[man[3] - 10 : man[3] - 2] = struct.pack(">Q", shift_fn(cur_ptr))
            elif cur_ptr not in enc_szs:
                assembled[man[3] - 10 : man[3] - 2] = struct.pack(">Q", enc[0][1])

    if shift_fn is not None:
        for ppc in by_name.get("PAudioProcessCommand", []):
            cur_ptr = struct.unpack(">Q", assembled[ppc[2] : ppc[2] + 8])[0]
            if cur_ptr != 0 and (cur_ptr & 0x8000000000000000) == 0:
                cand = shift_fn(cur_ptr)
                if cand in sz_to_obj and sz_to_obj[cand][4] == "PAudioClip":
                    assembled[ppc[2] : ppc[2] + 8] = struct.pack(">Q", cand)
        for vf in by_name.get("VideoFile", []):
            cur_ptr = struct.unpack(">Q", assembled[vf[2] : vf[2] + 8])[0]
            if cur_ptr != 0 and (cur_ptr & 0x8000000000000000) == 0:
                cand = shift_fn(cur_ptr)
                if cand in sz_to_obj and sz_to_obj[cand][4] == "FNPath":
                    assembled[vf[2] : vf[2] + 8] = struct.pack(">Q", cand)

    mdte_list = by_name.get("MDeviceTrackEvent", [])
    mft_list = by_name.get("MFolderTrack", [])
    for mft in mft_list:
        child_mdtes = [d for d in mdte_list if mft[2] <= d[0] and d[3] <= mft[3]]
        nested_mfts = [nf for nf in mft_list if nf is not mft and mft[2] <= nf[0] and nf[3] <= mft[3]]
        search_pos = mft[2]
        while True:
            p_tggf = assembled.find(b"tGgF\x00\x12", search_pos, mft[3])
            if p_tggf == -1:
                break
            search_pos = p_tggf + 6
            if any(nf[2] <= p_tggf < nf[3] for nf in nested_mfts):
                continue
            if p_tggf + 14 > mft[3]:
                continue
            cur_ptr = struct.unpack(">Q", assembled[p_tggf + 6 : p_tggf + 14])[0]
            if len(child_mdtes) == 1:
                assembled[p_tggf + 6 : p_tggf + 14] = struct.pack(">Q", child_mdtes[0][1])
            elif shift_fn is not None and cur_ptr != 0 and (cur_ptr & 0x8000000000000000) == 0:
                cand = shift_fn(cur_ptr)
                if cand in sz_to_obj and sz_to_obj[cand][4] == "MDeviceTrackEvent":
                    assembled[p_tggf + 6 : p_tggf + 14] = struct.pack(">Q", cand)
                elif child_mdtes and (cur_ptr not in sz_to_obj or sz_to_obj[cur_ptr][4] != "MDeviceTrackEvent"):
                    assembled[p_tggf + 6 : p_tggf + 14] = struct.pack(">Q", child_mdtes[0][1])
            elif child_mdtes and (cur_ptr not in sz_to_obj or sz_to_obj[cur_ptr][4] != "MDeviceTrackEvent"):
                assembled[p_tggf + 6 : p_tggf + 14] = struct.pack(">Q", child_mdtes[0][1])

    clip_sz_by_name = {}
    for pac in by_name.get("PAudioClip", []):
        slen = struct.unpack(">I", assembled[pac[2] : pac[2] + 4])[0]
        if 4 < slen < 512:
            cname = assembled[pac[2] + 4 : pac[2] + 4 + slen - 4].decode("utf-8", errors="replace")
            clip_sz_by_name[cname] = pac[1]

    for gte in by_name.get("GTreeEntry", []):
        cur_ptr = struct.unpack(">Q", assembled[gte[2] : gte[2] + 8])[0]
        if cur_ptr != 0 and (cur_ptr & 0x8000000000000000) == 0:
            slen = struct.unpack(">I", assembled[gte[2] + 14 : gte[2] + 18])[0]
            patched = False
            if 4 < slen < 512:
                nm = assembled[gte[2] + 18 : gte[2] + 18 + slen - 4].decode("utf-8", errors="replace")
                if nm in clip_sz_by_name:
                    assembled[gte[2] : gte[2] + 8] = struct.pack(">Q", clip_sz_by_name[nm])
                    patched = True
            if not patched and shift_fn is not None:
                cand = shift_fn(cur_ptr)
                if cand in sz_to_obj and sz_to_obj[cand][4] in ("PAudioClip", "PVideoClip"):
                    assembled[gte[2] : gte[2] + 8] = struct.pack(">Q", cand)

    mtl_top_list = by_name.get("MTrackList", [])
    mtl_top_s = mtl_top_list[0][2] if mtl_top_list else 0
    mtl_top_e = mtl_top_list[0][3] if mtl_top_list else len(assembled)
    visible_mts = [o for o in by_name.get("MMarkerTrackEvent", []) if mtl_top_s <= o[0] < mtl_top_e]
    p_mt_ph = assembled.find(_PH_MARKER_TRK_SZ)
    if p_mt_ph != -1 and visible_mts:
        assembled[p_mt_ph : p_mt_ph + 8] = struct.pack(">Q", visible_mts[0][1])
    if visible_mts and by_name.get("MTempoTrackEvent"):
        mtt0 = by_name["MTempoTrackEvent"][0]
        if mtt0[0] >= 24 and assembled[mtt0[0] - 24 : mtt0[0] - 8] == (b"\xff" * 8 + b"\x00" * 8):
            cur_mt_ptr = struct.unpack(">Q", assembled[mtt0[0] - 8 : mtt0[0]])[0]
            if cur_mt_ptr != 0 and (cur_mt_ptr & 0x8000000000000000) == 0:
                assembled[mtt0[0] - 8 : mtt0[0]] = struct.pack(">Q", visible_mts[0][1])

    track_objs_visible = [
        o
        for o in objs_final
        if o[4] in ("MFolderTrack", "MDeviceTrackEvent", "MAudioTrackEvent")
        or (o[4] == "MMarkerTrackEvent" and mtl_top_s <= o[0] < mtl_top_e)
    ]
    track_objs_all = [
        o
        for o in objs_final
        if o[4] in ("MFolderTrack", "MDeviceTrackEvent", "MAudioTrackEvent", "MMarkerTrackEvent")
    ]
    mroot_objs = by_name.get("MRoot", [])
    mroot_end = mroot_objs[0][3] if mroot_objs else len(assembled)
    tbl_s, _, tbl_cnt = _find_mroot_track_table(bytes(assembled), mroot_end)
    track_objs = track_objs_visible if tbl_cnt == len(track_objs_visible) else track_objs_all
    assert tbl_cnt == len(track_objs), f"MRoot track table count mismatch ({tbl_cnt} != {len(track_objs)})"
    for k, to in enumerate(track_objs):
        eo = tbl_s + k * 10
        assembled[eo : eo + 10] = struct.pack(">HQ", k + 1, to[1])


def validate_nuendo_arch(arch: bytes, expected_clips: Optional[int] = None, check_markers: bool = True) -> None:
    """Strictly validate RIF2 ARCH1 object graph, REFs, OrigPath FNPath REFs, PPool GTreeEntrys, and MRoot table."""
    tags, objs, crossings = parse_arch_objects(arch)
    assert crossings == 0, f"ARCH1 crossings={crossings}"

    for o in objs:
        if o[5] == "REF":
            assert o[6] in tags, f"REF {o[4]} @{o[0]:#x} -> missing tag {o[6]:#x}"
            assert o[6] < o[0], f"Forward REF {o[4]} @{o[0]:#x} -> {o[6]:#x}"

    for ph in (b"\x80\x00\x00\x00\x00\x77\x77", b"\x80\x00\x00\x00\x00\x77\x78", b"\x88" * 8, b"\x99" * 8, _PH_MARKER_TRK_SZ):
        hit = arch.find(ph)
        assert hit == -1, f"Leftover placeholder {ph.hex()} at {hit:#x}"

    _MANAGED_UNIQUE_DEFS = {
        "MFadeIn",
        "MFadeOut",
        "MLinearInterpolator",
        "MAudioEvent",
        "VolumeCurveDataNode",
        "FAttributes",
        "MMarkerTrackEvent",
        "MMarkerEvent",
    }
    def_counts = Counter(o[4] for o in objs if o[5] == "DEF" and o[4] in _MANAGED_UNIQUE_DEFS)
    dup_defs = {k: v for k, v in def_counts.items() if v > 1}
    assert not dup_defs, f"Duplicate DEF objects in ARCH1: {dup_defs}"

    for mae in [o for o in objs if o[4] == "MAudioEvent"]:
        sub = [o for o in objs if mae[2] <= o[0] and o[3] <= mae[3] and o[0] != mae[0]]
        fades = [o for o in sub if o[4] in ("MFadeIn", "MFadeOut")]
        for interp in [o for o in sub if o[4] == "MLinearInterpolator"]:
            assert any(f[2] <= interp[0] and interp[3] <= f[3] for f in fades), (
                f"Orphan MLinearInterpolator @{interp[0]:#x} outside MFadeIn/MFadeOut inside MAudioEvent @{mae[0]:#x}"
            )
        pacs = [o for o in sub if o[4] == "PAudioClip"]
        vcns = [o for o in sub if o[4] == "VolumeCurveDataNode"]
        assert len(vcns) == 1, f"Expected 1 VolumeCurveDataNode in MAudioEvent @{mae[0]:#x}, got {len(vcns)}"
        vcn0 = vcns[0][0]
        slot_start = (pacs[0][3] + 8) if pacs else (mae[2] + 42)
        slot_objs = [o for o in sub if o[0] >= slot_start and o[3] <= vcn0]
        pos = slot_start
        for _ in range(3):
            hit = next((fo for fo in slot_objs if fo[0] == pos), None)
            pos = hit[3] if hit is not None else pos + 8
        assert pos < vcn0, f"MAudioEvent @{mae[0]:#x} fade slots overran VolumeCurveDataNode"
        assert not any(pos <= o[0] and o[3] <= vcn0 for o in slot_objs), (
            f"Unexpected sub-object inside MAudioEvent @{mae[0]:#x} event_tail_after_nulls"
        )
        ev_tail = arch[pos:vcn0]
        assert len(ev_tail) >= 14 and ev_tail[-6:-1] == b"\x00" * 5 and ev_tail[-1] in (0, 1), (
            f"Corrupt MAudioEvent @{mae[0]:#x} tail (len={len(ev_tail)}, tail6={ev_tail[-6:].hex()})"
        )
        slen = struct.unpack(">I", ev_tail[:4])[0]
        assert 4 <= slen <= len(ev_tail) - 10, (
            f"Corrupt MAudioEvent @{mae[0]:#x} clip name length {slen} for tail_len={len(ev_tail)}"
        )
        cg = struct.unpack(">f", ev_tail[-10:-6])[0]
        assert math.isfinite(cg) and cg >= 0.0, f"Invalid clip gain float {cg} in MAudioEvent @{mae[0]:#x}"

    obj_starts = {o[0] for o in objs}
    i = 0
    while True:
        idx = arch.find(b"\x80\x00\x00\x00\x00", i)
        if idx == -1:
            break
        if idx not in obj_starts and idx + 16 <= len(arch):
            val = struct.unpack(">Q", arch[idx : idx + 8])[0]
            tgt = val & 0x7FFFFFFFFFFFFFFF
            sz = struct.unpack(">Q", arch[idx + 8 : idx + 16])[0]
            if 0x40 <= tgt < len(arch) and sz < len(arch) and (sz > 0 or tgt in tags):
                enc = [o[4] for o in objs if o[2] <= idx < o[3]]
                inner = enc[-1] if enc else "TOP"
                # Ignore IEEE-754 float64 -2.0 / 0x3ff0... inside curve/fade interpolators or MAudioEvent
                if not (inner in ("MLinearInterpolator", "MParamEventCurveRationalBezier", "MAudioEvent") and tgt in (0x3FF0, 0x80)):
                    raise AssertionError(f"Orphan unparsed REF @{idx:#x} -> {tgt:#x} (sz={sz}, inside={inner})")
        i = idx + 1

    # Verify every OrigPath REF points to an FNPath DEF
    p = 0
    while True:
        h = arch.find(b"OrigPath\x00\x00", p)
        if h == -1:
            break
        if h + 19 <= len(arch):
            ref = struct.unpack(">Q", arch[h + 11 : h + 19])[0]
            tgt = ref & 0x7FFFFFFFFFFFFFFF
            assert tgt in tags and tags[tgt][1] == "FNPath", f"Bad OrigPath REF @{h:#x} -> {tgt:#x}"
        p = h + 11

    # Verify PPool GTreeEntry pointers, PAudioClip internals, MAutomationNode, MFolderTrack, active MarkerTrack, and MRoot track table
    sz_to_obj = {o[1]: o for o in objs}
    obj_by_start = {o[0]: o for o in objs}
    sp_marker = b"StretchPreset\x00\x00\x12"
    auid_marker = b"AUID\x00\x00\xa2"
    for pac in [o for o in objs if o[4] == "PAudioClip"]:
        pac_sub = [o for o in objs if pac[2] <= o[0] and o[3] <= pac[3]]
        fn_clips = [o for o in pac_sub if o[4] == "FNPath"]
        acs = [o for o in pac_sub if o[4] == "AudioCluster"]
        afs = [o for o in pac_sub if o[4] == "AudioFile"]
        acss = [o for o in pac_sub if o[4] == "AClusterSegment"]
        if fn_clips and acs and afs and acss:
            fn_sz = fn_clips[0][1]
            ac_ptr = struct.unpack(">Q", arch[acs[0][2] : acs[0][2] + 8])[0]
            af_ptr = struct.unpack(">Q", arch[afs[0][2] + 18 : afs[0][2] + 26])[0]
            acs_ptr = struct.unpack(">Q", arch[acss[0][2] : acss[0][2] + 8])[0]
            assert ac_ptr == fn_sz, f"Bad AudioCluster->FNPath ptr {ac_ptr:#x} != {fn_sz:#x} in PAudioClip @{pac[0]:#x}"
            assert af_ptr == fn_sz, f"Bad AudioFile->FNPath ptr {af_ptr:#x} != {fn_sz:#x} in PAudioClip @{pac[0]:#x}"
            assert acs_ptr == afs[0][1], f"Bad AClusterSegment->AudioFile ptr {acs_ptr:#x} != {afs[0][1]:#x} in PAudioClip @{pac[0]:#x}"
        p_sp = arch.find(sp_marker, pac[2], pac[3])
        if p_sp != -1 and p_sp + len(sp_marker) + 8 <= pac[3]:
            sp_ptr = struct.unpack(">Q", arch[p_sp + len(sp_marker) : p_sp + len(sp_marker) + 8])[0]
            if sp_ptr != 0 and (sp_ptr & 0x8000000000000000) == 0:
                assert sp_ptr in sz_to_obj and sz_to_obj[sp_ptr][4] == "ElastiquePreset", (
                    f"Bad StretchPreset->ElastiquePreset ptr {sp_ptr:#x} in PAudioClip @{pac[0]:#x}"
                )
        p_auid = arch.find(auid_marker, pac[2], pac[3])
        if p_auid != -1 and p_auid + len(auid_marker) + 8 <= pac[3]:
            auid_ptr = struct.unpack(">Q", arch[p_auid + len(auid_marker) : p_auid + len(auid_marker) + 8])[0]
            if auid_ptr != 0 and (auid_ptr & 0x8000000000000000) == 0:
                assert auid_ptr in sz_to_obj and sz_to_obj[auid_ptr][4] == "FAttributes", (
                    f"Bad AUID->FAttributes ptr {auid_ptr:#x} in PAudioClip @{pac[0]:#x}"
                )

    matrks = [o for o in objs if o[4] == "MAutomationTrack"]
    for man in [o for o in objs if o[4] == "MAutomationNode"]:
        enc = [t for t in matrks if man[2] <= t[0] and t[3] <= man[3]]
        if enc:
            ptr = struct.unpack(">Q", arch[man[3] - 10 : man[3] - 2])[0]
            assert ptr in {t[1] for t in enc}, f"Bad MAutomationNode->MAutomationTrack ptr {ptr:#x} @{man[0]:#x}"

    for mft in [o for o in objs if o[4] == "MFolderTrack"]:
        p_tggf = arch.find(b"tGgF\x00\x12", mft[2], mft[3])
        if p_tggf != -1:
            ptr = struct.unpack(">Q", arch[p_tggf + 6 : p_tggf + 14])[0]
            assert ptr in sz_to_obj and sz_to_obj[ptr][4] == "MDeviceTrackEvent", (
                f"Bad MFolderTrack tGgF->MDeviceTrackEvent ptr {ptr:#x} @{mft[0]:#x}"
            )

    mtts = [o for o in objs if o[4] == "MTempoTrackEvent"]
    if mtts and mtts[0][0] >= 24 and arch[mtts[0][0] - 24 : mtts[0][0] - 8] == (b"\xff" * 8 + b"\x00" * 8):
        ptr = struct.unpack(">Q", arch[mtts[0][0] - 8 : mtts[0][0]])[0]
        if ptr != 0 and (ptr & 0x8000000000000000) == 0:
            assert ptr in sz_to_obj and sz_to_obj[ptr][4] == "MMarkerTrackEvent", (
                f"Bad MRoot->MMarkerTrackEvent ptr {ptr:#x} @{mtts[0][0] - 8:#x}"
            )

    gtes = [o for o in objs if o[4] == "GTreeEntry"]
    for g in gtes:
        ptr = struct.unpack(">Q", arch[g[2] : g[2] + 8])[0]
        if ptr != 0:
            if (ptr & 0x8000000000000000) != 0:
                assert g[2] in obj_by_start and obj_by_start[g[2]][4] == "PAudioClip", (
                    f"Bad inline GTreeEntry->PAudioClip @{g[2]:#x} (ptr={ptr:#x})"
                )
            else:
                assert ptr in sz_to_obj and sz_to_obj[ptr][4] == "PAudioClip", f"Bad GTreeEntry->PAudioClip ptr {ptr:#x}"
    if expected_clips is not None:
        assert len(gtes) >= 5 + expected_clips, f"Expected >= {5 + expected_clips} GTreeEntry, got {len(gtes)}"

    mtl_top_v = [o for o in objs if o[4] == "MTrackList"]
    mtl_vs = mtl_top_v[0][2] if mtl_top_v else 0
    mtl_ve = mtl_top_v[0][3] if mtl_top_v else len(arch)
    mroot_vs = [o for o in objs if o[4] == "MRoot"]
    mroot_ve = mroot_vs[0][3] if mroot_vs else len(arch)
    track_objs_visible = [
        o
        for o in objs
        if o[4] in ("MFolderTrack", "MDeviceTrackEvent", "MAudioTrackEvent")
        or (o[4] == "MMarkerTrackEvent" and mtl_vs <= o[0] < mtl_ve)
    ]
    track_objs_all = [
        o
        for o in objs
        if o[4] in ("MFolderTrack", "MDeviceTrackEvent", "MAudioTrackEvent", "MMarkerTrackEvent")
    ]
    tbl_s, _, tbl_cnt = _find_mroot_track_table(arch, mroot_ve)
    track_objs = track_objs_visible if tbl_cnt == len(track_objs_visible) else track_objs_all
    assert tbl_cnt == len(track_objs), f"MRoot track table mismatch ({tbl_cnt} != {len(track_objs)})"
    for k, to in enumerate(track_objs):
        idx_v, ptr_v = struct.unpack(">HQ", arch[tbl_s + k * 10 : tbl_s + k * 10 + 10])
        assert idx_v == k + 1 and ptr_v == to[1], f"MRoot table entry {k} mismatch"

    if mtl_top_v:
        mtl_o = mtl_top_v[0]
        declared_top_cnt = struct.unpack(">I", arch[mtl_o[2] + 18 : mtl_o[2] + 22])[0]
        direct_kids = []
        cur_k = mtl_o[2] + 22
        for o in objs:
            if o[0] >= cur_k and o[3] <= mtl_o[3]:
                direct_kids.append(o)
                cur_k = o[3]
        assert len(direct_kids) == declared_top_cnt, (
            f"MTrackList direct children count {len(direct_kids)} != declared {declared_top_cnt}"
        )
        direct_mt_starts = {o[0] for o in direct_kids if o[4] == "MMarkerTrackEvent"}
        for mt_o in [o for o in objs if o[4] == "MMarkerTrackEvent" and mtl_vs <= o[0] < mtl_ve]:
            assert mt_o[0] in direct_mt_starts, (
                f"MMarkerTrackEvent @{mt_o[0]:#x} is nested inside another track instead of direct child of MTrackList"
            )
            if check_markers:
                mt_mlns = [o for o in objs if o[4] == "MListNode" and mt_o[2] <= o[0] < mt_o[3]]
                assert mt_mlns, f"MMarkerTrackEvent @{mt_o[0]:#x} missing MListNode"
                mln_o = mt_mlns[0]
                slen = struct.unpack(">I", arch[mln_o[2] : mln_o[2] + 4])[0]
                hdr_off = mln_o[2] + 4 + slen
                assert hdr_off + 16 <= mln_o[3], f"MMarkerTrackEvent MListNode header truncated @{mln_o[0]:#x}"
                assert arch[hdr_off : hdr_off + 4] == b"\x00\x00\x00\x01", (
                    f"MMarkerTrackEvent MListNode version flag mismatch @{hdr_off:#x}"
                )
                assert arch[hdr_off + 4 : hdr_off + 12] == struct.pack(">d", 1.0), (
                    f"MMarkerTrackEvent MListNode double(1.0) mismatch @{hdr_off + 4:#x}"
                )
                decl_ev_cnt = struct.unpack(">I", arch[hdr_off + 12 : hdr_off + 16])[0]
                child_mevs = [o for o in objs if o[4] == "MMarkerEvent" and mln_o[2] <= o[0] < mln_o[3]]
                assert decl_ev_cnt == len(child_mevs), (
                    f"MMarkerTrackEvent MListNode event count {decl_ev_cnt} != actual MMarkerEvent count {len(child_mevs)}"
                )
                if child_mevs:
                    assert child_mevs[0][0] == hdr_off + 16, (
                        f"First MMarkerEvent @{child_mevs[0][0]:#x} does not immediately follow count @{hdr_off + 16:#x}"
                    )


def _reparse_track_rel_objs(blob: bytes, external_targets: dict[int, str]) -> list:
    """Parse all DEF and REF objects inside a track blob, including REFs to external prefix/placeholder targets."""
    _, objs_local, _ = parse_arch_objects(blob)
    seen_starts = {o[0] for o in objs_local}
    extra = []
    i = 0
    while True:
        idx = blob.find(b"\x80\x00\x00\x00\x00", i)
        if idx == -1:
            break
        if idx not in seen_starts and idx + 16 <= len(blob):
            val = struct.unpack(">Q", blob[idx : idx + 8])[0]
            tgt = val & 0x7FFFFFFFFFFFFFFF
            if tgt in external_targets:
                sz = struct.unpack(">Q", blob[idx + 8 : idx + 16])[0]
                bend = idx + 16 + sz
                if bend <= len(blob):
                    extra.append((idx, idx + 8, idx + 16, bend, external_targets[tgt], "REF", tgt))
                    seen_starts.add(idx)
        i = idx + 1
    combined = objs_local + extra
    combined.sort(key=lambda x: (x[0], -x[3]))
    return combined


def _patch_fade_placeholders(assembled: bytearray, objs_now: list):
    def_conc = {}
    for o in objs_now:
        if o[5] == "DEF" and o[4] not in def_conc:
            def_conc[o[4]] = o[6]
    ph_map = {
        _PH_FADE_IN: "MFadeIn",
        _PH_FADE_OUT: "MFadeOut",
        _PH_LIN_INTERP: "MLinearInterpolator",
        _PH_MAE_PTR: "MAudioEvent",
        _PH_VCN_PTR: "VolumeCurveDataNode",
        _PH_MARKER_EV: "MMarkerEvent",
        _PH_FATTR_REF: "FAttributes",
    }
    for ph, cname in ph_map.items():
        if cname not in def_conc:
            continue
        rep = struct.pack(">Q", 0x8000000000000000 | def_conc[cname])
        pos = 0
        while True:
            hit = assembled.find(ph, pos)
            if hit == -1:
                break
            assembled[hit : hit + 8] = rep
            pos = hit + 8


def _sync_colors_already_grouped(
    d_tgt: bytes,
    chunks: list,
    arch1_idx: int,
    a_tgt: bytes,
    tags: list,
    objs: list,
    color_children: bool,
    out_path: str,
    in_path: str = "",
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
):
    """Sync child MAudioTrackEvent colors, optionally apply group-aligned silence splitting & song structure markers."""
    mtl_top = [o for o in objs if o[4] == "MTrackList"][0]
    old_mtl_end = mtl_top[3]

    top_children = [
        o for o in objs
        if o[4] in ("MFolderTrack", "MAudioTrackEvent", "MDeviceTrackEvent", "MMarkerTrackEvent")
        and mtl_top[2] + 22 <= o[0] < old_mtl_end
    ]
    direct_children = []
    cur_end = mtl_top[2] + 22
    for o in top_children:
        if o[0] >= cur_end:
            direct_children.append(o)
            cur_end = o[3]

    # Collect tracks & clip info for optional silence splitting
    all_mates = [o for o in objs if o[4] == "MAudioTrackEvent" and mtl_top[2] + 22 <= o[0] < old_mtl_end]
    track_bus_map: dict[int, str] = {}
    report_groups: dict[str, list[str]] = {}
    reps: list[tuple[int, int, bytes]] = []

    for folder in direct_children:
        if folder[4] == "MMarkerTrackEvent":
            continue
        if folder[4] != "MFolderTrack":
            tname = get_track_name(a_tgt, objs, folder)
            report_groups.setdefault("Top-Level", []).append(tname)
            track_bus_map[folder[0]] = "VOCAL"
            continue
        fname = get_track_name(a_tgt, objs, folder)
        p_f_braf = a_tgt.rfind(b"braF\x00\x01", folder[2], folder[3])
        if p_f_braf == -1:
            continue
        f_color = struct.unpack(">Q", a_tgt[p_f_braf + 6 : p_f_braf + 14])[0]
        child_mates = [o for o in objs if folder[2] <= o[0] and o[3] <= folder[3] and o[4] == "MAudioTrackEvent"]
        for m in child_mates:
            m_name = get_track_name(a_tgt, objs, m)
            report_groups.setdefault(fname, []).append(m_name)
            track_bus_map[m[0]] = fname
            if color_children:
                mln = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MListNode"][0]
                mat_list = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioTrack"]
                search_end = mat_list[0][0] if mat_list else m[3]
                p_cb = a_tgt.find(b"braF\x00\x01", mln[3], search_end)
                if p_cb != -1:
                    if struct.unpack(">Q", a_tgt[p_cb + 6 : p_cb + 14])[0] != f_color:
                        reps.append((p_cb + 6, p_cb + 14, struct.pack(">Q", f_color)))
                else:
                    attr_cnt = struct.unpack(">I", a_tgt[mln[3] : mln[3] + 4])[0]
                    reps.append((mln[3], mln[3] + 4, struct.pack(">I", attr_cnt + 1)))
                    reps.append((mln[3] + 4, mln[3] + 4, b"braF\x00\x01" + struct.pack(">Q", f_color)))

    split_results: dict = {}
    bpm_old, ts_num, ts_den = _extract_nuendo_tempo_sig(a_tgt, objs)
    all_wavs = []
    for m in all_mates:
        _, wp = _extract_clip_info_from_track(a_tgt, objs, m, in_path)
        if wp:
            all_wavs.append(wp)
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".npr",
        all_wavs,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )
    silence_stats = {
        "tracks_split": 0,
        "total_segments": 0,
        "silence_removed_sec": 0.0,
        "tempo_updated": tempo_updated,
        "bpm_old": round(bpm_old, 2),
        "bpm": round(bpm, 2),
        "time_sig": f"{ts_num}/{ts_den}",
    }
    if silence_cfg and silence_cfg.enabled and in_path:
        sc_items = []
        for m in all_mates:
            maes = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioEvent"]
            if len(maes) != 1:
                continue
            _, wav_path = _extract_clip_info_from_track(a_tgt, objs, m, in_path)
            if not wav_path:
                continue
            st_sec, _, _ = struct.unpack(">ddd", a_tgt[maes[0][2] + 2 : maes[0][2] + 26])
            sc_items.append(
                {
                    "key": m[0],
                    "bus": track_bus_map.get(m[0], "FX BUS"),
                    "wav_path": wav_path,
                    "clip_start_sec": st_sec,
                    "clip_offset_sec": 0.0,
                    "clip_dur_sec": None,
                }
            )
        split_results, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)

    markers_list: list[dict] = []
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers and all_wavs:
        wav_items_ag = []
        for m in all_mates:
            nm, wp = _extract_clip_info_from_track(a_tgt, objs, m, in_path)
            tname = get_track_name(a_tgt, objs, m)
            if wp:
                item_ag: dict = {"wav_path": wp, "bus": track_bus_map.get(m[0], "FX BUS"), "name": tname or nm}
                sp_ag = _extract_track_clip_spans(a_tgt, objs, m, wp)
                if sp_ag:
                    item_ag["clip_spans"] = sp_ag
                wav_items_ag.append(item_ag)
        if wav_items_ag:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_ag, bpm, ts_num, ts_den)]

    if not reps and not split_results and not tempo_updated:
        with open(out_path, "wb") as f:
            f.write(d_tgt)
        if markers_list:
            apply_gain_staging_nuendo(out_path, out_path, [], markers=markers_list, update_markers=True)
        return {
            "daw": "Nuendo / Cubase",
            "output_path": out_path,
            "groups": report_groups,
            "silence_stats": silence_stats,
            "markers": markers_list,
            "note": "Project đã được phân nhóm và tô màu sẵn." + (f" Đã tạo {len(markers_list)} Marker cấu trúc." if markers_list else ""),
        }

    # Apply color + split per track cleanly
    prefix_defs = {o[4]: o[6] for o in objs if o[0] < mtl_top[2] and o[5] == "DEF"}
    fade_state = {
        "mfade_base_defined": ("MFadeIn" in prefix_defs or "MFadeOut" in prefix_defs),
        "fade_in_defined": "MFadeIn" in prefix_defs,
        "fade_out_defined": "MFadeOut" in prefix_defs,
        "lin_interp_defined": "MLinearInterpolator" in prefix_defs,
        "emitted_defs": set(),
    }
    mae_def = [o for o in objs if o[4] == "MAudioEvent" and o[5] == "DEF"]
    vcn_def = [o for o in objs if o[4] == "VolumeCurveDataNode" and o[5] == "DEF"]
    mae_ref_bytes = _PH_MAE_PTR if mae_def else b""
    vcn_ref_bytes = _PH_VCN_PTR if vcn_def else b""
    vcn_old_conc = vcn_def[0][6] if vcn_def else None

    mate_def_conc_to_name = {
        o[6]: o[4]
        for o in objs
        if o[5] == "DEF" and any(m[0] <= o[0] and o[3] <= m[3] for m in all_mates)
    }
    for pos, info in tags.items():
        if info[0] == "BASE" and any(m[0] <= pos < m[3] for m in all_mates):
            mate_def_conc_to_name.setdefault(pos, info[1])
    mate_ph_by_conc = {
        conc: struct.pack(">Q", 0x8000000000777800 + idx)
        for idx, conc in enumerate(sorted(mate_def_conc_to_name))
    }
    mate_ph_to_name = {ph: mate_def_conc_to_name[conc] for conc, ph in mate_ph_by_conc.items()}

    tail_old_defs = {}
    promoted_ref_starts: set[int] = set()
    if split_results:
        ext_targets = {pos: info[1] for pos, info in tags.items() if pos < old_mtl_end}
        ext_targets.update(mate_def_conc_to_name)
        ext_targets[0x7777A1] = "MFadeIn"
        ext_targets[0x7777A2] = "MFadeOut"
        ext_targets[0x7777A3] = "MLinearInterpolator"
        ext_targets[0x7777A4] = "PAudioClip"
        ext_targets[0x7777A5] = "MAudioEvent"
        ext_targets[0x7777A6] = "VolumeCurveDataNode"
        for idx, cname in enumerate(mate_def_conc_to_name.values()):
            ext_targets[0x777800 + idx] = cname
        for m in all_mates:
            if m[0] not in split_results:
                _track_unreplaced_fade_defs(a_tgt, objs, m, fade_state, reps, tail_old_defs)
                continue
            m_blob = a_tgt[m[0] : m[3]]
            rel_objs = [
                (o[0] - m[0], o[1] - m[0], o[2] - m[0], o[3] - m[0], o[4], o[5], o[6])
                for o in objs
                if m[0] <= o[0] and o[3] <= m[3]
            ]
            track_reps = [(rs - m[0], re_ - m[0], rb) for rs, re_, rb in reps if m[0] <= rs and re_ <= m[3]]
            reps = [r for r in reps if not (m[0] <= r[0] and r[1] <= m[3])]
            if track_reps:
                m_blob = apply_replacements_with_sizes(m_blob, rel_objs, track_reps)
                rel_objs = _reparse_track_rel_objs(m_blob, ext_targets)
            sr = split_results[m[0]]["sr"]
            segs = split_results[m[0]]["segments"]
            new_m_blob, ok_split = _split_track_audio_events(
                m_blob, rel_objs, segs, sr, fade_state, mae_ref_bytes, vcn_ref_bytes
            )
            if ok_split:
                rel_split = _reparse_track_rel_objs(new_m_blob, ext_targets)
                mut_m = bytearray(new_m_blob)
                for ro in rel_split:
                    if ro[5] == "REF" and ro[6] in mate_ph_by_conc:
                        mut_m[ro[0] : ro[0] + 8] = mate_ph_by_conc[ro[6]]
                reps.append((m[0], m[3], bytes(mut_m)))
            else:
                _track_unreplaced_fade_defs(a_tgt, objs, m, fade_state, reps, tail_old_defs)

        promoted_ref_starts = _promote_orphaned_fade_defs(objs, mate_def_conc_to_name, fade_state, reps)

    # Demote any old DEF in tail that was newly defined inside MTrackList
    for cname in fade_state["emitted_defs"]:
        for o in objs:
            if o[0] >= old_mtl_end and o[5] == "DEF" and o[4] == cname:
                tail_old_defs[o[6]] = cname
                ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                reps.append((o[0], o[1], ph))

    sorted_reps = sorted(reps, key=lambda r: r[0])

    def shift_off(x: int) -> int:
        s = x
        for rs, re_, rb in sorted_reps:
            if x >= re_:
                s += len(rb) - (re_ - rs)
        return s

    new_arch = bytearray(apply_replacements_with_sizes(a_tgt, objs, sorted_reps))

    # Shift existing REFs
    for o in objs:
        if o[5] == "REF":
            if o[0] in promoted_ref_starts:
                continue
            # Skip REFs inside replaced track blobs (their internal REFs were already handled or patched below)
            if any(rs <= o[0] and o[3] <= re_ for rs, re_, _ in sorted_reps):
                continue
            new_ref_pos = shift_off(o[0])
            if o[6] in tail_old_defs:
                cname = tail_old_defs[o[6]]
                ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                new_arch[new_ref_pos : new_ref_pos + 8] = ph
            elif o[6] in mate_ph_by_conc:
                new_arch[new_ref_pos : new_ref_pos + 8] = mate_ph_by_conc[o[6]]
            elif vcn_old_conc is not None and o[6] == vcn_old_conc:
                new_arch[new_ref_pos : new_ref_pos + 8] = _PH_VCN_PTR
            else:
                new_tgt = shift_off(o[6])
                new_arch[new_ref_pos : new_ref_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_tgt)

    tags_mid, objs_mid, _ = parse_arch_objects(bytes(new_arch))
    _patch_fade_placeholders(new_arch, objs_mid)
    mid_def_conc = {}
    for o in objs_mid:
        if o[5] == "DEF" and o[4] not in mid_def_conc:
            mid_def_conc[o[4]] = o[6]
    for pos, info in sorted(tags_mid.items()):
        if info[0] == "BASE" and info[1] not in mid_def_conc:
            mid_def_conc[info[1]] = pos
    for ph, cname in mate_ph_to_name.items():
        if cname not in mid_def_conc:
            continue
        rep = struct.pack(">Q", 0x8000000000000000 | mid_def_conc[cname])
        pos_s = 0
        while True:
            hit = new_arch.find(ph, pos_s)
            if hit == -1:
                break
            new_arch[hit : hit + 8] = rep
            pos_s = hit + 8

    tags_final, objs_final, cross_final = parse_arch_objects(bytes(new_arch))
    assert cross_final == 0, f"Crossings after color/silence sync: {cross_final}"
    ep_objs = [o for o in objs_final if o[4] == "ElastiquePreset"]
    ep_sz = ep_objs[0][1] if ep_objs else None
    _resolve_structural_pointers(new_arch, objs_final, tags_final, ep_sz, shift_fn=shift_off)
    if tempo_updated:
        _patch_nuendo_tempo(new_arch, objs_final, bpm)
    validate_nuendo_arch(bytes(new_arch), check_markers=(not bool(markers_list)))

    arch1_pos = chunks[arch1_idx][1]
    out = bytearray()
    out += b"RIF2"
    out += struct.pack(">Q", len(d_tgt) - len(a_tgt) + len(new_arch) - 16)
    out += d_tgt[12:16]
    out += d_tgt[16 : arch1_pos + 4]
    out += struct.pack(">Q", len(new_arch))
    out += bytes(new_arch)
    out += d_tgt[arch1_pos + 12 + len(a_tgt) :]
    with open(out_path, "wb") as f:
        f.write(out)

    if markers_list:
        apply_gain_staging_nuendo(out_path, out_path, [], markers=markers_list, update_markers=True)

    note = "Đã đồng bộ màu track con theo màu Group Track."
    if silence_stats["tracks_split"] > 0:
        grid_info = f", Grid {silence_stats['grid_snap']} @ {silence_stats['bpm']} BPM" if silence_stats.get("grid_sec", 0) > 0 else ""
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s{grid_info}) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."
    return {
        "daw": "Nuendo / Cubase",
        "output_path": out_path,
        "groups": report_groups,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def organize_cubase_nuendo(
    in_path: str,
    out_path: str,
    color_children: bool = True,
    group_vocals: bool = False,
    silence_cfg: Optional[SilenceConfig] = None,
    detect_markers: bool = True,
    markers_override: Optional[list[dict]] = None,
    preserve_empty_tracks: bool = False,
) -> dict:
    d_tgt, chunks = load_rif2_chunks(in_path)
    arch1_idx, dev_idx = _find_chunk_indices(chunks)
    a_tgt = chunks[arch1_idx][3]
    dev_tgt = chunks[dev_idx][3]

    tags, objs, crossings = parse_arch_objects(a_tgt)
    if crossings != 0:
        raise ValueError(f"Cấu trúc ARCH1 có lỗi lồng nhau ({crossings}).")

    mtl_top = [o for o in objs if o[4] == "MTrackList"][0]
    old_mtl_end = mtl_top[3]

    # Inspect direct children of top-level MTrackList
    direct_children = []
    cur_pos = mtl_top[2] + 22
    for o in objs:
        if o[4] in ("MFolderTrack", "MAudioTrackEvent", "MDeviceTrackEvent", "MMarkerTrackEvent") and o[0] >= cur_pos and o[3] <= old_mtl_end:
            direct_children.append(o)
            cur_pos = o[3]

    top_mates = [o for o in direct_children if o[4] == "MAudioTrackEvent"]
    existing_visible_mts = [o for o in direct_children if o[4] == "MMarkerTrackEvent"]
    other_folders = [o for o in direct_children if o[4] == "MFolderTrack" and get_track_name(a_tgt, objs, o) != "Stereo Out"]

    # If already grouped into BUS folders with no ungrouped non-vocal audio tracks -> sync colors / silence
    has_non_vocal_top = any(classify_track(get_track_name(a_tgt, objs, m), group_vocals=False) is not None for m in top_mates)
    if other_folders and (not top_mates or not has_non_vocal_top):
        return _sync_colors_already_grouped(
            d_tgt,
            chunks,
            arch1_idx,
            a_tgt,
            tags,
            objs,
            color_children,
            out_path,
            in_path=in_path,
            silence_cfg=silence_cfg,
            detect_markers=detect_markers,
            markers_override=markers_override,
        )

    if not top_mates:
        raise ValueError("Không tìm thấy Audio Track nào ở cấp top-level để sắp xếp.")

    # Load templates and remap base class REFs dynamically
    with open(resource_path(os.path.join("assets", "grp_template.bin")), "rb") as f:
        grp_tmpl_raw = f.read()
    with open(resource_path(os.path.join("assets", "folder_tail.bin")), "rb") as f:
        folder_tail_raw = f.read()

    target_base_offs = discover_base_offsets(tags, objs)
    grp_tmpl = remap_template_class_refs(grp_tmpl_raw, _REF_BASE_MAP, target_base_offs)
    folder_tail_tmpl = remap_template_class_refs(folder_tail_raw, {0x0003C5: "MTrack"}, target_base_offs)

    stereo_out_uid = _discover_stereo_out_uid(dev_tgt, a_tgt, objs)

    # Non-audio top-level tracks (e.g. Input/Output MFolderTrack) stay in prefix; replace existing visible marker track if present
    first_mate_start = min([top_mates[0][0]] + [o[0] for o in existing_visible_mts])
    prefix = a_tgt[:first_mate_start]
    last_top_end = direct_children[-1][3]
    mtl_after_tracks = a_tgt[last_top_end:old_mtl_end]
    tail = a_tgt[old_mtl_end:]

    # Classify all top-level MAudioTrackEvents by unique index (supports duplicate track names!)
    bus_order = get_active_bus_definitions(group_vocals=group_vocals)
    active_bus_map = get_active_bus_map()
    buckets: dict[str, list[tuple[int, str, tuple, bytes, Optional[str]]]] = {b.name: [] for b in bus_order}
    ungrouped_vocals: list[tuple[int, str, tuple, bytes, Optional[str]]] = []

    for tidx, m in enumerate(top_mates):
        tname = get_track_name(a_tgt, objs, m)
        stem_name, wav_path = _extract_clip_info_from_track(a_tgt, objs, m, in_path)
        blob = a_tgt[m[0] : m[3]]
        item = (tidx, tname, m, blob, wav_path)
        if preserve_empty_tracks and not wav_path:
            ungrouped_vocals.append(item)
            continue
        cls_name = stem_name if (is_generic_track_name(tname) and stem_name) else tname
        bname = classify_track(cls_name, group_vocals=group_vocals)
        if bname is None:
            ungrouped_vocals.append(item)
        else:
            if bname not in buckets:
                buckets[bname] = []
                if bname in active_bus_map:
                    bus_order.append(active_bus_map[bname])
            buckets[bname].append(item)

    non_empty_buses = [b for b in bus_order if buckets[b.name]]
    if not non_empty_buses:
        raise ValueError("Không có track nào được phân vào Bus Folder.")

    # Compute group-aligned silence segments if enabled + auto-tempo
    bpm_old, ts_num, ts_den = _extract_nuendo_tempo_sig(a_tgt, objs)
    all_wavs_ng = [
        wp
        for b in non_empty_buses
        for _, _, _, _, wp in buckets[b.name]
        if wp
    ] + [wp for _, nm, _, _, wp in ungrouped_vocals if wp and not is_track_excluded(nm)]
    bpm, tempo_updated = resolve_project_tempo(
        bpm_old,
        ".npr",
        all_wavs_ng,
        auto_tempo=(silence_cfg.auto_tempo if silence_cfg else True),
        bpm_override=(silence_cfg.bpm_override if silence_cfg else None),
    )

    split_results: dict = {}
    silence_stats = {
        "tracks_split": 0,
        "total_segments": 0,
        "silence_removed_sec": 0.0,
        "tempo_updated": tempo_updated,
        "bpm_old": round(bpm_old, 2),
        "bpm": round(bpm, 2),
        "time_sig": f"{ts_num}/{ts_den}",
    }
    if silence_cfg and silence_cfg.enabled:
        sc_items = []
        for b in non_empty_buses:
            for tidx, tname, m, _, wav_path in buckets[b.name]:
                if not wav_path:
                    continue
                maes = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioEvent"]
                if len(maes) == 1:
                    st_sec, _, _ = struct.unpack(">ddd", a_tgt[maes[0][2] + 2 : maes[0][2] + 26])
                    sc_items.append({"key": tidx, "bus": b.name, "wav_path": wav_path, "clip_start_sec": st_sec, "clip_offset_sec": 0.0, "clip_dur_sec": None})
        for tidx, tname, m, _, wav_path in ungrouped_vocals:
            if not wav_path or is_track_excluded(tname):
                continue
            maes = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioEvent"]
            if len(maes) == 1:
                st_sec, _, _ = struct.unpack(">ddd", a_tgt[maes[0][2] + 2 : maes[0][2] + 26])
                sc_items.append({"key": tidx, "bus": "VOCAL", "wav_path": wav_path, "clip_start_sec": st_sec, "clip_offset_sec": 0.0, "clip_dur_sec": None})
        split_results, silence_stats = compute_group_aligned_segments(
            sc_items, silence_cfg, bpm=bpm, time_sig_num=ts_num, time_sig_den=ts_den
        )
        silence_stats["tempo_updated"] = tempo_updated
        silence_stats["bpm_old"] = round(bpm_old, 2)

    # Determine which MAudioTrackEvent will sit FIRST in the assembled ARCH1,
    # and track DEF ownership across ALL top_mates (needed when templates have
    # empty MAudioTrackEvents before newly injected audio tracks).
    ordered_tracks = [item for b in non_empty_buses for item in buckets[b.name]] + ungrouped_vocals
    new_first_idx = buckets[non_empty_buses[0].name][0][0]
    old_first_idx = 0
    old_first_obj = top_mates[0]

    # Map every DEF inside any top_mates[i] -> (cname, owner_tidx, header_bytes)
    old_first_def_pos_to_name: dict[int, str] = {}
    old_mate_base_pos_to_name: dict[int, str] = {}
    def_headers: dict[str, bytes] = {}
    old_def_owner_idx: dict[str, int] = {}
    old_first_def_order: list[str] = []
    ep_full_bytes = None
    ep_old_owner_idx: int | None = None
    ep_objs_old: list[tuple] = []

    for mate_idx, mate_obj in enumerate(top_mates):
        m_start, m_end = mate_obj[0], mate_obj[3]
        for o in objs:
            if m_start <= o[0] and o[3] <= m_end:
                if o[5] == "DEF":
                    old_first_def_pos_to_name[o[6]] = o[4]
                    if o[0] != o[6] and tags.get(o[0], (None,))[0] == "BASE":
                        old_mate_base_pos_to_name[o[0]] = o[4]
                    if o[4] == "ElastiquePreset":
                        if ep_full_bytes is None:
                            ep_full_bytes = a_tgt[o[0] : o[3]]
                            ep_old_owner_idx = mate_idx
                            ep_objs_old = [(o[0] - m_start, o[1] - m_start, o[2] - m_start, o[3] - m_start, o[4], o[5], o[6])]
                    elif o[4] not in def_headers:
                        def_headers[o[4]] = a_tgt[o[0] : o[1]]
                        old_def_owner_idx[o[4]] = mate_idx
                        old_first_def_order.append(o[4])

    # Find the FIRST track in ordered_tracks that references/contains each DEF class
    new_def_owner_idx: dict[str, int] = {}
    sp_marker = b"StretchPreset\x00\x00\x12"
    ep_new_owner_idx: int | None = None
    for tidx, _, track_o, blob, _ in ordered_tracks:
        for o in objs:
            if track_o[0] <= o[0] and o[3] <= track_o[3]:
                if o[4] in def_headers and o[4] not in new_def_owner_idx:
                    new_def_owner_idx[o[4]] = tidx
        if ep_full_bytes is not None and ep_new_owner_idx is None and sp_marker in blob:
            ep_new_owner_idx = tidx

    # Create unique placeholder REFs for all classes first defined in top_mates
    ph_by_name = {cname: struct.pack(">Q", 0x8000000000000000 | (0x777700 + idx)) for idx, cname in enumerate(old_first_def_order)}
    ph_base_by_name = {
        cname: struct.pack(">Q", 0x8000000000000000 | (0x777800 + idx))
        for idx, cname in enumerate(dict.fromkeys(old_mate_base_pos_to_name.values()))
    }
    ep_ph_bytes = struct.pack(">Q", 0x8888888888888888)

    # Build color & output bus lookup per unique track index
    color_by_track: dict[int, int] = {}
    bus_uid_by_track: dict[int, int] = {tidx: stereo_out_uid for tidx, _, _, _, _ in ungrouped_vocals}

    existing_buids = collect_u64_attr_values(a_tgt, b"Bus UID") | collect_u64_attr_values(dev_tgt, b"Bus UID")
    next_buid = max(100, (max(existing_buids) + 10) if existing_buids else 100)
    if next_buid % 2 == 1:
        next_buid += 1

    bus_allocations = []  # (BusDef, id_string, own_uid, rec_uid, children)
    existing_gc_ids = set(re.findall(rb"GroupChannel(?: \d+)?\x00", a_tgt))
    gc_num = 1

    for bdef in non_empty_buses:
        while True:
            id_str = "GroupChannel" if gc_num == 1 else f"GroupChannel {gc_num}"
            gc_num += 1
            if (id_str.encode("ascii") + b"\x00") not in existing_gc_ids:
                break
        rec_uid = next_buid
        own_uid = next_buid + 1
        next_buid += 2
        bus_allocations.append((bdef, id_str, own_uid, rec_uid, buckets[bdef.name]))
        for tidx, _, _, _, _ in buckets[bdef.name]:
            color_by_track[tidx] = bdef.nuendo_color
            bus_uid_by_track[tidx] = own_uid

    # Process every MAudioTrackEvent (promote/demote, colorize, OutputBusValue, silence split)
    obv_prefix = b"OutputBusValue\x00\x00\x02\x00\x06\x00\x00\x00\x01\x00\x00\x00\x06Value\x00\x00\x01"
    processed_tracks: dict[int, bytes] = {}
    grp_needed_from_mates = [c for c in set(_REF_BASE_MAP.values()) if c in def_headers] if bus_allocations else []
    for c in grp_needed_from_mates:
        new_def_owner_idx[c] = -1
    need_ep_swap = (ep_full_bytes is not None and ep_new_owner_idx is not None and ep_new_owner_idx != ep_old_owner_idx)
    need_swap_first = bool(def_headers) and (
        any(new_def_owner_idx.get(c) != old_def_owner_idx.get(c) for c in def_headers)
        or need_ep_swap
    )

    prefix_defs = {o[4]: o[6] for o in objs if o[0] < first_mate_start and o[5] == "DEF"}

    # Detect / build Song Structure Marker Track (placed at very top of MTrackList)
    markers_list: list[dict] = []
    marker_track_blob = b""
    emitted_fattr_def = False
    if markers_override is not None:
        markers_list = list(markers_override)
    elif detect_markers:
        wav_items_for_struct = []
        for b in non_empty_buses:
            for _, nm, m_o, _, wp in buckets[b.name]:
                if wp:
                    it_s: dict = {"wav_path": wp, "bus": b.name, "name": nm}
                    sp_s = _extract_track_clip_spans(a_tgt, objs, m_o, wp)
                    if sp_s:
                        it_s["clip_spans"] = sp_s
                    wav_items_for_struct.append(it_s)
        for _, nm, m_o, _, wp in ungrouped_vocals:
            if wp and not is_track_excluded(nm):
                it_s = {"wav_path": wp, "bus": "VOCAL BUS", "name": nm}
                sp_s = _extract_track_clip_spans(a_tgt, objs, m_o, wp)
                if sp_s:
                    it_s["clip_spans"] = sp_s
                wav_items_for_struct.append(it_s)
        if wav_items_for_struct:
            markers_list = [s.to_dict() for s in detect_song_structure(wav_items_for_struct, bpm, ts_num, ts_den)]

    if markers_list:
        marker_track_blob, emitted_fattr_def = _build_marker_track_blob(markers_list, target_base_offs, prefix_defs)
        if emitted_fattr_def and "FAttributes" in ph_by_name:
            ph_by_name["FAttributes"] = _PH_FATTR_REF

    fade_state = {
        "mfade_base_defined": ("MFadeIn" in prefix_defs or "MFadeOut" in prefix_defs),
        "fade_in_defined": "MFadeIn" in prefix_defs,
        "fade_out_defined": "MFadeOut" in prefix_defs,
        "lin_interp_defined": "MLinearInterpolator" in prefix_defs,
        "emitted_defs": set(),
    }
    mae_ref_bytes = ph_by_name.get("MAudioEvent", struct.pack(">Q", 0x8000000000000000 | old_first_obj[6]))
    # Note: MAudioEvent DEF is inside old_first_obj; if not swapped, use its DEF conc_pos; if swapped, use ph_by_name["MAudioEvent"]
    mae_def_orig = [o for o in objs if old_first_obj[0] <= o[0] < old_first_obj[3] and o[4] == "MAudioEvent" and o[5] == "DEF"]
    vcn_def_orig = [o for o in objs if old_first_obj[0] <= o[0] < old_first_obj[3] and o[4] == "VolumeCurveDataNode" and o[5] == "DEF"]
    mae_ref_for_split = ph_by_name.get("MAudioEvent", _PH_MAE_PTR)
    vcn_ref_for_split = ph_by_name.get("VolumeCurveDataNode", _PH_VCN_PTR)

    ext_targets_ng = {pos: info[1] for pos, info in tags.items() if pos < first_mate_start}
    for pos, cname in old_first_def_pos_to_name.items():
        ext_targets_ng[pos] = cname
    for idx, cname in enumerate(old_first_def_order):
        ext_targets_ng[0x777700 + idx] = cname
    if mae_def_orig:
        ext_targets_ng[mae_def_orig[0][6]] = "MAudioEvent"
    if vcn_def_orig:
        ext_targets_ng[vcn_def_orig[0][6]] = "VolumeCurveDataNode"
    ext_targets_ng[0x7777A4] = "PAudioClip"
    ext_targets_ng[0x7777A5] = "MAudioEvent"
    ext_targets_ng[0x7777A6] = "VolumeCurveDataNode"

    for tidx, nm, track_o, blob, _ in [item for b in non_empty_buses for item in buckets[b.name]] + ungrouped_vocals:
        rel_objs = [
            (o[0] - track_o[0], o[1] - track_o[0], o[2] - track_o[0], o[3] - track_o[0], o[4], o[5], o[6])
            for o in objs
            if track_o[0] <= o[0] and o[3] <= track_o[3]
        ]

        # 0. Preserve multi-lane MAutomationNode -> MAutomationTrack lane index across track reordering
        mut_pre = bytearray(blob)
        rel_matrks = [ro for ro in rel_objs if ro[4] == "MAutomationTrack"]
        for man in [ro for ro in rel_objs if ro[4] == "MAutomationNode"]:
            enc = [t for t in rel_matrks if man[2] <= t[0] and t[3] <= man[3]]
            if len(enc) > 1:
                old_ptr = struct.unpack(">Q", mut_pre[man[3] - 10 : man[3] - 2])[0]
                lane_idx = next((i for i, t in enumerate(enc) if (t[1] + track_o[0]) == old_ptr), 0)
                mut_pre[man[3] - 10 : man[3] - 2] = struct.pack(">Q", (_PH_MAN_LANE_PREFIX << 32) | lane_idx)
        blob = bytes(mut_pre)

        # 1. Colorize if in a bus and color_children is enabled
        cur_blob = blob
        if color_children and tidx in color_by_track:
            cur_blob = apply_track_color(cur_blob, rel_objs, color_by_track[tidx])
            if len(cur_blob) != len(blob):
                delta_c = len(cur_blob) - len(blob)
                mln0 = [o for o in rel_objs if o[4] == "MListNode"][0]
                ins_p = mln0[3] + 4
                new_rel = []
                for ro in rel_objs:
                    s0, szo, bs0, be0, rnm, rk, rt = ro
                    ns0 = s0 + (delta_c if s0 >= ins_p else 0)
                    nszo = szo + (delta_c if szo >= ins_p else 0)
                    nbs0 = bs0 + (delta_c if bs0 >= ins_p else 0)
                    nbe0 = be0 + (delta_c if be0 >= ins_p else 0)
                    new_rel.append((ns0, nszo, nbs0, nbe0, rnm, rk, rt))
                rel_objs = new_rel

        # 2. Update OutputBusValue -> Value
        mut = bytearray(cur_blob)
        p_obv = mut.find(obv_prefix)
        if p_obv != -1:
            v_off = p_obv + len(obv_prefix)
            mut[v_off : v_off + 8] = struct.pack(">Q", bus_uid_by_track[tidx])
        cur_blob = bytes(mut)

        # 3. Handle DEF/REF promotion/demotion per class whenever any DEF owner moves
        if need_swap_first:
            reps = []
            seen_p = set()
            for ro in rel_objs:
                cname = ro[4]
                if cname in def_headers:
                    if cname == "FAttributes" and emitted_fattr_def:
                        if ro[5] == "DEF":
                            reps.append((ro[0], ro[1], _PH_FATTR_REF))
                        else:
                            reps.append((ro[0], ro[0] + 8, _PH_FATTR_REF))
                    elif tidx == new_def_owner_idx.get(cname):
                        if cname not in seen_p:
                            if ro[5] == "REF":
                                reps.append((ro[0], ro[0] + 8, def_headers[cname]))
                            seen_p.add(cname)
                        else:
                            if ro[5] == "DEF":
                                reps.append((ro[0], ro[1], ph_by_name[cname]))
                            elif ro[5] == "REF" and ro[6] in old_first_def_pos_to_name:
                                reps.append((ro[0], ro[0] + 8, ph_by_name[cname]))
                    else:
                        if ro[5] == "DEF":
                            reps.append((ro[0], ro[1], ph_by_name[cname]))
                        elif ro[5] == "REF" and ro[6] in old_first_def_pos_to_name:
                            reps.append((ro[0], ro[0] + 8, ph_by_name[old_first_def_pos_to_name[ro[6]]]))
                elif ro[5] == "REF" and ro[6] in old_first_def_pos_to_name:
                    reps.append((ro[0], ro[0] + 8, ph_by_name[old_first_def_pos_to_name[ro[6]]]))

            if need_ep_swap:
                if tidx == ep_new_owner_idx:
                    psp = cur_blob.find(sp_marker)
                    if psp != -1:
                        reps.append((psp + len(sp_marker), psp + len(sp_marker) + 8, ep_full_bytes))
                elif tidx == ep_old_owner_idx:
                    ep_ro = [ro for ro in rel_objs if ro[4] == "ElastiquePreset"][0]
                    reps.append((ep_ro[0], ep_ro[3], ep_ph_bytes))
            if reps:
                cur_blob = apply_replacements_with_sizes(cur_blob, rel_objs, reps)
        else:
            if tidx == old_def_owner_idx.get("FAttributes") and emitted_fattr_def:
                reps = []
                for ro in rel_objs:
                    if ro[4] == "FAttributes" and ro[5] == "DEF":
                        reps.append((ro[0], ro[1], _PH_FATTR_REF))
                    elif ro[4] == "FAttributes" and ro[5] == "REF":
                        reps.append((ro[0], ro[0] + 8, _PH_FATTR_REF))
                    elif ro[5] == "REF" and ro[6] in old_first_def_pos_to_name:
                        reps.append((ro[0], ro[0] + 8, ph_by_name[old_first_def_pos_to_name[ro[6]]]))
                cur_blob = apply_replacements_with_sizes(cur_blob, rel_objs, reps)
            else:
                mut2 = bytearray(cur_blob)
                for ro in rel_objs:
                    if ro[5] == "REF" and ro[6] in old_first_def_pos_to_name:
                        mut2[ro[0] : ro[0] + 8] = ph_by_name[old_first_def_pos_to_name[ro[6]]]
                cur_blob = bytes(mut2)

        # 4. Split silent regions + add MFadeIn / MFadeOut if applicable
        if tidx in split_results:
            rel_now = _reparse_track_rel_objs(cur_blob, ext_targets_ng)
            sr = split_results[tidx]["sr"]
            segs = split_results[tidx]["segments"]
            cur_blob, _ = _split_track_audio_events(
                cur_blob, rel_now, segs, sr, fade_state, mae_ref_for_split, vcn_ref_for_split
            )

        processed_tracks[tidx] = cur_blob

    # Allocators for RuntimeID, CVPortID, QC handles
    existing_rtids = collect_u64_attr_values(a_tgt, b"RuntimeID") | collect_u64_attr_values(dev_tgt, b"RuntimeID")
    rtid_cursor = max(4000, (max(existing_rtids) + 100) if existing_rtids else 4000)

    def alloc_rtid():
        nonlocal rtid_cursor
        v = rtid_cursor
        rtid_cursor += 1
        return v

    existing_cv = collect_u64_attr_values(a_tgt, b"CVPortID")
    cv_cursor = 0x7000000000000001

    def alloc_cvport():
        nonlocal cv_cursor
        while cv_cursor in existing_cv:
            cv_cursor += 1
        v = cv_cursor
        cv_cursor += 1
        return v

    qc_cursor = 0x7100000000000001

    def alloc_qc():
        nonlocal qc_cursor
        v = qc_cursor
        qc_cursor += 1
        return v

    # Constant headers from template structure
    folder_header_const = b"\x00" * 10 + b"\x40\x92\xc0" + b"\x00" * 13
    inner_mtl_const = b"\x00\x00\x00\x01\x3f\xf0" + b"\x00" * 8

    folder_blobs = []
    for bus_idx, (bdef, id_str, own_uid, rec_uid, children) in enumerate(bus_allocations):
        grp_bytes = build_group_channel(
            grp_tmpl,
            target_base_offs,
            bdef.name,
            id_str,
            bdef.nuendo_color,
            own_uid,
            rec_uid,
            stereo_out_uid,
            alloc_rtid,
            alloc_cvport,
            alloc_qc,
        )
        if grp_needed_from_mates:
            if bus_idx == 0:
                ext_grp_targets = {v: k for k, v in target_base_offs.items()}
                grp_rel = _reparse_track_rel_objs(grp_bytes, ext_grp_targets)
                grp_reps = []
                seen_grp_c: set[str] = set()
                for ro in grp_rel:
                    if ro[4] in grp_needed_from_mates:
                        if ro[4] not in seen_grp_c:
                            grp_reps.append((ro[0], ro[0] + 8, def_headers[ro[4]]))
                            seen_grp_c.add(ro[4])
                        else:
                            grp_reps.append((ro[0], ro[0] + 8, ph_by_name[ro[4]]))
                if grp_reps:
                    grp_bytes = apply_replacements_with_sizes(grp_bytes, grp_rel, grp_reps)
            else:
                mut_grp = bytearray(grp_bytes)
                for c in grp_needed_from_mates:
                    old_pat = struct.pack(">Q", 0x8000000000000000 | target_base_offs[c])
                    ph_pat = ph_by_name[c]
                    pos_g = 0
                    while True:
                        hit_g = mut_grp.find(old_pat, pos_g)
                        if hit_g == -1:
                            break
                        mut_grp[hit_g : hit_g + 8] = ph_pat
                        pos_g = hit_g + 8
                grp_bytes = bytes(mut_grp)
        children_bytes = grp_bytes + b"".join(processed_tracks[tidx] for tidx, _, _, _, _ in children)
        nb = bdef.name.encode("utf-8")
        inner_mtl_name = struct.pack(">I", len(nb) + 4) + nb + b"\x00\xef\xbb\xbf"
        inner_mtl_body = inner_mtl_name + inner_mtl_const + struct.pack(">I", 1 + len(children)) + children_bytes
        inner_mtl = struct.pack(">QQ", 0x8000000000000000 | target_base_offs["MTrackList"], len(inner_mtl_body)) + inner_mtl_body

        ftail = bytearray(folder_tail_tmpl)
        pb = ftail.find(b"braF\x00\x01")
        ftail[pb + 6 : pb + 14] = struct.pack(">Q", bdef.nuendo_color)
        pd = ftail.find(b"dpxE\x00\x01")
        ftail[pd + 6 : pd + 14] = struct.pack(">Q", 0)
        pt = ftail.find(b"tGgF\x00\x12")
        ftail[pt + 6 : pt + 14] = struct.pack(">Q", 0x9999999999999999)

        folder_body = folder_header_const + inner_mtl + bytes(ftail)
        folder_obj = struct.pack(">QQ", 0x8000000000000000 | target_base_offs["MFolderTrack"], len(folder_body)) + folder_body
        folder_blobs.append(folder_obj)

    # Assemble ARCH1
    preserved_mid_parts = []
    for o in direct_children:
        if o[0] >= first_mate_start and o[4] not in ("MAudioTrackEvent", "MMarkerTrackEvent"):
            p_mut = bytearray(a_tgt[o[0] : o[3]])
            p_rel = [
                (x[0] - o[0], x[1] - o[0], x[2] - o[0], x[3] - o[0], x[4], x[5], x[6])
                for x in objs
                if o[0] <= x[0] and x[3] <= o[3]
            ]
            p_matrks = [x for x in p_rel if x[4] == "MAutomationTrack"]
            for man in [x for x in p_rel if x[4] == "MAutomationNode"]:
                enc = [t for t in p_matrks if man[2] <= t[0] and t[3] <= man[3]]
                if len(enc) > 1:
                    old_ptr = struct.unpack(">Q", p_mut[man[3] - 10 : man[3] - 2])[0]
                    lane_idx = next((i for i, t in enumerate(enc) if (t[1] + o[0]) == old_ptr), 0)
                    p_mut[man[3] - 10 : man[3] - 2] = struct.pack(">Q", (_PH_MAN_LANE_PREFIX << 32) | lane_idx)
            preserved_mid_parts.append(bytes(p_mut))
    preserved_mid = b"".join(preserved_mid_parts)
    new_mtl_children = (
        marker_track_blob
        + preserved_mid
        + b"".join(folder_blobs)
        + b"".join(processed_tracks[tidx] for tidx, _, _, _, _ in ungrouped_vocals)
    )
    new_mtl_end = first_mate_start + len(new_mtl_children) + len(mtl_after_tracks)
    delta_mtl = new_mtl_end - old_mtl_end

    old_visible_mt_cnt = len(existing_visible_mts)
    new_visible_mt_cnt = 1 if marker_track_blob else 0
    non_mate_top_count = len([o for o in direct_children if o[4] not in ("MAudioTrackEvent", "MMarkerTrackEvent")])
    new_top_child_count = non_mate_top_count + new_visible_mt_cnt + len(folder_blobs) + len(ungrouped_vocals)

    prefix_mut = bytearray(prefix)
    prefix_mut[mtl_top[2] + 18 : mtl_top[2] + 22] = struct.pack(">I", new_top_child_count)
    prefix_mut[mtl_top[1] : mtl_top[1] + 8] = struct.pack(">Q", new_mtl_end - mtl_top[2])

    # Demote any old DEF in tail that was newly defined inside MTrackList, and replace inline MMarkerTrackEvent if present
    tail_work = tail
    tail_old_defs = {}
    tail_reps_abs: list[tuple[int, int, bytes]] = []
    inline_mts_abs = [o for o in objs if o[0] >= old_mtl_end and o[4] == "MMarkerTrackEvent"] if marker_track_blob else []
    if fade_state["emitted_defs"] or inline_mts_abs:
        tail_rel_objs = [
            (o[0] - old_mtl_end, o[1] - old_mtl_end, o[2] - old_mtl_end, o[3] - old_mtl_end, o[4], o[5], o[6])
            for o in objs
            if o[0] >= old_mtl_end
        ]
        tail_reps = []
        for ro in tail_rel_objs:
            if inline_mts_abs and ro[4] == "MMarkerTrackEvent":
                tail_reps.append((ro[0], ro[3], _PH_MARKER_TRK_SZ))
            elif ro[5] == "DEF" and ro[4] in fade_state["emitted_defs"]:
                # Skip if inside an inline MMarkerTrackEvent that is being completely replaced
                if any(im[0] - old_mtl_end <= ro[0] and ro[3] <= im[3] - old_mtl_end for im in inline_mts_abs):
                    continue
                tail_old_defs[ro[6]] = ro[4]
                ph = _PH_LIN_INTERP if ro[4] == "MLinearInterpolator" else (_PH_FADE_IN if ro[4] == "MFadeIn" else _PH_FADE_OUT)
                tail_reps.append((ro[0], ro[1], ph))
        if tail_reps:
            tail_reps_abs = [(old_mtl_end + rs, old_mtl_end + re_, rb) for rs, re_, rb in tail_reps]
            tail_work = apply_replacements_with_sizes(tail_work, tail_rel_objs, tail_reps)

    # Expand MRoot track table
    mroot_obj = [o for o in objs if o[4] == "MRoot"][0]
    mroot_end_rel_orig = mroot_obj[3] - old_mtl_end
    mroot_end_rel_work = mroot_end_rel_orig + (len(tail_work) - len(tail))
    old_table_start, p_ml_in_tail, old_tbl_cnt = _find_mroot_track_table(tail_work, mroot_end_rel_work)

    orig_tbl_s, _, orig_tbl_cnt = _find_mroot_track_table(a_tgt, mroot_obj[3])
    orig_sz_to_obj = {o[1]: o for o in objs}
    old_tbl_mt_cnt = sum(
        1
        for k in range(orig_tbl_cnt)
        if (orig_sz_to_obj.get(struct.unpack(">HQ", a_tgt[orig_tbl_s + k * 10 : orig_tbl_s + (k + 1) * 10])[1]) or (None,) * 5)[4]
        == "MMarkerTrackEvent"
    )
    new_tbl_mt_cnt = 1 if marker_track_blob else old_tbl_mt_cnt
    new_tbl_cnt = old_tbl_cnt + 2 * len(bus_allocations) + (new_tbl_mt_cnt - old_tbl_mt_cnt)
    tail_delta = len(tail_work) - len(tail) + (new_tbl_cnt - old_tbl_cnt) * 10
    tail_mut = bytearray(
        tail_work[: old_table_start - 2]
        + struct.pack(">H", new_tbl_cnt)
        + b"".join(struct.pack(">HQ", k + 1, 0) for k in range(new_tbl_cnt))
        + tail_work[p_ml_in_tail:]
    )

    parr_obj = [o for o in objs if o[4] == "PArrangement"][0]
    total_arch_delta = delta_mtl + tail_delta
    prefix_mut[mroot_obj[1] : mroot_obj[1] + 8] = struct.pack(">Q", (mroot_obj[3] - mroot_obj[2]) + total_arch_delta)
    prefix_mut[parr_obj[1] : parr_obj[1] + 8] = struct.pack(">Q", (parr_obj[3] - parr_obj[2]) + total_arch_delta)

    assembled = bytearray(bytes(prefix_mut) + new_mtl_children + mtl_after_tracks + bytes(tail_mut))

    # Resolve class REFs
    tags_now, objs_now, cross_now = parse_arch_objects(bytes(assembled))
    assert cross_now == 0, f"Crossings before ptr fix: {cross_now}"

    # Shift REFs in tail (accounting for any tail_old_defs demotion before p_ml_in_tail)
    _, old_p_ml_in_tail, _ = _find_mroot_track_table(tail, mroot_end_rel_orig)
    tbl_grow = (new_tbl_cnt - old_tbl_cnt) * 10

    def _shift_tail_abs(abs_pos: int) -> int:
        s = abs_pos + delta_mtl
        for rs_a, re_a, rb_a in tail_reps_abs:
            if abs_pos >= re_a:
                s += len(rb_a) - (re_a - rs_a)
        if abs_pos >= old_mtl_end + old_p_ml_in_tail:
            s += tbl_grow
        return s

    if need_swap_first or old_first_idx in split_results or bus_allocations or marker_track_blob:
        expected_defs = dict(old_first_def_pos_to_name)
        if emitted_fattr_def:
            expected_defs = {k: v for k, v in expected_defs.items() if v != "FAttributes"}
        new_first_conc = {}
        new_first_base = {}
        new_ep_sz_off = None
        for o in objs_now:
            if o[5] == "DEF" and o[4] in expected_defs.values():
                new_first_conc[o[4]] = o[6]
                new_first_base[o[4]] = o[0]
                if o[4] == "ElastiquePreset":
                    new_ep_sz_off = o[1]
        assert len(new_first_conc) == len(set(expected_defs.values())), "Missing promoted DEFs"

        for o in objs:
            if o[0] >= old_mtl_end and o[5] == "REF":
                if any(rs_a <= o[0] and o[3] <= re_a for rs_a, re_a, _ in tail_reps_abs):
                    continue
                new_pos = _shift_tail_abs(o[0])
                if o[6] in tail_old_defs:
                    cname = tail_old_defs[o[6]]
                    ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                    assembled[new_pos : new_pos + 8] = ph
                elif o[6] in old_first_def_pos_to_name:
                    cname = old_first_def_pos_to_name[o[6]]
                    if cname == "FAttributes" and emitted_fattr_def:
                        assembled[new_pos : new_pos + 8] = _PH_FATTR_REF
                    else:
                        assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
                elif o[6] in old_mate_base_pos_to_name:
                    cname = old_mate_base_pos_to_name[o[6]]
                    assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_first_base[cname])
                elif o[6] >= old_mtl_end:
                    assert o[6] < old_mtl_end + old_table_start
                    assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | _shift_tail_abs(o[6]))

        for cname, ph_pat in ph_by_name.items():
            if cname == "FAttributes" and emitted_fattr_def:
                continue
            rep_pat = struct.pack(">Q", 0x8000000000000000 | new_first_conc[cname])
            pos_s = 0
            while True:
                hit = assembled.find(ph_pat, pos_s)
                if hit == -1:
                    break
                assembled[hit : hit + 8] = rep_pat
                pos_s = hit + 8

        if need_ep_swap:
            p_ep_ph = assembled.find(ep_ph_bytes)
            assert p_ep_ph != -1
            assembled[p_ep_ph : p_ep_ph + 8] = struct.pack(">Q", new_ep_sz_off)
    else:
        for o in objs:
            if o[0] >= old_mtl_end and o[5] == "REF" and (o[6] >= old_mtl_end or o[6] in tail_old_defs):
                new_pos = _shift_tail_abs(o[0])
                if o[6] in tail_old_defs:
                    cname = tail_old_defs[o[6]]
                    ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                    assembled[new_pos : new_pos + 8] = ph
                else:
                    assembled[new_pos : new_pos + 8] = struct.pack(">Q", 0x8000000000000000 | _shift_tail_abs(o[6]))

    _patch_fade_placeholders(assembled, objs_now)

    tags_final, objs_final, cross_final = parse_arch_objects(bytes(assembled))
    assert cross_final == 0, f"Final crossings: {cross_final}"
    for o in objs_final:
        if o[5] == "REF":
            assert o[6] < o[0], f"Forward REF {o[4]} @{o[0]:#x} -> {o[6]:#x}"

    ep_finals = [o for o in objs_final if o[4] == "ElastiquePreset"]
    ep_sz_final = ep_finals[0][1] if ep_finals else None

    def _org_shift(x: int) -> int:
        if x < first_mate_start:
            return x
        if x >= old_mtl_end:
            return _shift_tail_abs(x)
        return -1

    _resolve_structural_pointers(assembled, objs_final, tags_final, ep_sz_final, shift_fn=_org_shift)
    if tempo_updated:
        _patch_nuendo_tempo(assembled, objs_final, bpm)
    validate_nuendo_arch(bytes(assembled))

    # Reassemble full RIF2
    new_arch = bytes(assembled)
    arch1_pos = chunks[arch1_idx][1]
    out = bytearray()
    out += b"RIF2"
    out += struct.pack(">Q", len(d_tgt) - len(a_tgt) + len(new_arch) - 16)
    out += d_tgt[12:16]
    out += d_tgt[16 : arch1_pos + 4]
    out += struct.pack(">Q", len(new_arch))
    out += new_arch
    out += d_tgt[arch1_pos + 12 + len(a_tgt) :]

    with open(out_path, "wb") as f:
        f.write(out)

    groups_report = {bdef.name: [nm for _, nm, _, _, _ in ch] for bdef, _, _, _, ch in bus_allocations}
    non_excluded_ungrouped = [nm for _, nm, _, _, _ in ungrouped_vocals if not is_track_excluded(nm)]
    if non_excluded_ungrouped:
        groups_report["Top-Level (Stereo Out)"] = non_excluded_ungrouped

    note = "Đã gom Folder, tạo Group Channel, route Bus và tô màu đồng bộ."
    if silence_stats["tracks_split"] > 0:
        grid_info = f", Grid {silence_stats['grid_snap']} @ {silence_stats['bpm']} BPM" if silence_stats.get("grid_sec", 0) > 0 else ""
        note += f" Đã cắt im lặng {silence_stats['tracks_split']} track ({silence_stats['total_segments']} đoạn, bỏ {silence_stats['silence_removed_sec']}s{grid_info}) + Fade In/Out."
    if markers_list:
        note += f" Đã tạo {len(markers_list)} Marker cấu trúc bài nhạc."

    return {
        "daw": "Nuendo / Cubase",
        "output_path": out_path,
        "groups": groups_report,
        "silence_stats": silence_stats,
        "markers": markers_list,
        "note": note,
    }


def extract_nuendo_track_clips(in_path: str) -> list[dict]:
    """Extract existing timeline clip spans [(start_sec, end_sec, offset_sec)] per MAudioTrackEvent."""
    _, chunks = load_rif2_chunks(in_path)
    arch1_idx, _ = _find_chunk_indices(chunks)
    arch = chunks[arch1_idx][3]
    _, objs, _ = parse_arch_objects(arch)
    out: list[dict] = []
    for m in [o for o in objs if o[4] == "MAudioTrackEvent"]:
        tname = get_track_name(arch, objs, m)
        stem, wp = _extract_clip_info_from_track(arch, objs, m, in_path)
        sr = 48000
        if wp:
            from engine.dsp.silence import read_wav_metadata
            meta = read_wav_metadata(wp)
            if meta:
                sr = meta["sr"]
        maes = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioEvent"]
        spans: list[tuple[float, float, float]] = []
        for mae in maes:
            st_sec, ln_samp, off_samp = struct.unpack(">ddd", arch[mae[2] + 2 : mae[2] + 26])
            dur_s = max(0.0, ln_samp / float(sr))
            off_s = max(0.0, off_samp / float(sr))
            if dur_s > 0.05:
                spans.append((st_sec, st_sec + dur_s, off_s))
        out.append({"key": m[0], "name": tname or stem, "wav_path": wp, "sr": sr, "spans": spans})
    return out


def apply_gain_staging_nuendo(
    in_path: str,
    out_path: str,
    track_plans: list[dict],
    markers: Optional[list[dict]] = None,
    update_markers: bool = True,
) -> dict:
    """
    Apply per-segment clip gain (float32 linear gain at vcn[0]-10:vcn[0]-6),
    phrase-safe event splits + fades, and optional SONG STRUCTURE Marker Track
    to a Nuendo (.npr) / Cubase (.cpr) project.
    """
    d_tgt, chunks = load_rif2_chunks(in_path)
    arch1_idx, _ = _find_chunk_indices(chunks)
    a_tgt = chunks[arch1_idx][3]
    tags, objs, crossings = parse_arch_objects(a_tgt)
    if crossings != 0:
        raise ValueError(f"Cấu trúc ARCH1 có lỗi lồng nhau ({crossings}).")

    mtl_top = [o for o in objs if o[4] == "MTrackList"][0]
    old_mtl_end = mtl_top[3]
    all_mates = [o for o in objs if o[4] == "MAudioTrackEvent" and mtl_top[2] + 22 <= o[0] < old_mtl_end]

    target_base_offs = discover_base_offsets(tags, objs)
    direct_children_gs = []
    cur_pos_gs = mtl_top[2] + 22
    for o in objs:
        if (
            o[4] in ("MFolderTrack", "MAudioTrackEvent", "MDeviceTrackEvent", "MMarkerTrackEvent")
            and o[0] >= cur_pos_gs
            and o[3] <= old_mtl_end
        ):
            direct_children_gs.append(o)
            cur_pos_gs = o[3]
    max_base_pos = max(target_base_offs.values())
    ins_at_after_bases = next((c[0] for c in direct_children_gs if c[0] > max_base_pos), mtl_top[2] + 22)

    plan_by_wav: dict[str, dict] = {}
    plan_by_name: dict[str, dict] = {}
    for tp in track_plans:
        if tp.get("wav_path"):
            plan_by_wav[os.path.normcase(os.path.abspath(tp["wav_path"]))] = tp
        if tp.get("track_name"):
            plan_by_name[tp["track_name"].strip().lower()] = tp

    prefix_defs = {o[4]: o[6] for o in objs if o[0] < ins_at_after_bases and o[5] == "DEF"}
    fade_state = {
        "mfade_base_defined": ("MFadeIn" in prefix_defs or "MFadeOut" in prefix_defs),
        "fade_in_defined": "MFadeIn" in prefix_defs,
        "fade_out_defined": "MFadeOut" in prefix_defs,
        "lin_interp_defined": "MLinearInterpolator" in prefix_defs,
        "emitted_defs": set(),
    }
    mae_def = [o for o in objs if o[4] == "MAudioEvent" and o[5] == "DEF"]
    vcn_def = [o for o in objs if o[4] == "VolumeCurveDataNode" and o[5] == "DEF"]
    mae_ref_bytes = _PH_MAE_PTR if mae_def else b""
    vcn_ref_bytes = _PH_VCN_PTR if vcn_def else b""
    vcn_old_conc = vcn_def[0][6] if vcn_def else None

    existing_visible_mts = [
        o for o in objs if o[4] == "MMarkerTrackEvent" and mtl_top[2] + 22 <= o[0] < old_mtl_end
    ]
    inline_mts_tail = [o for o in objs if o[0] >= old_mtl_end and o[4] == "MMarkerTrackEvent"]
    replaced_mt_ranges = (
        ([(existing_visible_mts[0][0], existing_visible_mts[0][3])] if existing_visible_mts else [])
        + [(im[0], im[3]) for im in inline_mts_tail]
    ) if (update_markers and markers) else []

    mate_def_conc_to_name = {
        o[6]: o[4]
        for o in objs
        if o[5] == "DEF"
        and (
            any(m[0] <= o[0] and o[3] <= m[3] for m in all_mates)
            or any(rs <= o[0] and o[3] <= re_ for rs, re_ in replaced_mt_ranges)
        )
    }
    for pos, info in tags.items():
        if info[0] == "BASE" and (
            any(m[0] <= pos < m[3] for m in all_mates)
            or any(rs <= pos < re_ for rs, re_ in replaced_mt_ranges)
        ):
            mate_def_conc_to_name.setdefault(pos, info[1])
    mate_ph_by_conc = {
        conc: struct.pack(">Q", 0x8000000000777800 + idx)
        for idx, conc in enumerate(sorted(mate_def_conc_to_name))
    }
    mate_ph_to_name = {ph: mate_def_conc_to_name[conc] for conc, ph in mate_ph_by_conc.items()}

    ext_targets = {pos: info[1] for pos, info in tags.items() if pos < old_mtl_end}
    ext_targets.update(mate_def_conc_to_name)
    ext_targets[0x7777A1] = "MFadeIn"
    ext_targets[0x7777A2] = "MFadeOut"
    ext_targets[0x7777A3] = "MLinearInterpolator"
    ext_targets[0x7777A4] = "PAudioClip"
    ext_targets[0x7777A5] = "MAudioEvent"
    ext_targets[0x7777A6] = "VolumeCurveDataNode"
    ext_targets[0x7777B1] = "MMarkerEvent"
    ext_targets[0x7777B2] = "FAttributes"
    for idx, cname in enumerate(mate_def_conc_to_name.values()):
        ext_targets[0x777800 + idx] = cname

    reps: list[tuple[int, int, bytes]] = []
    tail_old_defs: dict[int, str] = {}
    tracks_processed = 0
    total_clips = 0

    for m in all_mates:
        tname = get_track_name(a_tgt, objs, m)
        stem, wp = _extract_clip_info_from_track(a_tgt, objs, m, in_path)
        tp = None
        if wp:
            tp = plan_by_wav.get(os.path.normcase(os.path.abspath(wp)))
        if tp is None and tname:
            tp = plan_by_name.get(tname.strip().lower())
        if tp is None and stem:
            tp = plan_by_name.get(stem.strip().lower())
        if tp is None or not tp.get("segments"):
            _track_unreplaced_fade_defs(a_tgt, objs, m, fade_state, reps, tail_old_defs)
            continue

        segs = [
            (s["start_sec"], s["end_sec"], s["fade_in_s"], s["fade_out_s"], s["gain_db"], s["offset_sec"])
            for s in tp["segments"]
        ]
        m_blob = a_tgt[m[0] : m[3]]
        rel_objs = [
            (o[0] - m[0], o[1] - m[0], o[2] - m[0], o[3] - m[0], o[4], o[5], o[6])
            for o in objs
            if m[0] <= o[0] and o[3] <= m[3]
        ]
        new_m_blob, ok_split = _split_track_audio_events(
            m_blob,
            rel_objs,
            segs,
            int(tp.get("sr", 48000)),
            fade_state,
            mae_ref_bytes,
            vcn_ref_bytes,
            absolute_times=True,
        )
        if ok_split:
            rel_split = _reparse_track_rel_objs(new_m_blob, ext_targets)
            mut_m = bytearray(new_m_blob)
            for ro in rel_split:
                if ro[5] == "REF" and ro[6] in mate_ph_by_conc:
                    mut_m[ro[0] : ro[0] + 8] = mate_ph_by_conc[ro[6]]
            reps.append((m[0], m[3], bytes(mut_m)))
            tracks_processed += 1
            total_clips += len(segs)
        else:
            _track_unreplaced_fade_defs(a_tgt, objs, m, fade_state, reps, tail_old_defs)

    # Optional Marker Track update inside MTrackList
    markers_written = 0

    promoted_ref_starts = _promote_orphaned_fade_defs(
        objs, mate_def_conc_to_name, fade_state, reps,
        skip_ranges=[(im[0], im[3]) for im in inline_mts_tail],
    )
    delta_mt_tbl = 0
    emitted_fattr_def = False

    if update_markers and markers:
        mt_insert_pos = existing_visible_mts[0][0] if existing_visible_mts else ins_at_after_bases
        fattr_before_mt = (
            "FAttributes" not in prefix_defs
            and any(
                o[4] == "FAttributes" and o[5] == "DEF" and ins_at_after_bases <= o[0] < mt_insert_pos
                for o in objs
            )
        )
        mt_blob, emitted_fattr_def = _build_marker_track_blob(
            markers,
            target_base_offs,
            prefix_defs,
            fattr_use_placeholder=fattr_before_mt,
        )
        markers_written = len(markers)
        if existing_visible_mts:
            mt0 = existing_visible_mts[0]
            reps.append((mt0[0], mt0[3], mt_blob))
        else:
            ins_at = ins_at_after_bases
            reps.append((ins_at, ins_at, mt_blob))
            old_top_cnt = struct.unpack(">I", a_tgt[mtl_top[2] + 18 : mtl_top[2] + 22])[0]
            reps.append((mtl_top[2] + 18, mtl_top[2] + 22, struct.pack(">I", old_top_cnt + 1)))
            delta_mt_tbl = 1
        for im in inline_mts_tail:
            reps.append((im[0], im[3], _PH_MARKER_TRK_SZ))

    # Demote FAttributes DEF if MarkerTrack was placed before Track 0 and emitted it
    if emitted_fattr_def:
        mt_skip_end = existing_visible_mts[0][3] if existing_visible_mts else ins_at_after_bases
        fattr_conc = [
            o[6] for o in objs
            if o[4] == "FAttributes" and o[5] == "DEF" and o[0] >= mt_skip_end
        ]
        if fattr_conc:
            mate_ph_by_conc[fattr_conc[0]] = _PH_FATTR_REF
            # Also demote FAttributes DEF in any un-replaced track or tail (never inside mt_blob itself)
            for o in objs:
                if o[4] == "FAttributes" and o[5] == "DEF" and o[0] >= mt_skip_end:
                    if not any(rs <= o[0] and o[3] <= re_ for rs, re_, _ in reps):
                        reps.append((o[0], o[1], _PH_FATTR_REF))
                    else:
                        for r_i, (rs, re_, rb) in enumerate(reps):
                            if rs <= o[0] and o[3] <= re_:
                                loc_objs = _reparse_track_rel_objs(rb, ext_targets)
                                loc_f = [lo for lo in loc_objs if lo[4] == "FAttributes" and lo[5] == "DEF"]
                                if loc_f:
                                    reps[r_i] = (
                                        rs,
                                        re_,
                                        apply_replacements_with_sizes(
                                            rb, loc_objs, [(loc_f[0][0], loc_f[0][1], _PH_FATTR_REF)]
                                        ),
                                    )

    # Demote tail DEFs newly emitted in MTrackList
    for cname in fade_state["emitted_defs"]:
        for o in objs:
            if o[0] >= old_mtl_end and o[5] == "DEF" and o[4] == cname:
                if any(im[0] <= o[0] and o[3] <= im[3] for im in inline_mts_tail):
                    continue
                tail_old_defs[o[6]] = cname
                ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                reps.append((o[0], o[1], ph))

    # Expand MRoot table only when adding a net-new Marker Track pointer
    mroot_objs_gs = [o for o in objs if o[4] == "MRoot"]
    mroot_end_gs = mroot_objs_gs[0][3] if mroot_objs_gs else len(a_tgt)
    old_table_start, old_p_ml, old_tbl_cnt = _find_mroot_track_table(a_tgt, mroot_end_gs)
    orig_sz_to_obj_gs = {o[1]: o for o in objs}
    old_tbl_mt_cnt_gs = sum(
        1
        for k in range(old_tbl_cnt)
        if (orig_sz_to_obj_gs.get(struct.unpack(">HQ", a_tgt[old_table_start + k * 10 : old_table_start + (k + 1) * 10])[1]) or (None,) * 5)[4]
        == "MMarkerTrackEvent"
    )
    eff_delta_mt_tbl = (1 - old_tbl_mt_cnt_gs) if (update_markers and markers) else 0
    if eff_delta_mt_tbl != 0:
        new_tbl_cnt = old_tbl_cnt + eff_delta_mt_tbl
        reps.append(
            (
                old_table_start - 2,
                old_p_ml,
                struct.pack(">H", new_tbl_cnt) + b"".join(struct.pack(">HQ", k + 1, 0) for k in range(new_tbl_cnt)),
            )
        )

    sorted_reps = sorted(reps, key=lambda r: r[0])

    def shift_off(x: int) -> int:
        s = x
        for rs, re_, rb in sorted_reps:
            if x >= re_:
                s += len(rb) - (re_ - rs)
        return s

    new_arch = bytearray(apply_replacements_with_sizes(a_tgt, objs, sorted_reps))

    for o in objs:
        if o[5] == "REF":
            if o[0] in promoted_ref_starts:
                continue
            if any(rs <= o[0] and o[3] <= re_ for rs, re_, _ in sorted_reps):
                continue
            new_ref_pos = shift_off(o[0])
            if o[6] in tail_old_defs:
                cname = tail_old_defs[o[6]]
                ph = _PH_LIN_INTERP if cname == "MLinearInterpolator" else (_PH_FADE_IN if cname == "MFadeIn" else _PH_FADE_OUT)
                new_arch[new_ref_pos : new_ref_pos + 8] = ph
            elif o[6] in mate_ph_by_conc:
                new_arch[new_ref_pos : new_ref_pos + 8] = mate_ph_by_conc[o[6]]
            elif vcn_old_conc is not None and o[6] == vcn_old_conc:
                new_arch[new_ref_pos : new_ref_pos + 8] = _PH_VCN_PTR
            else:
                new_tgt = shift_off(o[6])
                new_arch[new_ref_pos : new_ref_pos + 8] = struct.pack(">Q", 0x8000000000000000 | new_tgt)

    tags_mid, objs_mid, _ = parse_arch_objects(bytes(new_arch))
    _patch_fade_placeholders(new_arch, objs_mid)
    mid_def_conc = {}
    for o in objs_mid:
        if o[5] == "DEF" and o[4] not in mid_def_conc:
            mid_def_conc[o[4]] = o[6]
    for pos, info in sorted(tags_mid.items()):
        if info[0] == "BASE" and info[1] not in mid_def_conc:
            mid_def_conc[info[1]] = pos
    for ph, cname in mate_ph_to_name.items():
        if cname not in mid_def_conc:
            continue
        rep = struct.pack(">Q", 0x8000000000000000 | mid_def_conc[cname])
        pos_s = 0
        while True:
            hit = new_arch.find(ph, pos_s)
            if hit == -1:
                break
            new_arch[hit : hit + 8] = rep
            pos_s = hit + 8

    tags_final, objs_final, cross_final = parse_arch_objects(bytes(new_arch))
    assert cross_final == 0, f"Crossings after gain-stage: {cross_final}"
    ep_objs = [o for o in objs_final if o[4] == "ElastiquePreset"]
    ep_sz = ep_objs[0][1] if ep_objs else None
    _resolve_structural_pointers(new_arch, objs_final, tags_final, ep_sz, shift_fn=shift_off)
    validate_nuendo_arch(bytes(new_arch))

    arch1_pos = chunks[arch1_idx][1]
    out = bytearray()
    out += b"RIF2"
    out += struct.pack(">Q", len(d_tgt) - len(a_tgt) + len(new_arch) - 16)
    out += d_tgt[12:16]
    out += d_tgt[16 : arch1_pos + 4]
    out += struct.pack(">Q", len(new_arch))
    out += bytes(new_arch)
    out += d_tgt[arch1_pos + 12 + len(a_tgt) :]
    with open(out_path, "wb") as f:
        f.write(out)

    note = f"Đã Gain-Stage {tracks_processed} track ({total_clips} clip) theo chuẩn -18 LUFS / -8 dBFS Peak."
    if markers_written > 0:
        note += f" Đã ghi {markers_written} Marker cấu trúc bài nhạc."
    return {
        "daw": "Nuendo / Cubase",
        "output_path": out_path,
        "tracks_processed": tracks_processed,
        "total_clips": total_clips,
        "markers_written": markers_written,
        "native_clip_gain_supported": True,
        "note": note,
    }


def read_nuendo_markers(in_path: str) -> list[dict[str, Any]]:
    """Read MMarkerEvent labels and start_sec from a Nuendo (.npr) / Cubase (.cpr) file."""
    _, chunks = load_rif2_chunks(in_path)
    arch_idx = _find_chunk_indices(chunks)[0]
    arch = next(x for x in chunks[arch_idx] if isinstance(x, (bytes, bytearray)) and len(x) > 64)
    _, objs, _ = parse_arch_objects(arch)
    markers: list[dict[str, Any]] = []
    for _start, _sz_off, bstart, bend, nm, _kind, _tgt in objs:
        if nm != "MMarkerEvent":
            continue
        body = arch[bstart:bend]
        if len(body) < 18:
            continue
        slen = struct.unpack(">I", body[0:4])[0]
        if 0 < slen < 256 and 4 + slen + 14 <= len(body):
            raw_s = body[4 : 4 + slen].decode("utf-8", errors="replace")
            clean_name = "".join(ch for ch in raw_s if ch.isprintable() and ch != "\ufeff").strip().upper()
            start_sec = struct.unpack(">d", body[4 + slen + 6 : 4 + slen + 14])[0]
            if math.isfinite(start_sec) and start_sec >= 0.0:
                markers.append({"label": clean_name or "MARKER", "start_sec": round(float(start_sec), 4)})
    markers.sort(key=lambda x: x["start_sec"])
    return markers
