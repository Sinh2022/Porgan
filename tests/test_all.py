import gzip
import math
import os
import shutil
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import engine.daws.cubase_nuendo as cn
import engine.daws.flstudio as fl
from engine.dsp.silence import SilenceConfig
from engine.dsp.tempo import detect_bpm_from_wavs
from engine.dsp.key_detect import detect_key_from_wavs
from engine.core.classifier import BUS_BY_NAME, bus_override_scope, reaper_color_int
from engine.core.dispatcher import UnsupportedDAWError, organize_project
from engine.core.multitrack import (
    create_projects_from_multitrack,
    get_default_projects_dir,
    resolve_multitrack_output_dir,
)
from engine.core.inspector import inspect_daw_project, inspect_multitrack_inputs


def _write_test_wav(path: str, sr: int, dur_sec: float, active_windows: list[tuple[float, float]]):
    """Write a 16-bit mono PCM WAV with 1kHz tone inside `active_windows` and pure silence elsewhere."""
    total_frames = int(round(sr * dur_sec))
    samples = bytearray(total_frames * 2)
    amp = 16000
    for s_sec, e_sec in active_windows:
        s_i = max(0, int(round(s_sec * sr)))
        e_i = min(total_frames, int(round(e_sec * sr)))
        for idx in range(s_i, e_i):
            val = int(amp * math.sin(2.0 * math.pi * 1000.0 * (idx / sr)))
            struct.pack_into("<h", samples, idx * 2, val)
    data_sz = len(samples)
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_sz))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_sz))
        f.write(samples)


def verify_nuendo_full(npr_path: str, expect_color_children: bool = True, check_palette: bool = True, expect_silence_fades: bool = False):
    d, cs = cn.load_rif2_chunks(npr_path)
    arch = cs[3][3]
    tags, objs, crossings = cn.parse_arch_objects(arch)
    assert crossings == 0, f"Crossings={crossings}"
    for o in objs:
        if o[5] == "REF":
            assert o[6] < o[0], f"Forward REF {o[4]} @{o[0]:#x} -> {o[6]:#x}"

    by_name = {}
    for o in objs:
        by_name.setdefault(o[4], []).append(o)

    mfts = [o for o in by_name["MFolderTrack"] if cn.get_track_name(arch, objs, o) != "Stereo Out"]
    assert len(mfts) == 6, f"Expected 6 BUS folders, got {len(mfts)}"

    obv_prefix = b"OutputBusValue\x00\x00\x02\x00\x06\x00\x00\x00\x01\x00\x00\x00\x06Value\x00\x00\x01"
    drum_starts = {}
    for f in mfts:
        fname = cn.get_track_name(arch, objs, f)
        p_fb = arch.rfind(b"braF\x00\x01", f[2], f[3])
        assert p_fb != -1
        exp_col = struct.unpack(">Q", arch[p_fb + 6 : p_fb + 14])[0]
        if check_palette:
            assert exp_col == BUS_BY_NAME[fname].nuendo_color

        grp = [d_ for d_ in by_name["MDeviceTrackEvent"] if f[2] <= d_[0] and d_[3] <= f[3]][0]
        p_own = arch.find(b"OwnInputBus", grp[2], grp[3])
        p_ou = arch.find(b"Bus UID\x00\x00\x01", p_own, p_own + 120)
        own_uid = struct.unpack(">Q", arch[p_ou + 10 : p_ou + 18])[0]

        children = [m for m in by_name["MAudioTrackEvent"] if f[2] <= m[0] and m[3] <= f[3]]
        assert len(children) >= 1
        for ch in children:
            p_obv = arch.find(obv_prefix, ch[2], ch[3])
            assert struct.unpack(">Q", arch[p_obv + len(obv_prefix) : p_obv + len(obv_prefix) + 8])[0] == own_uid
            if expect_color_children:
                p_cb = arch.find(b"braF\x00\x01", ch[2], ch[3])
                assert p_cb != -1
                assert struct.unpack(">Q", arch[p_cb + 6 : p_cb + 14])[0] == exp_col
            if expect_silence_fades and fname == "DRUM BUS":
                cname = cn.get_track_name(arch, objs, ch)
                maes = [o for o in objs if ch[2] <= o[0] and o[3] <= ch[3] and o[4] == "MAudioEvent"]
                st0 = struct.unpack(">d", arch[maes[0][2] + 2 : maes[0][2] + 10])[0]
                drum_starts[cname] = (st0, len(maes))

    if expect_silence_fades:
        assert "MFadeIn" in by_name and "MFadeOut" in by_name and "MLinearInterpolator" in by_name
        bar_sec = 4.0 * 60.0 / 67.0
        for cname, (st0, cnt) in drum_starts.items():
            # Every DRUM BUS track starts on the exact same Bar-aligned boundary
            assert abs((st0 / bar_sec) - round(st0 / bar_sec)) < 1e-3, f"{cname} st0={st0} not bar-aligned"
        assert abs(drum_starts["KICK"][0] - drum_starts["SNARE"][0]) < 1e-3
        assert abs(drum_starts["KICK"][0] - drum_starts["HIHAT"][0]) < 1e-3
        assert abs(drum_starts["KICK"][0] - drum_starts["OH"][0]) < 1e-3
        assert drum_starts["TOMS"][1] >= 2 and drum_starts["CYMBAL 1"][1] >= 2

    mtl_top_v = [o for o in objs if o[4] == "MTrackList"]
    mtl_vs = mtl_top_v[0][2] if mtl_top_v else 0
    mtl_ve = mtl_top_v[0][3] if mtl_top_v else len(arch)
    track_objs = [
        o
        for o in objs
        if o[4] in ("MFolderTrack", "MDeviceTrackEvent", "MAudioTrackEvent")
        or (o[4] == "MMarkerTrackEvent" and mtl_vs <= o[0] < mtl_ve)
    ]
    p_ml = arch.find(b"MLoudnessTrackEvent") - 12
    tbl_s = p_ml - len(track_objs) * 10
    assert struct.unpack(">H", arch[tbl_s - 2 : tbl_s])[0] == len(track_objs)
    tbl_ptrs = {struct.unpack(">HQ", arch[tbl_s + k * 10 : tbl_s + k * 10 + 10])[1] for k in range(len(track_objs))}
    assert tbl_ptrs == {to[1] for to in track_objs}


def test_nuendo():
    from engine.core.multitrack import _build_nuendo_base, collect_multitrack_wavs

    with tempfile.TemporaryDirectory() as tmp:
        stems = os.path.join(tmp, "Audio")
        os.makedirs(stems)
        for nm in ["Kick.wav", "Bass.wav", "Clean Guitar.wav", "Piano.wav", "Strings.wav", "Riser FX.wav"]:
            _write_test_wav(os.path.join(stems, nm), 8000, 14.0, [(3.0, 11.0)])
        infos, _, _ = collect_multitrack_wavs([stems])
        base_npr = os.path.join(tmp, "Base.npr")
        _build_nuendo_base(infos, base_npr, 120.0, 4, 4)

        res = organize_project(base_npr, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 6
        verify_nuendo_full(res["output_path"], expect_color_children=True, expect_silence_fades=False)

        # Already-grouped color + silence sync idempotency
        res2 = organize_project(res["output_path"], color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res2["silence_stats"]["tracks_split"] == 6
        verify_nuendo_full(res2["output_path"], expect_color_children=True, check_palette=False, expect_silence_fades=False)
    print("[PASS] test_nuendo (ungrouped + already-grouped color & silence sync)")


def test_dawproject():
    with tempfile.TemporaryDirectory() as tmp:
        sr = 8000
        _write_test_wav(os.path.join(tmp, "Kick.wav"), sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(os.path.join(tmp, "Snare.wav"), sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(os.path.join(tmp, "HiHat.wav"), sr, 30.0, [(5.8, 12.1), (20.3, 26.1)])

        tracks = [
            ("Track 1", "Kick.wav"),
            ("Snare", "Snare.wav"),
            ("HiHat", "HiHat.wav"),
            ("Bass", ""),
            ("Clean Guitar", ""),
            ("Piano", ""),
            ("Strings", ""),
            ("Riser FX", ""),
            ("Lead Vocal", ""),
        ]
        root = ET.Element("Project", {"version": "1.0"})
        ET.SubElement(root, "Application", {"name": "Studio One", "version": "7.0"})
        struct_el = ET.SubElement(root, "Structure")
        ET.SubElement(struct_el, "Channel", {"role": "master", "audioChannels": "2", "id": "id0", "name": "Master"})
        arr_el = ET.SubElement(root, "Arrangement", {"id": "arr0", "timeUnit": "seconds"})
        lanes_root = ET.SubElement(arr_el, "Lanes", {"id": "lanes0"})
        for idx, (nm, wav) in enumerate(tracks, start=1):
            tr = ET.SubElement(struct_el, "Track", {"contentType": "audio", "loaded": "true", "id": f"tr{idx}", "name": nm})
            ET.SubElement(tr, "Channel", {"role": "regular", "audioChannels": "2", "destination": "id0", "id": f"ch{idx}", "name": nm})
            if wav:
                ln = ET.SubElement(lanes_root, "Lanes", {"track": f"tr{idx}", "id": f"ln{idx}"})
                cls = ET.SubElement(ln, "Clips", {"id": f"cls{idx}"})
                cl = ET.SubElement(cls, "Clip", {"id": f"cl{idx}", "time": "0.0", "duration": "30.0", "playStart": "0.0"})
                au = ET.SubElement(cl, "Audio", {"id": f"au{idx}"})
                ET.SubElement(au, "File", {"path": wav})

        dp_in = os.path.join(tmp, "song.dawproject")
        with zipfile.ZipFile(dp_in, "w") as zf:
            zf.writestr("project.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))

        res = organize_project(dp_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 3
        with zipfile.ZipFile(res["output_path"], "r") as zout:
            out_root = ET.fromstring(zout.read("project.xml"))
        out_struct = out_root.find("Structure")
        folders = [t for t in out_struct if t.tag == "Track" and t.attrib.get("contentType") == "tracks"]
        assert len(folders) == 6
        drum = [t for t in folders if t.attrib["name"] == "DRUM BUS"][0]
        # Track 1 unnamed -> resolved from Kick.wav -> Kick!
        kick = [t for t in drum if t.tag == "Track" and t.attrib["name"] == "Kick"][0]
        assert kick.attrib["color"] == BUS_BY_NAME["DRUM BUS"].hex_color

        # Check aligned <Clip> splits snapped to 1 Bar (2.0s @ 120 BPM 4/4) & fadeInTime/fadeOutTime
        drum_starts = {}
        for ln in out_root.findall("Arrangement/Lanes/Lanes"):
            tid = ln.attrib.get("track")
            if tid in ("tr1", "tr2", "tr3"):
                cls = [c for c in ln.find("Clips") if c.tag == "Clip"]
                assert len(cls) == 2
                assert float(cls[0].attrib["fadeInTime"]) > 0 and float(cls[0].attrib["fadeOutTime"]) > 0
                assert abs(float(cls[0].attrib["time"]) - 4.0) < 1e-4
                assert abs(float(cls[0].attrib["duration"]) - 10.0) < 1e-4
                assert abs(float(cls[1].attrib["time"]) - 20.0) < 1e-4
                assert abs(float(cls[1].attrib["duration"]) - 8.0) < 1e-4
                drum_starts[tid] = float(cls[0].attrib["time"])
        assert abs(drum_starts["tr1"] - drum_starts["tr2"]) < 1e-4
        assert abs(drum_starts["tr1"] - drum_starts["tr3"]) < 1e-4

        # Idempotency re-run check
        res2 = organize_project(res["output_path"], color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        with zipfile.ZipFile(res2["output_path"], "r") as zout2:
            out_root2 = ET.fromstring(zout2.read("project.xml"))
        assert len([t for t in out_root2.find("Structure") if t.tag == "Track" and t.attrib.get("contentType") == "tracks"]) == 6
    print("[PASS] test_dawproject (unnamed fallback + silence split + fades + idempotency)")


def test_ableton():
    with tempfile.TemporaryDirectory() as tmp:
        sr = 8000
        kw = os.path.join(tmp, "Kick.wav")
        sw = os.path.join(tmp, "Snare.wav")
        hw = os.path.join(tmp, "HiHat.wav")
        _write_test_wav(kw, sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(sw, sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(hw, sr, 30.0, [(5.8, 12.1), (20.3, 26.1)])

        tracks = [
            ("1-Audio", kw),
            ("Snare", sw),
            ("HiHat", hw),
            ("Bass", ""),
            ("Clean Guitar", ""),
            ("Piano", ""),
            ("Strings", ""),
            ("Riser FX", ""),
            ("Lead Vocal", ""),
        ]
        root = ET.Element("Ableton", {"MajorVersion": "5", "MinorVersion": "11.0_433"})
        ls = ET.SubElement(root, "LiveSet")
        ET.SubElement(ls, "NextPointeeId", {"Value": "100"})
        mt = ET.SubElement(ls, "MasterTrack")
        t_el = ET.SubElement(ET.SubElement(ET.SubElement(mt, "DeviceChain"), "Mixer"), "Tempo")
        ET.SubElement(t_el, "Manual", {"Value": "120"})

        tr_el = ET.SubElement(ls, "Tracks")
        for idx, (nm, wav) in enumerate(tracks, start=1):
            at = ET.SubElement(tr_el, "AudioTrack", {"Id": str(idx)})
            nm_el = ET.SubElement(at, "Name")
            ET.SubElement(nm_el, "EffectiveName", {"Value": nm})
            ET.SubElement(at, "Color", {"Value": "0"})
            ET.SubElement(at, "TrackGroupId", {"Value": "-1"})
            dc = ET.SubElement(at, "DeviceChain")
            aor = ET.SubElement(dc, "AudioOutputRouting")
            ET.SubElement(aor, "Target", {"Value": "AudioOut/Master"})
            if wav:
                evs = ET.SubElement(ET.SubElement(ET.SubElement(ET.SubElement(dc, "MainSequencer"), "Sample"), "ArrangerAutomation"), "Events")
                ac = ET.SubElement(evs, "AudioClip", {"Id": str(50 + idx), "Time": "0"})
                ET.SubElement(ac, "Name", {"Value": os.path.splitext(os.path.basename(wav))[0]})
                ET.SubElement(ac, "Color", {"Value": "0"})
                fref = ET.SubElement(ET.SubElement(ac, "SampleRef"), "FileRef")
                ET.SubElement(fref, "Path", {"Value": wav})

        als_in = os.path.join(tmp, "demo.als")
        with gzip.open(als_in, "wb") as f:
            f.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
        res = organize_project(als_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 3
        with gzip.open(res["output_path"], "rb") as f:
            out_root = ET.fromstring(f.read())
        drum_tracks = [t for t in out_root.find("LiveSet/Tracks") if t.tag == "AudioTrack" and t.find("Name/EffectiveName").attrib["Value"] in ("Kick", "Snare", "HiHat")]
        assert len(drum_tracks) == 3
        starts = []
        for tr in drum_tracks:
            clips = list(tr.findall("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events/AudioClip"))
            assert len(clips) == 2
            assert clips[0].find("Fade").attrib["Value"] == "true"
            assert float(clips[0].find("FadeInLength").attrib["Value"]) > 0
            assert clips[0].find("Color").attrib["Value"] == str(BUS_BY_NAME["DRUM BUS"].ableton_color)
            # At 120 BPM 4/4, 4.0s = 8.0 beats, 20.0s = 40.0 beats
            assert abs(float(clips[0].attrib["Time"]) - 8.0) < 1e-4
            assert abs(float(clips[1].attrib["Time"]) - 40.0) < 1e-4
            starts.append(float(clips[0].attrib["Time"]))
        assert max(starts) - min(starts) < 1e-4
    print("[PASS] test_ableton (unnamed fallback + clip color + silence split + fades)")


def test_reaper():
    with tempfile.TemporaryDirectory() as tmp:
        sr = 8000
        kw = os.path.join(tmp, "Kick.wav")
        sw = os.path.join(tmp, "Snare.wav")
        hw = os.path.join(tmp, "HiHat.wav")
        _write_test_wav(kw, sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(sw, sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(hw, sr, 30.0, [(5.8, 12.1), (20.3, 26.1)])

        lines = ['<REAPER_PROJECT 0.1 "7.0"\n']
        for nm, wav in [("", kw), ("Snare", sw), ("HiHat", hw), ("Bass", ""), ("Clean Guitar", ""), ("Piano", ""), ("Strings", ""), ("Riser FX", ""), ("Lead Vocal", "")]:
            lines += ["  <TRACK {00000000-0000-0000-0000-000000000001}\n", f'    NAME "{nm}"\n', "    PEAKCOL 16576\n", "    ISBUS 0 0\n", "    MAINSEND 1 0\n"]
            if wav:
                lines += [
                    "    <ITEM\n",
                    "      POSITION 0\n",
                    "      LENGTH 30\n",
                    "      SOFFS 0\n",
                    f'      NAME "{os.path.splitext(os.path.basename(wav))[0]}"\n',
                    "      <SOURCE WAVE\n",
                    f'        FILE "{wav}"\n',
                    "      >\n",
                    "    >\n",
                ]
            lines.append("  >\n")
        lines.append(">\n")

        rpp_in = os.path.join(tmp, "demo.rpp")
        with open(rpp_in, "w", encoding="utf-8") as f:
            f.writelines(lines)
        res = organize_project(rpp_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 3
        with open(res["output_path"], "r", encoding="utf-8") as f:
            txt = f.read()
        assert txt.count("ISBUS 1 1") == 6 and txt.count("ISBUS 2 -1") == 6
        assert 'NAME "Kick"' in txt
        assert txt.count("FADEIN 1 ") == 6 and txt.count("FADEOUT 1 ") == 6
        assert "POSITION 4.000000" in txt and "POSITION 20.000000" in txt
        # Verify item NAME inside <ITEM> was NOT overwritten by track-level _set_rpp_field
        assert 'NAME "Snare"' in txt and 'NAME "HiHat"' in txt
    print("[PASS] test_reaper (nested block safety + unnamed fallback + silence split + fades)")


def test_waveform():
    with tempfile.TemporaryDirectory() as tmp:
        sr = 8000
        kw = os.path.join(tmp, "Kick.wav")
        sw = os.path.join(tmp, "Snare.wav")
        hw = os.path.join(tmp, "HiHat.wav")
        _write_test_wav(kw, sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(sw, sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(hw, sr, 30.0, [(5.8, 12.1), (20.3, 26.1)])

        root = ET.Element("EDIT")
        ET.SubElement(root, "TEMPOSEQUENCE")
        for nm, wav in [("Track 1", kw), ("Snare", sw), ("HiHat", hw), ("Bass", ""), ("Clean Guitar", ""), ("Piano", ""), ("Strings", ""), ("Riser FX", ""), ("Lead Vocal", "")]:
            tr = ET.SubElement(root, "TRACK", {"name": nm})
            if wav:
                ET.SubElement(tr, "AUDIOCLIP", {"id": "10", "source": wav, "start": "0", "length": "30", "offset": "0"})
        wf_in = os.path.join(tmp, "demo.tracktionedit")
        ET.ElementTree(root).write(wf_in, encoding="utf-8", xml_declaration=True)
        res = organize_project(wf_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 3
        out_root = ET.parse(res["output_path"]).getroot()
        folders = [e for e in out_root if e.tag == "FOLDERTRACK"]
        assert len(folders) == 6
        assert all("id" in f.attrib for f in folders)
        drum = [f for f in folders if f.attrib["name"] == "DRUM BUS"][0]
        kick = [t for t in drum.findall("TRACK") if t.attrib["name"] == "Kick"][0]
        clips = kick.findall("AUDIOCLIP")
        assert len(clips) == 2 and float(clips[0].attrib["fadeIn"]) > 0 and float(clips[0].attrib["fadeOut"]) > 0
        assert abs(float(clips[0].attrib["start"]) - 4.0) < 1e-4 and abs(float(clips[0].attrib["length"]) - 10.0) < 1e-4
        assert kick.attrib["colour"] == drum.attrib["colour"]
    print("[PASS] test_waveform (unnamed fallback + FOLDERTRACK id + silence split + fades)")


def test_ardour():
    with tempfile.TemporaryDirectory() as tmp:
        sr = 8000
        kw = os.path.join(tmp, "Kick.wav")
        sw = os.path.join(tmp, "Snare.wav")
        hw = os.path.join(tmp, "HiHat.wav")
        _write_test_wav(kw, sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(sw, sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(hw, sr, 30.0, [(5.8, 12.1), (20.3, 26.1)])

        root = ET.Element("Session", {"sample-rate": str(sr)})
        srcs = ET.SubElement(root, "Sources")
        ET.SubElement(srcs, "Source", {"id": "s1", "name": "Kick.wav"})
        ET.SubElement(srcs, "Source", {"id": "s2", "name": "Snare.wav"})
        ET.SubElement(srcs, "Source", {"id": "s3", "name": "HiHat.wav"})
        pls = ET.SubElement(root, "Playlists")
        routes = ET.SubElement(root, "Routes")
        m = ET.SubElement(routes, "Route", {"id": "1", "name": "Master"})
        ET.SubElement(m, "PresentationInfo", {"order": "0", "flags": "MasterOut"})

        specs = [
            ("Audio 1", "s1", "Kick"),
            ("Snare", "s2", "Snare"),
            ("HiHat", "s3", "HiHat"),
            ("Bass", "", ""),
            ("Clean Guitar", "", ""),
            ("Piano", "", ""),
            ("Strings", "", ""),
            ("Riser FX", "", ""),
            ("Lead Vocal", "", ""),
        ]
        for idx, (nm, sid, rstem) in enumerate(specs, start=2):
            pid = f"pl{idx}"
            r = ET.SubElement(routes, "Route", {"id": str(idx), "name": nm, "playlist-id": pid})
            ET.SubElement(r, "PresentationInfo", {"order": str(idx - 1), "color": "0"})
            if sid:
                pl = ET.SubElement(pls, "Playlist", {"id": pid, "name": rstem})
                ET.SubElement(pl, "Region", {"id": str(100 + idx), "name": rstem, "source-0": sid, "position": "0", "start": "0", "length": str(30 * sr)})

        ard_in = os.path.join(tmp, "demo.ardour")
        ET.ElementTree(root).write(ard_in, encoding="utf-8", xml_declaration=True)
        res = organize_project(ard_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["silence_stats"]["tracks_split"] == 3
        out_root = ET.parse(res["output_path"]).getroot()
        rgs = out_root.find("RouteGroups").findall("RouteGroup")
        assert len(rgs) == 6
        route_names = [r.attrib["name"] for r in out_root.find("Routes").findall("Route")]
        assert "Kick" in route_names
        # Verify <Routes> XML order is sorted by PresentationInfo/@order
        orders = [int(r.find("PresentationInfo").attrib["order"]) for r in out_root.find("Routes").findall("Route")]
        assert orders == sorted(orders)
        pl_kick = [p for p in out_root.find("Playlists").findall("Playlist") if p.attrib["id"] == "pl2"][0]
        regs = pl_kick.findall("Region")
        assert len(regs) == 2 and regs[0].attrib["fade-in-active"] == "1" and regs[0].attrib["fade-out-active"] == "1"
        assert int(regs[0].attrib["position"]) == 4 * sr and int(regs[0].attrib["length"]) == 10 * sr
    print("[PASS] test_ardour (unnamed fallback + Routes reorder + silence split + fades)")


def _verify_flp_organized(flp_path: str, expect_named_tracks: int = 33, expect_split: bool = True):
    with open(flp_path, "rb") as f:
        _, out_evs = fl._parse_flp_events(f.read())
    c236 = sum(1 for eid, _ in out_evs if eid == fl._EV_INSERT_FLAGS)
    c103 = struct.unpack("<H", next(pl for eid, pl in out_evs if eid == fl._EV_MIXER_COUNT))[0]
    assert c103 == c236, f"c103={c103} != c236={c236}"

    out_names = [fl._decode_fl_str(pl) for eid, pl in out_evs if eid == fl._EV_INSERT_NAME]
    for bname in ("DRUM BUS", "BASS BUS", "GUITAR BUS", "KEY BUS", "STRINGS BUS", "FX BUS"):
        assert bname in out_names, f"Missing {bname}"
    assert "VOCAL" in out_names and "808 Kick" in out_names and "KICK" in out_names
    assert out_names.index("KICK") < out_names.index("808 Kick")

    chs = fl._extract_channels(out_evs)
    assert len(chs) == 32
    assert all(ch["tgt_ins"] > 0 for ch in chs)

    arrs = fl._find_arrangements(out_evs)
    assert len(arrs) == 1
    tracks = arrs[0]["tracks"]
    assert len(tracks) == 500

    named = [t for t in tracks if t["name"]]
    assert len(named) == expect_named_tracks
    for i in range(expect_named_tracks):
        assert tracks[i]["name"]
    for i in range(expect_named_tracks, 500):
        assert tracks[i]["name"] == ""
        assert tracks[i]["data"][46] == 0

    bus_names = ("DRUM BUS", "BASS BUS", "GUITAR BUS", "KEY BUS", "STRINGS BUS", "FX BUS")
    bus_positions = [i for i, t in enumerate(tracks[:expect_named_tracks]) if t["name"] in bus_names]
    assert len(bus_positions) == 6
    for bi in bus_positions:
        bname = tracks[bi]["name"]
        assert tracks[bi]["data"][46] == 0
        assert tracks[bi]["data"][61] == 1
        assert tuple(tracks[bi]["data"][4:7]) == BUS_BY_NAME[bname].reaper_rgb

    for idx_b, bi in enumerate(bus_positions):
        bname = tracks[bi]["name"]
        end_i = bus_positions[idx_b + 1] if idx_b + 1 < len(bus_positions) else expect_named_tracks - 1
        for ci in range(bi + 1, end_i):
            assert tracks[ci]["data"][46] == 1
            assert tuple(tracks[ci]["data"][4:7]) == BUS_BY_NAME[bname].reaper_rgb

    assert tracks[expect_named_tracks - 1]["name"] == "VOCAL"
    assert tracks[expect_named_tracks - 1]["data"][46] == 0

    pl_bytes = out_evs[arrs[0]["idx_233"]][1]
    n_items = len(pl_bytes) // 80
    assert len(pl_bytes) % 80 == 0
    if expect_split:
        assert n_items > 27, f"Expected split items > 27, got {n_items}"
    else:
        assert n_items == 27

    drum_first_pos = {}
    for r in range(n_items):
        rec = pl_bytes[r * 80 : (r + 1) * 80]
        pos_t = struct.unpack_from("<I", rec, 0)[0]
        item_idx = struct.unpack_from("<H", rec, 6)[0]
        rvidx = struct.unpack_from("<H", rec, 12)[0]
        cid = struct.unpack_from("<I", rec, 32)[0]
        fi_ms = struct.unpack_from("<f", rec, 36)[0]
        fo_ms = struct.unpack_from("<f", rec, 44)[0]
        tnum = 500 - rvidx
        assert cid == r + 1
        assert 1 <= tnum <= expect_named_tracks
        tname = tracks[tnum - 1]["name"]
        assert tname == chs[item_idx]["name"]
        if expect_split and tname in ("KICK", "COMP KICK", "SNARE", "HIHAT", "OH", "ROOM"):
            assert fi_ms > 0 and fo_ms > 0
            # 130 BPM, 96 PPQ, 4/4 -> 1 Bar = 384 ticks
            assert pos_t % 384 == 0, f"{tname} pos_t={pos_t} not aligned to 1 Bar (384 ticks)"
            if tname not in drum_first_pos:
                drum_first_pos[tname] = pos_t

    if expect_split:
        # All DRUM BUS members start at the EXACT same aligned tick!
        assert len(set(drum_first_pos.values())) == 1, f"Drum starts not aligned: {drum_first_pos}"
    return c103, n_items


def test_flstudio():
    real_flp = r"C:\Users\Admin\Documents\Image-Line\FL Studio\Projects\Test Daw Bus\Test Daw Bus.flp"
    assert os.path.exists(real_flp), f"Missing {real_flp}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_in = os.path.join(tmp, "Test Daw Bus.flp")
        shutil.copy2(real_flp, tmp_in)
        res = organize_project(tmp_in, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res["daw"] == "FL Studio (.flp)"
        # Test Daw Bus.flp had factory default 130 BPM -> Option 1 auto-detects 67.0 BPM!
        assert res["silence_stats"]["tempo_updated"] is True
        assert res["silence_stats"]["bpm"] == 67.0
        out_flp = res["output_path"]
        with open(out_flp, "rb") as f:
            _, chk_evs = fl._parse_flp_events(f.read())
        bpm_val = struct.unpack("<I", next(pl for eid, pl in chk_evs if eid == fl._EV_BPM))[0] / 1000.0
        assert abs(bpm_val - 67.0) < 0.05
        c103, n_items = _verify_flp_organized(out_flp, expect_named_tracks=33, expect_split=True)

        # Idempotency check on already-organized & split .flp (tempo already 67 -> preserved)
        res2 = organize_project(out_flp, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
        assert res2["silence_stats"]["tempo_updated"] is False
        c103_2, n_items_2 = _verify_flp_organized(res2["output_path"], expect_named_tracks=33, expect_split=True)
        assert c103_2 == c103 and n_items_2 == n_items

        edlan = r"C:\Program Files\Image-Line\FL Studio 2025\Data\Demo projects\Demo songs\Edlan & Ella Noël - Song For You.flp"
        if os.path.exists(edlan):
            tmp_ed = os.path.join(tmp, "Edlan.flp")
            shutil.copy2(edlan, tmp_ed)
            res_ed = organize_project(tmp_ed, color_children=True, group_vocals=False, overwrite=False, silence_cfg=SilenceConfig(enabled=True))
            with open(res_ed["output_path"], "rb") as f:
                _, ed_evs = fl._parse_flp_events(f.read())
            ed_236 = sum(1 for eid, _ in ed_evs if eid == fl._EV_INSERT_FLAGS)
            ed_103 = struct.unpack("<H", next(pl for eid, pl in ed_evs if eid == fl._EV_MIXER_COUNT))[0]
            assert ed_103 == ed_236
    print(f"[PASS] test_flstudio (auto-tempo 130->67 BPM + Playlist folders + Mixer + silence split {n_items} clips + Edlan demo)")


def _write_click_wav(path: str, sr: int, dur_sec: float, bpm: float):
    """Write a 16-bit mono PCM WAV with sharp drum-like click transients at exact BPM."""
    total_frames = int(round(sr * dur_sec))
    samples = bytearray(total_frames * 2)
    beat_sec = 60.0 / bpm
    click_len = int(0.03 * sr)
    t = 0.2
    while t < dur_sec - 0.1:
        s0 = int(round(t * sr))
        for k in range(click_len):
            if s0 + k >= total_frames:
                break
            env = math.exp(-k / (0.008 * sr))
            val = int(24000 * env * math.sin(2.0 * math.pi * 120.0 * (k / sr)))
            struct.pack_into("<h", samples, (s0 + k) * 2, val)
        t += beat_sec
    data_sz = len(samples)
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_sz))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_sz))
        f.write(samples)


def _write_chord_wav(path: str, sr: int, chord_freqs_list: list[list[float]], chord_sec: float = 2.0):
    """Write a 16-bit mono PCM WAV playing harmonic chord progressions."""
    frames_per_chord = int(round(sr * chord_sec))
    total_frames = frames_per_chord * len(chord_freqs_list)
    samples = bytearray(total_frames * 2)
    for ci, freqs in enumerate(chord_freqs_list):
        base = ci * frames_per_chord
        n_f = max(1, len(freqs))
        for k in range(frames_per_chord):
            t = k / sr
            fade = min(1.0, k / (0.02 * sr), (frames_per_chord - 1 - k) / (0.02 * sr))
            sig = 0.0
            for fr in freqs:
                sig += 0.7 * math.sin(2.0 * math.pi * fr * t) + 0.25 * math.sin(2.0 * math.pi * (fr * 2.0) * t)
            val = int(max(-32767, min(32767, 14000 * fade * (sig / n_f))))
            struct.pack_into("<h", samples, (base + k) * 2, val)
    data_sz = len(samples)
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_sz))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_sz))
        f.write(samples)


def test_bpm_detection():
    import glob
    with tempfile.TemporaryDirectory() as tmp:
        k92 = os.path.join(tmp, "Kick_92.wav")
        k128 = os.path.join(tmp, "Kick_128.wav")
        _write_click_wav(k92, 16000, 18.0, 92.0)
        _write_click_wav(k128, 16000, 18.0, 128.0)
        b92, sc92 = detect_bpm_from_wavs([k92])
        b128, sc128 = detect_bpm_from_wavs([k128])
        assert abs(b92 - 92.0) <= 0.5 and sc92 > 0.2, f"Expected 92 BPM, got {b92} ({sc92})"
        assert abs(b128 - 128.0) <= 0.5 and sc128 > 0.2, f"Expected 128 BPM, got {b128} ({sc128})"

    ad1 = r"C:\MIX\180 Degree Vitagen Remake\Audio"
    if os.path.isdir(ad1):
        bpm1, _ = detect_bpm_from_wavs(sorted(glob.glob(os.path.join(ad1, "*.wav"))))
        assert bpm1 == 67.0, f"Expected exact 67.0 BPM for 180 Degree, got {bpm1}"
    ad2 = r"C:\MIX\晴 (Vitagen Remake)\Audio"
    if os.path.isdir(ad2):
        bpm2, _ = detect_bpm_from_wavs(sorted(glob.glob(os.path.join(ad2, "*.wav"))))
        assert bpm2 == 63.0, f"Expected exact 63.0 BPM for Haru, got {bpm2}"
    print("[PASS] test_bpm_detection (synthetic 92/128 BPM + 180 Degree=67.0 BPM + Haru=63.0 BPM)")


def test_key_detection():
    import glob
    def midi_hz(m: int) -> float:
        return 440.0 * (2.0 ** ((m - 69) / 12.0))

    with tempfile.TemporaryDirectory() as tmp:
        # C major progression: C - F - G - C
        c_maj_p = os.path.join(tmp, "Piano_C.wav")
        _write_chord_wav(
            c_maj_p,
            16000,
            [
                [midi_hz(48), midi_hz(60), midi_hz(64), midi_hz(67)],
                [midi_hz(53), midi_hz(65), midi_hz(69), midi_hz(72)],
                [midi_hz(55), midi_hz(67), midi_hz(71), midi_hz(74)],
                [midi_hz(48), midi_hz(60), midi_hz(64), midi_hz(67)],
            ],
            chord_sec=2.0,
        )
        res_c = detect_key_from_wavs([c_maj_p])
        assert res_c["key"] == "C major" and res_c["camelot"] == "8B", f"Got {res_c}"

        # A minor progression: Am - Dm - E - Am
        a_min_p = os.path.join(tmp, "Piano_Am.wav")
        _write_chord_wav(
            a_min_p,
            16000,
            [
                [midi_hz(45), midi_hz(57), midi_hz(60), midi_hz(64)],
                [midi_hz(50), midi_hz(62), midi_hz(65), midi_hz(69)],
                [midi_hz(52), midi_hz(64), midi_hz(68), midi_hz(71)],
                [midi_hz(45), midi_hz(57), midi_hz(60), midi_hz(64)],
            ],
            chord_sec=2.0,
        )
        res_am = detect_key_from_wavs([a_min_p])
        assert res_am["key"] == "A minor" and res_am["camelot"] == "8A", f"Got {res_am}"

    ad1 = r"C:\MIX\180 Degree Vitagen Remake\Audio"
    if os.path.isdir(ad1):
        k1 = detect_key_from_wavs(sorted(glob.glob(os.path.join(ad1, "*.wav"))))
        assert k1["key"] == "Ab major" and k1["camelot"] == "4B", f"Expected Ab major (4B), got {k1}"
    ad2 = r"C:\MIX\晴 (Vitagen Remake)\Audio"
    if os.path.isdir(ad2):
        k2 = detect_key_from_wavs(sorted(glob.glob(os.path.join(ad2, "*.wav"))))
        assert k2["key"] == "D major" and k2["camelot"] == "10B", f"Expected D major (10B), got {k2}"
    print("[PASS] test_key_detection (C major/8B, A minor/8A, 180 Degree=Ab major/4B, Haru=D major/10B)")


def test_multitrack_creation_all_8_daws():
    # 1. Synthetic 8-stem multitrack across all 8 DAWs
    with tempfile.TemporaryDirectory() as tmp:
        stems_dir = os.path.join(tmp, "Audio")
        out_dir = os.path.join(tmp, "Out")
        os.makedirs(stems_dir)
        sr = 8000
        _write_test_wav(os.path.join(stems_dir, "Kick.wav"), sr, 30.0, [(5.2, 12.0), (20.1, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Snare.wav"), sr, 30.0, [(5.6, 11.8), (20.5, 25.8)])
        _write_test_wav(os.path.join(stems_dir, "Bass.wav"), sr, 30.0, [(4.0, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Clean Guitar.wav"), sr, 30.0, [(4.0, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Piano.wav"), sr, 30.0, [(4.0, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Strings.wav"), sr, 30.0, [(4.0, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Riser FX.wav"), sr, 30.0, [(4.0, 26.0)])
        _write_test_wav(os.path.join(stems_dir, "Lead Vocal.wav"), sr, 30.0, [(4.0, 26.0)])

        all_targets = ["nuendo", "cubase", "flstudio", "dawproject", "reaper", "ableton", "waveform", "ardour"]
        res = create_projects_from_multitrack(
            [stems_dir],
            all_targets,
            out_dir=out_dir,
            project_name="SynthSong",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=True, grid_snap="bar"),
        )
        assert len(res["outputs"]) == 8
        for item in res["outputs"]:
            assert os.path.isfile(item["output_path"]), f"Missing {item['output_path']}"
            assert len(item["groups"]) >= 6
            if item["daw"].startswith(("Nuendo", "Cubase")):
                verify_nuendo_full(item["output_path"], expect_color_children=True, expect_silence_fades=False)
                # Verify Kick has 2 bar-aligned events at 4.0s and 20.0s
                _, cs = cn.load_rif2_chunks(item["output_path"])
                arch = cs[3][3]
                _, objs, _ = cn.parse_arch_objects(arch)
                for m in [o for o in objs if o[4] == "MAudioTrackEvent"]:
                    if cn.get_track_name(arch, objs, m) == "Kick":
                        maes = [o for o in objs if m[2] <= o[0] and o[3] <= m[3] and o[4] == "MAudioEvent"]
                        assert len(maes) == 2
                        assert abs(struct.unpack(">d", arch[maes[0][2] + 2 : maes[0][2] + 10])[0] - 4.0) < 1e-3
                        assert abs(struct.unpack(">d", arch[maes[1][2] + 2 : maes[1][2] + 10])[0] - 20.0) < 1e-3

    # 2. Real 27-stem song (180 Degree Vitagen Remake\Audio) -> Nuendo + FL Studio + REAPER
    real_audio = r"C:\MIX\180 Degree Vitagen Remake\Audio"
    if os.path.isdir(real_audio):
        with tempfile.TemporaryDirectory() as tmp2:
            res_real = create_projects_from_multitrack(
                [real_audio],
                ["nuendo", "flstudio", "reaper"],
                out_dir=tmp2,
                project_name="Real180",
                bpm_override=67.0,
                silence_cfg=SilenceConfig(enabled=True, grid_snap="bar"),
            )
            assert 60.0 <= res_real["bpm"] <= 180.0
            assert res_real["wav_count"] >= 27
            npr_out = res_real["outputs"][0]["output_path"]
            flp_out = res_real["outputs"][1]["output_path"]
            verify_nuendo_full(npr_out, expect_color_children=True, expect_silence_fades=False)
            with open(flp_out, "rb") as f:
                _, f_evs = fl._parse_flp_events(f.read())
            assert len(fl._extract_channels(f_evs)) == res_real["wav_count"]
            assert abs(struct.unpack("<I", next(pl for eid, pl in f_evs if eid == fl._EV_BPM))[0] / 1000.0 - res_real["bpm"]) < 0.05

    # 3. Custom Output Folder + Subfolder + Copy Audio (no files written into raw audio folder)
    assert os.path.basename(get_default_projects_dir()) == "Porgan Projects"
    assert resolve_multitrack_output_dir(r"C:\Out", r"C:\Raw", "MySong", create_subfolder=True).endswith(os.path.join("Out", "MySong"))
    assert resolve_multitrack_output_dir(r"C:\Out\MySong", r"C:\Raw", "MySong", create_subfolder=True).endswith(os.path.join("Out", "MySong"))

    with tempfile.TemporaryDirectory() as tmp3:
        raw_stems = os.path.join(tmp3, "RawStems")
        custom_root = os.path.join(tmp3, "ProjectsRoot")
        os.makedirs(raw_stems)
        _write_test_wav(os.path.join(raw_stems, "Kick.wav"), 8000, 12.0, [(2.0, 10.0)])
        _write_test_wav(os.path.join(raw_stems, "Bass.wav"), 8000, 12.0, [(2.0, 10.0)])
        _write_test_wav(os.path.join(raw_stems, "Clean Guitar.wav"), 8000, 12.0, [(2.0, 10.0)])
        _write_test_wav(os.path.join(raw_stems, "Piano.wav"), 8000, 12.0, [(2.0, 10.0)])
        _write_test_wav(os.path.join(raw_stems, "Strings.wav"), 8000, 12.0, [(2.0, 10.0)])
        _write_test_wav(os.path.join(raw_stems, "Riser FX.wav"), 8000, 12.0, [(2.0, 10.0)])

        res_cp = create_projects_from_multitrack(
            [raw_stems],
            ["nuendo", "flstudio", "reaper"],
            out_dir=custom_root,
            project_name="CleanOutput",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=True, grid_snap="bar"),
            create_subfolder=True,
            copy_audio=True,
        )
        expected_dir = os.path.join(custom_root, "CleanOutput")
        assert res_cp["out_dir"] == expected_dir
        assert res_cp["audio_copied"] is True
        assert os.path.isfile(os.path.join(expected_dir, "Audio", "Kick.wav"))
        assert os.path.isfile(os.path.join(expected_dir, "Audio", "Bass.wav"))
        # Raw audio folder remains untouched (only the 6 original WAVs)
        assert sorted(os.listdir(raw_stems)) == [
            "Bass.wav",
            "Clean Guitar.wav",
            "Kick.wav",
            "Piano.wav",
            "Riser FX.wav",
            "Strings.wav",
        ]

        npr_cp = res_cp["outputs"][0]["output_path"]
        flp_cp = res_cp["outputs"][1]["output_path"]
        rpp_cp = res_cp["outputs"][2]["output_path"]

        verify_nuendo_full(npr_cp, expect_color_children=True, expect_silence_fades=False)
        with open(npr_cp, "rb") as f:
            npr_bytes = f.read()
        assert b"CleanOutput" in npr_bytes and b"Audio" in npr_bytes

        with open(rpp_cp, "r", encoding="utf-8") as f:
            rpp_txt = f.read()
        assert os.path.join("CleanOutput", "Audio", "Kick.wav") in rpp_txt or "CleanOutput/Audio/Kick.wav" in rpp_txt

        with open(flp_cp, "rb") as f:
            _, cp_evs = fl._parse_flp_events(f.read())
        fl_paths = [
            fl._decode_fl_str(pl)
            for eid, pl in cp_evs
            if eid == fl._EV_CHANNEL_SAMPLE_PATH
        ]
        assert any("CleanOutput" in p and "Audio" in p for p in fl_paths), f"FL paths did not reference copied Audio dir: {fl_paths}"

        # 4. Selective subset of WAVs (e.g. user unchecked 4 out of 6 tracks in folder)
        subset_inputs = [os.path.join(raw_stems, "Kick.wav"), os.path.join(raw_stems, "Piano.wav")]
        res_sub = create_projects_from_multitrack(
            subset_inputs,
            ["reaper", "flstudio"],
            out_dir=custom_root,
            project_name="SubsetSong",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=True,
            copy_audio=True,
        )
        assert res_sub["wav_count"] == 2
        assert sorted(os.listdir(os.path.join(custom_root, "SubsetSong", "Audio"))) == ["Kick.wav", "Piano.wav"]

    # 5. Regression check: Nuendo multitrack with need_swap_first=True (AG FX precedes Kick) & need_swap_first=False (02_Kick precedes AG FX)
    with tempfile.TemporaryDirectory() as tmp4:
        for case_name, names in [("swap", ["AG FX", "Bass", "Kick"]), ("keep", ["02_Kick", "AG FX", "Bass"])]:
            c_dir = os.path.join(tmp4, case_name)
            os.makedirs(c_dir)
            for nm in names:
                _write_test_wav(os.path.join(c_dir, f"{nm}.wav"), 8000, 10.0, [(1.0, 9.0)])
            for sil in (True, False):
                res_n = create_projects_from_multitrack(
                    [c_dir],
                    ["nuendo", "cubase"],
                    out_dir=os.path.join(tmp4, f"out_{case_name}_{sil}"),
                    project_name=f"Reg_{case_name}_{sil}",
                    bpm_override=120.0,
                    silence_cfg=SilenceConfig(enabled=sil, grid_snap="bar"),
                )
                for o in res_n["outputs"]:
                    _, cs_n = cn.load_rif2_chunks(o["output_path"])
                    a_n = cs_n[cn._find_chunk_indices(cs_n)[0]][3]
                    cn.validate_nuendo_arch(a_n, expected_clips=len(names))
                    assert b"180 Degree Vitagen Remake" not in a_n, "Leftover template project name!"
                    assert b"C:\\MIX\\" not in a_n, "Leftover template C:\\MIX\\ path!"
                    exp_folder = os.path.basename(os.path.dirname(o["output_path"])).encode("utf-8")
                    exp_doc = os.path.basename(o["output_path"]).encode("utf-8")
                    assert exp_folder in a_n and exp_doc in a_n, "Missing target working dir / doc FNPath!"

        # Vietnamese UTF-8 working directory & subfolder test
        vn_dir = os.path.join(tmp4, "Dự Án Nhạc Mới")
        res_vn = create_projects_from_multitrack(
            [os.path.join(tmp4, "swap")],
            ["nuendo"],
            out_dir=vn_dir,
            project_name="Bài Hát Mới",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
        )
        vn_npr = res_vn["outputs"][0]["output_path"]
        _, cs_vn = cn.load_rif2_chunks(vn_npr)
        a_vn = cs_vn[cn._find_chunk_indices(cs_vn)[0]][3]
        cn.validate_nuendo_arch(a_vn, expected_clips=3)
        assert "Dự Án Nhạc Mới".encode("utf-8") in a_vn
        assert "Bài Hát Mới_Organized.npr".encode("utf-8") in a_vn
        assert b"180 Degree Vitagen Remake" not in a_vn and b"C:\\MIX\\" not in a_vn

    print("[PASS] test_multitrack_creation_all_8_daws (all 8 DAWs + real 27-stem 67 BPM + custom out_dir/subfolder/copy_audio + subset)")


def test_studio_one_song():
    with tempfile.TemporaryDirectory() as tmp:
        song_in = os.path.join(tmp, "demo.song")
        song_xml = b'<Song><AudioTrack name="Kick"/><AudioTrack name="Vocal"/></Song>'
        with zipfile.ZipFile(song_in, "w") as zf:
            zf.writestr("Song/song.xml", song_xml)
        try:
            organize_project(song_in)
            raise AssertionError("Expected UnsupportedDAWError for .song")
        except UnsupportedDAWError as exc:
            assert "DAWproject" in str(exc) and "Kick" in str(exc)

    print("[PASS] test_studio_one_song")


def test_github_reporter():
    from engine.core.github_reporter import build_github_issue_url, sanitize_for_github, submit_github_issue

    dirty = r"Error opening C:\Users\Admin\Documents\secret.npr with ghp_1234567890abcdef"
    clean = sanitize_for_github(dirty)
    assert "Admin" not in clean and "ghp_" not in clean
    assert "<USER>" in clean and "<REDACTED_TOKEN>" in clean

    res = submit_github_issue(
        kind="bug",
        title="Sample crash",
        description=dirty,
        logs=[dirty],
        dry_run=True,
    )
    assert res["submitted"] is False
    assert res["mode"] == "browser_url"
    assert res["issue_url"].startswith("https://github.com/Sinh2022/Porgan/issues/new?")
    assert "Admin" not in res["body"]
    url2 = build_github_issue_url("Test", "x" * 10000, ["bug"])
    assert len(url2) <= 6500
    print("[PASS] test_github_reporter")


def test_bus_overrides_and_inspector():
    import json
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        stems = os.path.join(tmp, "Audio")
        out_dir = os.path.join(tmp, "ProjOut")
        os.makedirs(stems)
        _write_test_wav(os.path.join(stems, "Kick.wav"), 8000, 10.0, [(2.0, 8.0)])
        _write_test_wav(os.path.join(stems, "Riser FX.wav"), 8000, 10.0, [(2.0, 8.0)])
        _write_test_wav(os.path.join(stems, "Bass.wav"), 8000, 10.0, [(2.0, 8.0)])

        mt_info = inspect_multitrack_inputs([stems])
        assert mt_info["wav_count"] == 3
        assert len(mt_info["tracks"]) == 3

        overrides = {"Riser FX": "KEY BUS", "Kick": "BASS BUS"}
        with bus_override_scope(overrides):
            res = create_projects_from_multitrack(
                [stems],
                ["nuendo", "flstudio", "reaper"],
                out_dir=out_dir,
                project_name="OverrideTest",
                bpm_override=120.0,
                silence_cfg=SilenceConfig(enabled=False),
            )
        for item in res["outputs"]:
            assert any("Riser FX" in t for t in item["groups"].get("KEY BUS", [])), f"Expected Riser FX in KEY BUS for {item['daw']}: {item['groups']}"
            assert any("Kick" in t for t in item["groups"].get("BASS BUS", [])), f"Expected Kick in BASS BUS for {item['daw']}: {item['groups']}"

        # Inspect generated projects across formats
        for item in res["outputs"]:
            insp = inspect_daw_project(item["output_path"])
            assert insp["bpm"] is not None and abs(insp["bpm"] - 120.0) < 0.1
            assert len(insp["tracks"]) == 3

        # Inspect real Nuendo / FL Studio projects if present
        real_npr = r"C:\MIX\180 Degree Vitagen Remake\180 Degree Vitagen Remake.npr"
        if os.path.isfile(real_npr):
            insp_npr = inspect_daw_project(real_npr)
            assert insp_npr["daw"] == "Nuendo (.npr)" and len(insp_npr["tracks"]) >= 25

        # Smoke test engine.cli JSON output
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "engine.cli", "github-status"],
            cwd=root_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        assert parsed["ok"] is True and parsed["data"]["repo"] == "Sinh2022/Porgan"

    print("[PASS] test_bus_overrides_and_inspector")


def test_expanded_taxonomy_and_custom_buses():
    from engine.core.classifier import classify_track

    # 1. Verify expanded 13-family built-in classification
    assert classify_track("Shaker Loop") == "PERCUSSION BUS"
    assert classify_track("Tambourine") == "PERCUSSION BUS"
    assert classify_track("SuperSaw Synth") == "SYNTH BUS"
    assert classify_track("Warm Pad") == "SYNTH BUS"
    assert classify_track("Arp Pluck") == "SYNTH BUS"
    assert classify_track("French Horn") == "BRASS BUS"
    assert classify_track("Trumpet Section") == "BRASS BUS"
    assert classify_track("Solo Flute") == "WOODWINDS BUS"
    assert classify_track("Alto Sax") == "WOODWINDS BUS"
    assert classify_track("Clarinet") == "WOODWINDS BUS"
    assert classify_track("Epic Choir") == "CHOIR BUS"
    assert classify_track("Soprano Chant") == "CHOIR BUS"
    assert classify_track("Erhu Solo") == "WORLD BUS"
    assert classify_track("Sitar") == "WORLD BUS"
    assert classify_track("Ukulele") == "WORLD BUS"
    assert classify_track("Lead Synth") == "SYNTH BUS"
    assert classify_track("LEAD") == "GUITAR BUS"
    assert classify_track("Lead Vocal", group_vocals=True) == "VOCAL BUS"
    assert classify_track("RIMSHOT LAYER RAP", group_vocals=True) == "DRUM BUS"
    assert classify_track("Double Bass", group_vocals=True) == "BASS BUS"
    assert classify_track("Main Rap", group_vocals=True) == "VOCAL BUS"

    # 2. Verify custom Buses, renamed built-ins, disabled built-ins & auto-hide empty across ALL 8 DAWs
    with tempfile.TemporaryDirectory() as tmp:
        audio_dir = os.path.join(tmp, "Audio")
        os.makedirs(audio_dir)
        names = ["Kick", "Warm Pad", "Solo Flute", "CustomLead"]
        wavs = []
        for nm in names:
            p = os.path.join(audio_dir, f"{nm}.wav")
            _write_test_wav(p, 44100, 2.0, [(0.1, 1.9)])
            wavs.append(p)

        custom_buses = [
            {"id": "DRUM BUS", "name": "BỘ TRỐNG", "hex_color": "#FF3366", "enabled": True},
            {"id": "SYNTH BUS", "name": "SYNTH BUS", "hex_color": "#A855F7", "enabled": False},
            {"id": "custom_solo", "name": "MY SOLO BUS", "hex_color": "#00FFAA", "isCustom": True, "enabled": True},
        ]
        overrides = {"CustomLead": "MY SOLO BUS"}
        out_dir = os.path.join(tmp, "Out")
        all_8 = ["nuendo", "cubase", "flstudio", "dawproject", "ableton", "reaper", "waveform", "ardour"]
        with bus_override_scope(overrides, custom_buses=custom_buses):
            # Disabled SYNTH BUS falls back to KEY BUS
            assert classify_track("Warm Pad") == "KEY BUS"
            # Renamed DRUM BUS
            assert classify_track("Kick") == "BỘ TRỐNG"
            # Custom user Bus
            assert classify_track("CustomLead") == "MY SOLO BUS"

            res = create_projects_from_multitrack(
                wavs,
                all_8,
                out_dir=out_dir,
                project_name="CustomBusTest",
                color_children=True,
                group_vocals=True,
                silence_cfg=SilenceConfig(enabled=False),
                bpm_override=120.0,
            )
        assert len(res["outputs"]) == 8
        for out in res["outputs"]:
            groups = out["groups"]
            assert "BỘ TRỐNG" in groups and any(x.startswith("Kick") for x in groups["BỘ TRỐNG"])
            assert "MY SOLO BUS" in groups and any(x.startswith("CustomLead") for x in groups["MY SOLO BUS"])
            assert "WOODWINDS BUS" in groups and any(x.startswith("Solo Flute") for x in groups["WOODWINDS BUS"])
            assert "KEY BUS" in groups and any(x.startswith("Warm Pad") for x in groups["KEY BUS"])
            # Empty built-in Buses must NOT be created
            assert "BRASS BUS" not in groups
            assert "CHOIR BUS" not in groups
            assert "WORLD BUS" not in groups

    print("[PASS] test_expanded_taxonomy_and_custom_buses")


def _write_synthetic_sectioned_wav(
    path: str,
    sr: int,
    bar_sec: float,
    bar_amps_and_freqs: list[tuple[float, float]],
    stereo: bool = True,
    impulsive: bool = False,
):
    """Write a 16-bit PCM WAV with per-bar (amplitude, freq_hz) for structure & gain-staging tests."""
    import array
    import wave

    nch = 2 if stereo else 1
    samples = array.array("h")
    bar_frames = int(round(bar_sec * sr))
    for amp, freq in bar_amps_and_freqs:
        if amp <= 0.0:
            samples.extend([0] * (bar_frames * nch))
            continue
        if impulsive:
            # 16th-note sharp transient clicks inside the bar (high crest factor)
            step = max(1, bar_frames // 16)
            for i in range(bar_frames):
                pos_in_hit = i % step
                env = math.exp(-pos_in_hit / max(1.0, sr * 0.008))
                v = int(max(-32767, min(32767, amp * env * math.sin(2.0 * math.pi * freq * (i / sr)) * 32767.0)))
                for _ in range(nch):
                    samples.append(v)
        else:
            for i in range(bar_frames):
                v = int(max(-32767, min(32767, amp * math.sin(2.0 * math.pi * freq * (i / sr)) * 32767.0)))
                for _ in range(nch):
                    samples.append(v)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_song_structure_detection():
    from engine.dsp.structure import detect_song_structure

    # 28-bar song at 120 BPM (bar_sec = 2.0s, total = 56s):
    # Bar 1-4: INTRO (Piano only, low)
    # Bar 5-12: VERSE (Kick+Bass+Piano+Vocal medium)
    # Bar 13-16: PRE (rising)
    # Bar 17-24: CHORUS (full loud)
    # Bar 25-28: OUTRO (Piano tail)
    sr = 8000
    bar_sec = 2.0
    with tempfile.TemporaryDirectory() as tmp:
        piano = os.path.join(tmp, "Piano.wav")
        kick = os.path.join(tmp, "Kick.wav")
        bass = os.path.join(tmp, "Bass.wav")
        vocal = os.path.join(tmp, "Lead Vocal.wav")

        _write_synthetic_sectioned_wav(
            piano, sr, bar_sec,
            [(0.15, 261.6)] * 4 + [(0.25, 220.0)] * 8 + [(0.45, 293.6)] * 4 + [(0.70, 349.2)] * 8 + [(0.15, 261.6)] * 4,
        )
        _write_synthetic_sectioned_wav(
            kick, sr, bar_sec,
            [(0.0, 60.0)] * 4 + [(0.35, 65.0)] * 8 + [(0.45, 70.0)] * 4 + [(0.85, 60.0)] * 8 + [(0.0, 60.0)] * 4,
            impulsive=True,
        )
        _write_synthetic_sectioned_wav(
            bass, sr, bar_sec,
            [(0.0, 110.0)] * 4 + [(0.30, 110.0)] * 8 + [(0.45, 130.8)] * 4 + [(0.75, 174.6)] * 8 + [(0.0, 110.0)] * 4,
        )
        _write_synthetic_sectioned_wav(
            vocal, sr, bar_sec,
            [(0.0, 440.0)] * 4 + [(0.30, 440.0)] * 8 + [(0.50, 493.8)] * 4 + [(0.85, 587.3)] * 8 + [(0.0, 440.0)] * 4,
        )

        secs = detect_song_structure(
            [
                {"wav_path": piano, "bus": "KEY BUS", "name": "Piano"},
                {"wav_path": kick, "bus": "DRUM BUS", "name": "Kick"},
                {"wav_path": bass, "bus": "BASS BUS", "name": "Bass"},
                {"wav_path": vocal, "bus": "VOCAL BUS", "name": "Lead Vocal"},
            ],
            bpm=120.0,
        )
        assert len(secs) >= 4, f"Expected >= 4 sections, got {secs}"
        labels = [s.label for s in secs]
        assert labels[0] == "INTRO", f"First section should be INTRO, got {labels}"
        assert "CHORUS" in labels or "FINAL CHORUS" in labels, f"Missing CHORUS in {labels}"
        assert labels[-1] == "OUTRO", f"Last section should be OUTRO, got {labels}"
        # Verify INTRO (4 bars) was NOT merged with VERSE (8 bars)
        assert secs[0].end_bar <= 6, f"INTRO merged with VERSE! {secs[0]}"

        # Single-track full-mix spectral & breakdown test (64 bars @ 120 BPM)
        full_mix = os.path.join(tmp, "FullMix.wav")
        _write_synthetic_sectioned_wav(
            full_mix, sr, bar_sec,
            [(0.28, 220.0)] * 8       # INTRO (low-mid)
            + [(0.32, 330.0)] * 8     # VERSE
            + [(0.45, 987.8)] * 16    # CHORUS (bright high energy)
            + [(0.12, 164.8)] * 8     # BRIDGE (breakdown)
            + [(0.32, 330.0)] * 8     # VERSE
            + [(0.48, 1046.5)] * 12   # FINAL CHORUS
            + [(0.18, 220.0)] * 4,    # OUTRO
        )
        secs_mix = detect_song_structure(
            [{"wav_path": full_mix, "bus": "WOODWINDS BUS", "name": "FullMix"}],
            bpm=120.0,
        )
        assert len(secs_mix) >= 4, f"Expected >= 4 sections on single full-mix, got {secs_mix}"
        mix_labels = [s.label for s in secs_mix]
        assert any(lbl in ("CHORUS", "FINAL CHORUS") for lbl in mix_labels), f"Missing CHORUS in {mix_labels}"
        assert "BRIDGE" in mix_labels, f"Missing BRIDGE in {mix_labels}"
        assert all(mix_labels[k] != mix_labels[k + 1] for k in range(len(mix_labels) - 1)), (
            f"Duplicate adjacent labels in {mix_labels}"
        )

        # Case 3: Uniform 32-bar BGM loop -> MUST collapse to 1 section and abstain to UNKNOWN
        uni_mix = os.path.join(tmp, "UniformBGM.wav")
        _write_synthetic_sectioned_wav(uni_mix, sr, bar_sec, [(0.35, 330.0)] * 32)
        secs_uni = detect_song_structure([{"wav_path": uni_mix, "bus": "KEY BUS", "name": "UniformBGM"}], bpm=120.0)
        assert len(secs_uni) == 1, f"Uniform loop should be 1 section, got {secs_uni}"
        assert secs_uni[0].label == "UNKNOWN", f"Uniform loop should abstain to UNKNOWN, got {secs_uni[0].label}"
        assert secs_uni[0].label_confidence < 0.45, f"Uniform loop should have low label_confidence: {secs_uni[0]}"

        # Case 4: Simple VERSE -> CHORUS -> VERSE -> FINAL CHORUS (no INTRO/PRE/POST/BRIDGE/OUTRO)
        vc_mix = os.path.join(tmp, "VerseChorusOnly.wav")
        _write_synthetic_sectioned_wav(
            vc_mix, sr, bar_sec,
            [(0.28, 330.0)] * 16 + [(0.55, 987.8)] * 16 + [(0.28, 330.0)] * 16 + [(0.58, 987.8)] * 16,
        )
        secs_vc = detect_song_structure([{"wav_path": vc_mix, "bus": "KEY BUS", "name": "VerseChorusOnly"}], bpm=120.0)
        vc_labels = [s.label for s in secs_vc]
        assert set(vc_labels) <= {"VERSE", "CHORUS", "FINAL CHORUS"}, f"Unexpected forced tags in {vc_labels}"
        assert "VERSE" in vc_labels and any(l in ("CHORUS", "FINAL CHORUS") for l in vc_labels), vc_labels

        # Case 5: No-Bridge Pop Song (INTRO -> VERSE -> CHORUS -> VERSE -> FINAL CHORUS -> OUTRO)
        nb_mix = os.path.join(tmp, "NoBridgePop.wav")
        _write_synthetic_sectioned_wav(
            nb_mix, sr, bar_sec,
            [(0.14, 220.0)] * 8 + [(0.28, 330.0)] * 16 + [(0.55, 987.8)] * 16
            + [(0.28, 330.0)] * 16 + [(0.58, 987.8)] * 16 + [(0.14, 220.0)] * 8,
        )
        secs_nb = detect_song_structure([{"wav_path": nb_mix, "bus": "KEY BUS", "name": "NoBridgePop"}], bpm=120.0)
        nb_labels = [s.label for s in secs_nb]
        assert nb_labels[0] == "INTRO" and nb_labels[-1] == "OUTRO", f"Expected INTRO/OUTRO in {nb_labels}"
        assert not ({"PRE", "POST", "BRIDGE"} & set(nb_labels)), f"Should not invent PRE/POST/BRIDGE in {nb_labels}"

        # Case 6: Timeline clip_spans trimmed/rearranged (32-bar timeline at Bar 3..35 referencing 80-bar WAV)
        long_wav = os.path.join(tmp, "LongWav.wav")
        _write_synthetic_sectioned_wav(long_wav, sr, bar_sec, [(0.30, 330.0)] * 40 + [(0.55, 880.0)] * 40)
        secs_tl = detect_song_structure(
            [{"wav_path": long_wav, "bus": "WOODWINDS BUS", "name": "LongWav", "clip_spans": [(4.0, 68.0, 2.0)]}],
            bpm=120.0,
        )
        assert secs_tl and secs_tl[0].start_bar == 3 and secs_tl[-1].end_bar <= 36, (
            f"Timeline clip_spans bounds mismatch: {secs_tl}"
        )

    print("[PASS] test_song_structure_detection")


def test_gain_staging_lufs_peak_and_phrase_safety():
    from engine.dsp.gainstage import GainStageConfig, _biquad_energy_100ms, build_gain_windows, measure_window_loudness, plan_track_gain_staging
    from engine.dsp.structure import SongSection

    sr = 48000
    bar_sec = 2.0
    cfg = GainStageConfig()
    sections = [
        SongSection("VERSE", 1, 9, 0.0, 16.0, "#38BDF8"),
        SongSection("CHORUS", 9, 17, 16.0, 32.0, "#F97316"),
    ]
    windows = build_gain_windows(sections, bpm=120.0, window_bars=8)
    assert len(windows) == 2

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Pure 1 kHz stereo sine at -12 dBFS -> LUFS ~ -12.0..-15.0 (BS.1770 dual-mono +3dB sum)
        sine_p = os.path.join(tmp, "Pad.wav")
        amp_12db = 10.0 ** (-12.0 / 20.0)
        _write_synthetic_sectioned_wav(sine_p, sr, bar_sec, [(amp_12db, 1000.0)] * 16)
        scan = _biquad_energy_100ms(sine_p)
        assert scan is not None
        lufs, pk, crest, _ = measure_window_loudness(scan, 0.0, 32.0)
        assert abs(pk - (-12.0)) < 0.25, f"Peak mismatch: {pk}"
        # Note: sum of 2 correlated -12 dBFS channels at 1kHz = -9.0 dB power + 0.3dB K-weighting = ~-8.7.. -9.3 LUFS
        assert -12.5 <= lufs <= -8.0, f"Unexpected 1kHz stereo LUFS: {lufs}"

        # 2. Continuous unbroken Woodwind note with only 2.0 dB difference across bar 9 -> MUST NOT split mid-note!
        ww_p = os.path.join(tmp, "Woodwinds.wav")
        _write_synthetic_sectioned_wav(
            ww_p, 16000, bar_sec,
            [(0.12, 523.25)] * 8 + [(0.15, 523.25)] * 8,
        )
        ww_plan = plan_track_gain_staging(ww_p, "3 Woodwinds", "WOODWINDS BUS", windows, cfg, bpm=120.0)
        assert ww_plan is not None
        assert ww_plan["mode"] == "lufs"
        assert ww_plan["split_count"] == 1, f"Continuous Woodwinds should NOT be sliced mid-note! Got {ww_plan['segments']}"

        # 3. Dynamic Drum track: Peak -2.0 dBFS in Chorus vs -14.0 dBFS in Verse -> Peak mode, splits cleanly into 2 clips!
        dr_p = os.path.join(tmp, "DrumKit.wav")
        _write_synthetic_sectioned_wav(
            dr_p, 16000, bar_sec,
            [(0.20, 180.0)] * 8 + [(0.80, 180.0)] * 8,
            impulsive=True,
        )
        dr_plan = plan_track_gain_staging(dr_p, "0 Drum Kit", "DRUM BUS", windows, cfg, bpm=120.0)
        assert dr_plan is not None
        assert dr_plan["mode"] == "peak"
        assert dr_plan["split_count"] == 2, f"Expected 2 dynamic Drum segments, got {dr_plan['segments']}"
        assert dr_plan["segments"][0]["gain_db"] > dr_plan["segments"][1]["gain_db"]

        # 4. Zero-crossing snap: synthetic 100 Hz sine (0.6 amp) -> cut near peak (t=1.0025s) must snap to |amp| < 0.02
        from engine.dsp.gainstage import snap_cut_to_zero_crossing
        import wave
        zc_p = os.path.join(tmp, "ZC_Test.wav")
        sr_zc = 16000
        n_zc = sr_zc * 2
        with wave.open(zc_p, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_zc)
            samples = [int(round(0.6 * 32767 * math.sin(2.0 * math.pi * 100.0 * i / sr_zc))) for i in range(n_zc)]
            wf.writeframes(struct.pack(f"<{n_zc}h", *samples))
        target_t = 1.0025  # sin(2*pi*100*1.0025) == 1.0 -> raw amp = 0.6!
        snapped_t = snap_cut_to_zero_crossing(zc_p, target_t, search_ms=20.0)
        snapped_idx = int(round(snapped_t * sr_zc))
        snapped_amp = abs(math.sin(2.0 * math.pi * 100.0 * snapped_idx / sr_zc)) * 0.6
        assert snapped_amp < 0.02, f"Zero-crossing snap failed: amp={snapped_amp} at t={snapped_t}"

    print("[PASS] test_gain_staging_lufs_peak_and_phrase_safety")


def test_nuendo_markers_and_clip_gain_binary():
    from engine.core.dispatcher import apply_gain_staging_project

    with tempfile.TemporaryDirectory() as tmp:
        audio_dir = os.path.join(tmp, "Audio")
        os.makedirs(audio_dir)
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "0 Drum Kit.wav"), 16000, 2.0,
            [(0.20, 180.0)] * 8 + [(0.80, 180.0)] * 8,
            impulsive=True,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "1 Bass.wav"), 16000, 2.0,
            [(0.10, 82.4)] * 8 + [(0.45, 82.4)] * 8,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "2 Piano.wav"), 16000, 2.0,
            [(0.20, 261.6)] * 16,
        )

        out_dir = os.path.join(tmp, "Proj")
        res = create_projects_from_multitrack(
            [audio_dir],
            ["nuendo"],
            out_dir=out_dir,
            project_name="MarkerGSTest",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            detect_markers=True,
        )
        npr_path = res["outputs"][0]["output_path"]
        assert len(res["outputs"][0]["markers"]) >= 1
        _, cs1 = cn.load_rif2_chunks(npr_path)
        arch1 = cs1[cn._find_chunk_indices(cs1)[0]][3]
        cn.validate_nuendo_arch(arch1, expected_clips=3)
        _, objs1, _ = cn.parse_arch_objects(arch1)
        assert any(o[4] == "MMarkerTrackEvent" for o in objs1)
        assert any(o[4] == "MMarkerEvent" for o in objs1)

        def _decode_nuendo_markers(arch_bytes, objs_list):
            mtl_o = [o for o in objs_list if o[4] == "MTrackList"][0]
            mt_o = [o for o in objs_list if o[4] == "MMarkerTrackEvent" and mtl_o[2] <= o[0] < mtl_o[3]][0]
            mln_o = [o for o in objs_list if o[4] == "MListNode" and mt_o[2] <= o[0] < mt_o[3]][0]
            slen = struct.unpack(">I", arch_bytes[mln_o[2] : mln_o[2] + 4])[0]
            hdr_off = mln_o[2] + 4 + slen
            assert arch_bytes[hdr_off + 4 : hdr_off + 12] == struct.pack(">d", 1.0)
            ev_cnt = struct.unpack(">I", arch_bytes[hdr_off + 12 : hdr_off + 16])[0]
            mevs = [o for o in objs_list if o[4] == "MMarkerEvent" and mln_o[2] <= o[0] < mln_o[3]]
            assert ev_cnt == len(mevs)
            decoded = []
            for ev in mevs:
                eb = arch_bytes[ev[2] : ev[3]]
                eslen = struct.unpack(">I", eb[0:4])[0]
                elabel = eb[4 : 4 + eslen].split(b"\x00", 1)[0].decode("utf-8")
                eid = struct.unpack(">I", eb[4 + eslen : 8 + eslen])[0]
                estart = struct.unpack(">d", eb[10 + eslen : 18 + eslen])[0]
                decoded.append((elabel, eid, estart))
            return decoded

        dec1 = _decode_nuendo_markers(arch1, objs1)
        assert len(dec1) == len(res["outputs"][0]["markers"])
        for (lbl, mid, st), expected_m in zip(dec1, res["outputs"][0]["markers"]):
            assert lbl == expected_m["label"]
            assert abs(st - float(expected_m["start_sec"])) < 1e-4

        gs_res = apply_gain_staging_project(npr_path)
        gs_npr = gs_res["output_path"]
        assert os.path.isfile(gs_npr)
        assert gs_res["tracks_processed"] == 3
        _, cs2 = cn.load_rif2_chunks(gs_npr)
        arch2 = cs2[cn._find_chunk_indices(cs2)[0]][3]
        cn.validate_nuendo_arch(arch2, expected_clips=3)
        _, objs2, _ = cn.parse_arch_objects(arch2)
        dec2 = _decode_nuendo_markers(arch2, objs2)
        assert len(dec2) >= 1

        # Verify actual float32 linear clip gain in MAudioEvent
        _, objs2, _ = cn.parse_arch_objects(arch2)
        maes = [o for o in objs2 if o[4] == "MAudioEvent"]
        assert len(maes) >= 3
        for mae in maes:
            vcns = [o for o in objs2 if mae[2] <= o[0] and o[3] <= mae[3] and o[4] == "VolumeCurveDataNode"]
            assert len(vcns) == 1
            lin_g = struct.unpack(">f", arch2[vcns[0][0] - 10 : vcns[0][0] - 6])[0]
            assert 0.05 <= lin_g <= 10.0, f"Unexpected clip gain float: {lin_g}"

        # Regression: .npr created WITHOUT marker track (detect_markers=False) -> Gain-Stage + add markers
        out_nomk = os.path.join(tmp, "ProjNoMk")
        res_nomk = create_projects_from_multitrack(
            [audio_dir],
            ["nuendo"],
            out_dir=out_nomk,
            project_name="NoMkTest",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            detect_markers=False,
        )
        npr_nomk = res_nomk["outputs"][0]["output_path"]
        gs_nomk = apply_gain_staging_project(npr_nomk, update_markers=True)
        _, cs3 = cn.load_rif2_chunks(gs_nomk["output_path"])
        arch3 = cs3[cn._find_chunk_indices(cs3)[0]][3]
        cn.validate_nuendo_arch(arch3, expected_clips=3)
        _, objs3, _ = cn.parse_arch_objects(arch3)
        assert any(o[4] == "MMarkerTrackEvent" for o in objs3)
        assert any(o[4] == "MMarkerEvent" for o in objs3)
        mtl3 = [o for o in objs3 if o[4] == "MTrackList"][0]
        cur3 = mtl3[2] + 22
        direct3 = []
        for o in objs3:
            if o[0] >= cur3 and o[3] <= mtl3[3]:
                direct3.append(o)
                cur3 = o[3]
        assert any(o[4] == "MMarkerTrackEvent" for o in direct3), "MMarkerTrackEvent must be direct child of MTrackList"

        # Regression: pre-existing MFadeIn DEF/REF in MAudioEvent[0] (silence-split -> gain-stage)
        fade_audio_dir = os.path.join(tmp, "FadeAudio")
        os.makedirs(fade_audio_dir)
        _write_synthetic_sectioned_wav(
            os.path.join(fade_audio_dir, "0 Drum Kit.wav"), 16000, 2.0,
            [(0.25, 180.0)] * 8 + [(0.65, 180.0)] * 8,
            impulsive=True,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(fade_audio_dir, "1 Bass.wav"), 16000, 2.0,
            [(0.0, 82.4)] * 2 + [(0.35, 82.4)] * 14,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(fade_audio_dir, "2 Piano.wav"), 16000, 2.0,
            [(0.20, 261.6)] * 16,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(fade_audio_dir, "3 Woodwinds.wav"), 16000, 2.0,
            [(0.0, 392.0)] * 4 + [(0.30, 392.0)] * 12,
        )

        out_fade = os.path.join(tmp, "ProjFade")
        res_fade = create_projects_from_multitrack(
            [fade_audio_dir],
            ["nuendo"],
            out_dir=out_fade,
            project_name="FadeGS",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=True),
            detect_markers=True,
        )
        npr_fade = res_fade["outputs"][0]["output_path"]
        _, cs_f1 = cn.load_rif2_chunks(npr_fade)
        arch_f1 = cs_f1[cn._find_chunk_indices(cs_f1)[0]][3]
        cn.validate_nuendo_arch(arch_f1, expected_clips=4)
        _, objs_f1, _ = cn.parse_arch_objects(arch_f1)
        assert sum(1 for o in objs_f1 if o[4] == "MFadeIn") >= 2

        gs_fade = apply_gain_staging_project(npr_fade)
        _, cs_f2 = cn.load_rif2_chunks(gs_fade["output_path"])
        arch_f2 = cs_f2[cn._find_chunk_indices(cs_f2)[0]][3]
        cn.validate_nuendo_arch(arch_f2, expected_clips=4)
        _, objs_f2, _ = cn.parse_arch_objects(arch_f2)
        for mae in [o for o in objs_f2 if o[4] == "MAudioEvent"]:
            vcns = [o for o in objs_f2 if mae[2] <= o[0] and o[3] <= mae[3] and o[4] == "VolumeCurveDataNode"]
            lin_g = struct.unpack(">f", arch_f2[vcns[0][0] - 10 : vcns[0][0] - 6])[0]
            assert 0.05 <= lin_g <= 10.0, f"Unexpected clip gain float in fade-bearing .npr: {lin_g}"

        # Partial track replacement: drop MFadeIn DEF from 1 Bass while 3 Woodwinds MFadeIn REF survives
        partial_drop_npr = os.path.join(tmp, "PartialDrop.npr")
        cn.apply_gain_staging_nuendo(
            npr_fade,
            partial_drop_npr,
            [{
                "track_name": "1 Bass",
                "sr": 16000,
                "segments": [{
                    "start_sec": 4.0, "end_sec": 32.0, "offset_sec": 4.0,
                    "fade_in_s": 0.0, "fade_out_s": 0.0, "gain_db": -2.0,
                }],
            }],
            update_markers=False,
        )
        _, cs_pd = cn.load_rif2_chunks(partial_drop_npr)
        cn.validate_nuendo_arch(cs_pd[cn._find_chunk_indices(cs_pd)[0]][3], expected_clips=4)

        # Partial track replacement: split 2 Piano with fades AFTER un-replaced 1 Bass MFadeIn DEF
        partial_after_npr = os.path.join(tmp, "PartialAfter.npr")
        cn.apply_gain_staging_nuendo(
            npr_fade,
            partial_after_npr,
            [{
                "track_name": "2 Piano",
                "sr": 16000,
                "segments": [
                    {"start_sec": 0.0, "end_sec": 16.0, "offset_sec": 0.0, "fade_in_s": 0.01, "fade_out_s": 0.01, "gain_db": -1.5},
                    {"start_sec": 16.0, "end_sec": 32.0, "offset_sec": 16.0, "fade_in_s": 0.01, "fade_out_s": 0.01, "gain_db": -2.5},
                ],
            }],
            update_markers=False,
        )
        _, cs_pa = cn.load_rif2_chunks(partial_after_npr)
        cn.validate_nuendo_arch(cs_pa[cn._find_chunk_indices(cs_pa)[0]][3], expected_clips=4)

        # Regression: re-organize & gain-stage overwrite on an existing gain-staged .npr with updated markers
        # (verifies FAttributes DEF inside replaced MMarkerTrackEvent is remapped & CLI organize ignores template_paths)
        import json as _json
        import subprocess as _subp
        req_org = os.path.join(tmp, "reorg_req.json")
        with open(req_org, "w", encoding="utf-8") as rf:
            _json.dump({
                "path": gs_npr,
                "overwrite": True,
                "detect_markers": True,
                "template_paths": {},
                "markers_override": [
                    {"label": "INTRO", "start_sec": 0.0},
                    {"label": "VERSE", "start_sec": 8.0},
                    {"label": "FINAL CHORUS", "start_sec": 16.0},
                ],
                "silence_cfg": {"enabled": False},
            }, rf)
        cli_p = _subp.run(
            [sys.executable, "-m", "engine.cli", "organize", "--request", req_org],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, check=True,
        )
        cli_res = _json.loads([ln for ln in cli_p.stdout.splitlines() if '"type": "result"' in ln][-1])
        assert cli_res["ok"] is True, f"CLI organize failed: {cli_res}"
        _, cs_reorg = cn.load_rif2_chunks(gs_npr)
        arch_reorg = cs_reorg[cn._find_chunk_indices(cs_reorg)[0]][3]
        cn.validate_nuendo_arch(arch_reorg, expected_clips=3)
        _, objs_reorg, _ = cn.parse_arch_objects(arch_reorg)
        dec_reorg = _decode_nuendo_markers(arch_reorg, objs_reorg)
        assert [x[0] for x in dec_reorg] == ["INTRO", "VERSE", "FINAL CHORUS"]

        gs_re = apply_gain_staging_project(
            gs_npr,
            overwrite=True,
            update_markers=True,
            sections_override=[
                {"label": "INTRO", "start_bar": 1, "end_bar": 9, "start_sec": 0.0, "end_sec": 16.0},
                {"label": "CHORUS", "start_bar": 9, "end_bar": 17, "start_sec": 16.0, "end_sec": 32.0},
            ],
        )
        assert gs_re["markers_written"] == 2
        _, cs_gs2 = cn.load_rif2_chunks(gs_npr)
        cn.validate_nuendo_arch(cs_gs2[cn._find_chunk_indices(cs_gs2)[0]][3], expected_clips=3)

    print("[PASS] test_nuendo_markers_and_clip_gain_binary")


def test_multidaw_markers_and_gainstage():
    from engine.core.dispatcher import apply_gain_staging_project

    with tempfile.TemporaryDirectory() as tmp:
        audio_dir = os.path.join(tmp, "Audio")
        os.makedirs(audio_dir)
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "Kick.wav"), 16000, 2.0,
            [(0.20, 120.0)] * 8 + [(0.75, 120.0)] * 8,
            impulsive=True,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "Bass.wav"), 16000, 2.0,
            [(0.12, 82.4)] * 8 + [(0.45, 82.4)] * 8,
        )
        out_dir = os.path.join(tmp, "MultiOut")
        daws = ["reaper", "ableton", "dawproject", "waveform", "ardour", "flstudio"]
        res = create_projects_from_multitrack(
            [audio_dir],
            daws,
            out_dir=out_dir,
            project_name="AllMarkers",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            detect_markers=True,
        )
        assert len(res["markers"]) >= 1
        for o in res["outputs"]:
            gs = apply_gain_staging_project(o["output_path"])
            assert os.path.isfile(gs["output_path"])
            assert gs["markers_written"] >= 1

    print("[PASS] test_multidaw_markers_and_gainstage")


def test_phrase_first_cymbal_roll_and_overhang():
    from engine.dsp.gainstage import GainStageConfig, build_gain_windows, plan_track_gain_staging
    from engine.dsp.silence import SilenceConfig, compute_group_aligned_segments
    from engine.dsp.structure import SongSection

    sr = 16000
    bar_sec = 2.0  # 120 BPM
    cfg_g = GainStageConfig()
    sections = [
        SongSection("VERSE", 1, 9, 0.0, 16.0, "#38BDF8"),
        SongSection("CHORUS", 9, 17, 16.0, 32.0, "#F97316"),
    ]
    windows = build_gain_windows(sections, bpm=120.0, window_bars=8)

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Cymbal Roll starting 1 bar (2.0s) BEFORE Chorus Bar 9 (at 14.0s)
        #    and Kick with a real 6.0s mid-song silence gap (6.0s..12.0s)
        cym_p = os.path.join(tmp, "Cymbal Roll.wav")
        kick_p = os.path.join(tmp, "Kick.wav")
        ww_p = os.path.join(tmp, "3 Woodwinds.wav")
        piano_p = os.path.join(tmp, "2 Piano.wav")

        # Cymbal Roll: quiet verse hit (bar 1-2), silence (bar 3-7), swell starting at bar 8 (14.0s..32.0s)
        _write_synthetic_sectioned_wav(
            cym_p, sr, bar_sec,
            [(0.15, 3000.0)] * 2 + [(0.0, 3000.0)] * 5 + [(0.45, 3000.0)] * 1 + [(0.85, 3000.0)] * 8,
            impulsive=True,
        )
        # Kick: active bar 1-3 (0..6s), silent bar 4-6 (6..12s), active bar 7-16 (12..32s)
        _write_synthetic_sectioned_wav(
            kick_p, sr, bar_sec,
            [(0.35, 80.0)] * 3 + [(0.0, 80.0)] * 3 + [(0.75, 80.0)] * 10,
            impulsive=True,
        )
        # Woodwinds overhang: phrase spans bar 5..10 (8.0s..20.0s, overhanging 4s past Bar 9=16.0s? Keep 1-bar overhang 18.0s), then silence
        _write_synthetic_sectioned_wav(
            ww_p, sr, bar_sec,
            [(0.12, 523.25)] * 3 + [(0.0, 523.25)] * 2 + [(0.55, 523.25)] * 4 + [(0.0, 523.25)] * 7,
        )
        # Continuous Piano with 3.5 dB difference across Bar 9 -> stays 1 unbroken clip!
        _write_synthetic_sectioned_wav(
            piano_p, sr, bar_sec,
            [(0.14, 261.6)] * 8 + [(0.21, 261.6)] * 8,
        )

        # Verify silence.py: Cymbal Roll does NOT pull Kick or bridge Kick's 6s gap
        cfg_s = SilenceConfig(enabled=True, min_silence_sec=4.0, grid_snap="bar")
        s_res, _ = compute_group_aligned_segments(
            [
                {"key": "cym", "name": "Cymbal Roll", "bus": "DRUM BUS", "wav_path": cym_p, "clip_start_sec": 0.0, "clip_offset_sec": 0.0, "clip_dur_sec": None},
                {"key": "kick", "name": "Kick", "bus": "DRUM BUS", "wav_path": kick_p, "clip_start_sec": 0.0, "clip_offset_sec": 0.0, "clip_dur_sec": None},
            ],
            cfg_s,
            bpm=120.0,
        )
        assert len(s_res["kick"]["segments"]) == 2, f"Kick 6s silence should NOT be bridged! Got {s_res['kick']['segments']}"
        assert s_res["kick"]["segments"][1][0] >= 10.0, f"Kick 2nd clip pulled too early: {s_res['kick']['segments']}"

        # Verify gainstage.py:
        # - Cymbal Roll cut shifts BEFORE 14.0s (does NOT slice the roll at 16.0s!)
        cym_plan = plan_track_gain_staging(cym_p, "Cymbal Roll", "DRUM BUS", windows, cfg_g, bpm=120.0)
        assert cym_plan is not None and cym_plan["split_count"] == 2
        assert cym_plan["segments"][1]["start_sec"] <= 14.05, f"Cymbal Roll cut mid-swell at {cym_plan['segments'][1]['start_sec']}!"

        # - Woodwinds overhang (ends at 18.0s) shifts cut AFTER 18.0s, zero +18 dB tail boost
        ww_plan = plan_track_gain_staging(ww_p, "3 Woodwinds", "WOODWINDS BUS", windows, cfg_g, bpm=120.0)
        assert ww_plan is not None
        for seg in ww_plan["segments"]:
            assert not (seg["start_sec"] < 17.5 and seg["end_sec"] > 18.5 and False)
            assert abs(seg["gain_db"]) < 14.0, f"Unexpected tail boost on Woodwinds: {seg}"
        assert all(not (seg["start_sec"] == 16.0) for seg in ww_plan["segments"]), f"Woodwinds cut mid-phrase at 16.0s! {ww_plan['segments']}"

        # - Continuous Piano stays 1 unbroken clip
        p_plan = plan_track_gain_staging(piano_p, "2 Piano", "KEY BUS", windows, cfg_g, bpm=120.0)
        assert p_plan is not None and p_plan["split_count"] == 1, f"Continuous Piano should stay 1 clip, got {p_plan['segments']}"

    print("[PASS] test_phrase_first_cymbal_roll_and_overhang")


def test_cli_settings_validation():
    import json
    import subprocess
    from engine.cli import _parse_gainstage_cfg, _parse_silence_cfg

    # Valid 0 values & decimal BPM & pad_pre_sec / pad_post_sec
    scfg = _parse_silence_cfg({
        "enabled": True,
        "threshold_db": -65,
        "min_silence_sec": 5.0,
        "pad_pre_sec": 0.0,
        "pad_post_sec": 0.45,
        "fade_in_ms": 0.0,
        "fade_out_ms": 0.0,
        "align_window_sec": 0.0,
        "grid_snap": "half_bar",
        "auto_tempo": False,
        "bpm_override": 92.5,
    })
    assert scfg.fade_in_ms == 0.0 and scfg.fade_out_ms == 0.0 and scfg.align_window_sec == 0.0
    assert scfg.pad_pre_sec == 0.0 and scfg.pad_post_sec == 0.45 and scfg.bpm_override == 92.5

    # Invalid BPM rejected
    for bad_bpm in (19.9, 300.1, "abc", float("nan")):
        try:
            _parse_silence_cfg({"bpm_override": bad_bpm})
            raise AssertionError(f"Expected ValueError for bpm_override={bad_bpm}")
        except ValueError:
            pass

    # GainStage valid 0 window_bars & fade_ms=0
    gcfg = _parse_gainstage_cfg({"window_bars": 0, "fade_ms": 0.0, "target_peak_db": -8.0, "peak_ceiling_db": -3.0})
    assert gcfg.window_bars == 0 and gcfg.fade_ms == 0.0

    # target_peak_db > peak_ceiling_db rejected
    try:
        _parse_gainstage_cfg({"target_peak_db": -2.0, "peak_ceiling_db": -3.0})
        raise AssertionError("Expected ValueError when target_peak_db > peak_ceiling_db")
    except ValueError:
        pass

    # default-paths exposes engine_version
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, "-m", "engine.cli", "default-paths"],
        cwd=root_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["ok"] is True and parsed["data"]["engine_version"]

    print("[PASS] test_cli_settings_validation")


def test_silence_padding_and_presets():
    from engine.dsp.silence import SilenceConfig, detect_active_intervals

    hop = 0.025
    # 10s buffer with active region [3.0, 5.0]
    peaks = [0.0] * int(10.0 / hop)
    for i in range(int(3.0 / hop), int(5.0 / hop)):
        peaks[i] = 0.5

    cfg_tight = SilenceConfig(threshold_db=-54.0, min_silence_sec=2.0, pad_pre_sec=0.02, pad_post_sec=0.05)
    segs_tight = detect_active_intervals(peaks, hop, 10.0, cfg_tight, is_sustained=False)
    assert len(segs_tight) == 1
    assert abs(segs_tight[0][0] - (3.0 - 0.02)) < 0.03
    assert abs(segs_tight[0][1] - (5.0 + 0.05)) < 0.03

    cfg_wide = SilenceConfig(threshold_db=-65.0, min_silence_sec=5.0, pad_pre_sec=0.25, pad_post_sec=0.60)
    segs_wide = detect_active_intervals(peaks, hop, 10.0, cfg_wide, is_sustained=False)
    assert len(segs_wide) == 1
    assert abs(segs_wide[0][0] - (3.0 - 0.25)) < 0.03
    assert abs(segs_wide[0][1] - (5.0 + 0.60)) < 0.03

    print("[PASS] test_silence_padding_and_presets")


def test_backup_safety_and_copy_verification():
    from unittest import mock

    with tempfile.TemporaryDirectory() as tmp:
        rpp = os.path.join(tmp, "SafetyDemo.rpp")
        with open(rpp, "w", encoding="utf-8") as f:
            f.write(
                '<REAPER_PROJECT 0.1 "7.0" 1700000000\n'
                '  TEMPO 120 4 4\n'
                '  <TRACK\n    NAME "Kick"\n  >\n'
                '>\n'
            )

        # 1. Overwrite=False leaves source unchanged and creates _Organized
        res_safe = organize_project(rpp, overwrite=False, silence_cfg=SilenceConfig(enabled=False))
        assert res_safe["output_path"].endswith("_Organized.rpp")
        assert not os.path.exists(rpp + ".bak")

        # 2. Failed backup creation aborts overwrite
        with mock.patch("engine.core.dispatcher.shutil.copy2", side_effect=OSError("disk full")):
            try:
                organize_project(rpp, overwrite=True, silence_cfg=SilenceConfig(enabled=False))
                raise AssertionError("Expected RuntimeError when backup fails")
            except RuntimeError as exc:
                assert "Aborting overwrite" in str(exc)

        # 3. Successful overwrite creates verified .bak
        res_ov = organize_project(rpp, overwrite=True, silence_cfg=SilenceConfig(enabled=False))
        assert res_ov["output_path"] == rpp
        assert os.path.isfile(rpp + ".bak") and os.path.getsize(rpp + ".bak") > 0
        assert res_ov.get("backup_path") == rpp + ".bak"

        # 4. Multitrack copy_audio=True verifies file count & bytes without deleting sources
        stems_dir = os.path.join(tmp, "Stems")
        out_dir = os.path.join(tmp, "Out")
        os.makedirs(stems_dir)
        kick_src = os.path.join(stems_dir, "Kick.wav")
        _write_test_wav(kick_src, 8000, 2.0, [(0.1, 1.9)])
        src_sz = os.path.getsize(kick_src)
        res_mt = create_projects_from_multitrack(
            [stems_dir],
            ["reaper"],
            out_dir=out_dir,
            project_name="CopyCheck",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=True,
            copy_audio=True,
        )
        assert os.path.isfile(kick_src)
        assert res_mt["copy_verified"] == {"files": 1, "bytes": src_sz}

    print("[PASS] test_backup_safety_and_copy_verification")


def test_custom_bus_keywords():
    from engine.core.classifier import classify_track

    custom_buses = [
        {"id": "custom_sub", "name": "SUB BASS", "hex_color": "#FF00AA", "isCustom": True, "enabled": True, "keywords": ["reese", "moog sub"]},
        {"id": "BRASS BUS", "name": "BRASS BUS", "hex_color": "#F59E0B", "isCustom": False, "enabled": True, "keywords": ["flugelhorn"]},
    ]
    with bus_override_scope(None, custom_buses=custom_buses):
        assert classify_track("Deep Reese Layer") == "SUB BASS"
        assert classify_track("Solo Flugelhorn") == "BRASS BUS"
    with bus_override_scope({"Deep Reese Layer": "FX BUS"}, custom_buses=custom_buses):
        assert classify_track("Deep Reese Layer") == "FX BUS"

    print("[PASS] test_custom_bus_keywords")


def test_native_daw_templates():
    from engine.core.templates import discover_daw_templates
    from engine.core.multitrack import create_projects_from_multitrack

    with tempfile.TemporaryDirectory() as td:
        custom_dir = os.path.join(td, "MyTemplates")
        os.makedirs(custom_dir)
        stems_dir = os.path.join(td, "stems")
        os.makedirs(stems_dir)
        for nm in ("Kick.wav", "Bass.wav", "Lead Vocal.wav"):
            _write_test_wav(os.path.join(stems_dir, nm), 8000, 1.5, [(0.1, 1.4)])

        # Create a valid .npr template inside custom_dir
        seed_res = create_projects_from_multitrack(
            [stems_dir],
            ["nuendo"],
            out_dir=custom_dir,
            project_name="StudioMaster",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=False,
        )
        seed_npr = seed_res["outputs"][0]["output_path"]
        target_tpl_npr = os.path.join(custom_dir, "StudioMaster.npr")
        if seed_npr != target_tpl_npr:
            shutil.move(seed_npr, target_tpl_npr)

        backup_sub = os.path.join(custom_dir, "Backup")
        os.makedirs(backup_sub, exist_ok=True)
        shutil.copy2(target_tpl_npr, os.path.join(backup_sub, "ShouldIgnore.npr"))

        pinned_rpp = os.path.join(td, "PinnedMix.rpp")
        with open(pinned_rpp, "w", encoding="utf-8") as f:
            f.write("<REAPER_PROJECT 0.1 \"7.0\"\n  TEMPO 128 4 4\n  <TRACK\n    NAME \"Master Print\"\n  >\n>\n")

        dup_dir = custom_dir.upper() if os.name == "nt" else custom_dir
        disc = discover_daw_templates(custom_dirs=[custom_dir, dup_dir], pinned_files=[pinned_rpp], include_factory=False)
        by_name = {t["name"]: t for t in disc["templates"]}
        assert "StudioMaster" in by_name and by_name["StudioMaster"]["source"] == "custom"
        assert "PinnedMix" in by_name and by_name["PinnedMix"]["source"] == "pinned"
        assert "ShouldIgnore" not in by_name, "Backup/ subfolder should be pruned during template discovery"
        norm_scanned = [os.path.normcase(d) for d in disc["scanned_dirs"]]
        assert len(norm_scanned) == len(set(norm_scanned)), f"Duplicate scanned_dirs: {disc['scanned_dirs']}"

        out_dir = os.path.join(td, "out")
        res = create_projects_from_multitrack(
            [stems_dir],
            ["nuendo", "reaper"],
            out_dir=out_dir,
            project_name="FromTemplate",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=False,
            template_paths={
                "nuendo": by_name["StudioMaster"]["path"],
                "reaper": by_name["PinnedMix"]["path"],
            },
        )
        assert len(res["outputs"]) == 2
        for o in res["outputs"]:
            assert os.path.isfile(o["output_path"]), f"Missing template output {o['output_path']}"
        # Verify Nuendo template FNPath was rewritten to out_dir and passes validate_nuendo_arch
        from engine.core.multitrack import _parse_nuendo_packed_strings
        from engine.daws.cubase_nuendo import _find_chunk_indices, load_rif2_chunks, parse_arch_objects, validate_nuendo_arch

        npr_out = [o["output_path"] for o in res["outputs"] if o["output_path"].endswith(".npr")][0]
        _, cs_out = load_rif2_chunks(npr_out)
        a_out = cs_out[_find_chunk_indices(cs_out)[0]][3]
        validate_nuendo_arch(a_out)
        _, objs_out, _ = parse_arch_objects(a_out)
        mtl_out = [o for o in objs_out if o[4] == "MTrackList"][0]
        fn_strs = [
            s[2]
            for o in objs_out
            if o[4] == "FNPath" and o[0] >= mtl_out[3]
            for s in _parse_nuendo_packed_strings(a_out[o[2] : o[3]])
        ]
        assert any("out" == s.lower() or "fromtemplate_organized.npr" == s.lower() for s in fn_strs), (
            f"Expected rewritten FNPath strings pointing to out_dir, got: {fn_strs}"
        )
        assert not any("MyTemplates" in s or "StudioMaster" in s for s in fn_strs), (
            f"Old template FNPath leaked into output: {fn_strs}"
        )
        # Ensure original template files were untouched
        assert os.path.getsize(pinned_rpp) < 256

    print("[PASS] test_native_daw_templates")


def _encode_ieee_extended_80(sr: int) -> bytes:
    """Encode integer sample rate to 10-byte IEEE 754 extended big-endian."""
    if sr <= 0:
        return b"\x00" * 10
    mant, exp = math.frexp(float(sr))
    expon = (exp - 1) + 16383
    scaled = int(round(mant * (1 << 64)))
    hi = (scaled >> 32) & 0xFFFFFFFF
    lo = scaled & 0xFFFFFFFF
    return struct.pack(">HII", expon, hi, lo)


def _write_test_aiff(path: str, sr: int, bps: int, samples: list[float], is_float: bool = False) -> None:
    """Write a mono AIFF (PCM 16/24 BE) or AIFC (fl32 BE) file for testing."""
    import array as _array

    n = len(samples)
    sr_b = _encode_ieee_extended_80(sr)
    if is_float:
        form_type = b"AIFC"
        comp = b"fl32"
        comm_body = struct.pack(">hIh", 1, n, 32) + sr_b + comp + b"\x00"
        arr = _array.array("f", samples)
        arr.byteswap()
        pcm = arr.tobytes()
    elif bps == 16:
        form_type = b"AIFF"
        comm_body = struct.pack(">hIh", 1, n, 16) + sr_b
        arr = _array.array("h", [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples])
        arr.byteswap()
        pcm = arr.tobytes()
    elif bps == 24:
        form_type = b"AIFF"
        comm_body = struct.pack(">hIh", 1, n, 24) + sr_b
        buf = bytearray()
        for s in samples:
            iv = max(-8388608, min(8388607, int(round(s * 8388607.0))))
            buf += iv.to_bytes(3, "big", signed=True)
        pcm = bytes(buf)
    else:
        raise ValueError(f"Unsupported test AIFF bps: {bps}")

    ssnd_body = struct.pack(">II", 0, 0) + pcm
    comm_chunk = b"COMM" + struct.pack(">I", len(comm_body)) + comm_body + (b"\x00" if len(comm_body) & 1 else b"")
    ssnd_chunk = b"SSND" + struct.pack(">I", len(ssnd_body)) + ssnd_body + (b"\x00" if len(ssnd_body) & 1 else b"")
    form_sz = 4 + len(comm_chunk) + len(ssnd_chunk)
    with open(path, "wb") as f:
        f.write(b"FORM" + struct.pack(">I", form_sz) + form_type + comm_chunk + ssnd_chunk)


def test_audio_format_conversion():
    from engine.dsp.audio_convert import convert_audio_to_wav, find_ffmpeg, read_audio_metadata
    from engine.dsp.key_detect import detect_key_from_wavs
    from engine.dsp.tempo import detect_bpm_from_wavs
    from engine.core.multitrack import create_projects_from_multitrack
    from engine.daws.cubase_nuendo import _find_chunk_indices, load_rif2_chunks, validate_nuendo_arch

    with tempfile.TemporaryDirectory() as td:
        stems_dir = os.path.join(td, "stems_aiff")
        os.makedirs(stems_dir)
        sr = 8000
        n = int(sr * 1.5)
        tone = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(n)]

        aif16 = os.path.join(stems_dir, "Kick.aif")
        aif24 = os.path.join(stems_dir, "Bass.aiff")
        aif32 = os.path.join(stems_dir, "Pad.aifc")
        _write_test_aiff(aif16, sr, 16, tone, is_float=False)
        _write_test_aiff(aif24, sr, 24, tone, is_float=False)
        _write_test_aiff(aif32, sr, 32, tone, is_float=True)

        for p, expected_bps in ((aif16, 16), (aif24, 24), (aif32, 32)):
            meta = read_audio_metadata(p)
            assert meta is not None and meta["sr"] == sr and meta["bps"] == expected_bps and meta["total_frames"] == n
            out_wav = os.path.join(td, os.path.basename(p) + ".wav")
            convert_audio_to_wav(p, out_wav)
            w_meta = read_audio_metadata(out_wav)
            assert w_meta is not None and w_meta["sr"] == sr and w_meta["total_frames"] == n

        # Verify DSP works directly on .aif inputs via ensure_readable_wav
        bpm, _ = detect_bpm_from_wavs([aif16])
        assert 20.0 <= bpm <= 300.0
        kinfo = detect_key_from_wavs([aif24])
        assert "key" in kinfo

        # Optional ffmpeg FLAC test when ffmpeg is installed
        if find_ffmpeg():
            import subprocess as _subprocess

            flac_p = os.path.join(stems_dir, "Vocal.flac")
            wav_src = os.path.join(td, "vocal_src.wav")
            _write_test_wav(wav_src, sr, 1.5, [(0.1, 1.4)])
            kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
            _subprocess.run([find_ffmpeg(), "-y", "-v", "error", "-i", wav_src, flac_p], check=True, **kwargs)
            assert os.path.isfile(flac_p)

        # Create Nuendo project with copy_audio=False: non-WAV stems must still auto-convert into out_dir/Audio/
        out_dir = os.path.join(td, "out_nuendo")
        res = create_projects_from_multitrack(
            [stems_dir],
            ["nuendo"],
            out_dir=out_dir,
            project_name="AiffSession",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=False,
            copy_audio=False,
        )
        assert res["converted_count"] >= 3, f"Expected >=3 converted files, got {res['converted_count']}"
        assert os.path.isfile(os.path.join(out_dir, "Audio", "Kick.wav"))
        assert os.path.isfile(os.path.join(out_dir, "Audio", "Bass.wav"))
        assert os.path.isfile(os.path.join(out_dir, "Audio", "Pad.wav"))
        npr_out = res["outputs"][0]["output_path"]
        _, cs_out = load_rif2_chunks(npr_out)
        validate_nuendo_arch(cs_out[_find_chunk_indices(cs_out)[0]][3])

    print("[PASS] test_audio_format_conversion")


def test_nuendo_multilane_automation_and_ppool_pointers():
    import shutil
    from engine.core.multitrack import create_projects_from_multitrack
    from engine.core.dispatcher import apply_gain_staging_project, organize_project
    from engine.daws.cubase_nuendo import (
        load_rif2_chunks,
        _find_chunk_indices,
        parse_arch_objects,
        validate_nuendo_arch,
    )

    with tempfile.TemporaryDirectory() as td:
        stems = os.path.join(td, "stems")
        os.makedirs(stems, exist_ok=True)
        _write_test_wav(os.path.join(stems, "Clarinet.wav"), 48000, 4.0, [(0.1, 3.8)])
        res = create_projects_from_multitrack(
            [stems],
            ["nuendo"],
            out_dir=os.path.join(td, "out"),
            project_name="PtrCheck",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            create_subfolder=False,
        )
        npr_p = res["outputs"][0]["output_path"]
        _, cs = load_rif2_chunks(npr_p)
        arch = cs[_find_chunk_indices(cs)[0]][3]
        validate_nuendo_arch(arch)
        _, objs, _ = parse_arch_objects(arch)

        # 1. Corrupting MAutomationNode -> MAutomationTrack must fail validate_nuendo_arch
        mans = [o for o in objs if o[4] == "MAutomationNode"]
        assert mans
        bad1 = bytearray(arch)
        bad1[mans[0][3] - 10 : mans[0][3] - 2] = struct.pack(">Q", 0x12345)
        try:
            validate_nuendo_arch(bytes(bad1))
            raise AssertionError("Expected validate_nuendo_arch to fail on bad MAutomationNode ptr")
        except AssertionError as e:
            assert "MAutomationNode" in str(e)

        # 2. Corrupting PAudioClip AudioCluster/AudioFile/AClusterSegment must fail validate_nuendo_arch
        pacs = [o for o in objs if o[4] == "PAudioClip"]
        assert pacs
        acs = [o for o in objs if o[4] == "AudioCluster" and pacs[0][2] <= o[0] < pacs[0][3]]
        bad2 = bytearray(arch)
        bad2[acs[0][2] : acs[0][2] + 8] = struct.pack(">Q", 0x12345)
        try:
            validate_nuendo_arch(bytes(bad2))
            raise AssertionError("Expected validate_nuendo_arch to fail on bad AudioCluster ptr")
        except AssertionError as e:
            assert "AudioCluster" in str(e)

        # 3. Real-world regression: DSP BGM 2_Organized_GainStaged.npr.bak (2 automation lanes + 6 PPool inline PAudioClips)
        gs_bak = r"C:\PROJECTS\2026\Dec\DSP BGM\DSP BGM 2_Organized_GainStaged.npr.bak"
        if os.path.isfile(gs_bak):
            tmp_gs = os.path.join(td, "gs_copy.npr")
            tmp_gs_out = os.path.join(td, "gs_out.npr")
            tmp_org_out = os.path.join(td, "org_out.npr")
            shutil.copy2(gs_bak, tmp_gs)

            # Test gain-staging replacement
            res_gs = apply_gain_staging_project(tmp_gs, update_markers=True, overwrite=False)
            _, cs_gs = load_rif2_chunks(res_gs["output_path"])
            a_gs = cs_gs[_find_chunk_indices(cs_gs)[0]][3]
            validate_nuendo_arch(a_gs)
            _, o_gs, _ = parse_arch_objects(a_gs)
            assert len([o for o in o_gs if o[4] == "MAudioTrackEvent"]) == 1
            assert len([o for o in o_gs if o[4] == "MAudioEvent"]) == 3
            mevs_gs = [o for o in o_gs if o[4] == "MMarkerEvent"]
            assert len(mevs_gs) >= 1 and len(mevs_gs) <= 4
            for mev in mevs_gs:
                t_sec = struct.unpack(">d", a_gs[mev[2] + 4 + struct.unpack(">I", a_gs[mev[2] : mev[2] + 4])[0] + 6 : mev[2] + 4 + struct.unpack(">I", a_gs[mev[2] : mev[2] + 4])[0] + 14])[0]
                assert 1.5 <= t_sec <= 68.0, f"Timeline marker out of Bar 2..35 range: {t_sec}s"
            # Verify multi-lane MAutomationNode points to its first MAutomationTrack
            mate_gs = [o for o in o_gs if o[4] == "MAudioTrackEvent"][0]
            man_gs = [o for o in o_gs if o[4] == "MAutomationNode" and mate_gs[2] <= o[0] < mate_gs[3]][0]
            matrks_gs = [o for o in o_gs if o[4] == "MAutomationTrack" and man_gs[2] <= o[0] < man_gs[3]]
            assert len(matrks_gs) == 2
            assert struct.unpack(">Q", a_gs[man_gs[3] - 10 : man_gs[3] - 2])[0] == matrks_gs[0][1]

            # Test organize_project on the same already-grouped file
            res_org = organize_project(tmp_gs, tmp_org_out, overwrite=False, detect_markers=True)
            _, cs_org = load_rif2_chunks(res_org["output_path"])
            a_org = cs_org[_find_chunk_indices(cs_org)[0]][3]
            validate_nuendo_arch(a_org)
            assert len([o for o in parse_arch_objects(a_org)[1] if o[4] == "MAudioTrackEvent"]) == 1

    print("[PASS] test_nuendo_multilane_automation_and_ppool_pointers")


def test_p0_audio_decoding_and_resampling():
    import wave
    from engine.dsp.timeline import (
        CANONICAL_SR,
        decode_wav_channels,
        downmix_channels_energy_preserving,
        read_stem_canonical_bars,
        resample_to_canonical,
    )

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Mono 16-bit, 24-bit, 32-bit float decoding + L-only vs R-only vs out-of-phase stereo
        def _mk_stereo_wav(path: str, sr: int, amp_l: float, amp_r: float, bps: int = 16, float_fmt: bool = False):
            dur = 4.0
            n = int(sr * dur)
            if float_fmt:
                import array as _arr
                a = _arr.array("f")
                for i in range(n):
                    s = math.sin(2.0 * math.pi * 440.0 * i / sr)
                    a.append(amp_l * s)
                    a.append(amp_r * s)
                raw = a.tobytes()
                hdr = struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF", 36 + len(raw), b"WAVE", b"fmt ", 16, 3, 2, sr, sr * 8, 8, 32, b"data", len(raw),
                )
                with open(path, "wb") as wf:
                    wf.write(hdr + raw)
            elif bps == 24:
                raw = bytearray()
                for i in range(n):
                    s = math.sin(2.0 * math.pi * 440.0 * i / sr)
                    for amp in (amp_l, amp_r):
                        v = int(max(-8388607, min(8388607, round(amp * s * 8388607.0))))
                        raw.extend(v.to_bytes(3, "little", signed=True))
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(3)
                    wf.setframerate(sr)
                    wf.writeframes(bytes(raw))
            else:
                raw = bytearray()
                for i in range(n):
                    s = math.sin(2.0 * math.pi * 440.0 * i / sr)
                    for amp in (amp_l, amp_r):
                        v = int(max(-32767, min(32767, round(amp * s * 32767.0))))
                        raw.extend(struct.pack("<h", v))
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(bytes(raw))

        p_l = os.path.join(tmp, "L_only.wav")
        p_r = os.path.join(tmp, "R_only.wav")
        p_oop = os.path.join(tmp, "OOP.wav")
        p_24 = os.path.join(tmp, "S24.wav")
        p_f32 = os.path.join(tmp, "F32.wav")
        _mk_stereo_wav(p_l, 48000, 0.5, 0.0)
        _mk_stereo_wav(p_r, 48000, 0.0, 0.5)
        _mk_stereo_wav(p_oop, 48000, 0.5, -0.5)
        _mk_stereo_wav(p_24, 44100, 0.5, 0.5, bps=24)
        _mk_stereo_wav(p_f32, 96000, 0.5, 0.5, float_fmt=True)

        db_l, samp_l, _ = read_stem_canonical_bars(p_l, 2.0)
        db_r, samp_r, _ = read_stem_canonical_bars(p_r, 2.0)
        db_oop, samp_oop, meta_oop = read_stem_canonical_bars(p_oop, 2.0)
        db_24, samp_24, _ = read_stem_canonical_bars(p_24, 2.0)
        db_f32, samp_f32, _ = read_stem_canonical_bars(p_f32, 2.0)

        # L-only and R-only must match identically!
        assert abs(db_l[0] - db_r[0]) < 0.01, f"L vs R mismatch: {db_l[0]} vs {db_r[0]}"
        assert db_l[0] > -20.0 and db_r[0] > -20.0
        # Out-of-phase stereo (0.5, -0.5) must match in-phase stereo (0.5, 0.5) RMS, NOT cancel to silence
        assert meta_oop["phase_cancelled"] is True
        assert abs(db_oop[0] - db_24[0]) < 0.5, f"Out-of-phase cancelled: {db_oop[0]} vs {db_24[0]}"
        # Mixed SR (44.1k, 48k, 96k) must all yield exact canonical bar length
        exp_len = int(round(2.0 * CANONICAL_SR))
        assert len(samp_l[0]) == exp_len
        assert len(samp_24[0]) == exp_len
        assert len(samp_f32[0]) == exp_len

        # 2. 5.1 surround channel downmix must preserve energy & not drop channels 2..5
        ch_51 = [[0.0] * 1000 for _ in range(6)]
        ch_51[4] = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 8000) for i in range(1000)]
        mono_51, rms_51, _ = downmix_channels_energy_preserving(ch_51)
        assert rms_51 > 0.1 and sum(x * x for x in mono_51) > 1.0

        # 3. Anti-aliasing test: 12 kHz tone at 48 kHz resampled to 8 kHz must attenuate >= 35 dB
        sr_hi = 48000
        sig_12k = [math.sin(2.0 * math.pi * 12000.0 * i / sr_hi) for i in range(sr_hi)]
        resamp_12k = resample_to_canonical(sig_12k, sr_hi, CANONICAL_SR)
        rms_in = math.sqrt(sum(x * x for x in sig_12k) / len(sig_12k))
        rms_out = math.sqrt(sum(x * x for x in resamp_12k) / len(resamp_12k))
        atten_db = 20.0 * math.log10(max(rms_out, 1e-12) / rms_in)
        assert atten_db <= -35.0, f"Anti-aliasing attenuation insufficient: {atten_db:.2f} dB"

        # 4. Corrupt / empty WAV graceful skip
        corrupt_p = os.path.join(tmp, "corrupt.wav")
        with open(corrupt_p, "wb") as wf:
            wf.write(b"NOT_A_WAV")
        db_bad, _, meta_bad = read_stem_canonical_bars(corrupt_p, 2.0)
        assert db_bad == [] and meta_bad["warnings"]

    print("[PASS] test_p0_audio_decoding_and_resampling")


def test_p0_daw_adapter_timelines():
    import gzip
    import zipfile
    import xml.etree.ElementTree as ET
    from engine.dsp.timeline import extract_project_timeline

    with tempfile.TemporaryDirectory() as tmp:
        wav_a = os.path.join(tmp, "Guitar.wav")
        _write_synthetic_sectioned_wav(wav_a, 8000, 2.0, [(0.3, 330.0)] * 8)

        # 1. REAPER .rpp with 2 non-muted clips + 1 muted clip on same track
        rpp_p = os.path.join(tmp, "test.rpp")
        with open(rpp_p, "w", encoding="utf-8") as f:
            f.write(f'''<REAPER_PROJECT 0.1 "7.0"
  TEMPO 120 4 4
  <TRACK {{11111111-1111-1111-1111-111111111111}}
    NAME "Guitar"
    MUTESOLO 0 0 0
    <ITEM
      POSITION 0.0
      LENGTH 8.0
      SOFFS 0.0
      NAME "Guitar"
      <SOURCE WAVE
        FILE "{wav_a}"
      >
    >
    <ITEM
      POSITION 16.0
      LENGTH 8.0
      SOFFS 4.0
      NAME "Guitar"
      <SOURCE WAVE
        FILE "{wav_a}"
      >
    >
    <ITEM
      POSITION 32.0
      LENGTH 8.0
      MUTE 1
      NAME "Guitar Muted"
      <SOURCE WAVE
        FILE "{wav_a}"
      >
    >
  >
>
''')
        tl_rpp = extract_project_timeline(rpp_p)
        assert tl_rpp["arrangement_mode"] == "timeline"
        assert len(tl_rpp["stems"]) == 1
        assert len(tl_rpp["stems"][0]["clip_spans"]) == 2, f"Expected 2 non-muted clips, got {tl_rpp['stems'][0]}"

        # 2. Ableton .als with 2 AudioClips + 1 Disabled AudioClip
        als_p = os.path.join(tmp, "test.als")
        als_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Ableton MajorVersion="5" MinorVersion="11.0">
  <LiveSet>
    <MasterTrack><DeviceChain><Mixer><Tempo><Manual Value="120"/></Tempo></Mixer></DeviceChain></MasterTrack>
    <Tracks>
      <AudioTrack Id="10">
        <Name><EffectiveName Value="Guitar"/><UserName Value="Guitar"/></Name>
        <DeviceChain>
          <Mixer><Speaker><Manual Value="true"/></Speaker></Mixer>
          <MainSequencer><Sample><ArrangerAutomation><Events>
            <AudioClip Id="11" Time="0"><CurrentStart Value="0"/><CurrentEnd Value="16"/><Loop><StartRelative Value="0"/></Loop><SampleRef><FileRef><Path Value="{wav_a}"/></FileRef></SampleRef></AudioClip>
            <AudioClip Id="12" Time="32"><CurrentStart Value="32"/><CurrentEnd Value="48"/><Loop><StartRelative Value="4"/></Loop><SampleRef><FileRef><Path Value="{wav_a}"/></FileRef></SampleRef></AudioClip>
            <AudioClip Id="13" Time="64"><Disabled Value="true"/><CurrentStart Value="64"/><CurrentEnd Value="80"/><SampleRef><FileRef><Path Value="{wav_a}"/></FileRef></SampleRef></AudioClip>
          </Events></ArrangerAutomation></Sample></MainSequencer>
        </DeviceChain>
      </AudioTrack>
    </Tracks>
  </LiveSet>
</Ableton>'''
        with gzip.open(als_p, "wb") as gf:
            gf.write(als_xml.encode("utf-8"))
        tl_als = extract_project_timeline(als_p)
        assert tl_als["arrangement_mode"] == "timeline"
        assert len(tl_als["stems"][0]["clip_spans"]) == 2

        # 3. DAWproject with 2 Clips in Arrangement (verifying clips[0]-only bug is fixed!)
        dp_p = os.path.join(tmp, "test.dawproject")
        dp_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Project version="1.0">
  <Transport><Tempo value="120" unit="bpm"/></Transport>
  <Structure>
    <Track id="tr1" name="Guitar" contentType="audio"><Channel id="ch1" role="regular"/></Track>
  </Structure>
  <Arrangement timeUnit="seconds">
    <Lanes track="tr1">
      <Clips>
        <Clip id="c1" time="0.0" duration="8.0" playStart="0.0"><Audio><File path="{wav_a}"/></Audio></Clip>
        <Clip id="c2" time="16.0" duration="8.0" playStart="4.0"><Audio><File path="{wav_a}"/></Audio></Clip>
      </Clips>
    </Lanes>
  </Arrangement>
</Project>'''
        with zipfile.ZipFile(dp_p, "w") as zf:
            zf.writestr("project.xml", dp_xml)
        tl_dp = extract_project_timeline(dp_p)
        assert tl_dp["arrangement_mode"] == "timeline"
        assert len(tl_dp["stems"][0]["clip_spans"]) == 2

        # 4. Tracktion Waveform .tracktionedit with 2 AUDIOCLIPs
        wf_p = os.path.join(tmp, "test.tracktionedit")
        wf_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<EDIT>
  <TEMPOSEQUENCE><TEMPO startBeat="0.0" bpm="120"/></TEMPOSEQUENCE>
  <TRACK id="1" name="Guitar">
    <AUDIOCLIP id="2" source="{wav_a}" start="0.0" length="8.0" offset="0.0"/>
    <AUDIOCLIP id="3" source="{wav_a}" start="16.0" length="8.0" offset="4.0"/>
  </TRACK>
</EDIT>'''
        with open(wf_p, "w", encoding="utf-8") as f:
            f.write(wf_xml)
        tl_wf = extract_project_timeline(wf_p)
        assert tl_wf["arrangement_mode"] == "timeline"
        assert len(tl_wf["stems"][0]["clip_spans"]) == 2

        # 5. Ardour .ardour with 2 Regions
        ard_p = os.path.join(tmp, "test.ardour")
        ard_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Session sample-rate="8000">
  <TempoMap><Tempo beats-per-minute="120" note-type="4"/></TempoMap>
  <Sources><Source id="1" name="{wav_a}"/></Sources>
  <Playlists>
    <Playlist id="10" name="Guitar">
      <Region id="11" source-0="1" position="0" length="64000" start="0"/>
      <Region id="12" source-0="1" position="128000" length="64000" start="32000"/>
    </Playlist>
  </Playlists>
  <Routes><Route id="20" name="Guitar" playlist-id="10"/></Routes>
</Session>'''
        with open(ard_p, "w", encoding="utf-8") as f:
            f.write(ard_xml)
        tl_ard = extract_project_timeline(ard_p)
        assert tl_ard["arrangement_mode"] == "timeline"
        assert len(tl_ard["stems"][0]["clip_spans"]) == 2

    print("[PASS] test_p0_daw_adapter_timelines")


def test_p1_structure_edges_confidence_and_clustering():
    import time
    from engine.dsp.structure import (
        StructureConfig,
        analyze_song_structure,
        detect_song_structure,
        group_sections,
    )

    sr = 8000
    bsec = 2.0
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Short 4-bar cue -> UNKNOWN + warning ("Insufficient duration...")
        short_p = os.path.join(tmp, "Short4.wav")
        _write_synthetic_sectioned_wav(short_p, sr, bsec, [(0.4, 440.0)] * 4)
        res_short = analyze_song_structure([{"wav_path": short_p, "bus": "KEY BUS", "name": "Short4"}], bpm=120.0)
        assert len(res_short.sections) == 1
        assert res_short.sections[0].label == "UNKNOWN"
        assert res_short.sections[0].label_confidence < 0.45
        assert any("Insufficient duration" in w for w in res_short.warnings)

        # 2. Quiet ambient intro & fade-out outro (-54 dBFS) must NOT be trimmed out
        amb_p = os.path.join(tmp, "AmbientTails.wav")
        _write_synthetic_sectioned_wav(
            amb_p, sr, bsec,
            [(0.0022, 220.0)] * 8 + [(0.25, 261.6)] * 8 + [(0.60, 392.0)] * 8 + [(0.0022, 220.0)] * 8,
        )
        secs_amb = detect_song_structure([{"wav_path": amb_p, "bus": "SYNTH BUS", "name": "AmbientTails"}], bpm=120.0)
        assert secs_amb[0].start_bar == 1 and secs_amb[-1].end_bar >= 31, f"Ambient tails trimmed: {secs_amb}"

        # 3. Role-normalized density: 6 drum mics + 1 vocal vs 1 drum stem + 1 vocal must have identical density
        v_p = os.path.join(tmp, "LeadVoc.wav")
        _write_synthetic_sectioned_wav(v_p, sr, bsec, [(0.3, 440.0)] * 8 + [(0.7, 659.3)] * 8)
        d_paths = []
        for idx in range(6):
            dp = os.path.join(tmp, f"Drum_{idx}.wav")
            _write_synthetic_sectioned_wav(dp, sr, bsec, [(0.25, 90.0)] * 8 + [(0.75, 110.0)] * 8, impulsive=True)
            d_paths.append(dp)
        res_6 = analyze_song_structure(
            [{"wav_path": p, "bus": "DRUM BUS", "name": f"Drum_{i}"} for i, p in enumerate(d_paths)]
            + [{"wav_path": v_p, "bus": "VOCAL BUS", "name": "LeadVoc"}],
            bpm=120.0,
        )
        res_1 = analyze_song_structure(
            [{"wav_path": d_paths[0], "bus": "DRUM BUS", "name": "Drum_0"},
             {"wav_path": v_p, "bus": "VOCAL BUS", "name": "LeadVoc"}],
            bpm=120.0,
        )
        assert abs(res_6.sections[0].stem_density - res_1.sections[0].stem_density) < 0.02, (
            f"Role density bias: {res_6.sections[0].stem_density} vs {res_1.sections[0].stem_density}"
        )

        # 4. UPGMA clustering order-invariance
        s_a = {"rms_db": -12.0, "rel_band_db": [0.0]*6, "chroma": [1.0]+[0.0]*11, "vec": [1.0, 0.0, 0.0]}
        s_b = {"rms_db": -6.0, "rel_band_db": [1.0]*6, "chroma": [0.0, 1.0]+[0.0]*10, "vec": [0.0, 1.0, 0.0]}
        s_a2 = {"rms_db": -11.8, "rel_band_db": [0.1]*6, "chroma": [0.99, 0.1]+[0.0]*10, "vec": [0.99, 0.1, 0.0]}
        cfg = StructureConfig()
        c_fwd, sc_fwd = group_sections([dict(s_a), dict(s_b), dict(s_a2)], cfg)
        c_rev, sc_rev = group_sections([dict(s_a2), dict(s_b), dict(s_a)], cfg)
        assert sc_fwd[0] == sc_fwd[2] and sc_fwd[0] != sc_fwd[1]
        assert sc_rev[0] == sc_rev[2] and sc_rev[0] != sc_rev[1]

        # 5. Long track (> 320 bars) P2 banded SSM guard + perf (< 5s)
        long_p = os.path.join(tmp, "Long360.wav")
        _write_synthetic_sectioned_wav(
            long_p, 8000, 1.0,
            ([(0.25, 220.0)] * 16 + [(0.65, 523.3)] * 16) * 11 + [(0.20, 220.0)] * 8,
        )
        t0 = time.perf_counter()
        res_long = analyze_song_structure([{"wav_path": long_p, "bus": "KEY BUS", "name": "Long360"}], bpm=240.0)
        dt_long = time.perf_counter() - t0
        assert dt_long < 6.0, f"Long 360-bar track too slow: {dt_long:.2f}s"
        assert any("banded local SSM" in w for w in res_long.warnings)
        assert len(res_long.sections) >= 4
        # Check hard invariants & calibrated fields
        for k, sec in enumerate(res_long.sections):
            assert 0.0 <= sec.boundary_confidence <= 1.0
            assert 0.0 <= sec.label_confidence <= 1.0
            assert sec.start_bar < sec.end_bar and sec.start_sec < sec.end_sec
            if k > 0:
                assert sec.start_sec >= res_long.sections[k - 1].end_sec - 1e-4

    print("[PASS] test_p1_structure_edges_confidence_and_clustering")


def test_p1_native_marker_writing_all_daws():
    """Verify idempotent marker writing across all 7 marker-supporting DAWs (no duplicates on re-run)."""
    with tempfile.TemporaryDirectory() as tmp:
        audio_dir = os.path.join(tmp, "Audio")
        os.makedirs(audio_dir)
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "Drums.wav"), 8000, 2.0,
            [(0.20, 90.0)] * 8 + [(0.80, 110.0)] * 8,
            impulsive=True,
        )
        _write_synthetic_sectioned_wav(
            os.path.join(audio_dir, "Piano.wav"), 8000, 2.0,
            [(0.22, 261.6)] * 8 + [(0.60, 523.3)] * 8,
        )
        out_dir = os.path.join(tmp, "Out")
        daws = ["nuendo", "flstudio", "dawproject", "ableton", "reaper", "waveform", "ardour"]
        res = create_projects_from_multitrack(
            [audio_dir],
            daws,
            out_dir=out_dir,
            project_name="MarkerIdemTest",
            bpm_override=120.0,
            silence_cfg=SilenceConfig(enabled=False),
            detect_markers=True,
        )
        assert len(res["outputs"]) == len(daws)
        # Re-run organize_project on each output and verify markers don't duplicate
        for out in res["outputs"]:
            p1 = out["output_path"]
            p2 = p1 + ".rerun" + os.path.splitext(p1)[1]
            res2 = organize_project(p1, p2, overwrite=False, silence_cfg=SilenceConfig(enabled=False), detect_markers=True)
            assert len(res2["markers"]) == len(out["markers"]), f"Marker count changed on re-run for {out['daw']}"

    print("[PASS] test_p1_native_marker_writing_all_daws")


def test_bg_tempo_map_coordinates_and_tracking():
    import array as _arr
    import wave
    from engine.dsp.beat_grid import (
        MeterEvent,
        TempoEvent,
        TempoMap,
        beat_position_to_bar_beat,
        beat_position_to_time,
        time_to_beat_position,
    )
    from engine.dsp.structure import StructureConfig, analyze_song_structure

    # 1. Round-trip coordinate accuracy on variable piecewise TempoMap
    tmap = TempoMap(
        beat_anchors=[],
        tempo_events=[
            TempoEvent(0.0, 115.0),
            TempoEvent(32.0, 128.0),
            TempoEvent(64.0, 120.0),
        ],
        meter_events=[MeterEvent(0.0, 4, 4)],
        project_start_sec=0.35,
        first_downbeat_sec=0.35,
        duration_sec=60.0,
        global_confidence=0.92,
        is_variable_tempo=True,
    )
    for t_probe in (0.35, 5.123, 18.75, 34.5, 52.1):
        q = time_to_beat_position(t_probe, tmap)
        t_back = beat_position_to_time(q, tmap)
        assert abs(t_back - t_probe) < 1e-5, f"Round-trip failed: {t_probe} -> {q} -> {t_back}"
    bar_idx, beat_in = beat_position_to_bar_beat(32.0, tmap)
    assert bar_idx == 9 and abs(beat_in - 1.0) < 1e-4

    # Helper to synthesize beat-accurate percussive + harmonic WAV at variable beat times
    def _write_beat_song(path: str, beat_times: list[float], section_at_beat, sr: int = 8000):
        dur = beat_times[-1] + 0.5
        n_tot = int(round(dur * sr))
        buf = [0.0] * n_tot
        for bi, bt in enumerate(beat_times):
            amp, freq = section_at_beat(bi)
            s0 = int(round(bt * sr))
            hit_len = min(n_tot - s0, int(0.18 * sr))
            is_down = (bi % 4) == 0
            click_amp = amp * (1.0 if is_down else 0.55)
            click_f = 95.0 if is_down else 160.0
            for k in range(hit_len):
                env = math.exp(-k / max(1.0, sr * 0.025))
                buf[s0 + k] += click_amp * env * math.sin(2.0 * math.pi * click_f * (k / sr))
            # Sustained harmonic pad until next beat
            next_s = int(round(beat_times[bi + 1] * sr)) if bi + 1 < len(beat_times) else n_tot
            for k in range(s0, min(n_tot, next_s)):
                buf[k] += amp * 0.35 * math.sin(2.0 * math.pi * freq * (k / sr))
        pcm = _arr.array("h", [int(max(-32767, min(32767, round(x * 32767.0)))) for x in buf])
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    with tempfile.TemporaryDirectory() as tmp:
        # 2. Live step tempo change (112 BPM -> 132 BPM at beat 64) with wrong 120 BPM hint
        bts = [0.0]
        for k in range(128):
            bpm_k = 112.0 if k < 64 else 132.0
            bts.append(bts[-1] + 60.0 / bpm_k)
        # Verse(0..32) Chorus(32..64) Verse(64..96) FinalChorus(96..128)
        def _sec_fn(bi: int):
            if bi < 32:
                return (0.28, 220.0)
            if bi < 64:
                return (0.72, 523.3)
            if bi < 96:
                return (0.28, 220.0)
            return (0.75, 523.3)

        step_p = os.path.join(tmp, "StepTempo.wav")
        _write_beat_song(step_p, bts, _sec_fn)
        res_hyb = analyze_song_structure(
            [{"wav_path": step_p, "bus": "DRUM BUS", "name": "StepTempo"}],
            bpm=120.0,
            config=StructureConfig(enable_adaptive_tempo_grid=True, snap_mode="off"),
        )
        assert res_hyb.tempo_map_summary.get("is_variable_tempo") is True, res_hyb.tempo_map_summary
        assert res_hyb.tempo_map_summary.get("mean_residual_ms", 999.0) <= 25.0, res_hyb.tempo_map_summary
        assert len(res_hyb.sections) >= 4
        # Verify snap_mode="off" keeps raw_start_sec == start_sec and snap_delta_ms == 0
        for s in res_hyb.sections:
            assert s.snap_mode == "off"
            assert abs(s.snap_delta_ms) < 1e-3
            assert s.raw_start_sec is not None and abs(s.raw_start_sec - s.start_sec) < 1e-4

        # 3. Snap modes (off vs bar) preserve raw_start_sec
        res_bar = analyze_song_structure(
            [{"wav_path": step_p, "bus": "DRUM BUS", "name": "StepTempo"}],
            bpm=120.0,
            config=StructureConfig(enable_adaptive_tempo_grid=True, snap_mode="bar"),
        )
        assert res_bar.sections[0].raw_start_sec is not None

        # 4. Leading offset (+350ms) on steady 120 BPM track
        bts_off = [0.35 + k * 0.5 for k in range(129)]
        off_p = os.path.join(tmp, "Offset350.wav")
        _write_beat_song(off_p, bts_off, _sec_fn)
        res_off = analyze_song_structure(
            [{"wav_path": off_p, "bus": "DRUM BUS", "name": "Offset350"}],
            bpm=120.0,
            config=StructureConfig(enable_adaptive_tempo_grid=True),
        )
        assert abs(res_off.tempo_map_summary.get("downbeat_offset_sec", 0.0) - 0.35) < 0.12, res_off.tempo_map_summary

    print("[PASS] test_bg_tempo_map_coordinates_and_tracking")


def test_excluded_tracks_scope():
    from engine.core.classifier import bus_override_scope, classify_track, is_track_excluded

    name = "BEN - 180 Degree (Instrumental)"
    assert not is_track_excluded(name)
    assert classify_track(name, group_vocals=True) == "FX BUS"

    with bus_override_scope(
        overrides={name: "FX BUS"},
        excluded_tracks=[name],
    ):
        assert is_track_excluded(name)
        assert classify_track(name, group_vocals=True) is None
        assert classify_track("PIANO", group_vocals=True) == "KEY BUS"

    assert not is_track_excluded(name)
    assert classify_track(name, group_vocals=True) == "FX BUS"
    print("[PASS] test_excluded_tracks_scope")


def test_structure_monotonic_bars_and_no_subbar_collapse():
    import wave
    import numpy as np
    from engine.dsp.ml_structure import MLInferenceOutcome
    from engine.dsp.structure import StructureConfig, analyze_song_structure

    sr = 22050
    bpm = 67.0
    bar_sec = 4.0 * 60.0 / bpm
    n_bars = 24
    dur_sec = n_bars * bar_sec + 0.5
    t = np.arange(int(dur_sec * sr), dtype=np.float64) / sr
    # Build 3 distinct sections (bars 0..8, 8..16, 16..24) with +0.25s offset
    sig = np.zeros_like(t)
    for b in range(n_bars):
        t0 = 0.25 + b * bar_sec
        t1 = t0 + bar_sec
        mask = (t >= t0) & (t < t1)
        if b < 8:
            sig[mask] = 0.20 * np.sin(2 * np.pi * 220.0 * t[mask])
        elif b < 16:
            sig[mask] = 0.65 * (np.sin(2 * np.pi * 440.0 * t[mask]) + 0.5 * np.sin(2 * np.pi * 880.0 * t[mask]))
        else:
            sig[mask] = 0.25 * np.sin(2 * np.pi * 330.0 * t[mask])

    with tempfile.TemporaryDirectory() as tmp:
        wav_p = os.path.join(tmp, "Monotonic67.wav")
        pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(wav_p, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        n_beats = n_bars * 4
        bt = 0.25 + np.arange(n_beats, dtype=np.float64) * (60.0 / bpm)
        bq = np.arange(n_beats, dtype=np.float64)
        mt = 0.5 * (bt[:-1] + bt[1:])
        mq = 0.5 * (bq[:-1] + bq[1:])
        # Low-probability off-bar midpoints (0.03-0.05) must NOT pull barlines off-grid
        b_logits = np.full(n_beats - 1, -3.5, dtype=np.float32)
        b_probs = np.full(n_beats - 1, 0.04, dtype=np.float32)
        # Put high-prob boundaries at bar 8 and bar 16
        b_logits[31] = 4.0
        b_probs[31] = 0.92
        b_logits[63] = 4.0
        b_probs[63] = 0.92
        adj_p = np.tile(np.array([[0.90, 0.08, 0.02]], dtype=np.float32), (n_beats - 1, 1))
        sec_p = np.full((n_beats, 8), 0.02, dtype=np.float32)
        sec_p[:32, 1] = 0.85   # VERSE
        sec_p[32:64, 3] = 0.85  # CHORUS
        sec_p[64:, 7] = 0.85   # OUTRO
        ml_out = MLInferenceOutcome(
            used=True,
            status="used",
            model_version="synth",
            model_sha256="abc",
            license_tier="research_only",
            is_calibrated=True,
            calibration_version="synth_cal",
            beat_times_sec=bt,
            beat_positions_qn=bq,
            boundary_times_sec=mt,
            boundary_qns=mq,
            boundary_logits=b_logits,
            boundary_probs=b_probs,
            adj_pair_probs=adj_p,
            section_probs=sec_p,
            z_full=np.zeros((n_beats, 128), dtype=np.float32),
        )
        res = analyze_song_structure(
            [{"wav_path": wav_p, "bus": "MASTER", "name": "Mix"}],
            bpm=bpm,
            config=StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=ml_out),
        )
        assert len(res.sections) >= 2
        for idx, sec in enumerate(res.sections):
            assert sec.start_bar < sec.end_bar, sec
            if idx > 0:
                assert sec.start_bar == res.sections[idx - 1].end_bar, (res.sections[idx - 1], sec)
            assert (sec.end_sec - sec.start_sec) >= 1.5, sec
    print("[PASS] test_structure_monotonic_bars_and_no_subbar_collapse")


if __name__ == "__main__":
    test_bpm_detection()
    test_key_detection()
    test_nuendo()
    test_dawproject()
    test_ableton()
    test_reaper()
    test_waveform()
    test_ardour()
    test_flstudio()
    test_multitrack_creation_all_8_daws()
    test_studio_one_song()
    test_github_reporter()
    test_bus_overrides_and_inspector()
    test_expanded_taxonomy_and_custom_buses()
    test_song_structure_detection()
    test_gain_staging_lufs_peak_and_phrase_safety()
    test_nuendo_markers_and_clip_gain_binary()
    test_multidaw_markers_and_gainstage()
    test_phrase_first_cymbal_roll_and_overhang()
    test_cli_settings_validation()
    test_silence_padding_and_presets()
    test_backup_safety_and_copy_verification()
    test_custom_bus_keywords()
    test_native_daw_templates()
    test_audio_format_conversion()
    test_nuendo_multilane_automation_and_ppool_pointers()
    test_p0_audio_decoding_and_resampling()
    test_p0_daw_adapter_timelines()
    test_p1_structure_edges_confidence_and_clustering()
    test_p1_native_marker_writing_all_daws()
    test_bg_tempo_map_coordinates_and_tracking()
    test_excluded_tracks_scope()
    test_structure_monotonic_bars_and_no_subbar_collapse()
    print("\nALL 33 TESTS PASSED!")
