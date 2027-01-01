"""Tests for meter-agnostic Downbeat-Anchored DP, Soft Confidence Arbitration, and Idle Feedback Tracker."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.parametrize("beats_per_bar,total_bars", [(3, 12), (6, 10), (4, 12)])
def test_downbeat_anchored_dp_adapts_to_meter(beats_per_bar: int, total_bars: int, monkeypatch, tmp_path) -> None:
    """Verify Downbeat-Anchored DP works for 3/4, 6/8, and 4/4 without hardcoded 4/8 beat windows."""
    monkeypatch.setenv("PORGAN_FEEDBACK_DIR", str(tmp_path / "fb"))
    from engine.dsp.beat_grid import BeatAnchor, MeterEvent, TempoEvent, TempoMap
    from engine.dsp.ml_structure import MLInferenceOutcome
    from engine.dsp.structure import StructureConfig, analyze_song_structure

    n_b = beats_per_bar * total_bars
    beat_dt = 0.5
    anchors = [
        BeatAnchor(
            time_sec=i * beat_dt,
            beat_position_qn=float(i),
            is_downbeat=(i % beats_per_bar == 0),
            onset_strength=0.9 if (i % beats_per_bar == 0) else 0.1,
            confidence=0.95,
            source_role="beat_this_onnx",
        )
        for i in range(n_b)
    ]
    tmap = TempoMap(
        beat_anchors=anchors,
        tempo_events=[TempoEvent(0.0, 120.0, 0.95, "beat_this_onnx")],
        meter_events=[MeterEvent(0.0, beats_per_bar, 4, 0.95, "beat_this_onnx")],
        project_start_sec=0.0,
        first_downbeat_sec=0.0,
        duration_sec=n_b * beat_dt,
        source="beat_this_onnx",
        is_variable_tempo=False,
        global_confidence=0.95,
    )

    # Plant two crisp section transitions at bar 4 and bar 8 (downbeats!)
    cut1 = 4 * beats_per_bar
    cut2 = 8 * beats_per_bar
    same_seg = np.full((n_b, n_b), 0.05, dtype=np.float16)
    for a, b in ((0, cut1), (cut1, cut2), (cut2, n_b)):
        same_seg[a:b, a:b] = 0.95
    same_sec = same_seg.copy()

    b_probs = np.full(n_b - 1, 0.02, dtype=np.float32)
    b_probs[cut1 - 1] = 0.92
    b_probs[cut2 - 1] = 0.94
    b_logits = np.log(b_probs / (1.0 - b_probs)).astype(np.float32)

    sec_probs = np.full((n_b, 8), 0.02, dtype=np.float32)
    sec_probs[0:cut1, 1] = 0.85   # VERSE
    sec_probs[cut1:cut2, 3] = 0.85  # CHORUS
    sec_probs[cut2:n_b, 4] = 0.85   # BRIDGE

    bt = np.array([a.time_sec for a in anchors], dtype=np.float64)
    bq = np.array([a.beat_position_qn for a in anchors], dtype=np.float64)
    ml_out = MLInferenceOutcome(
        used=True,
        status="used",
        model_version="v0.5.0",
        is_calibrated=True,
        beat_times_sec=bt,
        beat_positions_qn=bq,
        boundary_times_sec=bt[1:].copy(),
        boundary_qns=bq[1:].copy(),
        boundary_logits=b_logits,
        boundary_probs=b_probs,
        adj_pair_probs=np.zeros((n_b - 1, 3), dtype=np.float32),
        section_probs=sec_probs,
        z_full=np.zeros((n_b, 128), dtype=np.float32),
        pairwise_windows=[(0, n_b, same_sec, same_seg)],
        node_id_to_porgan={0: "INTRO", 1: "VERSE", 2: "PRE", 3: "CHORUS", 4: "BRIDGE", 5: "OUTRO", 6: "INSTRUMENTAL", 7: "TRANSITION"},
        used_pos_input=True,
        used_metrical_input=True,
        boundary_alignment="onbeat_entering",
        beat_is_downbeat=np.array([a.is_downbeat for a in anchors], dtype=bool),
    )

    # Synthetic feat dict matching extract_bar_features output keys needed by analyze_song_structure
    sr = 8000
    n_s = int(tmap.duration_sec * sr)
    # Build minimal temp WAV so extract_bar_features runs cleanly
    import wave

    wav_p = tmp_path / f"song_{beats_per_bar}.wav"
    t_arr = np.arange(n_s, dtype=np.float32) / sr
    sig = (0.2 * np.sin(2.0 * np.pi * 220.0 * t_arr)).astype(np.float32)
    sig[int(cut1 * beat_dt * sr) : int(cut2 * beat_dt * sr)] *= 2.5
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    cfg = StructureConfig(
        ml_mode="hybrid",
        allow_research_models=True,
        enable_adaptive_tempo_grid=False,
        ml_precomputed_outcome=ml_out,
    )
    res = analyze_song_structure([{"wav_path": str(wav_p), "bus": "OTHER", "name": "mix"}], 120.0, beats_per_bar, 4, config=cfg)
    assert res.ml_status == "used"
    starts = [round(s.start_sec, 2) for s in res.sections]
    assert abs(starts[1] - cut1 * beat_dt) <= 0.05
    assert abs(starts[2] - cut2 * beat_dt) <= 0.05
    assert all(s.snap_mode == "downbeat" for s in res.sections)


def test_soft_relative_confidence_and_idle_feedback_lifecycle(monkeypatch, tmp_path) -> None:
    """Test soft relative weighting (no hard cutoff), idle RPP scan, trust weight update, and stabilization."""
    fb_dir = tmp_path / "feedback_state"
    monkeypatch.setenv("PORGAN_FEEDBACK_DIR", str(fb_dir))

    from engine.dsp.feedback_tracker import (
        get_feedback_status,
        get_trust_weights,
        register_tracked_project,
        run_idle_feedback_scan,
    )

    rpp = tmp_path / "demo_track.rpp"
    rpp.write_text(
        '<REAPER_PROJECT 0.1\n'
        '  MARKER 1 0.0 "INTRO" 0\n'
        '  MARKER 2 20.0 "VERSE" 0\n'
        '  MARKER 3 52.0 "CHORUS" 0\n'
        '>\n',
        encoding="utf-8",
    )

    t_ml_0, t_dsp_0 = get_trust_weights("multitrack")
    assert abs((t_ml_0 + t_dsp_0) - 1.0) < 1e-6

    register_tracked_project(
        str(rpp),
        daw_type="reaper",
        context="multitrack",
        bpm=120.0,
        time_sig_num=4,
        time_sig_den=4,
        written_markers=[
            {"label": "INTRO", "start_sec": 0.0},
            {"label": "VERSE", "start_sec": 20.0},
            {"label": "CHORUS", "start_sec": 52.0},
        ],
        a3_snapshot={"boundary_times_sec": [0.0, 19.8, 52.1], "labels": ["INTRO", "VERSE", "CHORUS"]},
        dsp_snapshot={"boundary_times_sec": [0.0, 15.0, 48.0], "labels": ["INTRO", "BRIDGE", "OUTRO"]},
        z_full=np.zeros((32, 128), dtype=np.float32),
        metrical_feats=np.zeros((32, 6), dtype=np.float32),
        beat_times_sec=np.arange(32, dtype=np.float32) * 0.5,
        is_downbeat=np.arange(32) % 4 == 0,
    )

    # First idle scan with no edits -> updated=0
    s1 = run_idle_feedback_scan(max_projects_per_tick=2)
    assert s1["updated"] == 0

    # User edits .rpp markers manually (closer to A3!) and mtime advances
    time.sleep(0.05)
    rpp.write_text(
        '<REAPER_PROJECT 0.1\n'
        '  MARKER 1 0.0 "INTRO" 0\n'
        '  MARKER 2 19.65 "VERSE" 0\n'
        '  MARKER 3 52.35 "CHORUS" 0\n'
        '>\n',
        encoding="utf-8",
    )
    os.utime(rpp, (time.time() + 5.0, time.time() + 5.0))

    s2 = run_idle_feedback_scan(max_projects_per_tick=2)
    assert s2["scanned"] == 1
    assert s2["updated"] == 1
    assert s2["recent_finetune_ready"] == 1

    t_ml_1, t_dsp_1 = get_trust_weights("multitrack")
    assert t_ml_1 > t_ml_0  # A3 matched user edits -> ML trust increased!

    # Simulate 15 days later with no further edits -> stabilized & skipped permanently
    future_ts = time.time() + 15.0 * 86400.0
    s3 = run_idle_feedback_scan(max_projects_per_tick=2, stability_days=14.0, now_ts=future_ts)
    assert s3["stabilized"] == 1

    st = get_feedback_status()
    assert st["stabilized"] == 1
    assert st["watching"] == 0


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 8000) -> str:
    import wave

    pcm = np.clip(samples * 32767.0, -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return str(path)


def test_multitrack_stem_filter_stage1_regex_and_guards(tmp_path) -> None:
    """Stage 1 drops Reference/FX return stems when n>=5, respects <5 and >=2-remaining guards, and stays stdlib-only."""
    import subprocess
    from engine.dsp.structure import _filter_multitrack_noise_stems

    sr = 8000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    mk = lambda nm, bus: {"wav_path": _write_test_wav(tmp_path / f"{nm}.wav", sig, sr), "name": nm, "bus": bus, "clip_spans": [], "regions": []}

    # Stage 1: n=9 -> drops 6 Ref/FX stems, keeps 3 musical stems
    items = [
        mk("Kick", "DRUMS"),
        mk("Bass", "BASS"),
        mk("Vocal Lead", "VOCAL"),
        mk("Song (Instrumental)", "OTHER"),
        mk("Full Mix", "OTHER"),
        mk("Ref", "OTHER"),
        mk("FX 02-ValhallaVintageVerb", "FX BUS"),
        mk("FX 01-MannyM Reverb Stereo", "FX BUS"),
        mk("Delay Send", "FX BUS"),
    ]
    kept, sess, warns = _filter_multitrack_noise_stems(items, canonical_sr=sr)
    assert [it["name"] for it in kept] == ["Kick", "Bass", "Vocal Lead"]
    assert sess["n_stems"] == 3
    assert any("Excluded 6 reference/FX return track(s)" in w for w in warns)

    # Guard 1: < 5 stems untouched even if names match Ref/Reverb
    small = [mk("Kick_s", "DRUMS"), mk("Bass_s", "BASS"), mk("Ref_s", "OTHER"), mk("Reverb_s", "FX BUS")]
    kept_s, _, warns_s = _filter_multitrack_noise_stems(small, canonical_sr=sr)
    assert len(kept_s) == 4
    assert warns_s == []

    # Guard 2: refuses to drop when < 2 stems would remain
    almost_all_fx = [
        mk("Lead_g", "VOCAL"),
        mk("Reverb_g1", "FX BUS"),
        mk("Delay_g2", "FX BUS"),
        mk("Echo_g3", "FX BUS"),
        mk("Ref_g4", "OTHER"),
    ]
    kept_g, _, warns_g = _filter_multitrack_noise_stems(almost_all_fx, canonical_sr=sr)
    assert len(kept_g) == 5
    assert warns_g == []

    # Stdlib-only verification: A0 path with filter ON must never import numpy
    items_arg = repr(items)
    code = (
        "import sys; sys.modules['numpy'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from engine.dsp.structure import StructureConfig, analyze_song_structure; "
        f"res = analyze_song_structure({items_arg}, 120.0, config=StructureConfig(ml_mode='off', enable_multitrack_stem_filter=True)); "
        "assert res is not None; "
        "assert any('Excluded 6' in w for w in res.warnings); "
        "print('STDLIB_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "STDLIB_OK" in proc.stdout


def test_multitrack_stem_filter_stage2_correlation(tmp_path) -> None:
    """Stage 2 drops an unnamed OTHER track whose 100ms envelope matches the linear mix (r > 0.88, act_frac > 0.85)."""
    from engine.dsp.structure import _filter_multitrack_noise_stems

    sr = 8000
    dur_s = 6
    t = np.arange(sr * dur_s, dtype=np.float32) / sr
    # Distinct dynamic envelopes per stem (active across >85% of song, rising/falling dramatically)
    env_a = 0.08 + 0.35 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.4 * t))
    env_b = 0.08 + 0.30 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.7 * t + 1.1))
    env_c = 0.08 + 0.25 * (0.5 + 0.5 * np.cos(2.0 * np.pi * 0.25 * t))
    env_d = 0.08 + 0.20 * (t / dur_s)
    env_e = 0.08 + 0.20 * (1.0 - t / dur_s)

    s_a = env_a * np.sin(2.0 * np.pi * 110.0 * t)
    s_b = env_b * np.sin(2.0 * np.pi * 220.0 * t)
    s_c = env_c * np.sin(2.0 * np.pi * 330.0 * t)
    s_d = env_d * np.sin(2.0 * np.pi * 440.0 * t)
    s_e = env_e * np.sin(2.0 * np.pi * 550.0 * t)
    # Unnamed print of the full mix in OTHER bus
    s_mix = 0.5 * (s_a + s_b + s_c + s_d + s_e)

    def _it(nm: str, bus: str, arr: np.ndarray) -> dict:
        return {"wav_path": _write_test_wav(tmp_path / f"{nm}.wav", arr, sr), "name": nm, "bus": bus, "clip_spans": [], "regions": []}

    items = [
        _it("Drums1", "DRUMS", s_a),
        _it("Bass1", "BASS", s_b),
        _it("Keys1", "KEYS", s_c),
        _it("Guitar1", "GUITAR", s_d),
        _it("Vox1", "VOCAL", s_e),
        _it("Bounce_01", "OTHER", s_mix),
    ]
    kept, sess, warns = _filter_multitrack_noise_stems(items, canonical_sr=sr)
    kept_names = [it["name"] for it in kept]
    assert "Bounce_01" not in kept_names
    assert len(kept) == 5
    assert sess["n_stems"] == 5
    assert any("Excluded 1 reference/FX return track(s)" in w for w in warns)
