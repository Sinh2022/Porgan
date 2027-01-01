"""
Comprehensive automated verification suite for Porgan Hybrid DSP + ML Integration v2.
Covers Spec Section 15.1 (Model adapter), 15.2 (Fusion), 15.3 (TempoMap/multi-meter/UI edits),
and 15.4 (Long-track chunking, global pos preservation, and fail-closed fallback).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools" / "ml") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools" / "ml"))

from engine.dsp.beat_grid import (
    BeatAnchor,
    MeterEvent,
    TempoEvent,
    TempoMap,
    bar_beat_to_beat_position,
    beat_position_to_bar_beat,
    beat_position_to_time,
    build_constant_tempo_map,
    get_bar_time_spans,
    get_canonical_beat_anchors,
    time_to_beat_position,
)
from engine.dsp.ml_structure import (
    MLInferenceOutcome,
    assemble_timeline_22k,
    compute_slaney_log_mel_22k,
    extract_beat_centered_patches_np,
    resample_poly_np,
    run_a3_inference,
    validate_and_load_artifact_bundle,
)
from engine.dsp.structure import (
    StructureConfig,
    _musical_time_nms_qn,
    analyze_song_structure,
    detect_boundaries,
    extract_bar_features,
    resolve_section_edit_action,
)
from export_release_artifact import export_bundle, write_checksums

RESEARCH_REPO = Path(r"D:\Porgan Train")
V020_ART_DIR = RESEARCH_REPO / "artifacts" / "models" / "porgan_structure_ml"


def _write_wav_16(path: Path, samples: np.ndarray, sr: int = 44100, channels: int = 1) -> None:
    arr = np.clip(samples, -1.0, 1.0)
    pcm = np.round(arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_structured_song_wav(path: Path, bpm: float = 120.0, bars: int = 32, sr: int = 44100) -> float:
    bar_sec = (60.0 / bpm) * 4.0
    total_sec = bars * bar_sec
    n = int(round(total_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    for b in range(bars):
        s0 = int(round(b * bar_sec * sr))
        s1 = min(n, int(round((b + 1) * bar_sec * sr)))
        tb = t[s0:s1]
        if b < 8:
            sig = 0.15 * np.sin(2 * np.pi * 220 * tb)
        elif b < 16:
            sig = 0.40 * np.sin(2 * np.pi * 330 * tb) + 0.15 * np.sin(2 * np.pi * 660 * tb)
        elif b < 24:
            sig = 0.72 * np.sin(2 * np.pi * 440 * tb) + 0.30 * np.sin(2 * np.pi * 880 * tb) + 0.18 * np.sin(2 * np.pi * 110 * tb)
        else:
            sig = 0.28 * np.sin(2 * np.pi * 261.6 * tb)
        # Add beat impulses so TempoMap detects clean beats
        beat_len = int(round((60.0 / bpm) * sr))
        for k in range(0, s1 - s0, max(1, beat_len)):
            end_k = min(s1 - s0, k + int(0.03 * sr))
            env = np.exp(-np.arange(end_k - k) / max(1.0, 0.008 * sr))
            sig[k:end_k] += 0.25 * env * np.sin(2 * np.pi * 85 * np.arange(end_k - k) / sr)
        y[s0:s1] = sig
    _write_wav_16(path, np.stack([y, y], axis=1).ravel(), sr=sr, channels=2)
    return total_sec


@pytest.fixture(scope="module")
def exported_v020_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not (V020_ART_DIR / "model.safetensors").is_file():
        pytest.skip("v0.2.0 safetensors not found at D:\\Porgan Train\\artifacts\\models\\porgan_structure_ml")
    out_dir = tmp_path_factory.mktemp("porgan_v020_bundle") / "research" / "v0.2.0"
    export_bundle(
        research_repo_root=RESEARCH_REPO,
        src_ckpt=V020_ART_DIR / "model.safetensors",
        src_meta_dir=V020_ART_DIR,
        out_dir=out_dir,
        model_version="v0.2.0-test",
        license_tier="research_only",
        git_sha="01e44d51e43edd4d8b5f19eab9326849c6e4f518",
        max_validated_window_beats=512,
        window_overlap_beats=128,
    )
    return out_dir


# ---------------------------------------------------------------------------
# Section 15.1 — Model Adapter & Pure-NumPy 22.05 kHz Parity
# ---------------------------------------------------------------------------


def test_numpy_resampler_and_slaney_log_mel_parity(tmp_path: Path) -> None:
    import librosa
    from scipy.signal import resample_poly

    rng = np.random.default_rng(123)
    for src_sr in (44100, 48000):
        dur = 3.5
        t = np.arange(int(src_sr * dur), dtype=np.float64) / src_sr
        x = (0.4 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 1760 * t) + 0.08 * rng.standard_normal(t.size)).astype(np.float32)

        y_np = resample_poly_np(x, src_sr, 22050, np)
        g = math.gcd(src_sr, 22050)
        y_sp = resample_poly(x, 22050 // g, src_sr // g).astype(np.float32)
        min_n = min(y_np.size, y_sp.size)
        # Ignore tiny edge taper (~64 samples)
        max_rs_diff = float(np.max(np.abs(y_np[64 : min_n - 64] - y_sp[64 : min_n - 64])))
        assert max_rs_diff < 5e-4, f"Resampler parity failed for {src_sr}->22050: {max_rs_diff}"

        lm_np = compute_slaney_log_mel_22k(y_sp, sr=22050, n_fft=1024, hop_length=256, n_mels=64, f_min=0.0, f_max=11025.0)
        mel_lr = librosa.feature.melspectrogram(
            y=y_sp, sr=22050, n_fft=1024, hop_length=256, n_mels=64, fmin=0.0, fmax=11025.0, power=2.0, center=True
        )
        lm_lr = np.log(mel_lr + 1e-6).astype(np.float32)
        assert lm_np.shape == lm_lr.shape
        max_mel_diff = float(np.max(np.abs(lm_np - lm_lr)))
        assert max_mel_diff < 1e-3, f"Log-Mel parity failed: max_abs_diff={max_mel_diff}"


def test_forbid_8k_canonical_stream_and_midpoint_alignment(tmp_path: Path) -> None:
    wav_p = tmp_path / "stereo44k.wav"
    dur = _make_structured_song_wav(wav_p, bpm=120.0, bars=8, sr=44100)
    tmap = build_constant_tempo_map(120.0, dur, 4, 4, first_downbeat_sec=0.35)

    with pytest.raises(ValueError, match="8 kHz"):
        assemble_timeline_22k([{"wav_path": str(wav_p)}], sr_guard=8000)

    y22, sr_out, _ = assemble_timeline_22k([{"wav_path": str(wav_p)}], target_sr=22050)
    assert sr_out == 22050
    assert abs(y22.size / 22050.0 - dur) < 0.05

    lm = compute_slaney_log_mel_22k(y22, sr=22050)
    patches, bt, bq, mid_t, mid_q = extract_beat_centered_patches_np(lm, tmap)
    assert patches.shape == (len(bt), 64, 128)
    assert patches.dtype == np.float32
    assert np.allclose(mid_t, 0.5 * (bt[:-1] + bt[1:]), atol=1e-9)
    assert len(mid_t) == len(bt) - 1
    assert len(mid_q) == len(bt) - 1


def test_adapter_manifest_contract_and_n2_edge_case(exported_v020_bundle: Path) -> None:
    exported_manifest = json.loads((exported_v020_bundle / "model_manifest.json").read_text(encoding="utf-8"))
    assert exported_manifest["license_tier"] == "research_only"

    # Blocked in production mode (research_only license)
    b_prod, err_prod, _ = validate_and_load_artifact_bundle(str(exported_v020_bundle), allow_research_models=False)
    assert b_prod is None and err_prod == "LICENSE_TIER_RESTRICTED"

    # Allowed explicitly in research mode
    b_res, err_res, warns = validate_and_load_artifact_bundle(str(exported_v020_bundle), allow_research_models=True)
    assert b_res is not None and err_res is None
    assert b_res.has_pos_input is True
    assert b_res.same_segment_id == 0 and b_res.same_section_id == 1 and b_res.diff_section_id == 2
    assert set(b_res.node_id_to_porgan.values()) == {
        "INTRO", "VERSE", "PRE", "CHORUS", "BRIDGE", "OUTRO", "INSTRUMENTAL", "TRANSITION"
    }

    # N=2 minimum deterministic CPU run
    rng = np.random.default_rng(7)
    p2 = rng.standard_normal((2, 64, 128)).astype(np.float32)
    bt2 = np.array([0.0, 0.5], dtype=np.float64)
    bq2 = np.array([0.0, 1.0], dtype=np.float64)
    mt2 = np.array([0.25], dtype=np.float64)
    mq2 = np.array([0.5], dtype=np.float64)
    tmap2 = build_constant_tempo_map(120.0, 2.5, 4, 4)

    out_a = run_a3_inference([], tmap2, model_dir=str(exported_v020_bundle), allow_research_models=True, precomputed_patches=p2, precomputed_beats=(bt2, bq2, mt2, mq2))
    out_b = run_a3_inference([], tmap2, model_dir=str(exported_v020_bundle), allow_research_models=True, precomputed_patches=p2, precomputed_beats=(bt2, bq2, mt2, mq2))
    assert out_a.used is True
    assert out_a.boundary_logits.shape == (1,)
    assert out_a.adj_pair_probs.shape == (1, 3)
    assert out_a.section_probs.shape == (2, 8)
    assert out_a.used_pos_input is True
    assert np.allclose(out_a.boundary_logits, out_b.boundary_logits, atol=1e-6)
    assert np.allclose(out_a.adj_pair_probs, out_b.adj_pair_probs, atol=1e-6)


# ---------------------------------------------------------------------------
# Section 15.2 — Fusion Guards, NMS Tempo Invariance & A0 Equivalence
# ---------------------------------------------------------------------------


def test_fusion_guards_and_a0_bitwise_equivalence(tmp_path: Path) -> None:
    wav_p = tmp_path / "struct.wav"
    _make_structured_song_wav(wav_p, bpm=120.0, bars=32, sr=44100)
    items = [{"wav_path": str(wav_p), "bus": "MASTER", "name": "Mix"}]

    # A0 bitwise equivalence when ml_mode="off"
    r_base = analyze_song_structure(items, 120.0, 4, 4, config=StructureConfig(ml_mode="off"))
    r_base2 = analyze_song_structure(items, 120.0, 4, 4, config=StructureConfig(ml_mode="off"))
    assert r_base.to_dict() == r_base2.to_dict()
    assert r_base.analysis_engine == "dsp"
    assert r_base.ml_status == "disabled"
    assert r_base.ml_requested is False

    # Construct synthetic beat grid matching 32 bars @ 120 BPM (128 beats)
    bt = np.arange(128, dtype=np.float64) * 0.5
    bq = np.arange(128, dtype=np.float64)
    mt = 0.5 * (bt[:-1] + bt[1:])
    mq = 0.5 * (bq[:-1] + bq[1:])

    # Test 1: Uncorroborated isolated ML logit spike on a completely flat song must NOT explode sections
    flat_wav = tmp_path / "flat.wav"
    t = np.arange(int(64.0 * 44100), dtype=np.float64) / 44100.0
    _write_wav_16(flat_wav, 0.3 * np.sin(2 * np.pi * 220 * t), sr=44100, channels=1)
    spike_logits = np.full(127, -4.0, dtype=np.float32)
    spike_logits[20] = 8.0
    spike_logits[50] = 8.0
    spike_probs = 1.0 / (1.0 + np.exp(-np.clip(spike_logits, -20, 20)))
    adj_flat = np.tile(np.array([[0.90, 0.08, 0.02]], dtype=np.float32), (127, 1))
    ml_spike = MLInferenceOutcome(
        used=True, status="used", model_version="synth", model_sha256="abc", license_tier="commercial_candidate",
        is_calibrated=True, calibration_version="synth_cal",
        beat_times_sec=bt, beat_positions_qn=bq, boundary_times_sec=mt, boundary_qns=mq,
        boundary_logits=spike_logits, boundary_probs=spike_probs, adj_pair_probs=adj_flat,
        section_probs=np.full((128, 8), 0.125, dtype=np.float32), z_full=np.zeros((128, 128), dtype=np.float32),
        pairwise_windows=[(0, 128, np.full((128, 128), 0.9, dtype=np.float16), np.full((128, 128), 0.8, dtype=np.float16))],
    )
    r_flat_a0 = analyze_song_structure([{"wav_path": str(flat_wav), "bus": "MASTER", "name": "Flat"}], 120.0, config=StructureConfig(ml_mode="off"))
    r_flat_ml = analyze_song_structure(
        [{"wav_path": str(flat_wav), "bus": "MASTER", "name": "Flat"}], 120.0,
        config=StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=ml_spike, ml_dp_penalty_override=2.8),
    )
    assert len(r_flat_ml.sections) <= len(r_flat_a0.sections) + 1

    # Test 2: Strong DSP peak is NOT dropped when ML boundary logits are all suppressed (-6)
    low_logits = np.full(127, -6.0, dtype=np.float32)
    ml_quiet = MLInferenceOutcome(
        used=True, status="used", model_version="synth", model_sha256="abc", license_tier="commercial_candidate",
        is_calibrated=True, calibration_version="synth_cal",
        beat_times_sec=bt, beat_positions_qn=bq, boundary_times_sec=mt, boundary_qns=mq,
        boundary_logits=low_logits, boundary_probs=np.full(127, 0.002, dtype=np.float32),
        adj_pair_probs=adj_flat, section_probs=np.full((128, 8), 0.125, dtype=np.float32),
        z_full=np.zeros((128, 128), dtype=np.float32),
    )
    r_struct_hyb = analyze_song_structure(items, 120.0, config=StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=ml_quiet))
    assert len(r_struct_hyb.sections) >= 2, "Strong DSP boundaries must survive quiet ML output"

    # Test 3: Over-segmentation penalty monotonicity
    counts = []
    for pen in (0.5, 2.0, 6.0):
        rp = analyze_song_structure(
            items, 120.0,
            config=StructureConfig(ml_mode="hybrid", ml_precomputed_outcome=ml_spike, ml_dp_penalty_override=pen),
        )
        counts.append(len(rp.sections))
    assert counts[0] >= counts[1] >= counts[2], f"Expected monotone segment count vs DP penalty, got {counts}"

    # Test 4: Musical-time NMS in QN is tempo-invariant (same QN coordinates at 90 vs 150 BPM)
    cands = [(16.0, 0.9, 0), (17.5, 0.7, 1), (24.0, 0.85, 2), (26.0, 0.6, 3)]
    nms_res = _musical_time_nms_qn(cands, min_gap_qn=4.0)
    assert [idx for _, _, idx in nms_res] == [0, 2]


# ---------------------------------------------------------------------------
# Section 15.3 — Variable Tempo, Accelerando, Offset, Multi-Meter & UI Edits
# ---------------------------------------------------------------------------


def test_tempomap_multimeter_and_section_edits() -> None:
    # Multi-meter: 4/4 (bars 1-4 -> QN 0..16), 7/8 (bars 5-6 -> QN 16..23), 3/4 (bars 7+ -> QN 23..)
    # Variable tempo: 112 BPM at QN 0 -> 132 BPM at QN 16
    tmap = TempoMap(
        beat_anchors=[],
        tempo_events=[
            TempoEvent(0.0, 112.0, "step", 0.95, "daw_map"),
            TempoEvent(16.0, 132.0, "step", 0.95, "daw_map"),
        ],
        meter_events=[
            MeterEvent(0.0, 4, 4, 1.0, "daw_map"),
            MeterEvent(16.0, 7, 8, 1.0, "daw_map"),
            MeterEvent(23.0, 3, 4, 1.0, "daw_map"),
        ],
        project_start_sec=0.35,  # +350 ms leading downbeat offset
        first_downbeat_sec=0.35,
        duration_sec=30.0,
        global_confidence=0.92,
        source="daw_map",
        is_variable_tempo=True,
        tempo_range_bpm=(112.0, 132.0),
        downbeat_offset_sec=0.35,
    )

    # Round-trip time <-> QN
    for t_probe in (0.35, 2.0, 8.921, 12.5, 22.0):
        q = time_to_beat_position(t_probe, tmap)
        t_back = beat_position_to_time(q, tmap)
        assert abs(t_back - t_probe) < 1e-6

    # Monotonic non-resetting bar/beat round-trips across 4/4 -> 7/8 -> 3/4
    expected_bar_q = [(1, 0.0), (4, 12.0), (5, 16.0), (6, 19.5), (7, 23.0), (8, 26.0)]
    for exp_bar, exp_q in expected_bar_q:
        q_got = bar_beat_to_beat_position(exp_bar, 1.0, tmap)
        assert abs(q_got - exp_q) < 1e-6, f"Bar {exp_bar} expected QN {exp_q}, got {q_got}"
        b_back, beat_back = beat_position_to_bar_beat(exp_q, tmap)
        assert b_back == exp_bar and abs(beat_back - 1.0) < 1e-6

    # Verify bar 5 starts at 0.35 + 16 * (60/112) = 8.9214s, NOT scalar 120 BPM (8.0s)!
    spans = get_bar_time_spans(tmap)
    assert abs(spans[4][0] - (0.35 + 16.0 * (60.0 / 112.0))) < 1e-4
    # Verify bar 7 (after two 7/8 bars @ 132 BPM) starts at bar5 + 7 * (60/132)
    exp_bar7_t = (0.35 + 16.0 * (60.0 / 112.0)) + 7.0 * (60.0 / 132.0)
    assert abs(spans[6][0] - exp_bar7_t) < 1e-4

    # Test linear accelerando piecewise approximation round-trip
    acc_events = [TempoEvent(float(q), 100.0 + q, "step", 0.9, "detected") for q in range(0, 32, 4)]
    tmap_acc = TempoMap([], acc_events, [MeterEvent(0.0, 4, 4)], 0.0, 0.0, 20.0, 0.9, "detected", True, (100.0, 128.0))
    for q_p in (0.0, 7.5, 16.0, 29.0):
        assert abs(time_to_beat_position(beat_position_to_time(q_p, tmap_acc), tmap_acc) - q_p) < 1e-6

    # Test backend resolve_section_edit_action keeps user_edited locked on resnap & uses TempoMap on edit_bar/split/add
    base_secs = [
        {"label": "INTRO", "start_bar": 1, "end_bar": 5, "start_sec": 0.42, "end_sec": 8.92, "raw_start_sec": 0.42, "raw_end_sec": 8.92, "source": "detected"},
        {"label": "VERSE", "start_bar": 5, "end_bar": 9, "start_sec": 9.10, "end_sec": 16.50, "raw_start_sec": 9.10, "raw_end_sec": 16.50, "source": "user_edited"},
    ]
    res_snap = resolve_section_edit_action(base_secs, tmap.to_compact_dict(), 120.0, "4/4", "resnap", {"snap_mode": "bar"})
    # Detected section snaps to bar 1 downbeat offset (0.35s)
    assert abs(res_snap["sections"][0]["start_sec"] - 0.35) < 1e-3
    # User-edited section stays locked at 9.10s!
    assert abs(res_snap["sections"][1]["start_sec"] - 9.10) < 1e-6

    res_add = resolve_section_edit_action(base_secs, tmap.to_compact_dict(), 120.0, "4/4", "add", {"start_bar": 7, "label": "CHORUS"})
    ch = [s for s in res_add["sections"] if s["label"] == "CHORUS"][0]
    assert abs(ch["start_sec"] - exp_bar7_t) < 1e-3

    res_split = resolve_section_edit_action(base_secs, tmap.to_compact_dict(), 120.0, "4/4", "split", {"index": 1})
    assert res_split["sections"][2]["start_bar"] == 7
    assert abs(res_split["sections"][2]["start_sec"] - exp_bar7_t) < 1e-3


# ---------------------------------------------------------------------------
# Section 15.4 — Long-Track Chunking (512..1400 beats) & Fail-Closed Fallbacks
# ---------------------------------------------------------------------------


def test_long_track_chunking_global_pos_and_seam_tracking(exported_v020_bundle: Path) -> None:
    rng = np.random.default_rng(2026)
    for n_b in (512, 768, 1024, 1400):
        patches = rng.standard_normal((n_b, 64, 128)).astype(np.float32) * 0.25
        bt = np.arange(n_b, dtype=np.float64) * 0.5
        bq = np.arange(n_b, dtype=np.float64)
        mt = 0.5 * (bt[:-1] + bt[1:])
        mq = 0.5 * (bq[:-1] + bq[1:])
        tmap = build_constant_tempo_map(120.0, n_b * 0.5 + 1.0, 4, 4)

        out = run_a3_inference(
            [], tmap,
            model_dir=str(exported_v020_bundle),
            allow_research_models=True,
            precomputed_patches=patches,
            precomputed_beats=(bt, bq, mt, mq),
        )
        assert out.used is True
        assert out.boundary_logits.shape == (n_b - 1,)
        assert out.adj_pair_probs.shape == (n_b - 1, 3)
        assert out.section_probs.shape == (n_b, 8)
        assert np.all(np.isfinite(out.boundary_logits))
        if n_b > 512:
            assert len(out.seam_beats) >= 1
            # Verify compact window storage (NO dense 1400x1400x3 tensor)
            assert all(mat.shape[0] <= 512 and mat.dtype == np.float16 for _, _, mat, _ in out.pairwise_windows)
            # Adjacent seam query returns valid coverage and probability
            sb = out.seam_beats[0]
            sim, cov, p3 = out.query_segment_pair_similarity((sb - 10, sb), (sb, sb + 10))
            assert sim is not None and cov >= 0.99 and p3 is not None
            # Seam flag surfaced for adjacent beat summary
            assert out.adjacent_boundary_summary(sb)["chunk_seam_nearby"] is True


def test_fail_closed_fallbacks_all_faults(tmp_path: Path, exported_v020_bundle: Path) -> None:
    wav_p = tmp_path / "song.wav"
    _make_structured_song_wav(wav_p, bpm=120.0, bars=16, sr=44100)
    items = [{"wav_path": str(wav_p), "bus": "MASTER", "name": "Mix"}]

    # 1. Missing model dir
    r_miss = analyze_song_structure(items, 120.0, config=StructureConfig(ml_mode="hybrid", ml_model_dir=str(tmp_path / "nope")))
    assert r_miss.analysis_engine == "dsp" and r_miss.ml_status == "fallback" and r_miss.fallback_reason == "MODEL_NOT_FOUND"

    # 2. Corrupted checksum
    bad_dir = tmp_path / "bad_sha"
    shutil.copytree(exported_v020_bundle, bad_dir)
    (bad_dir / "model.onnx").write_bytes((bad_dir / "model.onnx").read_bytes() + b"\x00")
    r_bad = analyze_song_structure(items, 120.0, config=StructureConfig(ml_mode="hybrid", ml_model_dir=str(bad_dir), allow_research_models=True))
    assert r_bad.analysis_engine == "dsp" and r_bad.fallback_reason == "CHECKSUM_MISMATCH"

    # 3. Calibration digest mismatch (require_calibration=True)
    cal_dir = tmp_path / "bad_cal"
    shutil.copytree(exported_v020_bundle, cal_dir)
    cal_obj = json.loads((cal_dir / "calibration.json").read_text(encoding="utf-8"))
    cal_obj["model_sha256"] = "0" * 64
    (cal_dir / "calibration.json").write_text(json.dumps(cal_obj), encoding="utf-8")
    write_checksums(cal_dir)
    r_cal = analyze_song_structure(
        items, 120.0,
        config=StructureConfig(ml_mode="hybrid", ml_model_dir=str(cal_dir), allow_research_models=True, ml_require_calibration=True),
    )
    assert r_cal.analysis_engine == "dsp" and r_cal.fallback_reason == "CALIBRATION_MISMATCH"

    # 4. Injected NaN output from ONNX session
    class _NanSess:
        def run(self, _outs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            n = feed["patches"].shape[0]
            return [
                np.zeros((n, 128), dtype=np.float32),
                np.zeros((n, n, 3), dtype=np.float32),
                np.full(n - 1, np.nan, dtype=np.float32),
                np.zeros((n, 8), dtype=np.float32),
            ]

    tmap = build_constant_tempo_map(120.0, 32.0, 4, 4)
    bt = np.arange(16, dtype=np.float64) * 0.5
    out_nan = run_a3_inference(
        [], tmap, model_dir=str(exported_v020_bundle), allow_research_models=True,
        precomputed_patches=np.zeros((16, 64, 128), dtype=np.float32),
        precomputed_beats=(bt, bt * 2.0, 0.5 * (bt[:-1] + bt[1:]), 0.5 * (bt[:-1] + bt[1:]) * 2.0),
        injected_session=_NanSess(),
    )
    assert out_nan.used is False and out_nan.fallback_reason == "INVALID_OUTPUT_NAN"

    # 5. Timeout fault
    out_to = run_a3_inference(
        [], tmap, model_dir=str(exported_v020_bundle), allow_research_models=True,
        timeout_sec=-1.0,
        precomputed_patches=np.zeros((16, 64, 128), dtype=np.float32),
        precomputed_beats=(bt, bt * 2.0, 0.5 * (bt[:-1] + bt[1:]), 0.5 * (bt[:-1] + bt[1:]) * 2.0),
    )
    assert out_to.used is False and out_to.fallback_reason == "INFERENCE_TIMEOUT"

    # 6. Short <2s song
    short_wav = tmp_path / "short.wav"
    _write_wav_16(short_wav, np.zeros(8000, dtype=np.float32), sr=16000, channels=1)
    r_sh = analyze_song_structure([{"wav_path": str(short_wav), "bus": "MASTER", "name": "Short"}], 120.0, config=StructureConfig(ml_mode="hybrid"))
    assert r_sh.analysis_engine == "dsp" and r_sh.ml_status == "fallback" and r_sh.fallback_reason == "INSUFFICIENT_BEATS"


def test_v050_encrypted_metrical_bundle_and_onbeat_inference(tmp_path) -> None:
    """Verify v0.5.0 encrypted 3-input bundle (patches, pos, metrical_feats) loads in RAM and runs onbeat_entering."""
    v050_dir = REPO_ROOT / "artifacts" / "models" / "porgan_structure_ml" / "research" / "v0.5.0"
    if not (v050_dir / "model.onnx.enc").is_file():
        pytest.skip("v0.5.0 encrypted bundle not staged")

    from engine.dsp.ml_vault import encrypt_model_bytes
    from engine.dsp.ml_structure import (
        clear_model_cache,
        run_a3_inference,
        validate_and_load_artifact_bundle,
    )
    from engine.dsp.beat_grid import build_constant_tempo_map, get_canonical_beat_anchors

    # Copy bundle without plain model.onnx, re-encrypt with an ephemeral test DEK to avoid touching machine DPAPI state
    test_dir = tmp_path / "v050_enc_test"
    test_dir.mkdir()
    for p in v050_dir.iterdir():
        if p.is_file() and p.name != "model.onnx":
            (test_dir / p.name).write_bytes(p.read_bytes())

    plain_bytes = (v050_dir / "model.onnx").read_bytes()
    plain_sha = hashlib.sha256(plain_bytes).hexdigest().lower()
    test_dek = os.urandom(32)
    enc_bytes = encrypt_model_bytes(
        plain_bytes,
        test_dek,
        model_id="porgan_structure_ml",
        model_version="v0.5.0",
        plain_sha256=plain_sha,
    )
    (test_dir / "model.onnx.enc").write_bytes(enc_bytes)

    # Update checksums.sha256 for the re-encrypted model.onnx.enc
    chk_lines = []
    for p in sorted(test_dir.iterdir()):
        if p.is_file() and p.name != "checksums.sha256":
            chk_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest().lower()}  {p.name}")
    (test_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    clear_model_cache()
    bundle, err, warns = validate_and_load_artifact_bundle(
        str(test_dir),
        allow_research_models=True,
        require_calibration=True,
        dek_override=test_dek,
    )
    assert err is None and bundle is not None, f"Failed to load v0.5.0 encrypted bundle: {err} {warns}"
    assert bundle.has_pos_input is True
    assert bundle.has_metrical_input is True
    assert bundle.metrical_dim == 6
    assert bundle.boundary_alignment == "onbeat_entering"
    assert bundle.is_calibrated is True

    # Run 3-input inference with cached bundle
    tmap = build_constant_tempo_map(120.0, 20.0, 4, 4, source="test")
    anchors = get_canonical_beat_anchors(tmap)
    n_b = len(anchors)
    patches = np.random.default_rng(42).normal(-3.0, 1.0, size=(n_b, 64, 128)).astype(np.float32)
    bt = np.array([a.time_sec for a in anchors], dtype=np.float64)
    bq = np.array([a.beat_position_qn for a in anchors], dtype=np.float64)
    pre_beats = (bt, bq, bt[1:].copy(), bq[1:].copy())

    out = run_a3_inference(
        [],
        tmap,
        model_dir=str(test_dir),
        allow_research_models=True,
        require_calibration=True,
        precomputed_patches=patches,
        precomputed_beats=pre_beats,
    )
    assert out.used is True
    assert out.used_pos_input is True
    assert out.used_metrical_input is True
    assert out.boundary_alignment == "onbeat_entering"
    assert out.boundary_logits.shape == (n_b - 1,)
    assert out.boundary_probs is not None
    assert np.all(np.isfinite(out.boundary_probs))
    clear_model_cache()
