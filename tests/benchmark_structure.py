"""
Deterministic Song Structure Detection Benchmark Harness for Porgan.

Evaluates:
- Boundary Detection: Precision, Recall, F1 at +/-0.5s and +/-3.0s, Median Error (sec & bars),
  Missed-Boundary Rate, Over-Segmentation Rate.
- Section Grouping: Pairwise Frame Clustering (PFC) F1 on a 0.5s grid.
- Semantic Labeling: Per-class Precision/Recall/F1, Macro-F1, Confusion Matrix,
  Abstention rate (UNKNOWN/INSTRUMENTAL), and Confident-Label Accuracy.
- Segmented breakdowns: Stereo Mix vs Multitrack Stems, Timeline vs Source-Only,
  4/4 vs Non-4/4, Vocal vs Instrumental.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import random
import sys
import tempfile
import time
import wave
from collections import defaultdict
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine.dsp.structure import StructureConfig, analyze_song_structure, detect_song_structure  # noqa: E402


def _bar_sec(bpm: float, num: int = 4, den: int = 4) -> float:
    return (60.0 / float(bpm)) * max(1, int(num)) * (4.0 / max(1, int(den)))


def _write_wav(
    path: str,
    sr: int,
    bar_sec: float,
    bar_specs: list[dict[str, Any]],
    *,
    channels: int = 2,
    pan_mode: str = "center",  # "center" | "left_only" | "right_only" | "out_of_phase"
    seed: int = 42,
) -> None:
    """
    Generate deterministic 16-bit PCM WAV with per-bar specs:
    {"amp": float, "freq": float, "impulsive": bool, "fade_dir": 0|-1|1, "noise": float}
    """
    rng = random.Random(seed)
    bar_frames = max(1, int(round(bar_sec * sr)))
    out = array.array("h")

    for b_idx, spec in enumerate(bar_specs):
        amp = float(spec.get("amp", 0.0))
        freq = float(spec.get("freq", 220.0))
        impulsive = bool(spec.get("impulsive", False))
        fade_dir = int(spec.get("fade_dir", 0))
        noise_amp = float(spec.get("noise", 0.0))
        harmonic2 = float(spec.get("h2", 0.35))

        step = max(1, bar_frames // 16) if impulsive else 1
        for i in range(bar_frames):
            t = (b_idx * bar_frames + i) / float(sr)
            if amp <= 1e-7 and noise_amp <= 1e-7:
                s = 0.0
            else:
                if fade_dir > 0:
                    f_env = (i + 1) / float(bar_frames)
                elif fade_dir < 0:
                    f_env = max(0.02, 1.0 - (i / float(bar_frames)))
                else:
                    f_env = 1.0

                if impulsive:
                    pos = i % step
                    hit_env = math.exp(-pos / max(1.0, sr * 0.010))
                    tone = math.sin(2.0 * math.pi * freq * t) + 0.5 * math.sin(2.0 * math.pi * freq * 2.1 * t)
                    s = amp * f_env * hit_env * tone
                else:
                    tone = (
                        math.sin(2.0 * math.pi * freq * t)
                        + harmonic2 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
                        + 0.2 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
                    ) / (1.2 + harmonic2)
                    s = amp * f_env * tone
                if noise_amp > 0.0:
                    s += noise_amp * (rng.random() * 2.0 - 1.0)

            s = max(-0.98, min(0.98, s))
            if channels == 1:
                out.append(int(round(s * 32767.0)))
            else:
                if pan_mode == "left_only":
                    l_val, r_val = s, 0.0
                elif pan_mode == "right_only":
                    l_val, r_val = 0.0, s
                elif pan_mode == "out_of_phase":
                    l_val, r_val = s, -s
                else:
                    l_val, r_val = s, s
                out.append(int(round(l_val * 32767.0)))
                out.append(int(round(r_val * 32767.0)))
                for _ in range(2, channels):
                    out.append(int(round(s * 0.5 * 32767.0)))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out.tobytes())


def _mix_bar_specs(stem_specs_list: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Build an approximate stereo-mix spec list from stem specs for stereo vs multitrack comparison."""
    n_bars = len(stem_specs_list[0])
    mixed: list[dict[str, Any]] = []
    for b in range(n_bars):
        tot_sq = 0.0
        w_freq = 0.0
        w_sum = 0.0
        imp = False
        fade_dir = 0
        for st in stem_specs_list:
            sp = st[b]
            a = float(sp.get("amp", 0.0))
            if a > 0.0:
                tot_sq += a * a
                w_freq += a * float(sp.get("freq", 220.0))
                w_sum += a
                if sp.get("impulsive"):
                    imp = True
                if sp.get("fade_dir", 0) != 0:
                    fade_dir = int(sp.get("fade_dir", 0))
        mixed.append(
            {
                "amp": min(0.92, math.sqrt(tot_sq) * 0.65),
                "freq": (w_freq / w_sum) if w_sum > 0 else 220.0,
                "impulsive": imp and w_sum < 1.0,
                "fade_dir": fade_dir,
            }
        )
    return mixed


def build_fixtures(tmp_dir: str) -> list[dict[str, Any]]:
    """Create 14 deterministic benchmark fixtures covering P0, P1, and musical edge cases."""
    fixtures: list[dict[str, Any]] = []

    # 1. Pop/Rock 4/4 Multitrack (64 bars @ 120 BPM, bar=2.0s)
    # Intro(4) Verse(8) Pre(4) Chorus(8) Verse(8) Bridge(8) FinalChorus(16) Outro(8) -> 64 bars
    bpm = 120.0
    bsec = _bar_sec(bpm, 4, 4)
    sr = 8000
    f1_dir = os.path.join(tmp_dir, "01_pop_rock_mt")
    os.makedirs(f1_dir)
    gt1 = [
        ("INTRO", 1, 5, "A"),
        ("VERSE", 5, 13, "B"),
        ("PRE", 13, 17, "C"),
        ("CHORUS", 17, 25, "D"),
        ("VERSE", 25, 33, "B"),
        ("BRIDGE", 33, 41, "E"),
        ("FINAL CHORUS", 41, 57, "D"),
        ("OUTRO", 57, 65, "F"),
    ]
    piano1 = (
        [{"amp": 0.16, "freq": 261.6}] * 4
        + [{"amp": 0.24, "freq": 220.0}] * 8
        + [{"amp": 0.36, "freq": 293.6}] * 4
        + [{"amp": 0.55, "freq": 392.0}] * 8
        + [{"amp": 0.24, "freq": 220.0}] * 8
        + [{"amp": 0.18, "freq": 174.6}] * 8
        + [{"amp": 0.58, "freq": 392.0}] * 16
        + [{"amp": 0.14, "freq": 261.6, "fade_dir": -1}] * 8
    )
    drums1 = (
        [{"amp": 0.0, "freq": 60.0}] * 4
        + [{"amp": 0.30, "freq": 75.0, "impulsive": True}] * 8
        + [{"amp": 0.42, "freq": 95.0, "impulsive": True}] * 4
        + [{"amp": 0.78, "freq": 110.0, "impulsive": True}] * 8
        + [{"amp": 0.30, "freq": 75.0, "impulsive": True}] * 8
        + [{"amp": 0.0, "freq": 60.0}] * 8
        + [{"amp": 0.82, "freq": 110.0, "impulsive": True}] * 16
        + [{"amp": 0.0, "freq": 60.0}] * 8
    )
    bass1 = (
        [{"amp": 0.0, "freq": 82.4}] * 4
        + [{"amp": 0.26, "freq": 82.4}] * 8
        + [{"amp": 0.38, "freq": 98.0}] * 4
        + [{"amp": 0.65, "freq": 110.0}] * 8
        + [{"amp": 0.26, "freq": 82.4}] * 8
        + [{"amp": 0.15, "freq": 65.4}] * 8
        + [{"amp": 0.68, "freq": 110.0}] * 16
        + [{"amp": 0.0, "freq": 82.4}] * 8
    )
    vocal1 = (
        [{"amp": 0.0, "freq": 440.0}] * 4
        + [{"amp": 0.28, "freq": 440.0}] * 8
        + [{"amp": 0.42, "freq": 493.9}] * 4
        + [{"amp": 0.72, "freq": 659.3}] * 8
        + [{"amp": 0.28, "freq": 440.0}] * 8
        + [{"amp": 0.22, "freq": 349.2}] * 8
        + [{"amp": 0.75, "freq": 659.3}] * 16
        + [{"amp": 0.0, "freq": 440.0}] * 8
    )
    for nm, bs, sp in [
        ("Piano", "KEY BUS", piano1),
        ("Drum Kit", "DRUM BUS", drums1),
        ("Bass", "BASS BUS", bass1),
        ("Lead Vocal", "VOCAL BUS", vocal1),
    ]:
        _write_wav(os.path.join(f1_dir, f"{nm}.wav"), sr, bsec, sp)
    fixtures.append({
        "id": "01_pop_rock_mt",
        "genre": "Pop/Rock",
        "is_multitrack": True,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f1_dir, f"{nm}.wav"), "bus": bs, "name": nm}
            for nm, bs in [("Piano", "KEY BUS"), ("Drum Kit", "DRUM BUS"), ("Bass", "BASS BUS"), ("Lead Vocal", "VOCAL BUS")]
        ],
        "gt": gt1,
    })

    # 2. Pop 4/4 Stereo Single Mix (same song collapsed to 1 stereo file)
    f2_dir = os.path.join(tmp_dir, "02_pop_stereo_mix")
    os.makedirs(f2_dir)
    mix_sp = _mix_bar_specs([piano1, drums1, bass1, vocal1])
    mix_p = os.path.join(f2_dir, "FullMix.wav")
    _write_wav(mix_p, 16000, bsec, mix_sp, channels=2)
    fixtures.append({
        "id": "02_pop_stereo_mix",
        "genre": "Pop/Rock",
        "is_multitrack": False,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [{"wav_path": mix_p, "bus": "FX BUS", "name": "FullMix"}],
        "gt": gt1,
    })

    # 3. Right-Channel-Only Stereo (exposes P0 channel-0 bug)
    f3_dir = os.path.join(tmp_dir, "03_right_channel_only")
    os.makedirs(f3_dir)
    _write_wav(os.path.join(f3_dir, "Piano.wav"), sr, bsec, piano1, pan_mode="center")
    _write_wav(os.path.join(f3_dir, "Lead Guitar R.wav"), sr, bsec, vocal1, pan_mode="right_only")
    _write_wav(os.path.join(f3_dir, "Drum Kit.wav"), sr, bsec, drums1, pan_mode="right_only")
    fixtures.append({
        "id": "03_right_channel_only",
        "genre": "Pop/Rock",
        "is_multitrack": True,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f3_dir, "Piano.wav"), "bus": "KEY BUS", "name": "Piano"},
            {"wav_path": os.path.join(f3_dir, "Lead Guitar R.wav"), "bus": "GUITAR BUS", "name": "Lead Guitar R"},
            {"wav_path": os.path.join(f3_dir, "Drum Kit.wav"), "bus": "DRUM BUS", "name": "Drum Kit"},
        ],
        "gt": gt1,
    })

    # 4. Out-of-Phase Stereo (L = +s, R = -s)
    f4_dir = os.path.join(tmp_dir, "04_out_of_phase_stereo")
    os.makedirs(f4_dir)
    oop_p = os.path.join(f4_dir, "WideMix.wav")
    _write_wav(oop_p, 16000, bsec, mix_sp, channels=2, pan_mode="out_of_phase")
    fixtures.append({
        "id": "04_out_of_phase_stereo",
        "genre": "Pop/Rock",
        "is_multitrack": False,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [{"wav_path": oop_p, "bus": "FX BUS", "name": "WideMix"}],
        "gt": gt1,
    })

    # 5. Mixed Sample-Rate Multitrack (44.1 kHz + 48 kHz)
    f5_dir = os.path.join(tmp_dir, "05_mixed_sample_rate")
    os.makedirs(f5_dir)
    _write_wav(os.path.join(f5_dir, "Drums44.wav"), 44100, bsec, drums1)
    _write_wav(os.path.join(f5_dir, "Bass44.wav"), 44100, bsec, bass1)
    _write_wav(os.path.join(f5_dir, "Piano48.wav"), 48000, bsec, piano1)
    _write_wav(os.path.join(f5_dir, "Vocal48.wav"), 48000, bsec, vocal1)
    fixtures.append({
        "id": "05_mixed_sample_rate",
        "genre": "Pop/Rock",
        "is_multitrack": True,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f5_dir, "Drums44.wav"), "bus": "DRUM BUS", "name": "Drums44"},
            {"wav_path": os.path.join(f5_dir, "Bass44.wav"), "bus": "BASS BUS", "name": "Bass44"},
            {"wav_path": os.path.join(f5_dir, "Piano48.wav"), "bus": "KEY BUS", "name": "Piano48"},
            {"wav_path": os.path.join(f5_dir, "Vocal48.wav"), "bus": "VOCAL BUS", "name": "Vocal48"},
        ],
        "gt": gt1,
    })

    # 6. Quiet Chorus (Chorus slightly softer in RMS than Verse, but repeating & brighter/vocal-present)
    f6_dir = os.path.join(tmp_dir, "06_quiet_chorus")
    os.makedirs(f6_dir)
    gt6 = [
        ("VERSE", 1, 9, "A"),
        ("CHORUS", 9, 17, "B"),
        ("VERSE", 17, 25, "A"),
        ("FINAL CHORUS", 25, 33, "B"),
    ]
    _write_wav(
        os.path.join(f6_dir, "Gtr.wav"), sr, bsec,
        [{"amp": 0.48, "freq": 196.0}] * 8
        + [{"amp": 0.34, "freq": 523.3}] * 8
        + [{"amp": 0.48, "freq": 196.0}] * 8
        + [{"amp": 0.36, "freq": 523.3}] * 8,
    )
    _write_wav(
        os.path.join(f6_dir, "Vocal.wav"), sr, bsec,
        [{"amp": 0.25, "freq": 330.0}] * 8
        + [{"amp": 0.42, "freq": 659.3}] * 8
        + [{"amp": 0.25, "freq": 330.0}] * 8
        + [{"amp": 0.44, "freq": 659.3}] * 8,
    )
    fixtures.append({
        "id": "06_quiet_chorus",
        "genre": "Acoustic",
        "is_multitrack": True,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f6_dir, "Gtr.wav"), "bus": "GUITAR BUS", "name": "Gtr"},
            {"wav_path": os.path.join(f6_dir, "Vocal.wav"), "bus": "VOCAL BUS", "name": "Vocal"},
        ],
        "gt": gt6,
    })

    # 7. Short 2-Bar Intro + Full-Band Non-Fading Outro
    f7_dir = os.path.join(tmp_dir, "07_short_intro_full_outro")
    os.makedirs(f7_dir)
    gt7 = [
        ("INTRO", 1, 3, "A"),
        ("VERSE", 3, 11, "B"),
        ("CHORUS", 11, 19, "C"),
        ("VERSE", 19, 27, "B"),
        ("FINAL CHORUS", 27, 35, "C"),
        ("OUTRO", 35, 39, "D"),
    ]
    _write_wav(
        os.path.join(f7_dir, "Keys.wav"), sr, bsec,
        [{"amp": 0.14, "freq": 261.6}] * 2
        + [{"amp": 0.28, "freq": 220.0}] * 8
        + [{"amp": 0.62, "freq": 440.0}] * 8
        + [{"amp": 0.28, "freq": 220.0}] * 8
        + [{"amp": 0.64, "freq": 440.0}] * 8
        + [{"amp": 0.35, "freq": 196.0}] * 4,
    )
    _write_wav(
        os.path.join(f7_dir, "Drums.wav"), sr, bsec,
        [{"amp": 0.0, "freq": 60.0}] * 2
        + [{"amp": 0.35, "freq": 80.0, "impulsive": True}] * 8
        + [{"amp": 0.80, "freq": 110.0, "impulsive": True}] * 8
        + [{"amp": 0.35, "freq": 80.0, "impulsive": True}] * 8
        + [{"amp": 0.82, "freq": 110.0, "impulsive": True}] * 8
        + [{"amp": 0.40, "freq": 70.0, "impulsive": True}] * 4,
    )
    fixtures.append({
        "id": "07_short_intro_full_outro",
        "genre": "Rock",
        "is_multitrack": True,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f7_dir, "Keys.wav"), "bus": "KEY BUS", "name": "Keys"},
            {"wav_path": os.path.join(f7_dir, "Drums.wav"), "bus": "DRUM BUS", "name": "Drums"},
        ],
        "gt": gt7,
    })

    # 8. Quiet Ambient Intro & Long Fade-Out Outro (-56 dBFS)
    f8_dir = os.path.join(tmp_dir, "08_quiet_ambient_tails")
    os.makedirs(f8_dir)
    gt8 = [
        ("INTRO", 1, 9, "A"),
        ("VERSE", 9, 17, "B"),
        ("CHORUS", 17, 25, "C"),
        ("OUTRO", 25, 33, "D"),
    ]
    _write_wav(
        os.path.join(f8_dir, "Pad.wav"), sr, bsec,
        [{"amp": 0.0020, "freq": 220.0}] * 8     # ~ -54 dBFS
        + [{"amp": 0.25, "freq": 261.6}] * 8
        + [{"amp": 0.60, "freq": 392.0}] * 8
        + [{"amp": 0.0022, "freq": 220.0}] * 8,  # ~ -53 dBFS
    )
    fixtures.append({
        "id": "08_quiet_ambient_tails",
        "genre": "Ambient",
        "is_multitrack": False,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [{"wav_path": os.path.join(f8_dir, "Pad.wav"), "bus": "SYNTH BUS", "name": "Pad"}],
        "gt": gt8,
    })

    # 9. EDM Build / Drop / Breakdown (no drums)
    f9_dir = os.path.join(tmp_dir, "09_edm_drop_breakdown")
    os.makedirs(f9_dir)
    gt9 = [
        ("INTRO", 1, 9, "A"),
        ("PRE", 9, 13, "B"),
        ("CHORUS", 13, 21, "C"),
        ("BRIDGE", 21, 29, "D"),
        ("FINAL CHORUS", 29, 37, "C"),
    ]
    _write_wav(
        os.path.join(f9_dir, "Synth.wav"), sr, bsec,
        [{"amp": 0.16, "freq": 220.0}] * 8
        + [{"amp": 0.42, "freq": 440.0, "fade_dir": 1}] * 4
        + [{"amp": 0.78, "freq": 587.3}] * 8
        + [{"amp": 0.20, "freq": 261.6}] * 8
        + [{"amp": 0.80, "freq": 587.3}] * 8,
    )
    _write_wav(
        os.path.join(f9_dir, "Drums.wav"), sr, bsec,
        [{"amp": 0.20, "freq": 80.0, "impulsive": True}] * 8
        + [{"amp": 0.45, "freq": 110.0, "impulsive": True, "fade_dir": 1}] * 4
        + [{"amp": 0.85, "freq": 120.0, "impulsive": True}] * 8
        + [{"amp": 0.0, "freq": 60.0}] * 8
        + [{"amp": 0.88, "freq": 120.0, "impulsive": True}] * 8,
    )
    fixtures.append({
        "id": "09_edm_drop_breakdown",
        "genre": "EDM",
        "is_multitrack": True,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": 128.0, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f9_dir, "Synth.wav"), "bus": "SYNTH BUS", "name": "Synth"},
            {"wav_path": os.path.join(f9_dir, "Drums.wav"), "bus": "DRUM BUS", "name": "Drums"},
        ],
        "gt": gt9,
    })

    # 10. Instrumental Solo / Interlude inside Vocal Song
    f10_dir = os.path.join(tmp_dir, "10_instrumental_section")
    os.makedirs(f10_dir)
    gt10 = [
        ("VERSE", 1, 9, "A"),
        ("CHORUS", 9, 17, "B"),
        ("INSTRUMENTAL", 17, 25, "C"),
        ("FINAL CHORUS", 25, 33, "B"),
    ]
    _write_wav(
        os.path.join(f10_dir, "Band.wav"), sr, bsec,
        [{"amp": 0.26, "freq": 220.0}] * 8
        + [{"amp": 0.65, "freq": 392.0}] * 8
        + [{"amp": 0.55, "freq": 523.3}] * 8
        + [{"amp": 0.68, "freq": 392.0}] * 8,
    )
    _write_wav(
        os.path.join(f10_dir, "LeadVocal.wav"), sr, bsec,
        [{"amp": 0.30, "freq": 440.0}] * 8
        + [{"amp": 0.72, "freq": 659.3}] * 8
        + [{"amp": 0.0, "freq": 440.0}] * 8
        + [{"amp": 0.74, "freq": 659.3}] * 8,
    )
    fixtures.append({
        "id": "10_instrumental_section",
        "genre": "Pop/Rock",
        "is_multitrack": True,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [
            {"wav_path": os.path.join(f10_dir, "Band.wav"), "bus": "GUITAR BUS", "name": "Band"},
            {"wav_path": os.path.join(f10_dir, "LeadVocal.wav"), "bus": "VOCAL BUS", "name": "LeadVocal"},
        ],
        "gt": gt10,
    })

    # 11. Multi-Clip Rearranged Timeline (2 clips on same track with offsets)
    f11_dir = os.path.join(tmp_dir, "11_multiclip_timeline")
    os.makedirs(f11_dir)
    # Source WAV has: bars 0..8 = soft (amp 0.22, f=220), bars 8..16 = loud chorus (amp 0.72, f=659)
    src11 = os.path.join(f11_dir, "Source.wav")
    _write_wav(src11, sr, bsec, [{"amp": 0.22, "freq": 220.0}] * 8 + [{"amp": 0.72, "freq": 659.3}] * 8)
    # Timeline: Bar 1..9 (0..16s) plays src[0..16s], Bar 9..17 (16..32s) plays src[16..32s],
    #           Bar 17..25 (32..48s) plays src[0..16s], Bar 25..33 (48..64s) plays src[16..32s]
    gt11 = [
        ("VERSE", 1, 9, "A"),
        ("CHORUS", 9, 17, "B"),
        ("VERSE", 17, 25, "A"),
        ("FINAL CHORUS", 25, 33, "B"),
    ]
    fixtures.append({
        "id": "11_multiclip_timeline",
        "genre": "Pop/Rock",
        "is_multitrack": False,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": True,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [{
            "wav_path": src11,
            "bus": "KEY BUS",
            "name": "Source",
            "clip_spans": [
                (0.0, 16.0, 0.0),
                (16.0, 32.0, 16.0),
                (32.0, 48.0, 0.0),
                (48.0, 64.0, 16.0),
            ],
        }],
        "gt": gt11,
    })

    # 12. Uniform Featureless Loop & Short 4-Bar Cue (abstention -> UNKNOWN)
    f12_dir = os.path.join(tmp_dir, "12_abstention_uniform_short")
    os.makedirs(f12_dir)
    uni_p = os.path.join(f12_dir, "Uniform32.wav")
    _write_wav(uni_p, sr, bsec, [{"amp": 0.35, "freq": 330.0}] * 32)
    fixtures.append({
        "id": "12_abstention_uniform",
        "genre": "Loop",
        "is_multitrack": False,
        "has_vocal": False,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": [{"wav_path": uni_p, "bus": "KEY BUS", "name": "Uniform32"}],
        "gt": [("UNKNOWN", 1, 33, "A")],
    })

    # 13. Non-4/4 Meter (3/4 Waltz at 120 BPM, bar = 1.5s)
    f13_dir = os.path.join(tmp_dir, "13_waltz_3_4")
    os.makedirs(f13_dir)
    bsec_34 = _bar_sec(120.0, 3, 4)
    gt13 = [
        ("INTRO", 1, 5, "A"),
        ("VERSE", 5, 13, "B"),
        ("CHORUS", 13, 21, "C"),
        ("OUTRO", 21, 25, "D"),
    ]
    _write_wav(
        os.path.join(f13_dir, "WaltzPiano.wav"), sr, bsec_34,
        [{"amp": 0.14, "freq": 220.0}] * 4
        + [{"amp": 0.30, "freq": 293.6}] * 8
        + [{"amp": 0.65, "freq": 523.3}] * 8
        + [{"amp": 0.14, "freq": 220.0, "fade_dir": -1}] * 4,
    )
    fixtures.append({
        "id": "13_waltz_3_4",
        "genre": "Waltz",
        "is_multitrack": False,
        "has_vocal": False,
        "meter": "3/4",
        "is_timeline": False,
        "bpm": 120.0, "ts_num": 3, "ts_den": 4,
        "items": [{"wav_path": os.path.join(f13_dir, "WaltzPiano.wav"), "bus": "KEY BUS", "name": "WaltzPiano"}],
        "gt": gt13,
    })

    # 14. Role-Density Bias Fixture (6 drum mics vs 1 vocal stem)
    f14_dir = os.path.join(tmp_dir, "14_role_density_bias")
    os.makedirs(f14_dir)
    gt14 = [
        ("VERSE", 1, 9, "A"),
        ("CHORUS", 9, 17, "B"),
        ("VERSE", 17, 25, "A"),
        ("FINAL CHORUS", 25, 33, "B"),
    ]
    drum_mics = ["Kick In", "Kick Out", "Snare Top", "Snare Bot", "OH L", "Room"]
    items14 = []
    for dm in drum_mics:
        dp = os.path.join(f14_dir, f"{dm}.wav")
        _write_wav(
            dp, sr, bsec,
            [{"amp": 0.30, "freq": 90.0, "impulsive": True}] * 8
            + [{"amp": 0.65, "freq": 110.0, "impulsive": True}] * 8
            + [{"amp": 0.30, "freq": 90.0, "impulsive": True}] * 8
            + [{"amp": 0.68, "freq": 110.0, "impulsive": True}] * 8,
        )
        items14.append({"wav_path": dp, "bus": "DRUM BUS", "name": dm})
    vp14 = os.path.join(f14_dir, "Lead Vocal.wav")
    _write_wav(
        vp14, sr, bsec,
        [{"amp": 0.28, "freq": 440.0}] * 8
        + [{"amp": 0.72, "freq": 659.3}] * 8
        + [{"amp": 0.28, "freq": 440.0}] * 8
        + [{"amp": 0.74, "freq": 659.3}] * 8,
    )
    items14.append({"wav_path": vp14, "bus": "VOCAL BUS", "name": "Lead Vocal"})
    fixtures.append({
        "id": "14_role_density_bias",
        "genre": "Pop/Rock",
        "is_multitrack": True,
        "has_vocal": True,
        "meter": "4/4",
        "is_timeline": False,
        "bpm": bpm, "ts_num": 4, "ts_den": 4,
        "items": items14,
        "gt": gt14,
    })

    return fixtures


def _match_boundaries(gt_bounds: list[float], pred_bounds: list[float], tol_sec: float) -> tuple[int, list[float]]:
    """Greedy bipartite matching of boundaries within tol_sec."""
    used: set[int] = set()
    errs: list[float] = []
    for gb in gt_bounds:
        best_j = -1
        best_d = tol_sec + 1.0
        for j, pb in enumerate(pred_bounds):
            if j in used:
                continue
            d = abs(pb - gb)
            if d <= tol_sec and d < best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            used.add(best_j)
            errs.append(best_d)
    return len(used), errs


def _pfc_f1(gt_secs: list[tuple[float, float, str]], pred_secs: list[tuple[float, float, str]], total_dur: float) -> float:
    """Pairwise Frame Clustering F1 on 0.5s grid."""
    step = 0.5
    n_frames = max(2, int(total_dur / step))
    gt_lbls: list[str] = []
    pr_lbls: list[str] = []
    for i in range(n_frames):
        t = (i + 0.25) * step
        gl = "NONE"
        for s, e, grp in gt_secs:
            if s <= t < e:
                gl = grp
                break
        pl = f"P_NONE_{i}"
        for k, (s, e, lbl) in enumerate(pred_secs):
            if s <= t < e:
                pl = lbl if lbl else f"P_{k}"
                break
        gt_lbls.append(gl)
        pr_lbls.append(pl)

    tp = fp = fn = 0
    for i in range(n_frames):
        for j in range(i + 1, n_frames):
            same_gt = gt_lbls[i] == gt_lbls[j]
            same_pr = pr_lbls[i] == pr_lbls[j]
            if same_gt and same_pr:
                tp += 1
            elif same_pr and not same_gt:
                fp += 1
            elif same_gt and not same_pr:
                fn += 1
    if tp == 0:
        return 0.0
    p = tp / float(tp + fp)
    r = tp / float(tp + fn)
    return (2.0 * p * r) / (p + r)


def run_benchmark() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        fixtures = build_fixtures(tmp)
        per_fixture: list[dict[str, Any]] = []

        tot_gt_b = 0
        tot_pr_b = 0
        hits_05 = 0
        hits_30 = 0
        all_abs_errs_sec: list[float] = []
        all_abs_errs_bars: list[float] = []
        pfc_scores: list[float] = []

        frame_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        confident_correct = 0
        confident_total = 0
        abstain_frames = 0
        total_eval_frames = 0
        invariants_ok = True

        for fx in fixtures:
            bsec = _bar_sec(fx["bpm"], fx["ts_num"], fx["ts_den"])
            t0 = time.perf_counter()
            secs = detect_song_structure(fx["items"], fx["bpm"], fx["ts_num"], fx["ts_den"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Check hard invariants
            for idx, s in enumerate(secs):
                if s.start_bar >= s.end_bar or s.start_sec >= s.end_sec:
                    invariants_ok = False
                if idx > 0 and s.start_sec < secs[idx - 1].end_sec - 1e-4:
                    invariants_ok = False

            gt_internal_b = [(sb - 1) * bsec for _, sb, _, _ in fx["gt"][1:]]
            pr_internal_b = [float(s.start_sec) for s in secs[1:]]

            m05, _ = _match_boundaries(gt_internal_b, pr_internal_b, 0.5)
            m30, _ = _match_boundaries(gt_internal_b, pr_internal_b, 3.0)
            tot_gt_b += len(gt_internal_b)
            tot_pr_b += len(pr_internal_b)
            hits_05 += m05
            hits_30 += m30

            # Nearest error per GT boundary for median
            for gb in gt_internal_b:
                if pr_internal_b:
                    d_sec = min(abs(pb - gb) for pb in pr_internal_b)
                else:
                    d_sec = (fx["gt"][-1][2] - 1) * bsec * 0.5
                all_abs_errs_sec.append(d_sec)
                all_abs_errs_bars.append(d_sec / max(0.01, bsec))

            gt_dur = (fx["gt"][-1][2] - 1) * bsec
            gt_sec_triples = [((sb - 1) * bsec, (eb - 1) * bsec, grp) for _, sb, eb, grp in fx["gt"]]
            pr_sec_triples = [
                (float(s.start_sec), float(s.end_sec), f"C_{getattr(s, 'cluster_id', -1)}" if getattr(s, "cluster_id", -1) >= 0 else s.label)
                for s in secs
            ]
            pfc = _pfc_f1(gt_sec_triples, pr_sec_triples, gt_dur)
            pfc_scores.append(pfc)

            # Frame-level semantic label evaluation (0.5s grid)
            n_fr = max(1, int(gt_dur / 0.5))
            for i in range(n_fr):
                t = (i + 0.25) * 0.5
                gl = "UNKNOWN"
                for lbl, sb, eb, _ in fx["gt"]:
                    if (sb - 1) * bsec <= t < (eb - 1) * bsec:
                        gl = lbl
                        break
                pl = "UNKNOWN"
                lconf = 1.0
                for s in secs:
                    if s.start_sec <= t < s.end_sec:
                        pl = s.label
                        lconf = float(getattr(s, "label_confidence", 1.0))
                        break
                frame_confusion[gl][pl] += 1
                total_eval_frames += 1
                if pl in ("UNKNOWN", "INSTRUMENTAL") and gl not in ("UNKNOWN", "INSTRUMENTAL"):
                    abstain_frames += 1
                if lconf >= 0.45 and pl != "UNKNOWN":
                    confident_total += 1
                    if pl == gl:
                        confident_correct += 1

            per_fixture.append({
                "id": fx["id"],
                "genre": fx["genre"],
                "is_multitrack": fx["is_multitrack"],
                "has_vocal": fx["has_vocal"],
                "meter": fx["meter"],
                "is_timeline": fx["is_timeline"],
                "elapsed_ms": round(elapsed_ms, 1),
                "gt_bounds": len(gt_internal_b),
                "pred_bounds": len(pr_internal_b),
                "hits_05s": m05,
                "hits_30s": m30,
                "pfc_f1": round(pfc, 4),
                "pred_labels": [(s.label, s.start_bar, s.end_bar) for s in secs],
            })

    def _prf(h: int, p_tot: int, g_tot: int) -> tuple[float, float, float]:
        if g_tot == 0 and p_tot == 0:
            return 1.0, 1.0, 1.0
        p = (h / float(p_tot)) if p_tot > 0 else 0.0
        r = (h / float(g_tot)) if g_tot > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    p05, r05, f05 = _prf(hits_05, tot_pr_b, tot_gt_b)
    p30, r30, f30 = _prf(hits_30, tot_pr_b, tot_gt_b)
    sorted_sec = sorted(all_abs_errs_sec)
    sorted_bar = sorted(all_abs_errs_bars)
    med_sec = sorted_sec[len(sorted_sec) // 2] if sorted_sec else 0.0
    med_bar = sorted_bar[len(sorted_bar) // 2] if sorted_bar else 0.0

    # Per-class Macro-F1
    classes = sorted(set(frame_confusion.keys()))
    per_class: dict[str, dict[str, float]] = {}
    for cls in classes:
        tp = frame_confusion[cls][cls]
        fn = sum(v for k, v in frame_confusion[cls].items() if k != cls)
        fp = sum(frame_confusion[other][cls] for other in classes if other != cls)
        cp, cr, cf1 = _prf(tp, tp + fp, tp + fn)
        per_class[cls] = {"precision": cp, "recall": cr, "f1": cf1}

    macro_f1 = round(sum(v["f1"] for v in per_class.values()) / max(1, len(per_class)), 4)

    return {
        "invariants_ok": invariants_ok,
        "boundary": {
            "f1_05s": f05, "precision_05s": p05, "recall_05s": r05,
            "f1_30s": f30, "precision_30s": p30, "recall_30s": r30,
            "median_err_sec": round(med_sec, 3),
            "median_err_bars": round(med_bar, 3),
            "missed_rate_30s": round(1.0 - r30, 4),
            "over_seg_rate_30s": round(1.0 - p30, 4),
            "gt_boundaries": tot_gt_b,
            "pred_boundaries": tot_pr_b,
        },
        "grouping": {
            "mean_pfc_f1": round(sum(pfc_scores) / max(1, len(pfc_scores)), 4),
        },
        "labeling": {
            "macro_f1": macro_f1,
            "per_class": per_class,
            "abstain_rate": round(abstain_frames / max(1, total_eval_frames), 4),
            "confident_accuracy": round(confident_correct / max(1, confident_total), 4),
            "confusion": {k: dict(v) for k, v in frame_confusion.items()},
        },
        "per_fixture": per_fixture,
    }


def run_ablation() -> dict[str, Any]:
    """
    Controlled ablation comparing Fixed-Grid (enable_adaptive_tempo_grid=False)
    vs Background Hybrid (enable_adaptive_tempo_grid=True) across 6 perturbation fixtures.
    """
    sr = 8000

    def _write_ablation_wav(path: str, beat_times: list[float], sec_fn, midbar_shift_idx: int = -1) -> list[float]:
        dur = beat_times[-1] + 0.5
        n_tot = int(round(dur * sr))
        buf = [0.0] * n_tot
        for bi, bt in enumerate(beat_times):
            amp, freq = sec_fn(bi)
            s0 = int(round(bt * sr))
            hit_len = min(n_tot - s0, int(0.18 * sr))
            is_down = (bi % 4) == 0
            click_amp = amp * (1.0 if is_down else 0.55)
            click_f = 95.0 if is_down else 160.0
            for k in range(hit_len):
                env = math.exp(-k / max(1.0, sr * 0.025))
                buf[s0 + k] += click_amp * env * math.sin(2.0 * math.pi * click_f * (k / sr))
            next_s = int(round(beat_times[bi + 1] * sr)) if bi + 1 < len(beat_times) else n_tot
            for k in range(s0, min(n_tot, next_s)):
                buf[k] += amp * 0.35 * math.sin(2.0 * math.pi * freq * (k / sr))
        pcm = array.array("h", [int(max(-32767, min(32767, round(x * 32767.0)))) for x in buf])
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return beat_times

    def _sec_4vc(bi: int):
        if bi < 32:
            return (0.28, 220.0)
        if bi < 64:
            return (0.72, 523.3)
        if bi < 96:
            return (0.28, 220.0)
        return (0.75, 523.3)

    with tempfile.TemporaryDirectory() as tmp:
        cases: list[tuple[str, str, float, list[float]]] = []
        # 1. Leading offset +350ms
        b1 = [0.35 + k * 0.5 for k in range(129)]
        p1 = os.path.join(tmp, "01_offset.wav")
        _write_ablation_wav(p1, b1, _sec_4vc)
        cases.append(("leading_offset_350ms", p1, 120.0, [b1[32], b1[64], b1[96]]))

        # 2. Wrong scalar BPM hint (120 BPM hint on 130 BPM audio)
        b2 = [k * (60.0 / 130.0) for k in range(129)]
        p2 = os.path.join(tmp, "02_wrong_bpm.wav")
        _write_ablation_wav(p2, b2, _sec_4vc)
        cases.append(("wrong_scalar_bpm_130_vs_120", p2, 120.0, [b2[32], b2[64], b2[96]]))

        # 3. Live tempo drift 115 -> 128 BPM
        b3 = [0.0]
        for k in range(128):
            bpm_k = 115.0 + (13.0 * k / 128.0)
            b3.append(b3[-1] + 60.0 / bpm_k)
        p3 = os.path.join(tmp, "03_drift.wav")
        _write_ablation_wav(p3, b3, _sec_4vc)
        cases.append(("live_tempo_drift_115_128", p3, 120.0, [b3[32], b3[64], b3[96]]))

        # 4. Step tempo change 112 -> 132 BPM
        b4 = [0.0]
        for k in range(128):
            b4.append(b4[-1] + 60.0 / (112.0 if k < 64 else 132.0))
        p4 = os.path.join(tmp, "04_step.wav")
        _write_ablation_wav(p4, b4, _sec_4vc)
        cases.append(("step_tempo_112_132", p4, 120.0, [b4[32], b4[64], b4[96]]))

        # 5. Unquantized drummer microtiming (+/- 25ms jitter, steady 120 BPM)
        rng = random.Random(77)
        b5 = [max(0.0, k * 0.5 + (0.0 if k % 4 == 0 else rng.uniform(-0.025, 0.025))) for k in range(129)]
        p5 = os.path.join(tmp, "05_micro.wav")
        _write_ablation_wav(p5, b5, _sec_4vc)
        cases.append(("microtiming_jitter_25ms", p5, 120.0, [b5[32], b5[64], b5[96]]))

        # 6. Mid-bar transition (Chorus enters 2 beats early at beat 30)
        b6 = [k * 0.5 for k in range(129)]
        p6 = os.path.join(tmp, "06_midbar.wav")
        _write_ablation_wav(p6, b6, lambda bi: (0.28, 220.0) if bi < 30 else ((0.72, 523.3) if bi < 64 else ((0.28, 220.0) if bi < 96 else (0.75, 523.3))))
        cases.append(("midbar_transition", p6, 120.0, [b6[30], b6[64], b6[96]]))

        results: dict[str, Any] = {}
        for mode_name, flag in (("fixed_grid", False), ("hybrid_bg", True)):
            h05 = h15 = gt_tot = pr_tot = 0
            errs: list[float] = []
            per_case: list[dict[str, Any]] = []
            for cid, wp, hint_bpm, gt_b in cases:
                res = analyze_song_structure(
                    [{"wav_path": wp, "bus": "DRUM BUS", "name": cid}],
                    bpm=hint_bpm,
                    config=StructureConfig(enable_adaptive_tempo_grid=flag, snap_mode="off" if flag else "bar"),
                )
                pr_b = [float(s.start_sec) for s in res.sections[1:]]
                m05, _ = _match_boundaries(gt_b, pr_b, 0.5)
                m15, _ = _match_boundaries(gt_b, pr_b, 1.5)
                h05 += m05
                h15 += m15
                gt_tot += len(gt_b)
                pr_tot += len(pr_b)
                case_errs = [min((abs(pb - gb) for pb in pr_b), default=5.0) for gb in gt_b]
                errs.extend(case_errs)
                per_case.append({"id": cid, "h05": m05, "h15": m15, "gt": len(gt_b), "max_err_s": round(max(case_errs), 3)})
            med_e = sorted(errs)[len(errs) // 2] if errs else 0.0
            f1_05 = (2.0 * h05 / max(1, gt_tot + pr_tot))
            f1_15 = (2.0 * h15 / max(1, gt_tot + pr_tot))
            results[mode_name] = {
                "f1_05s": round(f1_05, 4),
                "f1_15s": round(f1_15, 4),
                "median_err_sec": round(med_e, 3),
                "per_case": per_case,
            }
        return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-baseline", default=None)
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--ablation", action="store_true")
    args = ap.parse_args()

    if args.ablation:
        abl = run_ablation()
        print("=== Controlled Ablation: Fixed-Grid vs Background Hybrid ===")
        for k, v in abl.items():
            print(f"{k}: F1@0.5s={v['f1_05s']:.3f} F1@1.5s={v['f1_15s']:.3f} MedianErr={v['median_err_sec']}s")
            for c in v["per_case"]:
                print(f"  {c['id']}: H0.5={c['h05']}/{c['gt']} H1.5={c['h15']}/{c['gt']} max_err={c['max_err_s']}s")
        return

    res = run_benchmark()
    print("=== Porgan Song Structure Benchmark ===")
    b = res["boundary"]
    print(f"Invariants OK: {res['invariants_ok']}")
    print(f"Boundary ±0.5s: P={b['precision_05s']:.3f} R={b['recall_05s']:.3f} F1={b['f1_05s']:.3f}")
    print(f"Boundary ±3.0s: P={b['precision_30s']:.3f} R={b['recall_30s']:.3f} F1={b['f1_30s']:.3f}")
    print(f"Median Err: {b['median_err_sec']}s ({b['median_err_bars']} bars) | Missed={b['missed_rate_30s']:.3f} OverSeg={b['over_seg_rate_30s']:.3f}")
    print(f"Grouping Mean PFC F1: {res['grouping']['mean_pfc_f1']:.3f}")
    print(f"Labeling Macro-F1: {res['labeling']['macro_f1']:.3f} | Confident Acc: {res['labeling']['confident_accuracy']:.3f} | Abstain: {res['labeling']['abstain_rate']:.3f}")
    print("Per-class F1:", {k: v["f1"] for k, v in res["labeling"]["per_class"].items()})

    for cmp_path in args.compare:
        if os.path.isfile(cmp_path):
            with open(cmp_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            ob = old["boundary"]
            print(f"\n--- Diff vs {os.path.basename(cmp_path)} ---")
            print(
                f"F1@0.5s: {ob['f1_05s']:.3f} -> {b['f1_05s']:.3f} ({b['f1_05s']-ob['f1_05s']:+.3f}) | "
                f"F1@3.0s: {ob['f1_30s']:.3f} -> {b['f1_30s']:.3f} ({b['f1_30s']-ob['f1_30s']:+.3f}) | "
                f"PFC: {old['grouping']['mean_pfc_f1']:.3f} -> {res['grouping']['mean_pfc_f1']:.3f} | "
                f"MacroF1: {old['labeling']['macro_f1']:.3f} -> {res['labeling']['macro_f1']:.3f}"
            )

    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)), exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"\nSaved baseline to {args.save_baseline}")


if __name__ == "__main__":
    main()
