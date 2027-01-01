"""Pure-NumPy + ONNX Runtime frontend for CPJKU 'Beat This!' (ISMIR 2024, MIT).

Provides:
- Exact torchaudio-compatible LogMelSpect (sr=22050, n_fft=1024, hop=441, 128 Slaney mels, log1p(1000*X))
- Chunked inference (chunk_size=1500, border_size=6, overlap_mode="keep_first")
- Minimal peak-picking postprocessor (7-frame maxpool + width=1 deduplication)
- 6-dim metrical feature builder for A3 v0.5.0 (downbeat_prob, beat_prob, is_downbeat, sin/cos bar phase, local_bpm_norm)
- TempoMap conversion for Porgan's BeatGrid/Structure pipeline
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from engine.dsp.beat_grid import BeatAnchor, MeterEvent, TempoEvent, TempoMap

BEAT_THIS_SR = 22050
BEAT_THIS_N_FFT = 1024
BEAT_THIS_HOP = 441  # 50 fps at 22,050 Hz
BEAT_THIS_FPS = 50.0
BEAT_THIS_N_MELS = 128
BEAT_THIS_F_MIN = 30.0
BEAT_THIS_F_MAX = 11000.0
BEAT_THIS_LOG_MULT = 1000.0

_SESSION_CACHE: dict[str, Any] = {}
_MEL_FB_CACHE: Optional[np.ndarray] = None


def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    hz_arr = np.asarray(hz, dtype=np.float64)
    mels = hz_arr / f_sp
    mask = hz_arr >= min_log_hz
    if np.any(mask):
        mels = np.where(mask, min_log_mel + np.log(np.maximum(hz_arr, 1e-12) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    m_arr = np.asarray(mels, dtype=np.float64)
    hz = f_sp * m_arr
    mask = m_arr >= min_log_mel
    if np.any(mask):
        hz = np.where(mask, min_log_hz * np.exp(logstep * (m_arr - min_log_mel)), hz)
    return hz


def _get_beat_this_mel_fb() -> np.ndarray:
    """Build (128, 513) Slaney mel filterbank matching torchaudio.functional.melscale_fbanks(norm=None)."""
    global _MEL_FB_CACHE
    if _MEL_FB_CACHE is not None:
        return _MEL_FB_CACHE

    n_freqs = BEAT_THIS_N_FFT // 2 + 1
    all_freqs = np.linspace(0.0, BEAT_THIS_SR / 2.0, n_freqs, dtype=np.float64)
    m_min = float(_hz_to_mel_slaney(np.array([BEAT_THIS_F_MIN]))[0])
    m_max = float(_hz_to_mel_slaney(np.array([BEAT_THIS_F_MAX]))[0])
    m_pts = np.linspace(m_min, m_max, BEAT_THIS_N_MELS + 2, dtype=np.float64)
    f_pts = _mel_to_hz_slaney(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]  # (n_mels + 1,)
    slopes = f_pts[None, :] - all_freqs[:, None]  # (n_freqs, n_mels + 2)
    down_slopes = (-slopes[:, :-2]) / np.maximum(f_diff[:-1][None, :], 1e-12)
    up_slopes = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))  # (n_freqs, n_mels)
    _MEL_FB_CACHE = fb.T.astype(np.float32)  # (n_mels, n_freqs)
    return _MEL_FB_CACHE


def compute_beat_this_log_mel(mono_22k: np.ndarray) -> np.ndarray:
    """
    Compute (T_frames, 128) float32 log-mel spectrogram matching CPJKU/beat_this LogMelSpect:
      MelSpectrogram(sample_rate=22050, n_fft=1024, hop_length=441, f_min=30, f_max=11000,
                     n_mels=128, mel_scale="slaney", normalized="frame_length", power=1)
      followed by log1p(1000 * X).T
    """
    y = np.asarray(mono_22k, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return np.zeros((0, BEAT_THIS_N_MELS), dtype=np.float32)

    pad = BEAT_THIS_N_FFT // 2
    if y.size > pad:
        y_pad = np.pad(y, (pad, pad), mode="reflect")
    else:
        y_pad = np.pad(y, (pad, pad), mode="edge")

    n_frames = 1 + (y_pad.size - BEAT_THIS_N_FFT) // BEAT_THIS_HOP
    if n_frames <= 0:
        return np.zeros((0, BEAT_THIS_N_MELS), dtype=np.float32)

    stride = y_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y_pad,
        shape=(n_frames, BEAT_THIS_N_FFT),
        strides=(BEAT_THIS_HOP * stride, stride),
    )

    hann = np.hanning(BEAT_THIS_N_FFT + 1)[:BEAT_THIS_N_FFT].astype(np.float32)
    win_norm = float(np.sqrt(np.sum(hann * hann)))
    fb = _get_beat_this_mel_fb()

    out = np.empty((n_frames, BEAT_THIS_N_MELS), dtype=np.float32)
    blk = 4096
    for s in range(0, n_frames, blk):
        e = min(n_frames, s + blk)
        win_fr = frames[s:e] * hann[None, :]
        mag = np.abs(np.fft.rfft(win_fr, axis=1)).astype(np.float32) / max(win_norm, 1e-12)
        mel = np.matmul(mag, fb.T)
        out[s:e] = np.log1p(BEAT_THIS_LOG_MULT * np.maximum(mel, 0.0))
    return out


def _get_ort_session(model_path: str, intra_threads: int = 4) -> Any:
    ap = os.path.abspath(model_path)
    if ap in _SESSION_CACHE:
        return _SESSION_CACHE[ap]
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(ap, sess_options=so, providers=["CPUExecutionProvider"])
    _SESSION_CACHE[ap] = sess
    return sess


def _deduplicate_peaks(peaks: np.ndarray, width: int = 1) -> np.ndarray:
    if peaks.size == 0:
        return np.zeros((0,), dtype=np.float64)
    res: list[float] = []
    p = float(int(peaks[0]))
    c = 1
    for p2_raw in peaks[1:]:
        p2 = float(int(p2_raw))
        if p2 - p <= width:
            c += 1
            p += (p2 - p) / float(c)
        else:
            res.append(p)
            p = p2
            c = 1
    res.append(p)
    return np.asarray(res, dtype=np.float64)


def _local_max_1d_7(x: np.ndarray) -> np.ndarray:
    """Exact 1D max pool with kernel_size=7, stride=1, padding=3 (padding=-inf)."""
    n = x.shape[0]
    if n == 0:
        return x.copy()
    padded = np.pad(x, (3, 3), mode="constant", constant_values=-1e9)
    out = padded[3 : 3 + n].copy()
    for off in (-3, -2, -1, 1, 2, 3):
        out = np.maximum(out, padded[3 + off : 3 + off + n])
    return out


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def postprocess_beat_this_minimal(
    beat_logits: np.ndarray,
    downbeat_logits: np.ndarray,
    fps: float = BEAT_THIS_FPS,
) -> dict[str, np.ndarray]:
    """
    Exact CPJKU/beat_this minimal postprocessor:
    7-frame local maxima > 0.0 -> deduplicate_peaks(width=1) -> snap downbeats to nearest beat.
    Also extracts per-beat beat_probs and downbeat_probs.
    """
    n = len(beat_logits)
    if n == 0:
        return {
            "beat_times_sec": np.zeros((0,), dtype=np.float64),
            "downbeat_times_sec": np.zeros((0,), dtype=np.float64),
            "is_downbeat": np.zeros((0,), dtype=bool),
            "beat_probs": np.zeros((0,), dtype=np.float32),
            "downbeat_probs": np.zeros((0,), dtype=np.float32),
        }

    b_max = _local_max_1d_7(beat_logits)
    db_max = _local_max_1d_7(downbeat_logits)
    b_idx = np.nonzero((beat_logits == b_max) & (beat_logits > 0.0))[0]
    db_idx = np.nonzero((downbeat_logits == db_max) & (downbeat_logits > 0.0))[0]

    b_frames = _deduplicate_peaks(b_idx, width=1)
    db_frames = _deduplicate_peaks(db_idx, width=1)

    beat_times = b_frames / float(fps)
    downbeat_times = db_frames / float(fps)

    is_downbeat = np.zeros(len(beat_times), dtype=bool)
    if len(beat_times) > 0 and len(downbeat_times) > 0:
        snapped_db: list[float] = []
        for dt in downbeat_times:
            bi = int(np.argmin(np.abs(beat_times - dt)))
            is_downbeat[bi] = True
            snapped_db.append(float(beat_times[bi]))
        downbeat_times = np.unique(np.asarray(snapped_db, dtype=np.float64))
    else:
        downbeat_times = np.zeros((0,), dtype=np.float64)

    b_prob_curve = _sigmoid_np(beat_logits.astype(np.float64))
    db_prob_curve = _sigmoid_np(downbeat_logits.astype(np.float64))
    beat_probs = np.zeros(len(beat_times), dtype=np.float32)
    downbeat_probs = np.zeros(len(beat_times), dtype=np.float32)
    for i, bf in enumerate(b_frames):
        lo = max(0, int(math.floor(bf)) - 1)
        hi = min(n, int(math.ceil(bf)) + 2)
        beat_probs[i] = float(np.max(b_prob_curve[lo:hi]))
        downbeat_probs[i] = float(np.max(db_prob_curve[lo:hi]))

    return {
        "beat_times_sec": beat_times,
        "downbeat_times_sec": downbeat_times,
        "is_downbeat": is_downbeat,
        "beat_probs": beat_probs,
        "downbeat_probs": downbeat_probs,
    }


def build_metrical_features(
    beat_times_sec: np.ndarray,
    beat_probs: np.ndarray,
    downbeat_probs: np.ndarray,
    is_downbeat: np.ndarray,
) -> np.ndarray:
    """
    Build (N, 6) float32 metrical feature tensor per beat:
      [0] downbeat_prob in [0, 1]
      [1] beat_prob in [0, 1]
      [2] is_downbeat in {0.0, 1.0}
      [3] sin(2*pi * phase_in_bar)
      [4] cos(2*pi * phase_in_bar)  (+1.0 on downbeat)
      [5] local_bpm_norm = clip((bpm - 110.0) / 50.0, -1.5, 1.5)
    """
    n = len(beat_times_sec)
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)

    feats = np.zeros((n, 6), dtype=np.float32)
    feats[:, 0] = np.clip(np.asarray(downbeat_probs, dtype=np.float32), 0.0, 1.0)
    feats[:, 1] = np.clip(np.asarray(beat_probs, dtype=np.float32), 0.0, 1.0)
    is_db = np.asarray(is_downbeat, dtype=bool)
    feats[:, 2] = is_db.astype(np.float32)

    db_indices = np.nonzero(is_db)[0]
    phases = np.zeros(n, dtype=np.float64)
    if len(db_indices) >= 2:
        med_bpb = float(np.median(np.diff(db_indices)))
        med_bpb = max(2.0, min(12.0, med_bpb))
        # Before first downbeat
        first_db = int(db_indices[0])
        for i in range(first_db):
            phases[i] = ((i - first_db) / med_bpb) % 1.0
        # Between consecutive downbeats
        for d_k in range(len(db_indices) - 1):
            a = int(db_indices[d_k])
            b = int(db_indices[d_k + 1])
            span = max(1, b - a)
            for i in range(a, b):
                phases[i] = float(i - a) / float(span)
        # At & after last downbeat
        last_db = int(db_indices[-1])
        for i in range(last_db, n):
            phases[i] = ((i - last_db) / med_bpb) % 1.0
    elif len(db_indices) == 1:
        d0 = int(db_indices[0])
        for i in range(n):
            phases[i] = ((i - d0) / 4.0) % 1.0
    else:
        for i in range(n):
            phases[i] = (i % 4) / 4.0

    angles = 2.0 * math.pi * phases
    feats[:, 3] = np.sin(angles).astype(np.float32)
    feats[:, 4] = np.cos(angles).astype(np.float32)

    if n >= 2:
        ibis = np.diff(np.asarray(beat_times_sec, dtype=np.float64))
        ibis = np.clip(ibis, 0.20, 2.00)
        raw_bpms = 60.0 / ibis
        # 5-beat median filter for smooth local BPM
        beat_bpms = np.empty(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - 2)
            hi = min(len(raw_bpms), i + 3)
            beat_bpms[i] = float(np.median(raw_bpms[lo:hi])) if hi > lo else 110.0
        feats[:, 5] = np.clip((beat_bpms - 110.0) / 50.0, -1.5, 1.5).astype(np.float32)

    return feats


def run_beat_this_onnx(
    mono_22k: np.ndarray,
    model_path: str,
    *,
    chunk_size: int = 1500,
    border_size: int = 6,
    intra_threads: int = 4,
) -> dict[str, Any]:
    """
    Run Beat This! ONNX inference on 22,050 Hz mono audio using the exact CPJKU/beat_this
    chunked prediction + border cropping + keep_first aggregation.
    """
    spect = compute_beat_this_log_mel(mono_22k)
    full_size = spect.shape[0]
    if full_size == 0:
        pp = postprocess_beat_this_minimal(np.zeros(0), np.zeros(0))
        pp["metrical_feats"] = np.zeros((0, 6), dtype=np.float32)
        pp["beat_logits"] = np.zeros((0,), dtype=np.float32)
        pp["downbeat_logits"] = np.zeros((0,), dtype=np.float32)
        return pp

    sess = _get_ort_session(model_path, intra_threads=intra_threads)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    starts = np.arange(-border_size, full_size - border_size, chunk_size - 2 * border_size)
    if len(starts) == 0:
        starts = np.array([-border_size], dtype=np.int64)
    if full_size > chunk_size - 2 * border_size:
        starts[-1] = full_size - (chunk_size - border_size)

    pred_beat = np.full((full_size,), -1000.0, dtype=np.float32)
    pred_downbeat = np.full((full_size,), -1000.0, dtype=np.float32)
    # Track filled mask for keep_first overlap_mode
    filled = np.zeros((full_size,), dtype=bool)

    for st in starts:
        st_i = int(st)
        sl = spect[max(st_i, 0) : min(st_i + chunk_size, full_size)]
        left_pad = max(0, -st_i)
        right_pad = max(0, min(border_size, st_i + chunk_size - full_size))
        if left_pad > 0 or right_pad > 0:
            chunk = np.pad(sl, ((left_pad, right_pad), (0, 0)), mode="constant", constant_values=0.0)
        else:
            chunk = sl
        outs = sess.run(out_names, {in_name: chunk[None, :, :].astype(np.float32, copy=False)})
        b_out = np.asarray(outs[0]).reshape(-1)
        db_out = np.asarray(outs[1]).reshape(-1)
        if border_size > 0 and len(b_out) > 2 * border_size:
            b_valid = b_out[border_size:-border_size]
            db_valid = db_out[border_size:-border_size]
        else:
            b_valid = b_out
            db_valid = db_out

        # Valid target interval in full_size
        start_dst = st_i + border_size
        end_dst = start_dst + len(b_valid)
        lo_dst = max(0, start_dst)
        hi_dst = min(full_size, end_dst)
        if hi_dst <= lo_dst:
            continue
        lo_src = lo_dst - start_dst
        hi_src = lo_src + (hi_dst - lo_dst)

        # keep_first: only write positions not yet filled
        write_mask = ~filled[lo_dst:hi_dst]
        if np.any(write_mask):
            pred_beat[lo_dst:hi_dst][write_mask] = b_valid[lo_src:hi_src][write_mask]
            pred_downbeat[lo_dst:hi_dst][write_mask] = db_valid[lo_src:hi_src][write_mask]
            filled[lo_dst:hi_dst][write_mask] = True

    pp = postprocess_beat_this_minimal(pred_beat, pred_downbeat, fps=BEAT_THIS_FPS)
    pp["metrical_feats"] = build_metrical_features(
        pp["beat_times_sec"],
        pp["beat_probs"],
        pp["downbeat_probs"],
        pp["is_downbeat"],
    )
    pp["beat_logits"] = pred_beat
    pp["downbeat_logits"] = pred_downbeat
    return pp


def beat_this_to_tempo_map(
    bt_out: dict[str, Any],
    duration_sec: float,
    *,
    ts_num: int = 4,
    ts_den: int = 4,
) -> TempoMap:
    """Convert Beat This! ONNX output into a Porgan TempoMap with BeatAnchors and MeterEvents."""
    beat_times = np.asarray(bt_out.get("beat_times_sec", []), dtype=np.float64)
    is_db = np.asarray(bt_out.get("is_downbeat", []), dtype=bool)
    beat_probs = np.asarray(bt_out.get("beat_probs", []), dtype=np.float32)
    db_probs = np.asarray(bt_out.get("downbeat_probs", []), dtype=np.float32)
    dur = max(float(duration_sec), float(beat_times[-1] + 0.5) if len(beat_times) > 0 else 2.0)

    if len(beat_times) < 2:
        from engine.dsp.beat_grid import build_constant_tempo_map

        return build_constant_tempo_map(120.0, dur, ts_num, ts_den, source="beat_this_fallback", confidence=0.35)

    # Infer beats per bar from median spacing between downbeats if present
    db_idx = np.nonzero(is_db)[0]
    inferred_num = int(ts_num)
    if len(db_idx) >= 2:
        med_b = int(round(float(np.median(np.diff(db_idx)))))
        if 2 <= med_b <= 7:
            inferred_num = med_b

    first_db_sec = float(beat_times[db_idx[0]]) if len(db_idx) > 0 else float(beat_times[0])
    # Anchor q=0.0 at first downbeat (or beat 0 if no downbeats)
    q0_idx = int(db_idx[0]) if len(db_idx) > 0 else 0

    anchors: list[BeatAnchor] = []
    for k in range(len(beat_times)):
        anchors.append(
            BeatAnchor(
                time_sec=float(beat_times[k]),
                beat_position_qn=float(k - q0_idx),
                is_downbeat=bool(is_db[k]) if k < len(is_db) else False,
                onset_strength=float(db_probs[k]) if k < len(db_probs) else 0.0,
                confidence=float(beat_probs[k]) if k < len(beat_probs) else 0.5,
                source_role="beat_this_onnx",
            )
        )

    ibis = np.diff(beat_times)
    ibis = ibis[(ibis >= 0.20) & (ibis <= 2.00)]
    med_bpm = float(60.0 / np.median(ibis)) if len(ibis) > 0 else 120.0

    # Piecewise TempoEvents starting from q=0
    active = [a for a in anchors if a.beat_position_qn >= 0.0]
    tempo_events: list[TempoEvent] = []
    if len(active) >= 2:
        for k in range(len(active) - 1):
            dt = active[k + 1].time_sec - active[k].time_sec
            dq = active[k + 1].beat_position_qn - active[k].beat_position_qn
            if dt > 0.15 and dq > 0.0:
                bpm_k = max(25.0, min(260.0, 60.0 * dq / dt))
                if not tempo_events or abs(bpm_k - tempo_events[-1].bpm_qn) >= 1.5:
                    tempo_events.append(
                        TempoEvent(
                            beat_position_qn=active[k].beat_position_qn,
                            bpm_qn=round(bpm_k, 3),
                            confidence=active[k].confidence,
                            source="beat_this_onnx",
                        )
                    )
    if not tempo_events:
        tempo_events = [TempoEvent(0.0, round(med_bpm, 3), confidence=0.75, source="beat_this_onnx")]

    mean_conf = float(np.mean(beat_probs)) if len(beat_probs) > 0 else 0.75
    return TempoMap(
        beat_anchors=anchors,
        tempo_events=tempo_events,
        meter_events=[MeterEvent(0.0, inferred_num, int(ts_den), mean_conf, "beat_this_onnx")],
        project_start_sec=0.0,
        first_downbeat_sec=first_db_sec,
        duration_sec=dur,
        source="beat_this_onnx",
        is_variable_tempo=len(tempo_events) > 1,
        global_confidence=mean_conf,
        mean_residual_ms=0.0,
        tempo_range_bpm=(
            round(min(e.bpm_qn for e in tempo_events), 2),
            round(max(e.bpm_qn for e in tempo_events), 2),
        ),
        downbeat_offset_sec=first_db_sec,
    )


def resolve_default_beat_this_model() -> Optional[str]:
    """Locate the bundled or local Beat This! small0 ONNX model."""
    from engine.core.resources import resource_path
    from engine.dsp.ml_vault import get_user_models_dir

    candidates = [
        Path(resource_path(os.path.join("artifacts", "models", "beat_this", "beat_this_small0.onnx"))),
        get_user_models_dir().parent / "beat_this" / "beat_this_small0.onnx",
        Path(r"D:\porgan_data\models\beat_this\beat_this_small0.onnx"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None
