"""
Lazy ONNX Runtime Inference Adapter, Pure-NumPy 22.05 kHz Audio Frontend,
Calibration Engine, and Long-Track Sliding-Window Chunker for A3 HybridStructureModel v2.

Design guarantees:
- 100% stdlib-only at module import time: A0 DSP remains usable when numpy/onnxruntime
  are not installed.
- Never upsamples Porgan's canonical 8 kHz stream; decodes directly from source WAVs
  at 22,050 Hz with energy-preserving, phase-cancellation-safe downmix and DAW AudioRegion
  timeline placement.
- Enforces the Section 3.4 10-file artifact contract, SHA256 verification, license tier
  isolation, explicit label_map decoding, calibration model-digest binding, and fail-closed
  fallback to A0 on any error, timeout, schema mismatch, or NaN/Inf output.
- Preserves global normalized beat positions (`pos = idx / max(1, N - 1)`) inside
  sliding windows (default 512 beats, 128-beat overlap) and avoids dense N x N x 3
  allocations on long tracks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from engine.dsp.audio_convert import ensure_readable_wav
from engine.dsp.beat_grid import TempoMap, get_canonical_beat_anchors, time_to_beat_position
from engine.dsp.silence import _parse_wav_header
from engine.dsp.timeline import CANONICAL_SR

ML_SAMPLE_RATE = 22050
ML_N_FFT = 1024
ML_HOP_LENGTH = 256
ML_N_MELS = 64
ML_F_MIN = 0.0
ML_F_MAX = 11025.0
ML_PATCH_FRAMES = 128

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "model.onnx",
    "model_manifest.json",
    "feature_config.json",
    "label_map.json",
    "calibration.json",
    "thresholds.json",
    "dataset_manifest.json",
    "training_report.json",
    "evaluation_report.json",
    "checksums.sha256",
)

CHECKSUM_VERIFIED_FILES: tuple[str, ...] = (
    "model.onnx",
    "model_manifest.json",
    "feature_config.json",
    "label_map.json",
    "calibration.json",
    "thresholds.json",
)

_SESSION_CACHE: dict[tuple[str, str], "_LoadedModelBundle"] = {}
_CACHE_LOCK = threading.Lock()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _parse_checksums_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if len(parts) == 2:
            digest = parts[0].strip().lower()
            rel = parts[1].strip().replace("\\", "/").lstrip("./")
            out[rel] = digest
    return out


def _lazy_import_ml() -> tuple[Any, Any]:
    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore

    return np, ort


def _sigmoid_scalar(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def apply_boundary_calibration_array(logits: Any, calibration: dict[str, Any], np_mod: Any) -> tuple[Any, bool, Optional[str]]:
    """
    Convert raw boundary logits into calibrated probabilities using calibration.json.
    Returns (probs_or_none, is_calibrated, calibration_version).
    """
    if not calibration:
        return None, False, None
    method = str(calibration.get("method") or "").strip().lower()
    params = calibration.get("parameters") or {}
    c_ver = str(calibration.get("calibration_version") or "") or None
    x = np_mod.asarray(logits, dtype=np_mod.float64)

    if method == "platt":
        if "a" not in params or "b" not in params:
            return None, False, None
        z = np_mod.clip(float(params["a"]) * x + float(params["b"]), -30.0, 30.0)
        return (1.0 / (1.0 + np_mod.exp(-z))).astype(np_mod.float32), True, c_ver

    if method == "temperature":
        temp = float(params.get("temperature", calibration.get("temperature", 0.0)))
        if temp <= 0.0:
            return None, False, None
        z = np_mod.clip(x / temp, -30.0, 30.0)
        return (1.0 / (1.0 + np_mod.exp(-z))).astype(np_mod.float32), True, c_ver

    if method == "isotonic":
        xs = params.get("x_knots") or []
        ys = params.get("y_knots") or []
        if len(xs) < 2 or len(xs) != len(ys):
            return None, False, None
        probs = np_mod.interp(x, np_mod.asarray(xs, dtype=np_mod.float64), np_mod.asarray(ys, dtype=np_mod.float64))
        return np_mod.clip(probs, 0.0, 1.0).astype(np_mod.float32), True, c_ver

    return None, False, None


@dataclass
class _LoadedModelBundle:
    model_dir: Path
    session: Any
    manifest: dict[str, Any]
    feature_config: dict[str, Any]
    label_map: dict[str, Any]
    calibration: dict[str, Any]
    thresholds: dict[str, Any]
    model_sha256: str
    model_version: str
    license_tier: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    has_pos_input: bool
    is_calibrated: bool
    calibration_version: Optional[str]
    same_segment_id: int
    same_section_id: int
    diff_section_id: int
    node_id_to_porgan: dict[int, str]
    max_window_beats: int
    overlap_beats: int
    has_metrical_input: bool = False
    metrical_dim: int = 0
    boundary_alignment: str = "midpoint"


@dataclass
class MLInferenceOutcome:
    """Structured result of running A3 HybridStructureModel v2 on a track."""

    used: bool
    status: str  # "used" | "fallback" | "disabled"
    fallback_reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    model_version: Optional[str] = None
    model_sha256: Optional[str] = None
    license_tier: Optional[str] = None
    calibration_version: Optional[str] = None
    is_calibrated: bool = False
    thresholds: dict[str, Any] = field(default_factory=dict)
    max_window_beats: int = 512
    overlap_beats: int = 128
    # Beat-aligned arrays (None when used=False)
    beat_times_sec: Any = None
    beat_positions_qn: Any = None
    boundary_times_sec: Any = None
    boundary_qns: Any = None
    boundary_logits: Any = None  # (N-1,) float32
    boundary_probs: Any = None   # (N-1,) float32 or None when uncalibrated
    adj_pair_probs: Any = None   # (N-1, 3) float32
    section_probs: Any = None    # (N, 8) float32
    z_full: Any = None           # (N, 128) float32
    seam_beats: list[int] = field(default_factory=list)
    # Compact per-window pairwise matrices: list[(start_idx, end_idx, same_sec_fp16[L,L], same_seg_fp16[L,L])]
    pairwise_windows: list[tuple[int, int, Any, Any]] = field(default_factory=list)
    same_segment_id: int = 0
    same_section_id: int = 1
    diff_section_id: int = 2
    node_id_to_porgan: dict[int, str] = field(default_factory=dict)
    runtime_sec: float = 0.0
    used_pos_input: bool = False
    used_metrical_input: bool = False
    boundary_alignment: str = "midpoint"
    beat_is_downbeat: Any = None

    def query_segment_pair_similarity(
        self,
        range_a: tuple[int, int],
        range_b: tuple[int, int],
    ) -> tuple[Optional[float], float, Optional[tuple[float, float, float]]]:
        """
        Aggregate pairwise structural relation between segment beat index ranges [a0, a1) and [b0, b1)
        strictly from windows covering BOTH ranges (never guessing cross-window relations).
        Returns (trimmed_mean_same_sec_sim, coverage_ratio, mean_3cls_probs_sameSeg_sameSec_diffSec).
        """
        if not self.used or not self.pairwise_windows:
            return None, 0.0, None
        a0, a1 = max(0, int(range_a[0])), max(0, int(range_a[1]))
        b0, b1 = max(0, int(range_b[0])), max(0, int(range_b[1]))
        if a1 <= a0 or b1 <= b0:
            return None, 0.0, None

        total_pairs = float((a1 - a0) * (b1 - b0))
        if total_pairs <= 0.0:
            return None, 0.0, None

        np, _ = _lazy_import_ml()
        collected_sec: list[Any] = []
        collected_seg: list[Any] = []
        covered_pairs = 0.0

        # Track unique (i, j) pairs by assigning each window to the largest overlap span
        seen_mask: Optional[Any] = None
        if len(self.pairwise_windows) > 1 and total_pairs <= 250000:
            seen_mask = np.zeros((a1 - a0, b1 - b0), dtype=bool)

        for ws, we, same_sec_fp16, same_seg_fp16 in self.pairwise_windows:
            oa0, oa1 = max(a0, ws), min(a1, we)
            ob0, ob1 = max(b0, ws), min(b1, we)
            if oa1 <= oa0 or ob1 <= ob0:
                continue
            la0, la1 = oa0 - ws, oa1 - ws
            lb0, lb1 = ob0 - ws, ob1 - ws
            sub_sec = same_sec_fp16[la0:la1, lb0:lb1].astype(np.float32)
            sub_seg = same_seg_fp16[la0:la1, lb0:lb1].astype(np.float32)
            if seen_mask is not None:
                m_slice = seen_mask[oa0 - a0 : oa1 - a0, ob0 - b0 : ob1 - b0]
                fresh = ~m_slice
                if not np.any(fresh):
                    continue
                collected_sec.append(sub_sec[fresh])
                collected_seg.append(sub_seg[fresh])
                covered_pairs += float(np.sum(fresh))
                m_slice[:] = True
            else:
                collected_sec.append(sub_sec.ravel())
                collected_seg.append(sub_seg.ravel())
                covered_pairs += float(sub_sec.size)

        if not collected_sec:
            return None, 0.0, None

        cov_ratio = min(1.0, covered_pairs / total_pairs)
        vals_sec = np.concatenate(collected_sec, axis=0)
        vals_seg = np.concatenate(collected_seg, axis=0)
        if vals_sec.size == 0:
            return None, 0.0, None

        # Symmetrized robust trimmed mean (10% trim each tail when >= 10 elements)
        if vals_sec.size >= 10:
            s_ord = np.sort(vals_sec)
            k = max(1, int(0.10 * s_ord.size))
            trim_sec = float(np.mean(s_ord[k : s_ord.size - k]))
        else:
            trim_sec = float(np.median(vals_sec))

        mean_seg = float(np.mean(vals_seg))
        mean_sec_only = max(0.0, float(np.mean(vals_sec)) - mean_seg)
        mean_diff = max(0.0, 1.0 - float(np.mean(vals_sec)))
        return trim_sec, cov_ratio, (mean_seg, mean_sec_only, mean_diff)

    def adjacent_boundary_summary(self, beat_idx: int) -> Optional[dict[str, Any]]:
        if not self.used or self.boundary_logits is None:
            return None
        if beat_idx < 0 or beat_idx >= len(self.boundary_logits):
            return None
        logit = float(self.boundary_logits[beat_idx])
        prob = float(self.boundary_probs[beat_idx]) if self.boundary_probs is not None else None
        p_adj = self.adj_pair_probs[beat_idx]
        p_same_seg = float(p_adj[self.same_segment_id])
        p_same_sec = float(p_adj[self.same_section_id])
        p_diff_sec = float(p_adj[self.diff_section_id])
        return {
            "beat_idx": int(beat_idx),
            "time_sec": float(self.boundary_times_sec[beat_idx]),
            "logit": logit,
            "probability": prob,
            "p_same_segment": p_same_seg,
            "p_same_section": p_same_sec,
            "p_diff_section": p_diff_sec,
            "p_pair_boundary": max(0.0, min(1.0, 1.0 - p_same_seg)),
            "chunk_seam_nearby": any(abs(beat_idx - sb) <= 4 for sb in self.seam_beats),
        }

    def segment_suggested_label(self, beat_range: tuple[int, int]) -> tuple[Optional[str], float]:
        """Diagnostic-only A3 node head suggestion mapped explicitly via label_map.json."""
        if not self.used or self.section_probs is None or not self.node_id_to_porgan:
            return None, 0.0
        b0 = max(0, int(beat_range[0]))
        b1 = min(int(self.section_probs.shape[0]), max(b0 + 1, int(beat_range[1])))
        if b0 >= b1:
            return None, 0.0
        np, _ = _lazy_import_ml()
        mean_p = np.mean(self.section_probs[b0:b1], axis=0)
        best_id = int(np.argmax(mean_p))
        lbl = self.node_id_to_porgan.get(best_id)
        return lbl, float(mean_p[best_id])

    def build_same_segment_matrix(self) -> Optional[Any]:
        """Reconstruct symmetric (N, N) float32 same_segment matrix from pairwise_windows."""
        if not self.used or not self.pairwise_windows or self.beat_times_sec is None:
            return None
        n_b = int(len(self.beat_times_sec))
        if n_b <= 0:
            return None
        np, _ = _lazy_import_ml()
        if len(self.pairwise_windows) == 1:
            ws, we, _same_sec, same_seg_fp16 = self.pairwise_windows[0]
            if ws == 0 and we == n_b:
                m = same_seg_fp16.astype(np.float32)
                return 0.5 * (m + m.T)
        acc = np.zeros((n_b, n_b), dtype=np.float32)
        cnt = np.zeros((n_b, n_b), dtype=np.float32)
        for ws, we, _same_sec, same_seg_fp16 in self.pairwise_windows:
            acc[ws:we, ws:we] += same_seg_fp16.astype(np.float32)
            cnt[ws:we, ws:we] += 1.0
        mat = np.where(cnt > 0.0, acc / np.maximum(cnt, 1.0), 0.0)
        return 0.5 * (mat + mat.T)


def resolve_default_model_dir(allow_research_models: bool = False) -> Optional[str]:
    """
    Locate a complete artifact release directory.
    Never selects research_only models unless allow_research_models=True.
    """
    from engine.core.resources import resource_path
    from engine.dsp.ml_vault import get_user_models_dir

    lanes = ["commercial_candidate"]
    if allow_research_models:
        lanes.append("research")
    roots = [
        get_user_models_dir(),
        Path(resource_path(os.path.join("artifacts", "models", "porgan_structure_ml"))),
    ]
    for base in roots:
        if not base.is_dir():
            continue
        for lane in lanes:
            lane_dir = base / lane
            if not lane_dir.is_dir():
                continue
            versions = sorted([p for p in lane_dir.iterdir() if p.is_dir() and (p / "model_manifest.json").is_file()], reverse=True)
            if versions:
                return str(versions[0])
    return None


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()


def validate_and_load_artifact_bundle(
    model_dir: str,
    *,
    allow_research_models: bool = False,
    require_calibration: bool = False,
    dek_override: Optional[bytes] = None,
) -> tuple[Optional[_LoadedModelBundle], Optional[str], list[str]]:
    """
    Strictly validate Section 3.4 artifact contract, SHA256 checksums, license tier,
    feature config, explicit label map, calibration digest, and ONNX graph I/O schema.
    Supports AES-256-GCM encrypted `model.onnx.enc` decrypted strictly in RAM.
    Returns (bundle, fallback_reason, warnings).
    """
    warnings: list[str] = []
    if not model_dir:
        return None, "MODEL_NOT_FOUND", ["ML model directory not configured."]
    mdir = Path(model_dir).resolve()
    if not mdir.is_dir():
        return None, "MODEL_NOT_FOUND", [f"ML model directory not found: {mdir}"]

    is_encrypted = (mdir / "model.onnx.enc").is_file()
    model_filename = "model.onnx.enc" if is_encrypted else "model.onnx"
    req_files = tuple(model_filename if fn == "model.onnx" else fn for fn in REQUIRED_ARTIFACT_FILES)
    chk_files = tuple(model_filename if fn == "model.onnx" else fn for fn in CHECKSUM_VERIFIED_FILES)

    missing = [fn for fn in req_files if not (mdir / fn).is_file()]
    if missing:
        if model_filename in missing:
            return None, "MODEL_NOT_FOUND", [f"Missing {model_filename} in {mdir}"]
        return None, "MANIFEST_INCOMPLETE", [f"Incomplete model release bundle; missing: {', '.join(missing)}"]

    try:
        checksums = _parse_checksums_file(mdir / "checksums.sha256")
    except OSError as exc:
        return None, "CHECKSUM_MISMATCH", [f"Could not read checksums.sha256: {exc}"]

    for rel in chk_files:
        expected = checksums.get(rel)
        if not expected:
            return None, "CHECKSUM_MISMATCH", [f"Missing checksum entry for {rel}"]
        actual = _sha256_file(mdir / rel)
        if actual.lower() != expected.lower():
            return None, "CHECKSUM_MISMATCH", [f"SHA256 mismatch for {rel}: expected {expected[:12]}..., got {actual[:12]}..."]

    try:
        manifest = json.loads((mdir / "model_manifest.json").read_text(encoding="utf-8"))
        feature_cfg = json.loads((mdir / "feature_config.json").read_text(encoding="utf-8"))
        label_map = json.loads((mdir / "label_map.json").read_text(encoding="utf-8"))
        calibration = json.loads((mdir / "calibration.json").read_text(encoding="utf-8"))
        thresholds = json.loads((mdir / "thresholds.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return None, "MANIFEST_INVALID", [f"Failed to parse artifact JSON metadata: {exc}"]

    model_sha = str(manifest.get("model_sha256") or "").strip().lower() if is_encrypted else checksums["model.onnx"]
    if not model_sha:
        model_sha = checksums[model_filename]
    license_tier = str(manifest.get("license_tier") or "unknown").strip().lower()
    if (not allow_research_models) and license_tier != "commercial_candidate":
        return None, "LICENSE_TIER_RESTRICTED", [
            f"Model license_tier='{license_tier}' blocked in production mode (requires commercial_candidate)."
        ]
    if license_tier != "commercial_candidate":
        warnings.append(f"Loaded non-commercial model lane: license_tier='{license_tier}'.")

    # Feature config check
    if (
        int(feature_cfg.get("sample_rate", 0)) != ML_SAMPLE_RATE
        or int(feature_cfg.get("n_mels", 0)) != ML_N_MELS
        or int(feature_cfg.get("n_fft", 0)) != ML_N_FFT
        or int(feature_cfg.get("hop_length", 0)) != ML_HOP_LENGTH
        or int(feature_cfg.get("patch_frames", 0)) != ML_PATCH_FRAMES
    ):
        return None, "FEATURE_CONFIG_MISMATCH", [f"Unsupported ML feature_config: {feature_cfg}"]

    # Label map check (never assume class order!)
    pw_map = label_map.get("pairwise_id_to_class")
    if not isinstance(pw_map, dict) or len(pw_map) != 3:
        return None, "LABEL_MAP_INVALID", ["label_map.json missing explicit 3-class pairwise_id_to_class mapping."]
    inv_pw = {str(v).strip().lower(): int(k) for k, v in pw_map.items()}
    for req_cls in ("same_segment", "same_section", "different_section"):
        if req_cls not in inv_pw:
            return None, "LABEL_MAP_INVALID", [f"pairwise_id_to_class missing '{req_cls}'."]

    node_to_porgan_raw = label_map.get("node_to_porgan_taxonomy") or label_map.get("node_id_to_label")
    if not isinstance(node_to_porgan_raw, dict) or len(node_to_porgan_raw) != 8:
        return None, "LABEL_MAP_INVALID", ["label_map.json missing explicit 8-class node_to_porgan_taxonomy."]
    node_id_to_porgan = {int(k): str(v).strip().upper() for k, v in node_to_porgan_raw.items()}

    # Calibration digest check
    cal_sha = str(calibration.get("model_sha256") or "").strip().lower()
    is_calibrated = False
    cal_ver: Optional[str] = None
    if cal_sha != model_sha.lower():
        if require_calibration:
            return None, "CALIBRATION_MISMATCH", [
                f"calibration.json digest ({cal_sha[:12]}...) does not match model.onnx ({model_sha[:12]}...)."
            ]
        warnings.append("Calibration artifact digest mismatch; exposing uncalibrated boundary_score only.")
    else:
        method = str(calibration.get("method") or "").strip().lower()
        if method in ("platt", "temperature", "isotonic"):
            is_calibrated = True
            cal_ver = str(calibration.get("calibration_version") or method)
        elif require_calibration:
            return None, "CALIBRATION_MISMATCH", [f"Unsupported calibration method '{method}'."]
        else:
            warnings.append("Calibration artifact missing valid method; exposing uncalibrated boundary_score only.")

    active_dek: Optional[bytes] = None
    if is_encrypted:
        from engine.dsp.ml_vault import decrypt_model_bytes, get_active_model_dek

        if dek_override is not None:
            active_dek = dek_override
        else:
            model_id = str(manifest.get("model_id") or "porgan_structure_ml")
            model_ver = str(manifest.get("model_version") or "v0.4.0")
            active_dek, lock_reason = get_active_model_dek(model_id, model_ver)
            if active_dek is None:
                return None, lock_reason or "LICENSE_LOCKED", [
                    f"Encrypted ML model locked ({lock_reason or 'LICENSE_LOCKED'}). "
                    "Verify Gmail + Google Authenticator + OTP in Settings to unlock."
                ]

    cache_key = (str(mdir), model_sha)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached, None, warnings

    try:
        np, ort = _lazy_import_ml()
    except Exception:
        return None, "ORT_UNAVAILABLE", ["onnxruntime/numpy not installed; falling back to A0 DSP."]

    try:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
        sess_opts.inter_op_num_threads = 1
        if is_encrypted:
            assert active_dek is not None
            model_bytes = decrypt_model_bytes(
                (mdir / "model.onnx.enc").read_bytes(),
                active_dek,
                model_id=str(manifest.get("model_id") or "porgan_structure_ml"),
                model_version=str(manifest.get("model_version") or "v0.4.0"),
                expected_plain_sha256=model_sha,
            )
            try:
                sess = ort.InferenceSession(
                    model_bytes,
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
            finally:
                del model_bytes
        else:
            sess = ort.InferenceSession(
                str(mdir / "model.onnx"),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
    except Exception as exc:
        if is_encrypted:
            return None, "MODEL_DECRYPT_FAILED", [f"Failed to decrypt/initialize encrypted ONNX model: {exc}"]
        return None, "ORT_INIT_FAILED", [f"Failed to initialize ONNX CPUExecutionProvider: {exc}"]

    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    in_names = tuple(i.name for i in inputs)
    out_names = tuple(o.name for o in outputs)

    # Validate ranks and expected logical outputs
    expected_out_io = (manifest.get("onnx_io") or {}).get("outputs") or {}
    req_outputs = ("z_full", "pairwise_logits", "boundary_logits", "section_logits")
    for ro in req_outputs:
        mapped_name = expected_out_io.get(ro, {}).get("name", ro) if isinstance(expected_out_io, dict) else ro
        if mapped_name not in out_names:
            return None, "SCHEMA_MISMATCH", [f"ONNX graph missing required output '{mapped_name}' (found {out_names})."]

    in_ranks = {i.name: len(i.shape) for i in inputs}
    out_ranks = {o.name: len(o.shape) for o in outputs}
    if "patches" not in in_names or in_ranks["patches"] != 3:
        return None, "SCHEMA_MISMATCH", [f"ONNX graph missing rank-3 'patches' input (found {in_ranks})."]
    has_pos_input = "pos" in in_names and in_ranks.get("pos") == 1
    if not has_pos_input:
        warnings.append("Legacy 1-input ONNX loaded (no global 'pos' input); chunked windows will use local 0..1 positions.")
    has_metrical_input = "metrical_feats" in in_names and in_ranks.get("metrical_feats") == 2
    metrical_dim = int(manifest.get("metrical_dim") or (6 if has_metrical_input else 0))
    boundary_alignment = str(
        manifest.get("boundary_alignment") or ("onbeat_entering" if has_metrical_input else "midpoint")
    ).strip().lower()

    if out_ranks.get("boundary_logits") != 1 or out_ranks.get("pairwise_logits") != 3 or out_ranks.get("section_logits") != 2:
        return None, "SCHEMA_MISMATCH", [f"ONNX output rank mismatch: {out_ranks}"]

    max_w = int(manifest.get("max_validated_window_beats", 512))
    ov_w = int(manifest.get("window_overlap_beats", 128))
    if ov_w >= max_w:
        ov_w = max(16, max_w // 4)

    bundle = _LoadedModelBundle(
        model_dir=mdir,
        session=sess,
        manifest=manifest,
        feature_config=feature_cfg,
        label_map=label_map,
        calibration=calibration,
        thresholds=thresholds,
        model_sha256=model_sha,
        model_version=str(manifest.get("model_version") or manifest.get("version") or "unknown"),
        license_tier=license_tier,
        input_names=in_names,
        output_names=out_names,
        has_pos_input=has_pos_input,
        is_calibrated=is_calibrated,
        calibration_version=cal_ver,
        same_segment_id=inv_pw["same_segment"],
        same_section_id=inv_pw["same_section"],
        diff_section_id=inv_pw["different_section"],
        node_id_to_porgan=node_id_to_porgan,
        max_window_beats=max_w,
        overlap_beats=ov_w,
        has_metrical_input=has_metrical_input,
        metrical_dim=metrical_dim,
        boundary_alignment=boundary_alignment,
    )
    with _CACHE_LOCK:
        _SESSION_CACHE[cache_key] = bundle
    return bundle, None, warnings


# ---------------------------------------------------------------------------
# Pure-NumPy 22,050 Hz Source Audio Decoder, Safe Downmix & Polyphase Resampler
# ---------------------------------------------------------------------------


def _downmix_safe_np(audio_ch_first: Any, np: Any) -> Any:
    """Energy-preserving, phase-cancellation-safe downmix matching porgan_ml/features.py."""
    arr = np.asarray(audio_ch_first, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    n_ch = int(arr.shape[0])
    if n_ch == 1:
        return arr[0]
    if n_ch == 2:
        l_ch, r_ch = arr[0], arr[1]
        inv_s2 = np.float32(1.0 / math.sqrt(2.0))
        mid = (l_ch + r_ch) * inv_s2
        side = (l_ch - r_ch) * inv_s2
        rms_mid = float(np.sqrt(np.mean(mid * mid) + 1e-12))
        rms_side = float(np.sqrt(np.mean(side * side) + 1e-12))
        if rms_mid < 0.35 * rms_side:
            target_rms = float(np.sqrt(0.5 * (np.mean(l_ch * l_ch) + np.mean(r_ch * r_ch)) + 1e-12))
            scale = np.float32(target_rms / max(rms_side, 1e-8))
            return (side * scale).astype(np.float32, copy=False)
        return mid.astype(np.float32, copy=False)

    energies = np.mean(arr * arr, axis=1)
    ref_idx = int(np.argmax(energies))
    ref = arr[ref_idx]
    signs = np.ones((n_ch, 1), dtype=np.float32)
    for c in range(n_ch):
        if float(np.dot(arr[c], ref)) < 0.0:
            signs[c, 0] = -1.0
    summed = np.sum(arr * signs, axis=0) / np.float32(math.sqrt(float(n_ch)))
    target_rms = float(np.sqrt(np.mean(energies) + 1e-12))
    cur_rms = float(np.sqrt(np.mean(summed * summed) + 1e-12))
    if cur_rms > 1e-8:
        summed = summed * np.float32(target_rms / cur_rms)
    return summed.astype(np.float32, copy=False)


def _decode_chunk_np(raw: bytes, afmt: int, nch: int, ba: int, bps: int, np: Any) -> Any:
    usable = len(raw) - (len(raw) % ba)
    if usable <= 0:
        return np.zeros((nch, 0), dtype=np.float32)
    if len(raw) != usable:
        raw = raw[:usable]
    if afmt == 3 and bps == 32:
        flat = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
    elif afmt == 3 and bps == 64:
        flat = np.frombuffer(raw, dtype="<f8").astype(np.float32)
    elif afmt == 1 and bps == 16:
        flat = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
    elif afmt == 1 and bps == 32:
        flat = np.frombuffer(raw, dtype="<i4").astype(np.float32) * np.float32(1.0 / 2147483648.0)
    elif afmt == 1 and bps == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        packed = np.zeros((b.shape[0], 4), dtype=np.uint8)
        packed[:, 1:4] = b
        flat = packed.view("<i4").ravel().astype(np.float32) * np.float32(1.0 / 2147483648.0)
    else:
        return np.zeros((nch, 0), dtype=np.float32)
    n_frames = flat.size // nch
    return flat[: n_frames * nch].reshape(n_frames, nch).T


def _kaiser_sinc_filter(up: int, down: int, np: Any, half_len_mult: int = 10, beta: float = 5.0) -> Any:
    max_rate = max(up, down)
    f_c = 1.0 / float(max_rate)
    half_len = half_len_mult * max_rate
    t = np.arange(-half_len, half_len + 1, dtype=np.float64)
    # Match scipy.signal.resample_poly Kaiser-windowed FIR design
    h = np.sinc(t * f_c) * np.kaiser(2 * half_len + 1, beta)
    h = h / np.sum(h) * float(up)
    return h.astype(np.float64)


def resample_poly_np(x: Any, sr_in: int, sr_out: int, np: Any) -> Any:
    """
    Pure-NumPy Kaiser-windowed polyphase rational resampler matching
    scipy.signal.resample_poly(x, up, down) without requiring scipy.
    Uses two-stage 2x decimation when sr_in >= 4 * sr_out (e.g. 96k -> 48k -> 22.05k).
    """
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.size == 0 or sr_in == sr_out:
        return x_arr
    if sr_in >= 4 * sr_out and sr_in % 2 == 0:
        half = resample_poly_np(x_arr, sr_in, sr_in // 2, np)
        return resample_poly_np(half, sr_in // 2, sr_out, np)

    g = math.gcd(int(sr_in), int(sr_out))
    up = int(sr_out) // g
    down = int(sr_in) // g
    if up == 1 and down == 1:
        return x_arr

    h = _kaiser_sinc_filter(up, down, np).astype(np.float32)
    half_len = (h.size - 1) // 2
    n_in = x_arr.size
    n_out = int(math.ceil(n_in * up / float(down)))

    # Fast path for exact integer decimation (e.g., 44100 -> 22050, 96000 -> 48000)
    if up == 1:
        pad = half_len
        xp = np.pad(x_arr, (pad, pad), mode="constant")
        out = np.zeros(n_out, dtype=np.float32)
        for k in range(h.size):
            hk = np.float32(h[k])
            if hk == 0.0:
                continue
            src = xp[k : k + n_out * down : down]
            out[: src.size] += hk * src
        return out

    # Exact general rational polyphase filterbank (e.g. 48000 -> 22050: up=147, down=320)
    phase_len = int(math.ceil(h.size / float(up)))
    h_pad = np.zeros(phase_len * up, dtype=np.float32)
    h_pad[: h.size] = h
    poly = h_pad.reshape(phase_len, up).T  # (up, phase_len)

    pad_l = phase_len
    pad_r = phase_len + down + 2
    xp = np.pad(x_arr, (pad_l, pad_r), mode="constant")

    m = np.arange(n_out, dtype=np.int64)
    u_idx = m * down + half_len
    q_idx = u_idx // up
    p_idx = u_idx % up

    out = np.zeros(n_out, dtype=np.float32)
    block = 32768
    for b0 in range(0, n_out, block):
        b1 = min(n_out, b0 + block)
        qb = q_idx[b0:b1]
        pb = p_idx[b0:b1]
        acc = np.zeros(b1 - b0, dtype=np.float32)
        for r in range(phase_len):
            idx_in = pad_l + qb - r
            acc += poly[pb, r] * xp[idx_in]
        out[b0:b1] = acc
    return out


def _add_to_sr_buf(
    buf_map: dict[int, Any],
    len_map: dict[int, int],
    sr_key: int,
    dst_off: int,
    mono_chunk: Any,
    gain: float,
    np: Any,
) -> None:
    if mono_chunk.size == 0 or gain == 0.0:
        return
    need = dst_off + int(mono_chunk.size)
    buf = buf_map.get(sr_key)
    if buf is None:
        cap = max(need, sr_key * 16)
        buf = np.zeros(cap, dtype=np.float32)
        buf_map[sr_key] = buf
    elif need > buf.size:
        new_cap = max(need, buf.size * 2)
        new_buf = np.zeros(new_cap, dtype=np.float32)
        cur_len = len_map.get(sr_key, 0)
        if cur_len > 0:
            new_buf[:cur_len] = buf[:cur_len]
        buf = new_buf
        buf_map[sr_key] = buf
    if gain == 1.0:
        buf[dst_off:need] += mono_chunk
    else:
        buf[dst_off:need] += mono_chunk * np.float32(gain)
    if need > len_map.get(sr_key, 0):
        len_map[sr_key] = need


def assemble_timeline_22k(
    normalized_items: list[dict[str, Any]],
    *,
    target_sr: int = ML_SAMPLE_RATE,
    sr_guard: Optional[int] = None,
) -> tuple[Any, int, list[str]]:
    """
    Decode original source audio files directly and assemble the DAW AudioRegion timeline
    at 22,050 Hz. Uses linearity of resampling (sum-first per sample rate, then resample
    each rate once) and chunked 16s streaming to stay fast & low-RAM on 96 kHz multitracks.
    Explicitly forbids any 8 kHz canonical buffer input.
    """
    if sr_guard is not None and int(sr_guard) == CANONICAL_SR:
        raise ValueError("8 kHz canonical stream is forbidden in the ML 22.05 kHz feature path.")

    np, _ = _lazy_import_ml()
    warnings: list[str] = []
    mix_by_sr: dict[int, Any] = {}
    len_by_sr: dict[int, int] = {}

    for item in normalized_items:
        wp = str(item.get("wav_path") or "")
        if not wp or not os.path.isfile(wp):
            continue
        resolved_path = ensure_readable_wav(wp) or wp
        regions = item.get("regions") or []
        try:
            with open(resolved_path, "rb") as f:
                parsed = _parse_wav_header(f)
                if parsed is None:
                    warnings.append(f"ML frontend skipped unsupported WAV header: {os.path.basename(wp)}")
                    continue
                afmt, nch, src_sr, ba, bps, data_off, data_sz = parsed
                total_frames = data_sz // ba
                if total_frames <= 0 or src_sr <= 0:
                    continue
                if src_sr <= CANONICAL_SR:
                    warnings.append(f"Source audio {os.path.basename(wp)} native SR={src_sr} Hz (<=8 kHz).")

                chunk_frames = max(src_sr, int(src_sr * 16))
                if regions:
                    active_regs = [r for r in regions if (not r.muted) and r.end_sec > r.start_sec + 1e-4]
                    for reg in active_regs:
                        stretch = float(reg.stretch_ratio) if getattr(reg, "stretch_ratio", 1.0) > 0.05 else 1.0
                        reg_dur = float(reg.end_sec - reg.start_sec)
                        gain = float(reg.gain_linear)
                        src_s = max(0.0, float(reg.source_offset_sec))
                        src_e = src_s + reg_dur * stretch
                        sf0 = max(0, min(total_frames, int(round(src_s * src_sr))))
                        sf1 = max(sf0, min(total_frames, int(round(src_e * src_sr))))
                        if sf1 <= sf0:
                            continue
                        if abs(stretch - 1.0) > 1e-3:
                            f.seek(data_off + sf0 * ba)
                            raw = f.read((sf1 - sf0) * ba)
                            chs = _decode_chunk_np(raw, afmt, nch, ba, bps, np)
                            if chs.shape[1] == 0:
                                continue
                            mono = _downmix_safe_np(chs, np)
                            if src_sr != target_sr:
                                mono = resample_poly_np(mono, src_sr, target_sr, np)
                            tgt_n = max(1, int(round(reg_dur * target_sr)))
                            if mono.size > 1:
                                xi = np.linspace(0.0, float(mono.size - 1), tgt_n)
                                mono = np.interp(xi, np.arange(mono.size, dtype=np.float64), mono).astype(np.float32)
                            dst_off = max(0, int(round(float(reg.start_sec) * target_sr)))
                            _add_to_sr_buf(mix_by_sr, len_by_sr, target_sr, dst_off, mono, gain, np)
                        else:
                            dst_base = max(0, int(round(float(reg.start_sec) * src_sr)))
                            cur = sf0
                            while cur < sf1:
                                nxt = min(sf1, cur + chunk_frames)
                                f.seek(data_off + cur * ba)
                                raw = f.read((nxt - cur) * ba)
                                chs = _decode_chunk_np(raw, afmt, nch, ba, bps, np)
                                if chs.shape[1] > 0:
                                    mono = _downmix_safe_np(chs, np)
                                    _add_to_sr_buf(mix_by_sr, len_by_sr, src_sr, dst_base + (cur - sf0), mono, gain, np)
                                cur = nxt
                else:
                    cur = 0
                    while cur < total_frames:
                        nxt = min(total_frames, cur + chunk_frames)
                        f.seek(data_off + cur * ba)
                        raw = f.read((nxt - cur) * ba)
                        chs = _decode_chunk_np(raw, afmt, nch, ba, bps, np)
                        if chs.shape[1] > 0:
                            mono = _downmix_safe_np(chs, np)
                            _add_to_sr_buf(mix_by_sr, len_by_sr, src_sr, cur, mono, 1.0, np)
                        cur = nxt
        except OSError as exc:
            warnings.append(f"ML frontend failed to read {os.path.basename(wp)}: {exc}")

    if not len_by_sr:
        return np.zeros(0, dtype=np.float32), target_sr, warnings

    resampled_parts: list[Any] = []
    max_len = 0
    for sr_k, n_k in len_by_sr.items():
        if n_k <= 0:
            continue
        seg = mix_by_sr[sr_k][:n_k]
        if sr_k != target_sr:
            seg = resample_poly_np(seg, sr_k, target_sr, np)
        resampled_parts.append(seg)
        if seg.size > max_len:
            max_len = int(seg.size)
    mix_by_sr.clear()

    if max_len <= 0:
        return np.zeros(0, dtype=np.float32), target_sr, warnings

    mix = np.zeros(max_len, dtype=np.float32)
    for part in resampled_parts:
        mix[: part.size] += part
    return mix, target_sr, warnings


def _hz_to_mel_slaney(freq: Any, np: Any) -> Any:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freq_arr = np.asarray(freq, dtype=np.float64)
    mels = (freq_arr - f_min) / f_sp
    mask = freq_arr >= min_log_hz
    if np.any(mask):
        mels = np.where(mask, min_log_mel + np.log(np.maximum(freq_arr, 1e-12) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: Any, np: Any) -> Any:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    m_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * m_arr
    mask = m_arr >= min_log_mel
    if np.any(mask):
        freqs = np.where(mask, min_log_hz * np.exp(logstep * (m_arr - min_log_mel)), freqs)
    return freqs


def build_slaney_mel_filterbank(
    sr: int = ML_SAMPLE_RATE,
    n_fft: int = ML_N_FFT,
    n_mels: int = ML_N_MELS,
    f_min: float = ML_F_MIN,
    f_max: float = ML_F_MAX,
    np: Any = None,
) -> Any:
    if np is None:
        np, _ = _lazy_import_ml()
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    m_lo = float(_hz_to_mel_slaney(f_min, np))
    m_hi = float(_hz_to_mel_slaney(f_max, np))
    mel_f = _mel_to_hz_slaney(np.linspace(m_lo, m_hi, n_mels + 2), np)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / np.maximum(fdiff[:-1, None], 1e-12)
    upper = ramps[2:] / np.maximum(fdiff[1:, None], 1e-12)
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def compute_slaney_log_mel_22k(
    y: Any,
    *,
    sr: int = ML_SAMPLE_RATE,
    n_fft: int = ML_N_FFT,
    hop_length: int = ML_HOP_LENGTH,
    n_mels: int = ML_N_MELS,
    f_min: float = ML_F_MIN,
    f_max: float = ML_F_MAX,
) -> Any:
    """
    Pure-NumPy Slaney log-Mel spectrogram matching:
    librosa.feature.melspectrogram(y=y, sr=22050, n_fft=1024, hop_length=256,
                                   n_mels=64, fmin=0, fmax=11025, power=2.0, center=True)
    followed by np.log(mel + 1e-6).
    """
    np, _ = _lazy_import_ml()
    y_arr = np.asarray(y, dtype=np.float32)
    pad = n_fft // 2
    y_pad = np.pad(y_arr, (pad, pad), mode="constant")
    if y_pad.size < n_fft:
        y_pad = np.pad(y_pad, (0, n_fft - y_pad.size), mode="constant")
    n_frames = 1 + (y_pad.size - n_fft) // hop_length

    # Periodic Hann window matching scipy.signal.get_window("hann", n_fft, fftbins=True)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))).astype(np.float32)
    fb = build_slaney_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, f_min=f_min, f_max=f_max, np=np)

    # Chunked strided rFFT keeps memory tiny even on 15-minute tracks
    log_mel = np.empty((n_mels, n_frames), dtype=np.float32)
    blk = 2048
    step = y_pad.strides[0]
    for f0 in range(0, n_frames, blk):
        f1 = min(n_frames, f0 + blk)
        cnt = f1 - f0
        sub = y_pad[f0 * hop_length :]
        frames = np.lib.stride_tricks.as_strided(
            sub, shape=(cnt, n_fft), strides=(hop_length * step, step), writeable=False
        )
        spec = np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = np.matmul(fb, power.T)
        log_mel[:, f0:f1] = np.log(mel + np.float32(1e-6))
    return log_mel


def extract_beat_centered_patches_np(
    log_mel: Any,
    tmap: TempoMap,
    *,
    sr: int = ML_SAMPLE_RATE,
    hop_length: int = ML_HOP_LENGTH,
    patch_frames: int = ML_PATCH_FRAMES,
    boundary_alignment: str = "midpoint",
) -> tuple[Any, Any, Any, Any, Any]:
    """
    Slice beat-centered log-Mel patches (N, 64, 128) strictly aligned to A0 BeatAnchors.
    Returns (patches, beat_times_sec, beat_positions_qn, boundary_times_sec, boundary_qns).
    """
    np, _ = _lazy_import_ml()
    anchors = get_canonical_beat_anchors(tmap)
    n_mels, n_frames = int(log_mel.shape[0]), int(log_mel.shape[1])
    half_l = patch_frames // 2
    half_r = patch_frames - half_l
    padded = np.pad(log_mel, ((0, 0), (half_l, half_r)), mode="edge")

    n_b = len(anchors)
    patches = np.empty((n_b, n_mels, patch_frames), dtype=np.float32)
    beat_times = np.empty(n_b, dtype=np.float64)
    beat_qns = np.empty(n_b, dtype=np.float64)

    for i, a in enumerate(anchors):
        t_s = float(a.time_sec)
        beat_times[i] = t_s
        beat_qns[i] = float(a.beat_position_qn)
        c_fr = max(0, min(n_frames - 1, int(round(t_s * sr / float(hop_length)))))
        patches[i] = padded[:, c_fr : c_fr + patch_frames]

    if boundary_alignment == "onbeat_entering":
        bound_times = beat_times[1:].copy()
        bound_qns = beat_qns[1:].copy()
    else:
        bound_times = 0.5 * (beat_times[:-1] + beat_times[1:])
        bound_qns = np.asarray([time_to_beat_position(float(t), tmap) for t in bound_times], dtype=np.float64)
    return patches, beat_times, beat_qns, bound_times, bound_qns


# ---------------------------------------------------------------------------
# Sliding-Window Execution with Global Beat Position & Seam Tapering
# ---------------------------------------------------------------------------


def _build_chunk_windows(n_beats: int, window_size: int, overlap: int) -> list[tuple[int, int]]:
    if n_beats <= window_size:
        return [(0, n_beats)]
    stride = max(1, window_size - overlap)
    wins: list[tuple[int, int]] = []
    s = 0
    while s + window_size < n_beats:
        wins.append((s, s + window_size))
        s += stride
    last_s = max(0, n_beats - window_size)
    if not wins or wins[-1][0] != last_s:
        wins.append((last_s, n_beats))
    return wins


def _window_taper_weights(s: int, e: int, n_total: int, overlap: int, np: Any) -> Any:
    length = e - s
    w = np.ones(length, dtype=np.float32)
    taper = min(max(4, overlap // 2), length // 3)
    if taper <= 0:
        return w
    ramp = (0.05 + 0.95 * (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, taper)))).astype(np.float32)
    if s > 0:
        w[:taper] = ramp
    if e < n_total:
        w[-taper:] = ramp[::-1]
    return w


def run_a3_inference(
    normalized_items: list[dict[str, Any]],
    tmap: TempoMap,
    *,
    model_dir: Optional[str] = None,
    allow_research_models: bool = False,
    require_calibration: bool = False,
    timeout_sec: float = 30.0,
    max_beats_hard_cap: int = 4096,
    precomputed_patches: Any = None,
    precomputed_beats: Optional[tuple[Any, Any, Any, Any]] = None,
    precomputed_mix_22k: Any = None,
    precomputed_metrical_feats: Any = None,
    sr_guard: Optional[int] = None,
    injected_session: Any = None,
) -> MLInferenceOutcome:
    """
    Execute A3 HybridStructureModel v2 on source audio aligned to A0 TempoMap.
    Always fails closed to MLInferenceOutcome(used=False, status='fallback', fallback_reason=...).
    """
    t0 = time.perf_counter()
    if sr_guard is not None and int(sr_guard) == CANONICAL_SR:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="INVALID_SAMPLE_RATE_8K",
            warnings=["8 kHz canonical stream is forbidden in ML inference path."],
        )

    eff_dir = model_dir or resolve_default_model_dir(allow_research_models=allow_research_models)
    if not eff_dir:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="MODEL_NOT_FOUND",
            warnings=["No compatible A3 model release bundle found; falling back to A0 DSP."],
        )

    bundle, err_reason, warns = validate_and_load_artifact_bundle(
        eff_dir,
        allow_research_models=allow_research_models,
        require_calibration=require_calibration,
    )
    if bundle is None:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason=err_reason or "MODEL_LOAD_FAILED",
            warnings=warns,
        )

    try:
        np, _ = _lazy_import_ml()
    except Exception:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="ORT_UNAVAILABLE",
            warnings=warns + ["numpy/onnxruntime unavailable; falling back to A0 DSP."],
        )

    # Feature extraction (from original source audio at 22,050 Hz, unless precomputed in tests/eval)
    try:
        if precomputed_patches is not None and precomputed_beats is not None:
            patches = np.asarray(precomputed_patches, dtype=np.float32)
            beat_times, beat_qns, bound_times, bound_qns = precomputed_beats
        else:
            if precomputed_mix_22k is not None:
                mix_22k = np.asarray(precomputed_mix_22k, dtype=np.float32)
                sr_22k = ML_SAMPLE_RATE
            else:
                mix_22k, sr_22k, dec_warns = assemble_timeline_22k(normalized_items, target_sr=ML_SAMPLE_RATE, sr_guard=sr_guard)
                warns.extend(dec_warns)
            if mix_22k.size < sr_22k * 2:
                return MLInferenceOutcome(
                    used=False,
                    status="fallback",
                    fallback_reason="INSUFFICIENT_BEATS",
                    warnings=warns + ["Decoded 22.05 kHz audio shorter than 2.0 s."],
                    model_version=bundle.model_version,
                    model_sha256=bundle.model_sha256,
                    license_tier=bundle.license_tier,
                )
            log_mel = compute_slaney_log_mel_22k(mix_22k, sr=sr_22k)
            patches, beat_times, beat_qns, bound_times, bound_qns = extract_beat_centered_patches_np(
                log_mel, tmap, boundary_alignment=bundle.boundary_alignment
            )
    except Exception as exc:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="INSUFFICIENT_BEATS" if isinstance(exc, ValueError) else "FEATURE_EXTRACTION_FAILED",
            warnings=warns + [f"ML feature extraction failed: {type(exc).__name__}: {exc}"],
            model_version=bundle.model_version,
            model_sha256=bundle.model_sha256,
            license_tier=bundle.license_tier,
        )

    n_beats = int(patches.shape[0])
    if n_beats < 2:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="INSUFFICIENT_BEATS",
            warnings=warns + [f"Need at least 2 beats for A3 inference (got {n_beats})."],
            model_version=bundle.model_version,
            model_sha256=bundle.model_sha256,
            license_tier=bundle.license_tier,
        )
    if n_beats > max_beats_hard_cap:
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="TOO_MANY_BEATS",
            warnings=warns + [f"Track has {n_beats} beats (> hard cap {max_beats_hard_cap}); falling back to A0 DSP."],
            model_version=bundle.model_version,
            model_sha256=bundle.model_sha256,
            license_tier=bundle.license_tier,
        )
    if not np.all(np.isfinite(patches)):
        return MLInferenceOutcome(
            used=False,
            status="fallback",
            fallback_reason="INVALID_INPUT_FEATURES",
            warnings=warns + ["Non-finite values in 22.05 kHz log-Mel patches."],
            model_version=bundle.model_version,
            model_sha256=bundle.model_sha256,
            license_tier=bundle.license_tier,
        )

    global_pos = (np.arange(n_beats, dtype=np.float32) / float(max(1, n_beats - 1))).astype(np.float32)
    metrical_feats: Any = None
    if bundle.has_metrical_input:
        m_dim = max(1, int(bundle.metrical_dim or 6))
        if precomputed_metrical_feats is not None:
            cand_mf = np.asarray(precomputed_metrical_feats, dtype=np.float32)
            if cand_mf.shape == (n_beats, m_dim):
                metrical_feats = cand_mf
        if metrical_feats is None:
            if m_dim == 6:
                from engine.dsp.beat_this_onnx import build_metrical_features

                anchors_mf = get_canonical_beat_anchors(tmap)
                if len(anchors_mf) == n_beats:
                    b_probs = np.asarray([float(a.confidence) for a in anchors_mf], dtype=np.float32)
                    db_probs = np.asarray(
                        [float(a.onset_strength) if a.is_downbeat else 0.05 for a in anchors_mf],
                        dtype=np.float32,
                    )
                    is_db = np.asarray([bool(a.is_downbeat) for a in anchors_mf], dtype=bool)
                    metrical_feats = build_metrical_features(beat_times, b_probs, db_probs, is_db)
            if metrical_feats is None or metrical_feats.shape != (n_beats, m_dim):
                metrical_feats = np.zeros((n_beats, m_dim), dtype=np.float32)
        if not np.all(np.isfinite(metrical_feats)):
            return MLInferenceOutcome(
                used=False,
                status="fallback",
                fallback_reason="INVALID_INPUT_FEATURES",
                warnings=warns + ["Non-finite values in metrical_feats."],
                model_version=bundle.model_version,
                model_sha256=bundle.model_sha256,
                license_tier=bundle.license_tier,
            )

    windows = _build_chunk_windows(n_beats, bundle.max_window_beats, bundle.overlap_beats)
    seam_beats: list[int] = []
    for k in range(len(windows) - 1):
        s_next = windows[k + 1][0]
        e_prev = windows[k][1]
        seam_beats.append((s_next + e_prev) // 2)

    out_io = (bundle.manifest.get("onnx_io") or {}).get("outputs") or {}
    nm_z = out_io.get("z_full", {}).get("name", "z_full")
    nm_pair = out_io.get("pairwise_logits", {}).get("name", "pairwise_logits")
    nm_bound = out_io.get("boundary_logits", {}).get("name", "boundary_logits")
    nm_sec = out_io.get("section_logits", {}).get("name", "section_logits")
    run_outputs = [nm_z, nm_pair, nm_bound, nm_sec]

    sess = injected_session if injected_session is not None else bundle.session

    b_acc = np.zeros(n_beats - 1, dtype=np.float64)
    b_wsum = np.zeros(n_beats - 1, dtype=np.float64)
    sec_acc = np.zeros((n_beats, 8), dtype=np.float64)
    z_acc: Optional[Any] = None
    n_wsum = np.zeros(n_beats, dtype=np.float64)
    adj_pair_acc = np.zeros((n_beats - 1, 3), dtype=np.float64)
    pairwise_windows: list[tuple[int, int, Any, Any]] = []

    t_infer = time.perf_counter()
    for ws, we in windows:
        if (time.perf_counter() - t_infer) > float(timeout_sec):
            return MLInferenceOutcome(
                used=False,
                status="fallback",
                fallback_reason="INFERENCE_TIMEOUT",
                warnings=warns + [f"A3 inference exceeded {timeout_sec:.1f}s timeout."],
                model_version=bundle.model_version,
                model_sha256=bundle.model_sha256,
                license_tier=bundle.license_tier,
            )

        feed = {"patches": patches[ws:we]}
        if bundle.has_pos_input:
            feed["pos"] = global_pos[ws:we]
        if bundle.has_metrical_input and metrical_feats is not None:
            feed["metrical_feats"] = metrical_feats[ws:we]

        try:
            outs = sess.run(run_outputs, feed)
        except Exception as exc:
            return MLInferenceOutcome(
                used=False,
                status="fallback",
                fallback_reason="INFERENCE_ERROR",
                warnings=warns + [f"ONNX inference error: {type(exc).__name__}: {exc}"],
                model_version=bundle.model_version,
                model_sha256=bundle.model_sha256,
                license_tier=bundle.license_tier,
            )

        z_w, pair_w, bound_w, sec_w = outs
        win_len = we - ws
        if (
            z_w.ndim != 2 or z_w.shape[0] != win_len
            or pair_w.shape != (win_len, win_len, 3)
            or bound_w.shape != (win_len - 1,)
            or sec_w.shape != (win_len, 8)
        ):
            return MLInferenceOutcome(
                used=False,
                status="fallback",
                fallback_reason="INVALID_OUTPUT_SHAPE",
                warnings=warns + [
                    f"Unexpected ONNX output shapes for window len={win_len}: "
                    f"z={z_w.shape}, pair={pair_w.shape}, bound={bound_w.shape}, sec={sec_w.shape}"
                ],
                model_version=bundle.model_version,
                model_sha256=bundle.model_sha256,
                license_tier=bundle.license_tier,
            )

        if not (
            np.all(np.isfinite(z_w))
            and np.all(np.isfinite(pair_w))
            and np.all(np.isfinite(bound_w))
            and np.all(np.isfinite(sec_w))
        ):
            return MLInferenceOutcome(
                used=False,
                status="fallback",
                fallback_reason="INVALID_OUTPUT_NAN",
                warnings=warns + ["Non-finite (NaN/Inf) values in A3 model outputs."],
                model_version=bundle.model_version,
                model_sha256=bundle.model_sha256,
                license_tier=bundle.license_tier,
            )

        # Stable softmax for pairwise (L, L, 3) and section (L, 8)
        p_shift = pair_w - np.max(pair_w, axis=-1, keepdims=True)
        p_exp = np.exp(p_shift)
        p_prob = p_exp / np.maximum(np.sum(p_exp, axis=-1, keepdims=True), 1e-12)
        # Symmetrize pairwise probabilities strictly (Section 3.3 / 5.2)
        p_prob = 0.5 * (p_prob + np.transpose(p_prob, (1, 0, 2)))

        s_shift = sec_w - np.max(sec_w, axis=-1, keepdims=True)
        s_exp = np.exp(s_shift)
        s_prob = s_exp / np.maximum(np.sum(s_exp, axis=-1, keepdims=True), 1e-12)

        w_node = _window_taper_weights(ws, we, n_beats, bundle.overlap_beats, np)
        w_mid = 0.5 * (w_node[:-1] + w_node[1:])

        if z_acc is None:
            z_acc = np.zeros((n_beats, int(z_w.shape[1])), dtype=np.float64)
        z_acc[ws:we] += z_w.astype(np.float64) * w_node[:, None]
        sec_acc[ws:we] += s_prob.astype(np.float64) * w_node[:, None]
        n_wsum[ws:we] += w_node.astype(np.float64)

        b_acc[ws : we - 1] += bound_w.astype(np.float64) * w_mid
        b_wsum[ws : we - 1] += w_mid.astype(np.float64)

        idx_adj = np.arange(win_len - 1)
        adj_p = p_prob[idx_adj, idx_adj + 1, :]  # (win_len - 1, 3)
        adj_pair_acc[ws : we - 1] += adj_p.astype(np.float64) * w_mid[:, None]

        same_seg_mat = p_prob[:, :, bundle.same_segment_id].astype(np.float16)
        same_sec_mat = np.clip(
            p_prob[:, :, bundle.same_segment_id] + p_prob[:, :, bundle.same_section_id],
            0.0,
            1.0,
        ).astype(np.float16)
        pairwise_windows.append((ws, we, same_sec_mat, same_seg_mat))

    assert z_acc is not None
    b_logits = (b_acc / np.maximum(b_wsum, 1e-8)).astype(np.float32)
    z_full = (z_acc / np.maximum(n_wsum[:, None], 1e-8)).astype(np.float32)
    sec_probs = (sec_acc / np.maximum(n_wsum[:, None], 1e-8)).astype(np.float32)
    adj_pair_probs = (adj_pair_acc / np.maximum(b_wsum[:, None], 1e-8)).astype(np.float32)

    b_probs, is_cal, cal_ver = apply_boundary_calibration_array(b_logits, bundle.calibration, np)
    if not bundle.is_calibrated:
        b_probs = None
        is_cal = False
        cal_ver = None

    anchors_db = get_canonical_beat_anchors(tmap)
    if len(anchors_db) == n_beats:
        beat_is_db = np.asarray([bool(a.is_downbeat) for a in anchors_db], dtype=bool)
    else:
        beat_is_db = np.zeros(n_beats, dtype=bool)

    return MLInferenceOutcome(
        used=True,
        status="used",
        fallback_reason=None,
        warnings=warns,
        model_version=bundle.model_version,
        model_sha256=bundle.model_sha256,
        license_tier=bundle.license_tier,
        calibration_version=cal_ver,
        is_calibrated=is_cal,
        thresholds=bundle.thresholds,
        max_window_beats=bundle.max_window_beats,
        overlap_beats=bundle.overlap_beats,
        beat_times_sec=beat_times,
        beat_positions_qn=beat_qns,
        boundary_times_sec=bound_times,
        boundary_qns=bound_qns,
        boundary_logits=b_logits,
        boundary_probs=b_probs,
        adj_pair_probs=adj_pair_probs,
        section_probs=sec_probs,
        z_full=z_full,
        seam_beats=seam_beats,
        pairwise_windows=pairwise_windows,
        same_segment_id=bundle.same_segment_id,
        same_section_id=bundle.same_section_id,
        diff_section_id=bundle.diff_section_id,
        node_id_to_porgan=bundle.node_id_to_porgan,
        runtime_sec=round(time.perf_counter() - t0, 4),
        used_pos_input=bundle.has_pos_input,
        used_metrical_input=bundle.has_metrical_input,
        boundary_alignment=bundle.boundary_alignment,
        beat_is_downbeat=beat_is_db,
    )
