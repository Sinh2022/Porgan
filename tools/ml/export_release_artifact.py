"""
Re-export HybridStructureModel v2 with explicit global `pos` ONNX input
and emit a complete Section 3.4 10-file release artifact bundle.

Usage (via training venv containing torch/safetensors/onnx/onnxruntime):
  python tools/ml/export_release_artifact.py \
      --src-ckpt path/to/hybrid_a3_best.safetensors \
      --src-meta-dir path/to/old_artifact_dir \
      --out-dir artifacts/models/porgan_structure_ml/research/v0.2.0 \
      --lane research_only \
      --version v0.2.0 \
      --git-sha <sha>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors.torch import load_file


class OnnxHybridWrapper(nn.Module):
    """
    Zero-parameter wrapper around HybridStructureModel v2 exposing global beat position
    `pos: float32[n_beats]` so 512-beat sliding windows preserve true global song position.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        patches: torch.Tensor,
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.model.encoder(patches)
        return self.model.forward_from_embeddings(
            enc["z_coarse"], enc["z_refined"], enc["z_full"], pos_override=pos
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def write_checksums(pkg_dir: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            rel = p.relative_to(pkg_dir).as_posix()
            dg = sha256_file(p)
            entries[rel] = dg
            lines.append(f"{dg}  {rel}")
    (pkg_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entries


def export_two_input_onnx(model: nn.Module, out_onnx: Path, opset: int = 18) -> dict[str, Any]:
    wrapper = OnnxHybridWrapper(model).eval()
    dummy_p = torch.randn(32, 64, 128, dtype=torch.float32)
    dummy_pos = torch.linspace(0.0, 1.0, 32, dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_p, dummy_pos),
        str(out_onnx),
        input_names=["patches", "pos"],
        output_names=["z_full", "pairwise_logits", "boundary_logits", "section_logits"],
        dynamic_axes={
            "patches": {0: "n_beats"},
            "pos": {0: "n_beats"},
            "z_full": {0: "n_beats"},
            "pairwise_logits": {0: "n_beats", 1: "n_beats"},
            "boundary_logits": {0: "n_beats_minus_1"},
            "section_logits": {0: "n_beats"},
        },
        opset_version=opset,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    cases = [
        (16, 0.0, 1.0),
        (64, 0.25, 0.75),  # shifted global position simulating middle chunk!
        (512, 0.30, 0.68),
    ]
    max_diff = 0.0
    max_diff_small = 0.0
    max_mean_diff = 0.0
    per_case: list[dict[str, Any]] = []
    for n_b, p0, p1 in cases:
        x = torch.randn(n_b, 64, 128, dtype=torch.float32)
        pos = torch.linspace(p0, p1, n_b, dtype=torch.float32)
        with torch.inference_mode():
            pt_outs = [t.numpy() for t in wrapper(x, pos)]
        ort_outs = sess.run(None, {"patches": x.numpy(), "pos": pos.numpy()})
        cd = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
        cm = max(float(np.mean(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
        max_diff = max(max_diff, cd)
        max_mean_diff = max(max_mean_diff, cm)
        if n_b <= 64:
            max_diff_small = max(max_diff_small, cd)
        per_case.append({
            "n_beats": n_b,
            "pos_range": [p0, p1],
            "max_abs_diff": round(cd, 8),
            "mean_abs_diff": round(cm, 8),
        })

    if max_diff_small > 1e-4 or max_mean_diff > 1e-4 or max_diff > 1e-3:
        raise RuntimeError(
            f"2-input ONNX parity failed: max_small={max_diff_small}, max_mean={max_mean_diff}, max_512={max_diff}"
        )

    return {
        "opset": opset,
        "max_abs_diff": round(max_diff, 8),
        "max_abs_diff_le64": round(max_diff_small, 8),
        "max_mean_abs_diff": round(max_mean_diff, 8),
        "cases": per_case,
        "inputs": {
            "patches": {"name": "patches", "dtype": "float32", "shape": ["n_beats", 64, 128]},
            "pos": {"name": "pos", "dtype": "float32", "shape": ["n_beats"]},
        },
        "outputs": {
            "z_full": {"name": "z_full", "dtype": "float32", "shape": ["n_beats", 128]},
            "pairwise_logits": {"name": "pairwise_logits", "dtype": "float32", "shape": ["n_beats", "n_beats", 3]},
            "boundary_logits": {"name": "boundary_logits", "dtype": "float32", "shape": ["n_beats_minus_1"]},
            "section_logits": {"name": "section_logits", "dtype": "float32", "shape": ["n_beats", 8]},
        },
    }


def build_label_map_payload() -> dict[str, Any]:
    return {
        "label_map_version": "porgan_ml_label_map_v1",
        "pairwise_id_to_class": {
            "0": "same_segment",
            "1": "same_section",
            "2": "different_section",
        },
        "node_id_to_label": {
            "0": "INTRO",
            "1": "VERSE",
            "2": "PRE",
            "3": "CHORUS",
            "4": "BRIDGE",
            "5": "OUTRO",
            "6": "INSTRUMENTAL",
            "7": "TRANSITION",
        },
        "node_to_porgan_taxonomy": {
            "0": "INTRO",
            "1": "VERSE",
            "2": "PRE",
            "3": "CHORUS",
            "4": "BRIDGE",
            "5": "OUTRO",
            "6": "INSTRUMENTAL",
            "7": "TRANSITION",
        },
        "porgan_taxonomy_11": [
            "INTRO", "VERSE", "PRE", "CHORUS", "POST", "BRIDGE",
            "FINAL CHORUS", "OUTRO", "INSTRUMENTAL", "TRANSITION", "UNKNOWN",
        ],
        "node_head_enabled_default": False,
        "node_head_note": "Auxiliary diagnostic only; A0 DSP remains semantic authority until Macro-F1 beats A0.",
    }


def default_thresholds_payload() -> dict[str, Any]:
    return {
        "thresholds_version": "default_priors_v1",
        "tuned_on_split": "uncalibrated_prior",
        "fusion_profiles": {
            "single_mix": {
                "weights": {
                    "w_ml": 0.30, "w_pair": 0.15, "w_cont": 0.20, "w_bar": 0.10,
                    "w_role": 0.00, "w_chroma": 0.10, "w_phrase": 0.15,
                },
                "min_nms_qn": 4.0,
                "dp_penalty": 0.85,
                "dp_nov_bonus": 1.65,
            },
            "multistem": {
                "weights": {
                    "w_ml": 0.15, "w_pair": 0.10, "w_cont": 0.10, "w_bar": 0.10,
                    "w_role": 0.35, "w_chroma": 0.00, "w_phrase": 0.20,
                },
                "min_nms_qn": 4.0,
                "dp_penalty": 0.85,
                "dp_nov_bonus": 1.65,
            },
            "conservative": {
                "weights": {
                    "w_ml": 0.20, "w_pair": 0.10, "w_cont": 0.15, "w_bar": 0.15,
                    "w_role": 0.10, "w_chroma": 0.10, "w_phrase": 0.20,
                },
                "min_nms_qn": 4.0,
                "dp_penalty": 0.95,
                "dp_nov_bonus": 1.50,
            },
        },
        "pairwise_upgma": {
            "blend_weight_default": 0.20,
            "min_coverage_ratio": 0.50,
            "min_physical_sim_floor": 0.35,
            "rms_diff_hard_guard_db": 4.0,
        },
        "semantic_blend_lambda": 0.0,
    }


def export_bundle(
    *,
    research_repo_root: Path,
    src_ckpt: Path,
    src_meta_dir: Path,
    out_dir: Path,
    model_version: str,
    license_tier: str,
    git_sha: str,
    max_validated_window_beats: int = 512,
    window_overlap_beats: int = 128,
    calibration_override: dict[str, Any] | None = None,
    thresholds_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    old_manifest = json.loads((src_meta_dir / "manifest.json").read_text(encoding="utf-8")) if (src_meta_dir / "manifest.json").is_file() else {}
    old_fcfg = json.loads((src_meta_dir / "feature_config.json").read_text(encoding="utf-8")) if (src_meta_dir / "feature_config.json").is_file() else {}
    old_ds = json.loads((src_meta_dir / "dataset_manifest.json").read_text(encoding="utf-8")) if (src_meta_dir / "dataset_manifest.json").is_file() else {}
    old_metrics = json.loads((src_meta_dir / "metrics.json").read_text(encoding="utf-8")) if (src_meta_dir / "metrics.json").is_file() else {}
    old_cal = json.loads((src_meta_dir / "calibration.json").read_text(encoding="utf-8")) if (src_meta_dir / "calibration.json").is_file() else {}
    sys.path.insert(0, str(research_repo_root))
    sys.path.insert(0, str(research_repo_root / "tools" / "training"))
    from porgan_ml.encoders import HybridStructureModel, MLevelEncoder

    enc = MLevelEncoder()
    model = HybridStructureModel(enc, ssm_channels=24, ssm_dilations=(1, 2, 4, 8, 16, 32), max_beats=1500)
    sd = load_file(str(src_ckpt))
    model.load_state_dict(sd, strict=True)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    onnx_io = export_two_input_onnx(model, onnx_path, opset=18)
    onnx_sha = sha256_file(onnx_path)

    fcfg = {
        "sample_rate": 22050,
        "n_mels": 64,
        "n_fft": 1024,
        "hop_length": 256,
        "f_min": 0.0,
        "f_max": 11025.0,
        "patch_frames": 128,
        "mel_norm": "slaney",
        "htk": False,
        "center": True,
        "pad_mode": "constant",
        "beat_centering": "center_frame=round(time_sec*sr/hop_length)",
        "embedded_input_normalization": True,
        "patch_duration_sec": round(128 * 256 / 22050.0, 4),
    }
    if old_fcfg.get("sample_rate") == 22050:
        fcfg.update({k: v for k, v in old_fcfg.items() if k in fcfg})

    if calibration_override is not None:
        cal_payload = dict(calibration_override)
        cal_payload["model_sha256"] = onnx_sha
    else:
        t_val = float(old_cal.get("temperature", 1.0)) if old_cal else 1.0
        cal_payload = {
            "calibration_version": f"legacy_temp_T{t_val:.2f}_unverified",
            "method": "temperature",
            "parameters": {"temperature": t_val},
            "model_sha256": onnx_sha,
            "note": "Initial copied temperature; replace with validation-only Platt fit through production inference pipeline.",
            "val_before": old_cal.get("val_before", {}),
            "val_after": old_cal.get("val_after", {}),
        }

    thresholds_payload = dict(thresholds_override) if thresholds_override is not None else default_thresholds_payload()
    ds_digest = hashlib.sha256(json.dumps(old_ds, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    training_report = {
        "model_version": model_version,
        "source_commit_sha": git_sha,
        "training_run_mode": old_manifest.get("training_run_mode", "unknown"),
        "seeds": old_manifest.get("seeds", []),
        "best_val_seed": old_manifest.get("best_val_seed"),
        "framework_versions": old_manifest.get("framework_versions", {}),
        "hardware": old_manifest.get("hardware", ""),
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    eval_report = {
        "model_version": model_version,
        "comparison_table": old_metrics.get("comparison_table", {}),
        "a3_multiseed_stats": old_metrics.get("a3_multiseed_stats", {}),
        "per_domain_metrics": old_metrics.get("per_domain_metrics", {}),
    }
    manifest = {
        "model_id": "porgan_structure_ml",
        "model_version": model_version,
        "architecture_version": "hybrid_a3_v2",
        "git_commit_sha": git_sha,
        "build_date_utc": datetime.now(timezone.utc).isoformat(),
        "onnx_opset": 18,
        "model_sha256": onnx_sha,
        "onnx_io": onnx_io,
        "feature_config": fcfg,
        "encoder_dims": {"embedding_dim": 128, "coarse_dim": 64, "refined_dim": 64, "ssm_channels": 24},
        "max_validated_window_beats": max_validated_window_beats,
        "window_overlap_beats": window_overlap_beats,
        "padding_policy": "edge_pad_mel_frames_and_boundary_midpoint_alignment",
        "position_encoding_convention": "global_normalized_idx_over_N_minus_1",
        "label_map_version": "porgan_ml_label_map_v1",
        "pairwise_class_ids": {"same_segment": 0, "same_section": 1, "different_section": 2},
        "calibration_method": cal_payload.get("method"),
        "calibration_version": cal_payload.get("calibration_version"),
        "threshold_profile": thresholds_payload.get("thresholds_version"),
        "supported_input_modes": ["single_mix", "multistem", "conservative"],
        "dataset_manifest_digest": ds_digest,
        "split_counts": old_ds.get("split_counts", {}),
        "seeds": old_manifest.get("seeds", []),
        "best_val_seed": old_manifest.get("best_val_seed"),
        "license_tier": license_tier,
    }

    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "feature_config.json").write_text(json.dumps(fcfg, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(json.dumps(build_label_map_payload(), indent=2), encoding="utf-8")
    (out_dir / "calibration.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")
    (out_dir / "dataset_manifest.json").write_text(json.dumps(old_ds, indent=2), encoding="utf-8")
    (out_dir / "training_report.json").write_text(json.dumps(training_report, indent=2), encoding="utf-8")
    (out_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    write_checksums(out_dir)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-repo", default=r"D:\Porgan Train")
    ap.add_argument("--src-ckpt", required=True)
    ap.add_argument("--src-meta-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--lane", required=True, choices=["research_only", "internal_only", "commercial_candidate"])
    ap.add_argument("--git-sha", required=True)
    ap.add_argument("--max-window", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=128)
    args = ap.parse_args()

    m = export_bundle(
        research_repo_root=Path(args.research_repo),
        src_ckpt=Path(args.src_ckpt),
        src_meta_dir=Path(args.src_meta_dir),
        out_dir=Path(args.out_dir),
        model_version=args.version,
        license_tier=args.lane,
        git_sha=args.git_sha,
        max_validated_window_beats=args.max_window,
        window_overlap_beats=args.overlap,
    )
    print(json.dumps({"exported": args.out_dir, "onnx_sha256": m["model_sha256"], "max_abs_diff": m["onnx_io"]["max_abs_diff"]}, indent=2))


if __name__ == "__main__":
    main()
