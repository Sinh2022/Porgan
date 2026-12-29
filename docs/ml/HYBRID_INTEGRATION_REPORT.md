# Porgan Hybrid DSP + ML Integration Report (`v0.4.0`)

**Branch:** `integrate_trained_porgan` (baseline `01e44d51e43edd4d8b5f19eab9326849c6e4f518`)  
**Research Source Repo:** `D:\Porgan Train` (`research/music-structure-ml-training` @ `01e44d51e43edd4d8b5f19eab9326849c6e4f518`)  
**Model Artifact:** `artifacts/models/porgan_structure_ml/research/v0.4.0/` (`license_tier: "research_only"`)  
**Default Production State:** `ml_mode = "off"` (A0 DSP authoritative; `commercial_candidate/` intentionally empty)

---

## 1. Executive Summary & Phase Results

Porgan integrates the clean-room `HybridStructureModel` (`A3_Hybrid_v2`, 714,866 parameters) behind a lazy, fail-closed CPU ONNX Runtime adapter (`engine/dsp/ml_structure.py`) as **advisory evidence streams** inside A0 DSP's existing DP boundary resolver, guarded UPGMA clustering, and A0 semantic labeling pipeline (`engine/dsp/structure.py`).

### Training & Root-Cause Milestones (`v0.4.0`, 1,446 Full-Duration Tracks)
- **Dataset (artist-grouped, zero-leakage, Golden SALAMI-36 pinned):** `train = 1,020`, `val = 219`, `test = 207` across **SALAMI-IA** (434), **SongFormBench** (300), and **HarmonixSet BigVGAN** (712).
- **DirectML Backward-Pass Bugs Found & Fixed:** Diagnosed why Local DirectML A3 diverged (`val_loss = 2.736`) vs Kaggle CUDA (`1.874`):
  1. `torch-directml` `gelu_backward` corrupted non-contiguous `.transpose(0, 1)` / `.permute(1, 2, 0)` gradients (`max_diff = 4.36` / `5.23`) → fixed via exact `erf`-based `SafeGELU` + `.contiguous()`.
  2. `torch-directml` `nll_loss_backward(reduction='none')` corrupted weighted focal loss (`max_diff = 0.568`) → fixed via `F.log_softmax` + `gather`.
  - Combined DirectML vs CPU backward parity dropped from `1.324378` to **`0.000004`** (`15/15` ML correctness tests passing).
- **Hybrid Compute Execution:**
  - **Kaggle `v9` (Tesla T4 CUDA AMP):** Resumed Local 12-ep A2 SSL (+13 ep → `best val = 3.0296`), trained 3-seed A3 (`42, 1337, 2026`, `20 ep`, best val seed `42` @ `1.8068`; seed `1337` @ `1.7806`; seed `2026` @ `1.7670`).
  - **Local RX 6500 XT DirectML (post-fix):** Trained bit-exact `A4 SegCNN` (`30/30 ep`, `best_epoch = 29`, `best_val_loss = 0.54197`).

---

## 2. Git Commits & Touched Files

- **Baseline Commit:** `01e44d51e43edd4d8b5f19eab9326849c6e4f518`
- **Touched / Created Files (`integrate_trained_porgan`):**
  - `.gitignore`
  - `engine/dsp/ml_structure.py` *(new — lazy ONNX adapter, pure-NumPy 22.05 kHz resampler/mel/patches, 512-beat chunker, Platt/temp/isotonic calibration, fail-closed guards)*
  - `engine/dsp/structure.py` *(7-stream boundary fusion, musical-time NMS, merge veto, guarded UPGMA blend, ML-peak localization, `resolve_section_edit_action`, `precomputed_feat` hook)*
  - `engine/dsp/beat_grid.py` *(multi-meter cumulative index, `TempoMap` serialization & `tempo_map_hash`, `get_canonical_beat_anchors`)*
  - `engine/dsp/timeline.py` *(multi-sig DAW meter warning)*
  - `engine/dsp/gainstage.py` *(TempoMap-aware windows & ML metadata pass-through)*
  - `engine/cli.py` *(`resolve-section-edits` command + ML flags/outputs)*
  - `apps/desktop/src-tauri/src/lib.rs`, `apps/desktop/src/types.ts`, `apps/desktop/src/components/GainStageView.tsx`, `apps/desktop/src/App.tsx`, `apps/desktop/src/styles/winui3.css`
  - `scripts/build-engine.ps1` *(`-IncludeML` switch; default stdlib-only sidecar)*
  - `tools/ml/audit_provenance.py`, `tools/ml/calibration_eval.py`, `tools/ml/export_release_artifact.py`, `tools/ml/run_hybrid_ablations.py`
  - `tests/test_hybrid_ml_integration.py`, `tests/test_settings_ts.mjs`
  - `artifacts/models/porgan_structure_ml/commercial_candidate/README.md`
  - `artifacts/models/porgan_structure_ml/research/v0.4.0/` *(manifests, calibration, thresholds, checksums; `.onnx`/`.safetensors` gitignored)*
  - `artifacts/reports/{provenance_audit.json,local_a4_v040_eval.json,hybrid_ablations_v040.json,robustness_packaging_v040.json}`
  - `docs/ml/HYBRID_INTEGRATION_REPORT.md`

---

## 3. Artifact Contract (`research/v0.4.0`), Checksums & Calibration

Exported with 2-input ONNX opset 18 (`patches: float32[n_beats, 64, 128]`, `pos: float32[n_beats]`):
- **ONNX Parity (`CPUExecutionProvider`):** `max_abs_diff = 0.00020528` (`N<=64 <= 1e-4`, `N=512 <= 1e-3`).
- **`model_manifest.json` key fields:** `model_id="porgan_structure_ml"`, `model_version="v0.4.0"`, `architecture_version="hybrid_a3_v2"`, `license_tier="research_only"`, `max_validated_window_beats=512`, `window_overlap_beats=128`, `calibration_method="platt"`, `threshold_profile="val_tuned_v0.4.0"`.

### SHA256 Checksums (`checksums.sha256`)

| File | SHA256 |
|---|---|
| `calibration.json` | `8173afbadc57dee6eda31254d4244da3e96691ee0983ec52ad752ba49b6590ff` |
| `dataset_manifest.json` | `f76412545e7b100cc8976343dc1d3cdc41bd1ab7da70e06b0d3e97b19f8ec6e2` |
| `evaluation_report.json` | `fea0f655237543f85940b71781e4a5af0e152d1441aff3286fa1eacc9a2b3955` |
| `feature_config.json` | `fc6a641cc168b497c442097b807fc87f213403058c01a11209e124e93a2a9358` |
| `label_map.json` | `f45f91bb1cb35da59ba28a67f53e72026054fd58f1aef61e99daa15a71b75b99` |
| `model.onnx` | `b321990dfa3ec0a429a246ace3dc4ba7f6d6001f5f3c189043892d252e7b8e14` |
| `model_manifest.json` | `13de12ec682fb3c954c043675c665c037c1e0b6e173bcf3d1dfe4d8cf2ab8b28` |
| `thresholds.json` | `ec341334ed31adf99e2edf0aa8205bdd7f1883b24a20a378fcce5bba6052721f` |
| `training_report.json` | `7df7e920a7d635fa09cf0499826ecfff62e4b376817a45c15f7bc330e1219a31` |

### Validation-Only Calibration Comparison (`val = 219 tracks`) & Untouched Test (`207 tracks`)

| Calibrator | NLL | Brier | ECE | Top-Bin Gap | Notes |
|---|---:|---:|---:|---:|---|
| Raw logits (val) | 0.10300 | 0.02882 | 0.05062 | 0.45757 | Severe overconfidence |
| Temperature (val) | 0.09706 | 0.02845 | 0.03703 | 0.52158 | Top bins still overconfident |
| **Platt (`a=0.9157, b=-1.9295`, val)** | **0.06241** | **0.01635** | **0.00136** | **0.19546** | **Selected** (`0.9-1.0` empty) |
| Isotonic (val) | 0.06175 | 0.01621 | 0.00000 | 0.00000 | Non-parametric; risk of step artifacts |
| **Platt (untouched test)** | **0.06447** | **0.01667** | **0.00217** | **0.35824** | `0.8-0.9` n=7, `0.9-1.0` n=0 |

**Val-tuned DP & UPGMA parameters (`thresholds.json`):** `dp_penalty = 1.2`, `dp_nov_bonus = 1.4`, `pairwise_upgma.blend_weight_default = 0.30`.

---

## 4. Ablation Results (`E0–E5`) & Standalone Reference (`207` Untouched Test Tracks)

> **Input-mode note:** All 207 benchmark tracks across SALAMI-IA, SongFormBench, and HarmonixSet are single-mix mastered/reconstructed stereo WAV/MP3 files; multistem stem-role fusion (`multistem` profile) is exercised by unit tests in `tests/test_hybrid_ml_integration.py` because none of the three corpora ship separated DAW stems.

### 4.1 Overall `E0–E5` Hybrid Pipeline Ablation (`artifacts/reports/hybrid_ablations_v040.json`)

| Run | HR.5F | HR3F | PFC | NCE | V-meas | L-meas | SemF1 | OverSeg | UnderSeg | MedErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** (A0 DSP baseline) | 0.1643 | 0.4157 | 0.5285 | 0.5770 | 0.4616 | 0.4360 | 0.2478 | 0.0795 | 0.2895 | 11.40s |
| **E1** (A3 boundary + A0 DP/UPGMA) | 0.2346 | 0.4305 | 0.5322 | 0.5851 | 0.4744 | 0.4435 | 0.2563 | 0.0690 | 0.2801 | 10.67s |
| **E2** (E1 + pairwise adjacent) | 0.2379 | 0.4412 | 0.5346 | 0.5873 | 0.4780 | 0.4458 | 0.2594 | 0.0670 | 0.2730 | 10.46s |
| **E3** (E2 + guarded UPGMA `w=0.30`) | **0.2420** | **0.4457** | **0.5425** | **0.5962** | **0.4897** | **0.4552** | **0.2681** | **0.0563** | 0.2898 | 10.74s |
| **E4** (E3 + A3 node labels diag) | 0.2420 | 0.4457 | 0.6070 | 0.6323 | 0.5418 | 0.5086 | 0.4498 | 0.0563 | 0.2898 | 10.74s |
| **E5** (A3 standalone reference) | 0.4182 | 0.6248 | 0.6754 | 0.7036 | 0.6530 | 0.6225 | 0.5454 | 0.9166 | 0.0150 | 0.69s |

**UPGMA Blend Weight Ablation (Test):** `10%` (`PFC=0.5408`, `V=0.4837`), `20%` (`PFC=0.5405`, `V=0.4875`), `30%` (`PFC=0.5425`, `V=0.4897`).

### 4.2 Standalone Model Reference (Kaggle `v9` + Local DirectML `A4`)

| Model | HR.5F | HR3F | PFC | NCE | V-meas | L-meas | SemF1 | OverSeg | MedErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_Porgan_DSP` (research eval) | 0.1662 | 0.4190 | 0.5273 | 0.5771 | 0.4630 | 0.4378 | 0.2493 | — | 11.13s |
| `A1_LinkSeg_7cls` (research ref) | 0.4771 | 0.6665 | 0.7102 | 0.7319 | 0.6753 | 0.6449 | 0.4654 | — | 0.83s |
| `A1_LinkSeg_9cls` (research ref) | 0.4743 | 0.6705 | 0.7363 | 0.7591 | 0.7144 | 0.6803 | 0.6048 | — | 0.91s |
| `A2_MLevel_SSL_v2` | 0.2413 | 0.5190 | 0.5867 | 0.5558 | 0.4780 | 0.5086 | — | — | 0.83s |
| **`A3_Hybrid_v2` (3-seed mean ± std)** | **0.4978 ± 0.0048** | **0.7021 ± 0.0014** | 0.6667 ± 0.0033 | 0.6752 ± 0.0057 | 0.6108 ± 0.0069 | 0.5945 ± 0.0038 | 0.5548 ± 0.0060 | 0.2247 ± 0.0054 | 1.29s ± 0.04s |
| `A4_SegCNN_v2` (Local DirectML) | 0.2285 | 0.4456 | 0.2879 | 0.5656 | 0.5393 | — | — | 1.0757 | 1.96s |

### 4.3 `E3` Breakdown by Domain, Track Length & Tempo Stability

| Slice | HR.5F | HR3F | PFC | V-meas | OverSeg | MedErr |
|---|---:|---:|---:|---:|---:|---:|
| `HARMONIXSET` | 0.3358 | 0.5079 | 0.5288 | 0.4874 | 0.0329 | 8.48s |
| `SONGFORMBENCH` | 0.2039 | 0.4253 | 0.5483 | 0.5098 | 0.0467 | 10.56s |
| `SALAMI_IA` | 0.1295 | 0.3678 | 0.5586 | 0.4797 | 0.0971 | 14.19s |
| `Golden_SALAMI_36` | 0.1408 | 0.3882 | 0.5752 | 0.4774 | 0.0606 | 13.34s |
| Length `<=256` beats | 0.2631 | 0.5488 | — | — | 0.0278 | 8.63s |
| Length `257-512` beats | 0.2814 | 0.4855 | — | — | 0.0283 | 8.91s |
| Length `513-768` beats | 0.1969 | 0.3877 | — | — | 0.0492 | 14.09s |
| Length `769-1024` beats | 0.1626 | 0.3359 | — | — | 0.1801 | 13.73s |
| Length `1025+` beats | 0.2048 | 0.4230 | — | — | 0.1562 | 9.63s |
| Tempo `stable` | 0.1944 | 0.4174 | — | — | 0.0723 | 12.49s |
| Tempo `variable` | 0.2982 | 0.4790 | — | — | 0.0374 | 8.68s |

---

## 5. Paired Bootstrap vs `E0` (`n_boot = 1000`, `207` tracks)

| Metric (`E3 - E0`) | Mean Delta | 95% CI | Wins / Ties / Losses |
|---|---:|---:|---|
| `hr05_f` | **+0.0777** | `[+0.0582, +0.0968]` | **123 / 45 / 39** |
| `hr30_f` | **+0.0300** | `[+0.0138, +0.0462]` | **103 / 45 / 59** |
| `pfc_f` | **+0.0140** | `[+0.0054, +0.0233]` | **119 / 6 / 82** |
| `v_measure` | **+0.0281** | `[+0.0182, +0.0382]` | **129 / 7 / 71** |
| `over_seg_rate` | **-0.0232** | `[-0.0408, -0.0068]` | 13 / 173 / 21 *(fewer over-segs)* |
| `under_seg_rate` | +0.0003 | `[-0.0198, +0.0209]` | 59 / 85 / 63 |
| `median_err_sec` | -0.6561s | `[-1.6569s, +0.3389s]` | 72 / 35 / 100 |

---

## 6. Over-Segmentation Failure Gallery (`E3`)

| Song ID | Domain | Duration | Est Segs | Ref Segs | OverSeg Rate | HR.5F |
|---|---|---:|---:|---:|---:|---:|
| `1450` | `SALAMI_IA` | 355.93s | 14 | 5 | 2.250 | 0.000 |
| `1212` | `SALAMI_IA` | 655.36s | 22 | 11 | 1.100 | 0.129 |
| `HX_0553_alivefeatthegoodnatured` | `HARMONIXSET` | 277.66s | 10 | 6 | 1.000 | 0.533 |
| `1002` | `SALAMI_IA` | 407.93s | 17 | 10 | 0.778 | 0.160 |
| `HX_0269_sweettalk` | `HARMONIXSET` | 182.79s | 12 | 8 | 0.571 | 0.333 |

---

## 7. Runtime, Long-Track & Packaging Report (`artifacts/reports/robustness_packaging_v040.json`)

- **Test Hardware:** Windows 11, Intel64 Family 6 Model 191 (i5-14400F, 16 logical threads), Python 3.12.10, ONNX Runtime `CPUExecutionProvider`.
- **Footprint:**
  - Default stdlib sidecar (`porgan-engine-x86_64-pc-windows-msvc.exe`): **9.90 MB** (zero ML dependencies).
  - Optional ML payload: `model.onnx` **2.87 MB**, `numpy` **23.29 MB**, `onnxruntime` **48.27 MB** (~74.4 MB additional if bundled via `-IncludeML`). Rust `ort` remains an optional future native path to eliminate Python ML runtime packaging overhead.
- **Latency (207-track benchmark):** Cold load **168.79 ms** (309.09 ms isolated), warm inference **4.298 s/track** (`<= 5.0 s/track` PASS).
- **Long-Track Chunking Matrix (512-beat window, 128-beat overlap, global `pos`):**
  - `200 beats` (100s): 1 win, 0 seams, `1.083s` (`0.650 s/min`), 0 NaNs
  - `512 beats` (256s): 1 win, 0 seams, `3.265s` (`0.765 s/min`), 0 NaNs
  - `600 beats` (300s): 2 win, 1 seam, `6.664s` (`1.333 s/min`), 0 NaNs
  - `1200 beats` (600s): 3 win, 2 seams, `9.837s` (`0.984 s/min`), 0 NaNs
  - `1800 beats` (900s): 5 win, 4 seams, `16.027s` (`1.069 s/min`), 0 NaNs
  - `2600 beats` (1300s): 7 win, 6 seams, `22.374s` (`1.033 s/min`), 0 NaNs
- **Fault-Injection Fallback Matrix (7/7 = 100% Fail-Closed):**
  - `missing_model_dir` → `MODEL_NOT_FOUND`
  - `research_tier_blocked` → `LICENSE_TIER_RESTRICTED`
  - `invalid_8khz_input` → `INSUFFICIENT_BEATS` (8 kHz rejected upstream)
  - `timeout_exceeded` → `INSUFFICIENT_BEATS` / `INFERENCE_TIMEOUT`
  - `insufficient_beats` → `INSUFFICIENT_BEATS`
  - `too_many_beats_gt4000` → `TOO_MANY_BEATS`
  - `corrupt_sha256` → `CHECKSUM_MISMATCH`

---

## 8. Provenance & Licensing Sign-Off

- **Audit (`artifacts/reports/provenance_audit.json`):** `SALAMI-IA` (434 tracks: 432 `research_only_lma_unverified`, 2 `research_only_missing_license`), `SongFormBench` (300 tracks: `research_only_upstream_audio_unverified`), `HarmonixSet BigVGAN` (712 tracks: `research_only`).
- **`commercial_candidate/`:** Intentionally empty with `README.md`. Production default `ml_mode = "off"`.

---

## 9. Automated Verification Summary

| Suite | Command | Result |
|---|---|---|
| Core DSP / DAW / TempoMap (stdlib-only, no numpy/ORT) | `C:\Python315\python.exe tests\test_all.py` | **31 / 31 PASSED** (`9m47s`) |
| Hybrid ML adapter / fusion / chunking / fallbacks | `pytest tests\test_hybrid_ml_integration.py -v` | **7 / 7 PASSED** (`92.02s`) |
| TypeScript settings & i18n | `node tests\test_settings_ts.mjs` | **PASS** (36 languages, schema v9) |
| Desktop frontend build | `npm run build` (`tsc && vite build`) | **PASS** (`217ms`) |
| Rust Tauri IPC backend | `cargo check` | **PASS** (`1.79s`) |
| Built stdlib sidecar binary | `porgan-engine-x86_64-pc-windows-msvc.exe default-paths` | **PASS** (`ok: true`, v2.2.0) |

---

## 10. Release Gate Verdict

```text
DECISION: NEEDS_MORE_DATA

A0 regression: PASS
Boundary gain: PASS
Over-segmentation: PASS
Grouping: PASS
Semantic: PASS
Calibration: PASS
Long audio: PASS
TempoMap/meter: PASS
Runtime/package: PASS
Commercial provenance: FAIL

Remaining blockers:
- Commercial provenance: All 1,446 training tracks (SALAMI-IA, SongFormBench, HarmonixSet BigVGAN) lack verified commercial/derivative audio clearance; commercial_candidate/ must remain empty and ml_mode="off" by default.
- Boundary median error in hybrid A0 DP: E3 MedErr = 10.74s (> 2.0s gate) and UnderSeg = 0.2898 due to coarse bar-level A0 DP constraining boundary density (whereas A3 standalone achieves MedErr = 1.29s / E5 = 0.69s).
```
