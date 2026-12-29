# Commercial Candidate Model Lane (Intentionally Empty)

This directory is intentionally kept **empty** (no ONNX weights or model artifacts shipped here).

## Why No Commercial Candidate Exists Yet

All three datasets used to train Porgan Structure ML (`v0.2.0`, `v0.3.0`, and `v0.4.0`) carry unresolved commercial/derivative audio licensing constraints:

1. **SALAMI-IA (434 tracks):** Although SALAMI annotations (`DDMAL/salami-data-public`) are CC0-1.0, the underlying Internet Archive Live Music Archive (LMA) concert recordings carry heterogeneous or non-commercial/share-alike/missing license metadata (`432` `research_only_lma_unverified`, `2` `research_only_missing_license` in `artifacts/reports/provenance_audit.json`).
2. **SongFormBench (300 tracks):** Upstream audio provenance (Harmonix/CN-Pop subsets) is unverified for commercial derivative model distribution (`research_only_upstream_audio_unverified`).
3. **HarmonixSet BigVGAN (712 tracks):** Synthetic/reconstructed BigVGAN audio from Harmonix annotations is restricted to `research_only`.

Because derivative weights trained on `research_only` audio cannot be shipped commercially, all trained bundles live under `artifacts/models/porgan_structure_ml/research/<version>/` with `license_tier: "research_only"`, and Porgan's default `ml_mode` remains `"off"` (A0 DSP authoritative).

A `commercial_candidate` bundle may only be promoted here after retraining from scratch on a corpus with 100% cleared commercial/derivative rights and passing all Section 11 release gates.
