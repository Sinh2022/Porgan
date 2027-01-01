# Changelog

All notable changes to **Porgan** are documented in this file.

## [2.3.0] - 2027-01-01

### Added
- **Hybrid DSP + ML Song Structure `v0.5.0` (`engine/dsp/beat_this_onnx.py`, `engine/dsp/ml_structure.py`, `artifacts/models/porgan_structure_ml/research/v0.5.0/`)**:
  - Integrated **`Beat This! small0`** ONNX neural beat/downbeat tracker paired with 3-input **`hybrid_a3_v3_metrical`** (`716,402` params, `metrical_dim=6`, `onbeat_entering` alignment, `research_only`, disabled by default).
  - Kept default sidecar stdlib-only; added `-IncludeML` / `-IncludeResearchModel` build switches in `scripts/build-engine.ps1` bundling `Beat This! small0` and encrypted `v0.5.0/model.onnx.enc` only (never plaintext `.onnx`).
- **Meter-Agnostic Downbeat-Anchored DP, Soft Relative Confidence & Idle Feedback Tracker (`engine/dsp/structure.py`, `engine/dsp/feedback_tracker.py`)**:
  - Dynamic 1-bar floor anchored to real downbeats (adapting natively to `3/4`, `6/8`, `4/4`, etc. instead of fixed 4/8-beat windows) with stem role bonuses strictly on downbeats.
  - Soft relative confidence arbitration ($\gamma = 1.5$, no hard cutoff) plus dynamic intra-track trust updates.
  - Idle background feedback scanner (runs only when Porgan is open, idle `>= 60s`, with no active job) comparing manual DAW marker edits against Porgan snapshots to update ML vs DSP trust weights and auto-stabilizing unchanged projects after 14 days.
- **Multitrack Reference/Full-Mix & FX Reverb/Delay Return Stem Filter (`engine/dsp/structure.py`)**:
  - Added pure-stdlib 2-stage `_filter_multitrack_noise_stems` (`enable_multitrack_stem_filter=True`): excludes reference/instrumental prints and reverb/delay return stems by name when `n_stems >= 5` (Stage 1) and unnamed full-mix tracks in `OTHER`/`FX BUS`/empty via 100 ms envelope Pearson correlation `> 0.88` with `act_frac > 0.85` when `n_work >= 6` (Stage 2), always retaining `>= 2` stems.
  - Verified on 3 real Nuendo projects: Pure A0 DSP mean `HR.5` `0.2963 → 0.3704 (+0.0741)` / `HR3` `0.5111 → 0.5497 (+0.0386)` / `PFC` `0.6486 → 0.6620` / `Sem` `0.6619 → 0.6824`; Hybrid `v0.5.0` mean `HR.5` `0.2099 → 0.4528 (+0.2429)` / `HR3` `0.4886 → 0.6371 (+0.1485)` / `PFC` `0.5746 → 0.6202` / `Sem` `0.5758 → 0.6627`.
- **AES-256-GCM In-RAM Model Vault & 3FA Verification (`engine/dsp/ml_vault.py`, `services/porgan-auth-worker/`, `VaultLicensePanel.tsx`)**:
  - Protects optional research ONNX models on disk (`model.onnx.enc`) and decrypts strictly in RAM after server-bound Personal Key + Email + Authenticator TOTP + 16-character Online OTP popup verification via Cloudflare Worker, sealed locally with Windows DPAPI + Ed25519 signatures.
- **Adaptive Background Beat-Grid, Evidence Inspector & Independent Marker Editing (`engine/dsp/beat_grid.py`, `GainStageView.tsx`)**:
  - Multi-meter `TempoMap` with variable-tempo badge, snap toggle (`auto` / `bar` / `beat` / `off`), raw boundary metadata, section confidence tiers, arrangement warnings, and Nuendo/Cubase marker reader (`read_nuendo_markers()`).
- **AIFF / Multi-Format Audio Import (`engine/dsp/audio_convert.py`)**, Pro-Audio Workstation UI polish, and standalone `tools/ml/ablate_a0_multitrack.py`.

### Fixed
- Fixed 96 kHz multitrack hang & ML timeout (sum-first 22.05 kHz resampling, NumPy CIC-3 decimation, FFT K-weighting, progress streaming).
- Fixed Nuendo/Cubase RIF2 `MRoot` gapped-ID track table resolution, nested `MFolderTrack` `tGgF` shift, multi-lane `MAutomationNode` / inline `PAudioClip` pointer shifting, and replaced marker `FAttributes` REF remapping.
- Fixed **`×`** track exclusion on `BusPreviewBoard` across both Organize and Create modes so excluded tracks are omitted cleanly from export instead of jumping into a Top-Level group.
- Fixed `structure.py` short-track fallback `label_source`, overlapping start-bar section guards, and `TempoSettings` copy for the default-off Hybrid ML lane.

## [2.2.0] - 2026-12-23

### Added
- **Streamlined Dual Workflows & Native DAW Templates (`engine/core/templates.py`, `DawTemplatesView.tsx`)**:
  - Focused navigation around **Create New Project** (from raw `.wav` stems) and a unified **Organize Project** workspace with **`Bus Organize`** and **`Gain-Staging`** tabs sharing the active project.
  - Added **DAW Templates** discovery (`list-templates` / `list_daw_templates`) scanning user/custom/pinned DAW templates on disk (`.npr`, `.cpr`, `.flp`, `.dawproject`, `.rpp`, `.als`, `.tracktionedit`, `.ardour`) so new multitrack projects inherit existing DAW routing, Control Room, and loaded VST/FX chains.
- **Centralized Settings Center (Schema v9, 9 Categories) & 36-Language Localization**:
  - Consolidated Settings into 9 focused categories (`General & Workflow`, `DAW & Export`, `Track Organization & Buses`, `Tempo & Analysis`, `Silence Cutting`, `Gain-Staging`, `DAW Compatibility`, `Network & Updates`, `Diagnostics & Maintenance`) with live Search & highlight jump, `Reset this category`, and `Reset All Settings` (preserving `Recent Projects` and custom template paths).
  - Converted `ConfigModal.tsx` (`Ctrl+,`) into a compact Quick Settings shortcut sharing the canonical `useSettingsStore` state (`idle` / `dirty` / `saving` / `saved` / `error` + Retry + atomic `settings.json.tmp` -> `settings.json` persistence with `settings.json.prev` rollback).
  - Hardened safety & validation: verified `.bak` backup before overwrite (aborting on backup failure) + final confirmation dialog, `check_dir_writable` pre-flight check, verified WAV copy count/bytes (`mtCopyAudio`), strict Python sidecar parameter validation, and safe numeric inputs preserving valid `0` values (`window_bars=0`, `fade_ms=0`, `fade_in_ms=0`, `align_window_sec=0`).
  - Exposed Gain-Staging advanced parameters (`min_gain_diff_db`, `phrase_hold_diff_db`, `fade_ms`), Silence pre/post padding (`pad_pre_sec`, `pad_post_sec`), and Custom Bus classifier keywords wired end-to-end into `engine/core/classifier.py` and `engine/cli.py`.
  - Added Import/Export settings with schema validation, `Restore previous settings`, sanitized Diagnostics Bundle export, and GitHub Issue/Log reporting.
  - Expanded UI localization from 2 to **36 popular world languages** (`en-US` default, including RTL layout support for Arabic, Hebrew, and Persian).
- **Multi-Stem Song Structure Detector & Native DAW Markers (`engine/dsp/structure.py`)**:
  - Automatically detects musical sections (`INTRO`, `VERSE`, `PRE`, `CHORUS`, `POST`, `BRIDGE`, `FINAL CHORUS`, `OUTRO`) snapped to bar/phrase boundaries using multi-stem Chroma, stem activity, bus role energy curves, Self-Similarity Matrix novelty, and Dynamic Programming segmentation.
  - Writes native markers across all supported DAWs: visible `MMarkerTrackEvent` ("SONG STRUCTURE") in Nuendo/Cubase, Playlist Time Markers in FL Studio, `MARKER` in REAPER, `<Locators>` in Ableton Live, `<Markers>` in DAWproject, `<MARKERTRACK>` in Waveform, and `<Locations>` in Ardour.
  - Added compact interactive **Song Structure Marker Strip** on `BusPreviewBoard` and toggle in `ConfigModal → Bus & Luồng chạy`.
- **Section-Aware 8-Bar Auto Gain-Staging (`engine/dsp/gainstage.py`)**:
  - Pure-Python ITU-R BS.1770-4 K-weighted Integrated Loudness (`0 VU = -18.0 LUFS`) and Sample Peak (`-8.0 dBFS` for transient Drum/Percussion tracks) with `-3.0 dBFS` safety ceiling.
  - Pattern-aligned 8-bar measurement windows that never cross section boundaries, plus **Phrase-First / Anti-Mid-Note-Slicing protection** (`±1.5 bar` independent per-track boundary shifting for cymbal rolls, strings pickups, and woodwind overhangs, `5.5 dB` continuous-chord hold, and converging post-merge) so steady or continuous sustained phrases are never chopped mid-note while dynamic tracks split cleanly with anti-click fades.
  - Upgraded `engine/dsp/silence.py` so cymbal/swell/fill tracks do not pull core drum tracks backward or bridge genuine mid-song silence gaps, and soft melodic tracks receive adaptive threshold & decay-tail protection.
  - Writes native Clip Gain in Nuendo/Cubase (`MAudioEvent` float32), REAPER (`VOLPAN`), Ableton (`SampleVolume`), DAWproject (`gain`), Waveform (`gain`), and Ardour (`scale-amplitude`).
  - Added post-create **Gain-Staging Prompt Modal** (`GainStagePromptModal.tsx`) and standalone **`Gain-Staging`** workspace (`GainStageView.tsx`) with Editable Marker Timeline and Per-Track Gain-Staging Preview Table.
  - Preserves `-4 dB` default clip gain headroom when Gain-Staging is not run.

### Fixed
- Rewrote `tail` `FNPath` entries in `_build_nuendo_from_template` so projects created from native Nuendo/Cubase templates point to the new output folder and document name instead of the template's original path.
- Drained `stderr` asynchronously in the Rust sidecar runner (`run_engine_command`) to prevent pipe deadlocks and surface Python tracebacks on unexpected engine exits.
- Fixed multi-file template pinning stale closures, case-insensitive path matching, read-only `.song` template guards, and ignored `Backup/`/`Audio/` subfolders during template discovery.
- Fixed Nuendo/Cubase `MMarkerTrackEvent` insertion offset so marker tracks are placed after `Stereo Out` rather than splitting base class tags.
- Fixed Nuendo/Cubase `_split_track_audio_events()` 3-slot fade-walker and fade DEF/REF reconciliation when processing tracks with pre-existing `MFadeIn`/`MFadeOut` objects or partial track selections.

---

## [2.1.0] - 2026-12-16

### Changed & Added
- **3-Stage Production Flow (`Import → Organize Bus → Export`)**:
  - Top bar: Project summary, WAV/Track count, BPM pill with `×2` / `÷2` octave toggle, Musical Key + Camelot badge, and source actions.
  - Middle workspace: Track/Audio selector with pointer-event drag-and-drop AND click/keyboard Bus Quick-Picker menu alongside a symmetrical 4×2 Bus matrix (`VOCAL BUS` enabled by default).
  - Bottom export deck: Live destination preview, inline validation alerts, single-row DAW chips, and dismissible Result Summary Banner with one-click Explorer reveal.
- **Tabbed `ConfigModal` (`Ctrl+,`)**: Moved DSP/Tempo/Silence presets, Bus/Workflow toggles, and Default Output settings out of the side column into a clean 3-tab Fluent dialog (`Tempo & Cắt im lặng`, `Bus & Luồng chạy`, `Thư mục xuất`).
- **Expanded 13-Family Instrument Taxonomy & Auto-Hide Empty Buses**:
  - Expanded built-in classification (`engine/core/classifier.py`) to 13 instrument families: `DRUM`, `PERCUSSION`, `BASS`, `GUITAR`, `KEY`, `SYNTH`, `STRINGS`, `BRASS`, `WOODWINDS`, `CHOIR`, `WORLD`, `FX`, and `VOCAL`.
  - Automatically hides empty built-in Buses on `BusPreviewBoard` (`Hiện tất cả` toggle + `N Bus trống đã ẩn` indicator) and omits empty Buses from all exported DAW projects.
- **Full Custom Bus Manager (Add, Rename, Custom Color, Enable/Disable)**:
  - Added `+ Thêm Bus` popover on `BusPreviewBoard` (create custom Buses with 14 curated color swatches or custom hex `<input type="color">`, or 1-click reveal hidden built-in Buses) plus direct card-header color dot picker and inline Bus renaming.
  - Added full Bus Manager list inside `ConfigModal → Bus & Luồng chạy` with live rename, color picker, enable/disable switches, custom Bus creation/deletion, and reset, wired end-to-end through Tauri, `engine/cli.py`, and all 8 DAW handlers.
- **High-Precision BPM & Musical Key Engine (`engine/dsp/tempo.py`, `engine/dsp/key_detect.py`)**:
  - Upgraded BPM estimator with duration-consensus dry stem filtering, 5 ms adaptive onset flux, FFT-accelerated autocorrelation, and `2:1` octave disambiguation.
  - Added pure-Python 4096-pt HPCP Key + Camelot detector with `A4` tuning calibration and bass/cadence weighting.
- **Honest DAW Capability Matrix & Accessibility**: Added DAW support matrix in Settings, per-entry Recent removal, `:focus-visible` outlines, `aria-label`s, and `prefers-reduced-motion` support.

---

## [2.0.0] - 2026-12-14

### Added
- **Tauri 2.0 + WinUI 3 Fluent Design 2 Desktop App**:
  - Native Windows 11 Dark Mica backdrop, custom frameless titlebar, and Fluent `NavigationView` sidebar (`Organize Project`, `Create from Multitrack`, `Recent`, `Settings`).
  - **Interactive Bus Preview Board**: Inspect all tracks grouped by Bus with DAW color stripes, search/filter, and reassign individual tracks to any Bus before exporting (`bus_override_scope`).
  - **Quick 1-Click Toggle**: Choose between reviewing the Bus Preview Board or immediately running organization on drag-and-drop.
  - **Multitrack Output Controls**: Dedicated Output Folder picker (defaulting to `Documents\Porgan Projects`), `Create Project Subfolder`, and `Copy WAVs into Audio/` option with live destination preview.
  - **Silence Cut Presets & Advanced Expander**: 3 one-click presets (*Natural*, *Standard*, *Tight*) plus collapsible advanced numeric controls.
  - **Persistent Settings & Recent Projects**: Automatically saved to `%APPDATA%\Porgan\settings.json`.
  - **Collapsible Log Drawer & Real-Time Step Progress**: Keeps the main workspace clean while preserving full diagnostic output on demand.
- **Headless Sidecar & Inspector**:
  - Added `engine/core/inspector.py` for fast read-only project/WAV inspection across all supported DAWs.
  - Added `engine/cli.py` UTF-8 JSON-Lines sidecar (`porgan-engine`) with real-time progress events.
- **Native Windows NSIS Installer**: Bundled via `tauri build` (`Porgan_2.0.0_x64-setup.exe`).

### Fixed
- Fixed Nuendo/Cubase `MRoot` track table pointer synchronization when `SilenceConfig(enabled=False)` and the first audio track remains first (`engine/daws/cubase_nuendo.py`).
- Cross-DAW audit fixes across FL Studio 25, Ableton Live, REAPER, DAWproject, Waveform, and Ardour (unnamed track fallback from audio clip filenames, duplicate-name safety, depth-aware REAPER block parsing).

---

## [1.0.0] - 2026-12-14

### Added
- **Automated 6-Bus + Vocal Organization**: Classifies tracks into `DRUM BUS`, `BASS BUS`, `GUITAR BUS`, `KEY BUS`, `STRINGS BUS`, `FX BUS`, and optional `VOCAL BUS` (top-level `VOCAL` by default), with Group Channel routing and child track/clip color synchronization.
- **Pure-Python Tempo Detection**: Auto-detects BPM from WAV multitrack stems and updates DAW projects still at factory default tempo (`120.0` / `130.0` BPM).
- **Group-Aligned, Tempo-Grid Snapped Silence Cutter**: Splits silent regions, aligns cut IN/OUT points across instruments in the same Bus, snaps boundaries to `bar` / `half_bar` / `beat` / `half_beat`, and writes native DAW Fade-In / Fade-Out curves.
- **8-DAW Multitrack Project Creator**: Generates ready-to-mix projects from raw WAV stems for Nuendo (`.npr`), Cubase (`.cpr`), FL Studio (`.flp`), Studio One / Bitwig (`.dawproject`), REAPER (`.rpp`), Ableton Live (`.als`), Tracktion Waveform (`.tracktionedit`), and Ardour / Mixbus (`.ardour`).
