<div align="center">

# Porgan

**Automated Multi-DAW Bus Folder Organizer, Hybrid DSP+ML Song Structure Markers, Auto Gain-Staging, BPM & Key Detector, Grid-Snapped Silence Cutter & Multitrack Project Creator**

[![Release](https://img.shields.io/badge/Release-v2.3.0-60CDFF?style=for-the-badge)](https://github.com/Sinh2022/Porgan/releases)
[![Tauri 2.0](https://img.shields.io/badge/Tauri-2.0-24C8DB?style=for-the-badge&logo=tauri&logoColor=white)](https://tauri.app/)
[![WinUI 3](https://img.shields.io/badge/UI-WinUI%203%20Fluent%202-0078D4?style=for-the-badge&logo=windows11&logoColor=white)](https://learn.microsoft.com/windows/apps/winui/winui3/)
[![Python](https://img.shields.io/badge/Engine-Python%203-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E9E6B?style=for-the-badge)](LICENSE)

**English** · [Tiếng Việt](docs/i18n/README.vi.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [简体中文](docs/i18n/README.zh-CN.md)

<br />

<img src="docs/images/app-v2-preview.png" alt="Porgan v2.2 — WinUI 3 Fluent Design + Tauri 2.0 Mica UI" width="880" />

</div>

---

## Overview

**Porgan** eliminates repetitive mixing prep across major DAWs. Drop an existing DAW project file **or** a folder of raw multitrack `.wav` stems, preview and fine-tune track assignments on the interactive **Bus Preview Board**, and export a cleanly organized, color-synced, tempo-detected, silence-trimmed session in seconds.

### Key Highlights

- **Interactive Bus Preview Board, Custom Bus Manager & Clean Track Exclusion** — Inspect every track grouped by Bus before exporting, **auto-hide empty Buses** (`Show All` toggle), **create custom Buses** (`+ Add Bus`), **rename & recolor any Bus** live on the card header or inside **`Settings → Track Organization & Buses`**, exclude unwanted tracks cleanly with **`×`** (omitted directly from export without moving to a Top-Level group) across both Organize and Create modes, filter by name, or drag-and-drop / quick-pick to reassign tracks across **all 8 DAW formats**.
- **Focused Dual-Workflow + Native DAW Templates** — Streamlined around **Create New Project** (from raw `.wav` / `.aiff` / multi-format stems) and a unified **Organize Project** workspace (**`Bus Organize`** + **`Gain-Staging`** tabs), paired with **Native DAW Templates** discovery (`engine/core/templates.py`, `DawTemplatesView.tsx`) so new projects can inherit your existing DAW routing, Control Room, and loaded VST/FX chains.
- **13 Instrument Mixing Buses (Auto-Cleared When Empty)** — Automatically classifies tracks into `DRUM`, `PERCUSSION`, `BASS`, `GUITAR`, `KEY`, `SYNTH`, `STRINGS`, `BRASS`, `WOODWINDS`, `CHOIR`, `WORLD`, `FX`, and `VOCAL`, creates Group/Folder Channels, routes outputs, and syncs child track & clip colors.
- **Auto-BPM Detection & Tempo Sync** — Pure-Python DSP (`engine/dsp/tempo.py`, `engine/dsp/key_detect.py`) detects song tempo and musical key (Camelot) from WAV stems and updates DAW projects still at factory default tempo (`120.0` / `130.0` BPM), with high-sample-rate (`96 kHz`) sum-first resampling support.
- **Multi-Stem Song Structure & Optional Hybrid DSP+ML (`v0.5.0`)** — Pure-Python A0 DSP (`engine/dsp/structure.py`) detects `INTRO`, `VERSE`, `PRE`, `CHORUS`, `POST`, `BRIDGE`, `FINAL CHORUS`, `OUTRO` (plus `INSTRUMENTAL`, `TRANSITION`, `UNKNOWN`) with an automatic **Multitrack Reference/Full-Mix & FX Reverb/Delay Return Stem Filter** (stdlib-only, active when `>= 5` stems), adaptive background beat-grid, confidence tiers, evidence inspector, and native DAW markers. An optional **`research_only` Hybrid ML lane (disabled by default)** pairs **`Beat This! small0`** neural downbeat tracking (`engine/dsp/beat_this_onnx.py`) with 3-input **`hybrid_a3_v3_metrical`** ONNX structure inference (`engine/dsp/ml_structure.py`), **Meter-Agnostic Downbeat-Anchored DP** (`3/4`, `6/8`, `4/4`, etc.), **Soft Relative Confidence Arbitration**, and an **Idle Background Feedback Tracker** (`engine/dsp/feedback_tracker.py`) that refines ML vs DSP trust weights from manual DAW marker edits.
- **Encrypted In-RAM Model Vault (AES-256-GCM + 3FA)** — Optional research ONNX weights are stored encrypted on disk (`model.onnx.enc`) and decrypted strictly in RAM (`engine/dsp/ml_vault.py`) only after server-bound Personal Key + Email + Authenticator TOTP + 16-character Online OTP verification (`services/porgan-auth-worker/`), sealed locally with Windows DPAPI + Ed25519 signatures.
- **Section-Aware Auto Gain-Staging (`-18 LUFS` / `-8 dBFS Peak`)** — Optional post-export prompt & integrated **`Gain-Staging`** tab (`engine/dsp/gainstage.py`) with ITU-R BS.1770-4 loudness metering, FFT K-weighting, 8-bar pattern windows, and **Phrase-Safe** anti-mid-note-slicing protection.
- **Group-Aligned, Tempo-Grid Snapped Silence Cutter** — Trims silent regions (`engine/dsp/silence.py`), aligns cut IN/OUT boundaries across instruments in the same Bus (so drum kit elements or layered guitars stay visually aligned), snaps cuts to musical grid (`1 Bar`, `1/2 Bar`, `1 Beat`, `1/2 Beat`), and writes **native DAW Fade-In / Fade-Out** curves.
- **Multitrack → New DAW Project Creator (Multi-Format Audio Import)** — Build brand-new organized projects from raw `.wav` (or `.aiff`/multi-format via `engine/dsp/audio_convert.py`) stems across **8 DAW formats** simultaneously (blank or from any native DAW template), with a dedicated **Output Folder picker**, optional **Project Subfolder**, and **Copy WAVs to `Audio/`** self-contained export.
- **Native Windows 11 Desktop Experience (36 Languages)** — Built on **Tauri 2.0** (Rust + WebView2 + native Dark/Light Mica + System Tray) and **WinUI 3 Fluent Design 2**, featuring a 9-category **Centralized Settings Center** (schema v9, atomic persistence, `.bak` backup verification, custom Bus keywords, advanced DSP parameters, diagnostics bundle, GitHub issue/log reporting) and **36 languages** (`en-US` default, including RTL).

---

## Standardized Bus Architecture & Colors

| Bus Group | Color | Example Track Keywords |
| :--- | :--- | :--- |
| **DRUM BUS** | `#E87A24` (Orange) | `Kick`, `Snare`, `Hihat`, `Toms`, `OH`, `Room`, `Cymbal`, `Rimshot`, `Drum Reverb` |
| **PERCUSSION BUS** | `#D97706` (Amber) | `Perc`, `Shaker`, `Tambourine`, `Conga`, `Bongo`, `Cajon`, `Timpani`, `Taiko`, `Cowbell` |
| **BASS BUS** | `#2E9E6B` (Green) | `Bass`, `Sub`, `808`, `Contrabass`, `Double Bass`, `Upright`, `Reese` |
| **GUITAR BUS** | `#3B82F6` (Blue) | `Guitar`, `AG`, `Clean`, `Crunch`, `Dist G`, `Lead`, `Strum`, `Riff` |
| **KEY BUS** | `#8B5CF6` (Violet) | `Piano`, `EP`, `Rhodes`, `Wurli`, `Keys`, `Organ`, `Clav`, `Mallet`, `Marimba` |
| **SYNTH BUS** | `#A855F7` (Purple) | `Synth`, `Pad`, `Arp`, `Pluck`, `SuperSaw`, `Acid`, `Drone`, `Atmos`, `Lead Synth` |
| **STRINGS BUS** | `#EC4899` (Pink) | `Strings`, `Violin`, `Viola`, `Cello`, `Harp`, `Spiccato`, `Pizzicato`, `Orch` |
| **BRASS BUS** | `#F59E0B` (Gold) | `Brass`, `Trumpet`, `Trombone`, `French Horn`, `Tuba`, `Flugelhorn` |
| **WOODWINDS BUS** | `#06B6D4` (Cyan) | `Woodwinds`, `Flute`, `Clarinet`, `Oboe`, `Bassoon`, `Saxophone`, `Shakuhachi` |
| **CHOIR BUS** | `#F472B6` (Rose) | `Choir`, `Choral`, `Chant`, `Soprano`, `Baritone`, `Opera` |
| **WORLD BUS** | `#84CC16` (Lime) | `Erhu`, `Sitar`, `Koto`, `Guzheng`, `Ukulele`, `Banjo`, `Mandolin`, `Accordion` |
| **FX BUS** | `#14B8A6` (Teal) | `Riser`, `Sweep`, `Impact`, `FX`, and unmatched auxiliary tracks |
| **VOCAL BUS** *(Optional / Top-Level)* | `#EF4444` (Red) | `Vocal`, `Vox`, `BGV`, `Harmony`, `Adlib`, `Rap` |

> Empty built-in Buses are automatically hidden on the board and omitted from exported DAW sessions. You can also **add custom Buses**, **rename**, **recolor**, or **enable/disable** any Bus in **Settings → Track Organization & Buses**.

---

## Supported DAWs

| DAW / Format | Organize Existing | Create from WAV | Group Routing | Color Sync | Auto BPM | Native Silence + Fades | Song Markers | Auto Gain-Stage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nuendo** (`.npr`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Cubase** (`.cpr`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **FL Studio 25** (`.flp`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| **Studio One / Bitwig** (`.dawproject`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Ableton Live** (`.als`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **REAPER** (`.rpp`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Tracktion Waveform** (`.tracktionedit`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Ardour / Mixbus** (`.ardour`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

> See [docs/SUPPORTED_DAWS.md](docs/SUPPORTED_DAWS.md) for format-specific details and Studio One `.song` guidance.

---

## Quick Start

### Option 1 — Windows Installer (Recommended)
1. Download **`Porgan_2.3.0_x64-setup.exe`** from the [Releases](https://github.com/Sinh2022/Porgan/releases) page.
2. Run the installer (Windows 10/11 x64, no admin rights required).
3. Launch **Porgan** and drag-and-drop any DAW project file or multitrack `.wav` folder.

### Option 2 — Build from Source
See [docs/BUILDING.md](docs/BUILDING.md) for full instructions (Python 3.11+, Node.js, Rust, Tauri CLI).

### Option 3 — Headless CLI
```powershell
# Organize an existing DAW project
python -m engine.legacy_gui --cli "C:\Path\To\Project.npr" --grid-snap bar

# Create organized Nuendo + FL Studio projects from multitrack WAVs
python -m engine.legacy_gui --create-from "C:\Path\To\Audio" --target-daw nuendo,flstudio --out-dir "C:\Projects" --create-subfolder --copy-audio
```

---

## Project Structure

```text
Porgan/
├── .github/
│   ├── ISSUE_TEMPLATE/    # Bug report & feature request forms
│   └── workflows/         # GitHub Actions CI & CodeQL security scanning
├── apps/
│   └── desktop/
│       ├── src/
│       │   ├── components/# Modular WinUI 3 Fluent React components
│       │   └── styles/    # Windows 11 Dark Mica & Fluent Design 2 CSS tokens
│       └── src-tauri/
│           ├── capabilities/ # Tauri 2.0 security permissions
│           ├── icons/        # Multi-resolution Windows app icons
│           └── src/          # Rust native shell, Mica backdrop & sidecar IPC
├── artifacts/
│   ├── models/            # Structure ML metadata & encrypted research bundles (v0.4.0, v0.5.0)
│   └── reports/           # Provenance audits, ablation & packaging evaluation JSONs
├── assets/                # Bundled DAW project/binary templates & app icon
├── docs/
│   ├── i18n/              # Multilingual READMEs (vi, ja, ko, zh-CN)
│   ├── images/            # UI preview screenshots
│   └── ml/                # Hybrid DSP+ML integration & evaluation report
├── engine/
│   ├── core/              # Bus classifier, dispatcher, inspector, templates, reporter, multitrack
│   ├── daws/              # Native parsers/writers for 9 DAW formats
│   ├── dsp/               # Pure-Python DSP + optional Beat This!/A3 ONNX, Vault & Feedback Tracker
│   ├── cli.py             # UTF-8 JSON-Lines sidecar entrypoint
│   └── legacy_gui.py      # Standalone Tkinter GUI & CLI runner
├── installer/             # Legacy WinForms installer, icon generator & template builder
├── scripts/               # PowerShell build scripts (sidecar + Tauri NSIS bundle)
├── services/
│   └── porgan-auth-worker/# Cloudflare Worker 3FA vault auth service for encrypted ML unlock
├── tests/                 # End-to-end, ML, vault, feedback, settings & benchmark suites
└── tools/
    └── ml/                # Ablation, calibration, provenance, ONNX export & vault tools
```

### Directory Guide

| Directory | Purpose & Contents |
| :--- | :--- |
| [`.github/`](.github/) | GitHub repository configuration, Dependabot update rules (`dependabot.yml`), issue forms, and CI workflows |
| [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) | Standardized Markdown templates for bug reports (`bug_report.md`) and feature requests (`feature_request.md`) |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions automation, including CodeQL static security analysis (`codeql.yml`) |
| [`apps/`](apps/) | Top-level container for user-facing desktop applications |
| [`apps/desktop/`](apps/desktop/) | Tauri 2.0 + WinUI 3 Fluent Design 2 Windows desktop workspace (`package.json`, Vite & TypeScript configs) |
| [`apps/desktop/src/`](apps/desktop/src/) | React 19 + TypeScript frontend entrypoints (`App.tsx`, `busCatalog.ts`, `types.ts`, `main.tsx`) |
| [`apps/desktop/src/components/`](apps/desktop/src/components/) | Modular UI components (`BusPreviewBoard`, `ConfigModal`, `DawTemplatesView`, `ExportPreviewModal`, `FirstRunModal`, `GainStageView`, `GainStagePromptModal`, `GitHubReportModal`, `SettingsView`, `Sidebar`, `TitleBar`, `LogDrawer`, `Icons`) |
| [`apps/desktop/src/components/settings/`](apps/desktop/src/components/settings/) | 9-category Settings panels (`BusSettings`, `CompatibilitySettings`, `DawExportSettings`, `DiagnosticsSettings`, `GainStageSettings`, `GeneralSettings`, `NetworkUpdatesSettings`, `SilenceSettings`, `TempoSettings`, `VaultLicensePanel`) |
| [`apps/desktop/src/styles/`](apps/desktop/src/styles/) | Windows 11 Dark Mica & WinUI 3 Fluent Design 2 stylesheet (`winui3.css`) |
| [`apps/desktop/src-tauri/`](apps/desktop/src-tauri/) | Rust / Tauri 2.0 native shell crate (`Cargo.toml`, `tauri.conf.json`, `build.rs`) |
| [`apps/desktop/src-tauri/src/`](apps/desktop/src-tauri/src/) | Rust backend (`lib.rs`, `main.rs`): Dark Mica backdrop, `porgan-engine` sidecar spawning with async stderr drain, idle feedback tick & vault IPC, settings persistence, and Explorer/DAW launch IPC |
| [`apps/desktop/src-tauri/capabilities/`](apps/desktop/src-tauri/capabilities/) | Tauri 2.0 capability & permission definitions (`default.json`) |
| [`apps/desktop/src-tauri/icons/`](apps/desktop/src-tauri/icons/) | Multi-resolution application icons (`icon.ico`, `icon.png`, `32x32.png`, `128x128.png`) |
| [`artifacts/`](artifacts/) | ML manifests, calibration, checksums, and encrypted research bundles (`models/porgan_structure_ml/research/{v0.4.0,v0.5.0}/`, `commercial_candidate/`, `reports/`); plaintext `*.onnx` weights are gitignored |
| [`assets/`](assets/) | Bundled binary/project templates for Nuendo/Cubase (`nuendo_base_template.npr.gz`, `grp_template.bin`, `folder_tail.bin`), FL Studio (`fl_empty_template.flp`, `fl_audioclip_template.bin`), and `app.ico` |
| [`docs/`](docs/) | Technical architecture, build guide, user manual, DAW compatibility matrix, Hybrid ML report, and localized READMEs |
| [`docs/i18n/`](docs/i18n/) | Multilingual README translations in Tiếng Việt, 日本語, 한국어, and 简体中文 |
| [`docs/images/`](docs/images/) | UI preview screenshots and visual assets referenced by documentation |
| [`docs/ml/`](docs/ml/) | Hybrid DSP+ML integration, calibration, ablation, and `v0.5.0` evaluation report ([`HYBRID_INTEGRATION_REPORT.md`](docs/ml/HYBRID_INTEGRATION_REPORT.md)) |
| [`engine/`](engine/) | Core Python DAW & Audio DSP engine (`cli.py` JSON-Lines sidecar entrypoint and `legacy_gui.py` Tkinter/CLI runner) |
| [`engine/core/`](engine/core/) | Orchestration layer: 13-family + custom Bus classifier (`classifier.py`), DAW dispatcher (`dispatcher.py`), read-only project/WAV inspector (`inspector.py`), multitrack project creator (`multitrack.py`), native DAW templates (`templates.py`), GitHub reporter (`github_reporter.py`), and resource loader (`resources.py`) |
| [`engine/daws/`](engine/daws/) | Native format handlers for Nuendo/Cubase (`cubase_nuendo.py`), FL Studio 25 (`flstudio.py`), Ableton Live (`ableton.py`), REAPER (`reaper.py`), DAWproject (`dawproject.py`), Waveform (`waveform.py`), Ardour (`ardour.py`), and Studio One (`studio_one.py`) |
| [`engine/dsp/`](engine/dsp/) | Pure-Python audio DSP (`tempo.py`, `key_detect.py`, `silence.py`, `structure.py` with Module 1 stem filter & Downbeat-Anchored DP, `gainstage.py`, `beat_grid.py`, `timeline.py`, `audio_convert.py`) plus optional Hybrid ML (`beat_this_onnx.py`, `ml_structure.py`), encrypted model vault (`ml_vault.py`), and idle feedback tracker (`feedback_tracker.py`) |
| [`installer/`](installer/) | Legacy WinForms installer source (`SetupApp.cs`, `SetupApp.csproj`), icon generator (`make_icon.py`), and DAW binary template builder (`build_templates.py`) |
| [`scripts/`](scripts/) | Reproducible PowerShell build scripts (`build-engine.ps1` with `-IncludeML`/`-IncludeResearchModel`, `build-desktop.ps1`) |
| [`services/porgan-auth-worker/`](services/porgan-auth-worker/) | Cloudflare Worker 3FA verification service (Email + Authenticator TOTP + 16-char Online OTP) for unlocking encrypted optional ML model bundles |
| [`tests/`](tests/) | Automated suites: `test_all.py` (core DSP & DAWs), `test_hybrid_ml_integration.py`, `test_vault_crypto_and_flow.py`, `test_feedback_and_downbeat_dp.py`, `test_settings_ts.mjs`, and `benchmark_structure.py` |
| [`tools/ml/`](tools/ml/) | ML ablation (`ablate_a0_multitrack.py`, `run_hybrid_ablations.py`), calibration, provenance auditing, ONNX export, and vault encryption CLI (`porgan_vault.py`) |

---

## Documentation

- [User Guide](docs/USER_GUIDE.md) — Mode 1, Mode 2, Bus Preview Board, Silence Presets & CLI
- [Supported DAWs Matrix](docs/SUPPORTED_DAWS.md) — Capabilities & notes per DAW format
- [System Architecture](docs/ARCHITECTURE.md) — Tauri 2.0, WinUI 3 UI, JSONL Sidecar & DSP Engine
- [Hybrid DSP+ML Integration Report](docs/ml/HYBRID_INTEGRATION_REPORT.md) — `v0.4.0 → v0.5.0` architecture, ablations, real-DAW cross-check & vault packaging
- [Building from Source](docs/BUILDING.md) — Toolchain setup, stdlib & ML sidecar builds, tests & NSIS bundle
- [Security Policy](SECURITY.md) — Vulnerability reporting, local-only processing & encrypted model vault scope
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [License (MIT)](LICENSE)
