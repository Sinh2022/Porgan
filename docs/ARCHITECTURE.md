# System Architecture

**Porgan v2.2** uses a decoupled three-layer desktop architecture: a **Tauri 2.0 (Rust)** native Windows 11 shell, a **WinUI 3 Fluent Design 2 (React + TypeScript)** UI, and a **Python DAW & Audio DSP Engine** packaged as a headless sidecar (`porgan-engine`).

```mermaid
flowchart LR
    UI["WinUI 3 Fluent UI<br/>(React 19 + TypeScript + Vite)"]
    TAURI["Tauri 2.0 Core (Rust)<br/>Dark Mica • Dialogs • Settings • Idle Tick"]
    ENGINE["Python Sidecar (porgan-engine)<br/>engine/cli.py JSON-Lines IPC"]
    INSPECT["engine/core/inspector.py & templates.py<br/>Read-Only Preview • Overrides • Templates"]
    DSP["Pure-Python Audio DSP<br/>tempo • key_detect • silence • structure (M1 Filter)<br/>gainstage • beat_grid • timeline • audio_convert"]
    ML["Optional Hybrid ML v0.5.0 (Default OFF)<br/>beat_this_onnx • ml_structure • ml_vault<br/>feedback_tracker (In-RAM AES-256-GCM)"]
    DAWS["9 DAW Format Handlers<br/>engine/daws/*"]

    UI <-->|"Tauri Commands &<br/>engine-progress events"| TAURI
    TAURI <-->|"UTF-8 JSON Request File +<br/>Stdout JSONL (CREATE_NO_WINDOW)"| ENGINE
    ENGINE --> INSPECT
    ENGINE --> DSP
    DSP -.->|"Lazy ONNX / 3FA Unlock"| ML
    ENGINE --> DAWS
```

## Layer Breakdown

### 1. Frontend (`apps/desktop/src/`)
- **`styles/winui3.css`**: Implements Windows 11 Dark Fluent Design 2 tokens over a translucent Mica backdrop (`rgba(24, 26, 32, 0.78)`), `Segoe UI Variable` typography, `NavigationView` active pills, `ToggleSwitch`, `Expander`, and slim scrollbars.
- **`components/BusPreviewBoard.tsx`**: Renders the 3-stage workspace (`Import → Bus Preview Board → Export`) with drag-and-drop track reassignment, live search, auto-hiding empty Buses, custom Bus creation (`+ Add Bus`), inline Bus renaming/recoloring, clean **`×` track exclusion** (omitting tracks from export across both Organize and Create modes without moving to a Top-Level group), and the Song Structure Marker Strip with confidence tiers.
- **`components/DawTemplatesView.tsx`**: Discovers and pins native DAW templates on disk so new multitrack projects inherit routing, Control Room, and loaded VST/FX chains.
- **`settings/` & `i18n/`**: Canonical Settings store (`useSettingsStore.ts`, **schema v9** migration, validation, shared `dawCapabilities.ts`) and 36-language localization (`en-US` default, RTL support for `ar-SA`, `he-IL`, `fa-IR`).
- **`components/settings/`**: **9-category** Centralized Settings Center with live search, visible save state machine, `SafeNumberInput`, `AdvancedExpander`, Bus keyword editor, DAW compatibility matrix, sanitized diagnostics export, `TempoSettings.tsx` (default-off Hybrid ML toggle & snap controls), and `VaultLicensePanel.tsx` (Email + Authenticator TOTP → 16-char Online OTP unlock UI; no account-admin controls in client).
- **`components/ConfigModal.tsx`**: Compact Quick Settings shortcut (`Ctrl+,`) reading the canonical Settings state with direct jumps to full Settings categories.
- **`components/GainStageView.tsx` & `GainStagePromptModal.tsx`**: Standalone section-aware Auto Gain-Staging workspace and post-export prompt modal with editable Song Structure Marker timeline, evidence inspector, arrangement warnings, and per-segment LUFS/Peak preview table.
- **`App.tsx`**: Triggers silent idle feedback scans only when Porgan is open, idle `>= 60s`, and no job is running (with cooldown).
- **`components/LogDrawer.tsx`**: Slide-up diagnostic console hidden by default to keep the workspace clean.

### 2. Native Shell (`apps/desktop/src-tauri/src/lib.rs`)
- Enables Windows 11 Dark theme and `Effect::Mica` on startup (`decorations: false`, `transparent: true`).
- Spawns `porgan-engine.exe` asynchronously with `CREATE_NO_WINDOW` (`0x08000000`), draining `stderr` asynchronously to prevent pipe deadlocks, passing UTF-8 JSON via a unique temporary request file, and streaming `progress` events to the UI.
- Exposes IPC commands for idle feedback scanning, encrypted model vault status/3FA unlock (`services/porgan-auth-worker/`), DAW template discovery, `check_dir_writable`, and `get_app_diagnostics`.
- Persists user preferences atomically (`settings.json.tmp` → `settings.json` with `settings.json.prev` rollback) in `%APPDATA%\Porgan\settings.json`.
- Supports Windows Explorer right-click launch via `get_initial_arg` and one-click DAW launching.

### 3. Python DAW & DSP Engine (`engine/`)
- **`engine/core/classifier.py`**: Regex-based 13-family + custom Bus classifier with `contextvars`-backed `bus_override_scope(...)` and `bus_session_scope(...)` so user overrides and custom Buses apply cleanly across all DAW handlers.
- **`engine/core/inspector.py` & `templates.py`**: Fast read-only inspector extracting tracks, tempo, key, time signature, song structure markers, and linked `.wav` paths across all supported DAWs and multitrack folders, plus native DAW template discovery/pinning.
- **`engine/dsp/tempo.py`, `key_detect.py` & `audio_convert.py`**: Pure-Python stdlib WAV onset-strength & autocorrelation BPM estimator (`detect_bpm_from_wavs`), 4096-pt HPCP Key + Camelot detector (`detect_key_from_wavs`), and AIFF/multi-format conversion to WAV.
- **`engine/dsp/silence.py`**: Streaming `RIFF`/`RF64` WAV reader (PCM 16/24/32-bit, Float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`) + group-aligned, tempo-grid quantized segment solver (`compute_group_aligned_segments`) with anti-gap-bridging and decay-tail protection.
- **`engine/dsp/beat_grid.py` & `timeline.py`**: Multi-meter `TempoMap`, variable-tempo estimation, canonical timeline assembly (including sum-first 96 kHz → 22.05 kHz NumPy CIC-3 resampling when ML is active), and bar-span slicing.
- **`engine/dsp/structure.py`**: Pure-stdlib **Module 1 Multitrack Stem Filter** (`_filter_multitrack_noise_stems`: excludes Reference/Full-Mix & FX Reverb/Delay return stems when `n_stems >= 5`, Stage 2 correlation `> 0.88` when `n_work >= 6`, preserving `>= 2` stems), 4-stage A0 DSP detector, **Meter-Agnostic Downbeat-Anchored DP**, **Soft Relative Confidence Arbitration** ($\gamma = 1.5$), and native DAW marker generation.
- **`engine/dsp/beat_this_onnx.py` & `ml_structure.py`**: Lazy, fail-closed CPU ONNX Runtime adapters for **`Beat This! small0`** downbeat/beat tracking and 3-input **`hybrid_a3_v3_metrical`** (`v0.5.0`, `metrical_dim=6`, `onbeat_entering`, 512-beat chunking, calibration). Never imported when `ml_mode == "off"`.
- **`engine/dsp/ml_vault.py`**: AES-256-GCM in-RAM decryption for `model.onnx.enc` (`PGMV1`), Ed25519 + Windows DPAPI local license sealing, and 3FA unlock client talking to `services/porgan-auth-worker/`.
- **`engine/dsp/feedback_tracker.py`**: Stdlib-only-at-import background tracker reading user manual marker edits (REAPER `.rpp`, Nuendo/Cubase `.npr`/`.cpr` via `read_nuendo_markers()`), updating dynamic ML vs DSP trust weights (`trust_weights.json`), capping recent feature caches, and auto-stabilizing projects unchanged for 14 days.
- **`engine/dsp/gainstage.py`**: Pure-Python ITU-R BS.1770-4 K-weighted Integrated Loudness (`-18 LUFS`, FFT K-weighting for high sample rates) & Transient Peak (`-8 dBFS`) Auto Gain-Staging with Phrase-First anti-mid-note-slicing protection.
- **`engine/core/multitrack.py`**: Synthesizes clean base projects from bundled templates (`assets/`) or user DAW templates and routes them through `engine/daws/*`, with `create_subfolder` and `copy_audio` support.
