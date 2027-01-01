# Building from Source

## Prerequisites (Windows 10/11 x64)

- **Python** `3.11+` (tested on `3.15.2`) with `pip install pyinstaller`
- **Node.js** `20+` (with `npm`)
- **Rust** (`stable-x86_64-pc-windows-msvc` via `rustup`)
- **Microsoft Visual Studio Build Tools** (MSVC x64 C++ linker)
- **Microsoft Edge WebView2 Runtime** (pre-installed on Windows 11)

---

## 1. Run Automated Tests

```powershell
# Core DSP / DAW / TempoMap suite (stdlib-only compatible)
python tests/test_all.py

# Hybrid ML, Vault crypto, Downbeat-Anchored DP, Feedback Tracker & Module 1 stem filter
pytest tests/test_feedback_and_downbeat_dp.py tests/test_vault_crypto_and_flow.py tests/test_hybrid_ml_integration.py -v

# Synthetic Song Structure benchmark
python tests/benchmark_structure.py

# TypeScript settings schema & 36-language i18n checks
node tests/test_settings_ts.mjs
```

> Note: The optional ML/vault pytest suites require `numpy`, `onnxruntime`, `cryptography`, and `pytest`. Pure A0 DSP tests (`tests/test_all.py` and the stdlib-only subprocess check in `test_feedback_and_downbeat_dp.py`) do not require `numpy` or `onnxruntime`.

---

## 2. Build the Python Sidecar (`porgan-engine`)

### Default: Stdlib-Only Sidecar (Zero ML Dependencies, ~10 MB)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
```

### Optional: Hybrid ML Sidecar (`Beat This! small0` + Encrypted `v0.5.0/model.onnx.enc`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1 -IncludeML -IncludeResearchModel -PythonExe "<ml-venv>\Scripts\python.exe"
```

This compiles `engine/cli.py` into `apps/desktop/src-tauri/binaries/porgan-engine-x86_64-pc-windows-msvc.exe` and smoke-tests `default-paths`. When `-IncludeResearchModel` is passed, **only** the encrypted `model.onnx.enc` bundle and metadata are embedded alongside `Beat This! small0.onnx` (never plaintext `model.onnx`).

---

## 3. Build the Tauri 2.0 App & NSIS Installer

```powershell
# Standard stdlib-only desktop build
powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1

# Optional Hybrid ML desktop build (includes encrypted research v0.5.0 model)
powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1 -IncludeML -IncludeResearchModel -PythonExe "<ml-venv>\Scripts\python.exe"
```

Or manually inside `apps/desktop/`:

```powershell
cd apps/desktop
npm install
npm run build
npx tauri build
```

> **Note**: If `cargo` cannot find `link.exe`, `scripts/build-desktop.ps1` automatically initializes Visual Studio Build Tools (`vcvars64.bat`) if installed.

Outputs:
- **Release Binary**: `apps/desktop/src-tauri/target/release/Porgan.exe` (alongside `porgan-engine.exe`)
- **NSIS Windows Setup**: `apps/desktop/src-tauri/target/release/bundle/nsis/Porgan_2.3.0_x64-setup.exe`
