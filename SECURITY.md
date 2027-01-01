# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `2.x` (Tauri 2.0 + WinUI 3 + Python Sidecar) | ✅ Supported |
| `1.0.x` (Legacy Tkinter GUI) | ❌ Unsupported |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately using GitHub Private Vulnerability Reporting:
- 👉 **[Report a Vulnerability Privately](https://github.com/Sinh2022/Porgan/security/advisories/new)**

### What to Include
- Affected version (`v2.2.0`, commit SHA, or installer filename)
- Component involved (e.g. `.npr`/`.cpr`/`.flp`/`.als`/`.dawproject` parser, `engine/cli.py`, or Tauri IPC)
- Reproduction steps or a minimal proof-of-concept file

### Response Timeline
- **Initial acknowledgement**: within **72 hours**
- **Fix / Security Advisory target**: within **14 days** for confirmed vulnerabilities

## Security Scope Notes
- **Local-only audio & DSP processing**: Core DAW organization, DSP, and optional ONNX inference run 100% locally on your machine with no audio uploads or telemetry.
- **Encrypted Optional ML Model Vault**: The optional research Hybrid ML model (`v0.5.0`, disabled by default) is stored encrypted on disk (`model.onnx.enc`, AES-256-GCM) and decrypted strictly in RAM only after completing 3FA verification (Email + Authenticator TOTP + 16-character Online OTP via Cloudflare Worker in `services/porgan-auth-worker/`), sealed locally with Windows DPAPI and Ed25519 signatures. No private keys, TOTP secrets, app passwords, or plaintext `.onnx` weights are committed to this repository.
- **File safety**: By default, organizing existing DAW projects writes a separate `<Name>_Organized.<ext>` file and creates a verified `.bak` backup when overwrite mode is enabled.
