"""
Porgan ML Vault — Cryptographic Model Protection, 3-Factor Auth Client,
Windows DPAPI Device-Bound License Storage, and Encrypted Backup/Import.

Security guarantees:
- Contains ONLY public verification metadata (Ed25519 public key). Never stores
  private signing keys, DEKs, TOTP secrets, OTPs, or personal user emails.
- Encrypted ONNX models (PGMV1 / AES-256-GCM) are decrypted strictly in RAM and
  passed directly to onnxruntime.InferenceSession(bytes) — plaintext .onnx is
  never written to disk at runtime.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import io
import json
import os
import secrets
import socket
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Optional

DEFAULT_AUTH_WORKER_URL = "https://porgan-vault-auth.4wards-music.workers.dev"

# Ed25519 public key (raw 32 bytes, base64) used to verify license payloads signed by
# the Cloudflare auth worker. Replaced during vault initialization; safe for public repo.
ISSUER_ED25519_PUBKEY_B64 = "OoLrsejUs657XsbcLm/0EORPJ5z64FKUU0vPVxFIZRQ="

MODEL_ENC_MAGIC = b"PGMV1"
MODEL_ENC_VERSION = 1
VAULT_BACKUP_MAGIC = b"PGVB1"
VAULT_BACKUP_VERSION = 1
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1


class VaultError(RuntimeError):
    """Structured error carrying a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def get_auth_worker_url() -> str:
    url = os.environ.get("PORGAN_AUTH_WORKER_URL", "").strip()
    return (url or DEFAULT_AUTH_WORKER_URL).rstrip("/")


def get_vault_state_dir() -> Path:
    override = os.environ.get("PORGAN_VAULT_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(local_app) / "Porgan" / "vault"


def get_user_models_dir() -> Path:
    override = os.environ.get("PORGAN_USER_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(local_app) / "Porgan" / "models" / "porgan_structure_ml"


def get_device_id() -> str:
    """Return a deterministic 32-char hex identifier for the current Windows machine."""
    raw_id = ""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
                0,
                winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0),
            ) as key:
                val, _ = winreg.QueryValueEx(key, "MachineGuid")
                if isinstance(val, str) and val.strip():
                    raw_id = val.strip()
        except Exception:
            raw_id = ""
    if not raw_id:
        try:
            user = os.getlogin()
        except Exception:
            user = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
        raw_id = f"{socket.gethostname()}:{user}"
    return hashlib.sha256(f"porgan-device-v1:{raw_id}".encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Windows DPAPI Protection (current-user + machine bound)
# ---------------------------------------------------------------------------


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


def dpapi_protect(data: bytes) -> bytes:
    if sys.platform != "win32":
        raise VaultError("DPAPI_UNSUPPORTED", "Windows DPAPI is only available on win32.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(data, len(data))
    in_blob = _DATA_BLOB(
        len(data),
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)),
    )
    out_blob = _DATA_BLOB()
    # CRYPTPROTECT_UI_FORBIDDEN = 0x1
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "PorganVaultLicense",
        None,
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise VaultError("DPAPI_PROTECT_FAILED", f"CryptProtectData failed (err={ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(blob: bytes) -> bytes:
    if sys.platform != "win32":
        raise VaultError("DPAPI_UNSUPPORTED", "Windows DPAPI is only available on win32.")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(blob, len(blob))
    in_blob = _DATA_BLOB(
        len(blob),
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)),
    )
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise VaultError("DPAPI_UNPROTECT_FAILED", f"CryptUnprotectData failed (err={ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


# ---------------------------------------------------------------------------
# AES-256-GCM Model Encryption / In-RAM Decryption
# ---------------------------------------------------------------------------


def _model_aad(model_id: str, model_version: str, plain_sha256: str) -> bytes:
    return f"{model_id}|{model_version}|{plain_sha256.lower()}".encode("utf-8")


def encrypt_model_bytes(
    plain_bytes: bytes,
    dek: bytes,
    *,
    model_id: str,
    model_version: str,
    plain_sha256: Optional[str] = None,
) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(dek) != 32:
        raise VaultError("INVALID_DEK", "AES-256-GCM DEK must be 32 bytes.")
    digest = (plain_sha256 or hashlib.sha256(plain_bytes).hexdigest()).lower()
    nonce = os.urandom(12)
    aad = _model_aad(model_id, model_version, digest)
    ct = AESGCM(dek).encrypt(nonce, plain_bytes, aad)
    return MODEL_ENC_MAGIC + bytes([MODEL_ENC_VERSION]) + nonce + ct


def decrypt_model_bytes(
    enc_bytes: bytes,
    dek: bytes,
    *,
    model_id: str,
    model_version: str,
    expected_plain_sha256: str,
) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    header_len = len(MODEL_ENC_MAGIC) + 1 + 12
    if len(enc_bytes) <= header_len:
        raise VaultError("MODEL_DECRYPT_FAILED", "Encrypted model payload is truncated.")
    if enc_bytes[: len(MODEL_ENC_MAGIC)] != MODEL_ENC_MAGIC:
        raise VaultError("MODEL_DECRYPT_FAILED", "Invalid encrypted model magic header.")
    ver = enc_bytes[len(MODEL_ENC_MAGIC)]
    if ver != MODEL_ENC_VERSION:
        raise VaultError("MODEL_DECRYPT_FAILED", f"Unsupported encrypted model format version: {ver}")
    if len(dek) != 32:
        raise VaultError("MODEL_DECRYPT_FAILED", "Invalid DEK length.")
    nonce = enc_bytes[len(MODEL_ENC_MAGIC) + 1 : header_len]
    ct = enc_bytes[header_len:]
    aad = _model_aad(model_id, model_version, expected_plain_sha256)
    try:
        plain = AESGCM(dek).decrypt(nonce, ct, aad)
    except Exception as exc:
        raise VaultError("MODEL_DECRYPT_FAILED", f"AES-GCM model decryption failed: {exc}") from exc
    actual_sha = hashlib.sha256(plain).hexdigest().lower()
    if actual_sha != expected_plain_sha256.lower():
        raise VaultError("MODEL_DECRYPT_FAILED", "Decrypted ONNX SHA-256 mismatch.")
    return plain


# ---------------------------------------------------------------------------
# Ed25519 License Signing / Verification & DPAPI Storage
# ---------------------------------------------------------------------------


def canonical_license_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def verify_license_signature(
    payload: dict[str, Any],
    signature_b64: str,
    *,
    pubkey_b64: Optional[str] = None,
) -> bool:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    pk_b64 = (pubkey_b64 if pubkey_b64 is not None else ISSUER_ED25519_PUBKEY_B64).strip()
    if not pk_b64:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(pk_b64))
        sig = base64.b64decode(signature_b64)
        pub.verify(sig, canonical_license_bytes(payload))
        return True
    except Exception:
        return False


def _validate_license_payload(
    payload: dict[str, Any],
    signature_b64: str,
    *,
    pubkey_b64: Optional[str] = None,
) -> Optional[str]:
    if not verify_license_signature(payload, signature_b64, pubkey_b64=pubkey_b64):
        return "LICENSE_SIGNATURE_INVALID"
    expected_dev = get_device_id()
    if str(payload.get("device_id") or "") != expected_dev:
        return "LICENSE_DEVICE_MISMATCH"
    try:
        exp = float(payload.get("expires_at") or 0)
    except (TypeError, ValueError):
        return "LICENSE_EXPIRED"
    if exp <= time.time():
        return "LICENSE_EXPIRED"
    if not isinstance(payload.get("deks"), dict) or not payload["deks"]:
        return "LICENSE_INVALID"
    return None


def save_activated_license(
    payload: dict[str, Any],
    signature_b64: str,
    *,
    pubkey_b64: Optional[str] = None,
) -> dict[str, Any]:
    err = _validate_license_payload(payload, signature_b64, pubkey_b64=pubkey_b64)
    if err is not None:
        raise VaultError(err, f"License validation failed: {err}")
    state_dir = get_vault_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    record = json.dumps({"payload": payload, "signature_b64": signature_b64}, separators=(",", ":")).encode("utf-8")
    protected = dpapi_protect(record)
    lic_path = state_dir / "license.dpapi"
    tmp_path = state_dir / f"license.dpapi.tmp.{os.getpid()}"
    tmp_path.write_bytes(protected)
    os.replace(tmp_path, lic_path)
    return {
        "email": str(payload.get("email") or ""),
        "device_id": str(payload.get("device_id") or ""),
        "expires_at": int(payload.get("expires_at") or 0),
        "models": list(payload.get("models") or []),
    }


def load_activated_license(
    *,
    pubkey_b64: Optional[str] = None,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    lic_path = get_vault_state_dir() / "license.dpapi"
    if not lic_path.is_file():
        return None, "LICENSE_LOCKED"
    try:
        raw = dpapi_unprotect(lic_path.read_bytes())
        obj = json.loads(raw.decode("utf-8"))
        payload = obj.get("payload")
        sig = str(obj.get("signature_b64") or "")
        if not isinstance(payload, dict) or not sig:
            return None, "LICENSE_INVALID"
    except Exception:
        return None, "LICENSE_CORRUPT"
    err = _validate_license_payload(payload, sig, pubkey_b64=pubkey_b64)
    if err is not None:
        return None, err
    return payload, None


def clear_activated_license() -> bool:
    lic_path = get_vault_state_dir() / "license.dpapi"
    if lic_path.is_file():
        lic_path.unlink()
        return True
    return False


def get_active_model_dek(
    model_id: str,
    model_version: str,
    *,
    pubkey_b64: Optional[str] = None,
) -> tuple[Optional[bytes], Optional[str]]:
    payload, err = load_activated_license(pubkey_b64=pubkey_b64)
    if payload is None:
        return None, err or "LICENSE_LOCKED"
    deks = payload.get("deks") or {}
    key_name = f"{model_id}:{model_version}"
    b64 = deks.get(key_name) or deks.get(model_version) or deks.get("default")
    if not isinstance(b64, str) or not b64.strip():
        return None, "LICENSE_MODEL_MISSING"
    try:
        dek = base64.b64decode(b64.strip())
    except Exception:
        return None, "LICENSE_INVALID"
    if len(dek) != 32:
        return None, "LICENSE_INVALID"
    return dek, None


# ---------------------------------------------------------------------------
# TOTP & QR Helpers (RFC 6238)
# ---------------------------------------------------------------------------


def generate_totp_code(secret_b32: str, *, for_time: Optional[float] = None, step: int = 30, digits: int = 6) -> str:
    clean = secret_b32.strip().replace(" ", "").upper()
    pad = (-len(clean)) % 8
    raw_secret = base64.b32decode(clean + ("=" * pad), casefold=True)
    counter = int((for_time if for_time is not None else time.time()) // step)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(raw_secret, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % (10**digits)
    return str(code_int).zfill(digits)


def build_otpauth_uri(email: str, secret_b32: str, *, issuer: str = "Porgan") -> str:
    label = urllib.parse.quote(f"{issuer}:{email.strip().lower()}")
    params = urllib.parse.urlencode(
        {
            "secret": secret_b32.strip().replace(" ", "").upper(),
            "issuer": issuer,
            "algorithm": "SHA1",
            "digits": "6",
            "period": "30",
        }
    )
    return f"otpauth://totp/{label}?{params}"


def render_qr_svg(uri: str) -> str:
    try:
        import qrcode
        import qrcode.image.svg

        img = qrcode.make(uri, image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
        buf = io.BytesIO()
        img.save(buf)
        return buf.getvalue().decode("utf-8")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Cloudflare Auth Worker HTTPS Client
# ---------------------------------------------------------------------------


def _http_json(
    method: str,
    url: str,
    body: Optional[dict[str, Any]] = None,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    req_headers = {"Accept": "application/json", "User-Agent": "Porgan-Desktop/2.2.0"}
    if headers:
        req_headers.update(headers)
    data = None
    if body is not None:
        req_headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {"ok": True}
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            err_obj = json.loads(raw_err)
            code = str(err_obj.get("error") or err_obj.get("code") or f"HTTP_{exc.code}")
            msg = str(err_obj.get("message") or raw_err or f"HTTP {exc.code}")
        except Exception:
            code = f"HTTP_{exc.code}"
            msg = raw_err or f"HTTP {exc.code}"
        raise VaultError(code, msg) from exc
    except urllib.error.URLError as exc:
        raise VaultError("NETWORK_ERROR", f"Cannot reach auth server: {exc.reason}") from exc


def worker_health(worker_url: Optional[str] = None) -> dict[str, Any]:
    base = (worker_url or get_auth_worker_url()).rstrip("/")
    return _http_json("GET", f"{base}/health", timeout=10.0)


def worker_request_otp(
    email: str,
    personal_key: str,
    totp_code: str,
    *,
    device_label: str = "",
    worker_url: Optional[str] = None,
) -> dict[str, Any]:
    base = (worker_url or get_auth_worker_url()).rstrip("/")
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        raise VaultError("INVALID_EMAIL", "Vui lòng nhập địa chỉ Gmail hợp lệ.")
    if not personal_key.strip():
        raise VaultError("INVALID_PERSONAL_KEY", "Vui lòng nhập Personal Key.")
    clean_totp = "".join(ch for ch in totp_code.strip() if ch.isdigit())
    if len(clean_totp) != 6:
        raise VaultError("INVALID_TOTP", "Mã Google Authenticator phải gồm đúng 6 chữ số.")
    return _http_json(
        "POST",
        f"{base}/auth/request-otp",
        {
            "email": clean_email,
            "personal_key": personal_key.strip(),
            "totp_code": clean_totp,
            "device_label": (device_label or socket.gethostname())[:64],
        },
    )


def worker_verify_otp(
    challenge_id: str,
    email: str,
    otp: str,
    *,
    worker_url: Optional[str] = None,
    pubkey_b64: Optional[str] = None,
) -> dict[str, Any]:
    base = (worker_url or get_auth_worker_url()).rstrip("/")
    clean_email = email.strip().lower()
    clean_otp = "".join(ch for ch in otp.strip() if ch.isdigit())
    if not challenge_id.strip():
        raise VaultError("INVALID_CHALLENGE", "Thiếu challenge_id. Hãy bấm gửi mã OTP trước.")
    if len(clean_otp) != 6:
        raise VaultError("INVALID_OTP", "Mã OTP Gmail phải gồm đúng 6 chữ số.")
    res = _http_json(
        "POST",
        f"{base}/auth/verify-otp",
        {
            "challenge_id": challenge_id.strip(),
            "email": clean_email,
            "otp": clean_otp,
            "device_id": get_device_id(),
        },
    )
    payload = res.get("license_payload")
    sig = str(res.get("signature_b64") or "")
    if not isinstance(payload, dict) or not sig:
        raise VaultError("INVALID_SERVER_RESPONSE", "Auth server returned an incomplete license payload.")
    return save_activated_license(payload, sig, pubkey_b64=pubkey_b64)


def worker_admin_add_email(
    admin_token: str,
    email: str,
    *,
    worker_url: Optional[str] = None,
) -> dict[str, Any]:
    base = (worker_url or get_auth_worker_url()).rstrip("/")
    clean_email = email.strip().lower()
    if not admin_token.strip():
        raise VaultError("INVALID_ADMIN_TOKEN", "Vui lòng nhập Admin Token.")
    if not clean_email or "@" not in clean_email:
        raise VaultError("INVALID_EMAIL", "Địa chỉ Gmail mới không hợp lệ.")

    personal_key = f"PORGAN-{secrets.token_hex(4).upper()}-{secrets.token_hex(4).upper()}-{secrets.token_hex(4).upper()}"
    personal_key_hash = hashlib.sha256(personal_key.encode("utf-8")).hexdigest()
    totp_secret_b32 = base64.b32encode(os.urandom(20)).decode("ascii").rstrip("=")
    otpauth_uri = build_otpauth_uri(clean_email, totp_secret_b32)
    qr_svg = render_qr_svg(otpauth_uri)

    _http_json(
        "POST",
        f"{base}/admin/users",
        {
            "action": "upsert",
            "email": clean_email,
            "personal_key_hash": personal_key_hash,
            "totp_secret_b32": totp_secret_b32,
        },
        headers={"Authorization": f"Bearer {admin_token.strip()}"},
    )
    return {
        "email": clean_email,
        "personal_key": personal_key,
        "totp_secret_b32": totp_secret_b32,
        "otpauth_uri": otpauth_uri,
        "qr_svg": qr_svg,
    }


# ---------------------------------------------------------------------------
# Encrypted Backup / Direct Import (.porgan-vault: PGVB1)
# ---------------------------------------------------------------------------


def _derive_backup_key(passphrase: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    if len(passphrase) < 8:
        raise VaultError("WEAK_PASSPHRASE", "Mật khẩu backup phải có ít nhất 8 ký tự.")
    kdf = Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    return kdf.derive(passphrase.encode("utf-8"))


def export_encrypted_backup(
    out_path: str,
    passphrase: str,
    source_entries: list[tuple[str, str]],
) -> dict[str, Any]:
    """
    Create an AES-256-GCM encrypted `.porgan-vault` backup archive.
    `source_entries` is a list of `(archive_prefix, local_file_or_dir_path)`.
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    salt = os.urandom(16)
    key = _derive_backup_key(passphrase, salt)

    buf = io.BytesIO()
    manifest_entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arc_prefix, src_str in source_entries:
            src = Path(src_str)
            clean_prefix = arc_prefix.strip("/").replace("\\", "/")
            if src.is_file():
                data = src.read_bytes()
                arc_name = f"{clean_prefix}/{src.name}" if clean_prefix else src.name
                zf.writestr(arc_name, data)
                manifest_entries.append({"path": arc_name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
            elif src.is_dir():
                for item in sorted(src.rglob("*")):
                    if not item.is_file():
                        continue
                    rel = item.relative_to(src).as_posix()
                    arc_name = f"{clean_prefix}/{rel}" if clean_prefix else rel
                    data = item.read_bytes()
                    zf.writestr(arc_name, data)
                    manifest_entries.append({"path": arc_name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
        zf.writestr(
            "backup_manifest.json",
            json.dumps({"schema": 1, "created_at": int(time.time()), "files": manifest_entries}, indent=2),
        )

    zip_bytes = buf.getvalue()
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, zip_bytes, VAULT_BACKUP_MAGIC + bytes([VAULT_BACKUP_VERSION]))
    payload = VAULT_BACKUP_MAGIC + bytes([VAULT_BACKUP_VERSION]) + salt + nonce + ct

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    return {
        "out_path": str(out),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
        "file_count": len(manifest_entries),
    }


def _safe_rel_path(arc_name: str) -> Path:
    norm = arc_name.replace("\\", "/")
    if not norm or norm.startswith("/") or ":" in norm:
        raise VaultError("UNSAFE_ARCHIVE_PATH", f"Unsafe path in backup: {arc_name}")
    parts = [p for p in norm.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise VaultError("UNSAFE_ARCHIVE_PATH", f"Path traversal in backup: {arc_name}")
    return Path(*parts)


def import_encrypted_backup(
    in_path: str,
    passphrase: str,
    *,
    dest_dir: Optional[str] = None,
    install_as_model: bool = True,
) -> dict[str, Any]:
    """
    Decrypt and SHA-256-verify a `.porgan-vault` archive.
    When `install_as_model=True`, extracts `model_bundle/` (never extracting plaintext
    `model.onnx` when `model.onnx.enc` is present) into the user's Porgan models directory.
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    src = Path(in_path)
    if not src.is_file():
        raise VaultError("BACKUP_NOT_FOUND", f"Không tìm thấy file backup: {src}")
    raw = src.read_bytes()
    header_len = len(VAULT_BACKUP_MAGIC) + 1 + 16 + 12
    if len(raw) <= header_len or raw[: len(VAULT_BACKUP_MAGIC)] != VAULT_BACKUP_MAGIC:
        raise VaultError("BACKUP_INVALID", "File không đúng định dạng backup Porgan (.porgan-vault).")
    ver = raw[len(VAULT_BACKUP_MAGIC)]
    if ver != VAULT_BACKUP_VERSION:
        raise VaultError("BACKUP_INVALID", f"Phiên bản backup không được hỗ trợ: {ver}")

    salt_start = len(VAULT_BACKUP_MAGIC) + 1
    salt = raw[salt_start : salt_start + 16]
    nonce = raw[salt_start + 16 : header_len]
    ct = raw[header_len:]
    key = _derive_backup_key(passphrase, salt)
    try:
        zip_bytes = AESGCM(key).decrypt(nonce, ct, VAULT_BACKUP_MAGIC + bytes([VAULT_BACKUP_VERSION]))
    except Exception as exc:
        raise VaultError("BACKUP_DECRYPT_FAILED", "Sai mật khẩu hoặc file backup bị hỏng.") from exc

    extracted_count = 0
    model_version = "v0.4.0"
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        if "backup_manifest.json" not in zf.namelist():
            raise VaultError("BACKUP_INVALID", "Backup thiếu backup_manifest.json.")
        manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
        file_recs = manifest.get("files") or []
        expected_hashes = {str(r["path"]): str(r["sha256"]).lower() for r in file_recs}

        # Verify every archive entry before writing anything
        has_enc_bundle_onnx = any(p == "model_bundle/model.onnx.enc" for p in expected_hashes)
        if "model_bundle/model_manifest.json" in expected_hashes:
            mm = json.loads(zf.read("model_bundle/model_manifest.json").decode("utf-8"))
            model_version = str(mm.get("model_version") or model_version)

        verified_blobs: dict[str, bytes] = {}
        for info in zf.infolist():
            if info.is_dir() or info.filename == "backup_manifest.json":
                continue
            _safe_rel_path(info.filename)
            exp = expected_hashes.get(info.filename)
            if not exp:
                raise VaultError("BACKUP_TAMPERED", f"Unlisted entry in backup: {info.filename}")
            blob = zf.read(info.filename)
            if hashlib.sha256(blob).hexdigest().lower() != exp:
                raise VaultError("BACKUP_TAMPERED", f"Checksum mismatch for {info.filename}")
            verified_blobs[info.filename] = blob

        if install_as_model:
            target_root = Path(dest_dir) if dest_dir else (get_user_models_dir() / "research" / model_version)
            target_root.mkdir(parents=True, exist_ok=True)
            for arc_name, blob in verified_blobs.items():
                if not arc_name.startswith("model_bundle/"):
                    continue
                sub = arc_name[len("model_bundle/") :]
                if has_enc_bundle_onnx and sub == "model.onnx":
                    continue
                out_file = target_root / _safe_rel_path(sub)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(blob)
                extracted_count += 1
            if extracted_count == 0:
                raise VaultError("BACKUP_NO_MODEL", "Backup không chứa gói model_bundle/.")
        else:
            target_root = Path(dest_dir) if dest_dir else src.with_suffix("")
            target_root.mkdir(parents=True, exist_ok=True)
            for arc_name, blob in verified_blobs.items():
                out_file = target_root / _safe_rel_path(arc_name)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(blob)
                extracted_count += 1

    if install_as_model:
        try:
            from engine.dsp.ml_structure import clear_model_cache

            clear_model_cache()
        except Exception:
            pass

    return {
        "installed_dir": str(target_root),
        "files_count": extracted_count,
        "model_version": model_version,
    }
