"""
Unit & E2E tests for Porgan ML Vault:
- AES-256-GCM model encryption & in-RAM decryption (zero plaintext .onnx on disk)
- Ed25519 license signing/verification & device_id / expiry enforcement
- Windows DPAPI protect/unprotect round-trip
- Encrypted `.porgan-vault` backup export & direct import (incl. path traversal & wrong-passphrase rejection)
- RFC 6238 TOTP generation
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from engine.dsp import ml_structure, ml_vault


def _ephemeral_keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv, base64.b64encode(pub_raw).decode("ascii")


def _sign_payload(priv: Ed25519PrivateKey, payload: dict) -> str:
    sig = priv.sign(ml_vault.canonical_license_bytes(payload))
    return base64.b64encode(sig).decode("ascii")


def test_aes_gcm_model_roundtrip_and_tamper():
    dek = os.urandom(32)
    plain = b"SYNTHETIC-ONNX-BYTES-" * 200
    sha = hashlib.sha256(plain).hexdigest()

    enc = ml_vault.encrypt_model_bytes(
        plain, dek, model_id="porgan_structure_ml", model_version="v0.4.0", plain_sha256=sha
    )
    assert enc.startswith(ml_vault.MODEL_ENC_MAGIC)
    dec = ml_vault.decrypt_model_bytes(
        enc, dek, model_id="porgan_structure_ml", model_version="v0.4.0", expected_plain_sha256=sha
    )
    assert dec == plain

    # Wrong DEK fails
    with pytest.raises(ml_vault.VaultError):
        ml_vault.decrypt_model_bytes(
            enc, os.urandom(32), model_id="porgan_structure_ml", model_version="v0.4.0", expected_plain_sha256=sha
        )

    # Tampered ciphertext fails
    bad = bytearray(enc)
    bad[-10] ^= 0xFF
    with pytest.raises(ml_vault.VaultError):
        ml_vault.decrypt_model_bytes(
            bytes(bad), dek, model_id="porgan_structure_ml", model_version="v0.4.0", expected_plain_sha256=sha
        )


def test_dpapi_ed25519_license_lock_and_unlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PORGAN_VAULT_DIR", str(tmp_path / "vault"))
    priv, pub_b64 = _ephemeral_keypair()

    # Locked initially
    lic, reason = ml_vault.load_activated_license(pubkey_b64=pub_b64)
    assert lic is None and reason == "LICENSE_LOCKED"

    # Wrong device rejected
    bad_dev_payload = {
        "email": "test@example.com",
        "device_id": "0" * 32,
        "models": ["porgan_structure_ml:v0.4.0"],
        "deks": {"default": base64.b64encode(os.urandom(32)).decode("ascii")},
        "issued_at": int(time.time()),
        "expires_at": int(time.time()) + 3600,
    }
    with pytest.raises(ml_vault.VaultError, match="LICENSE_DEVICE_MISMATCH"):
        ml_vault.save_activated_license(bad_dev_payload, _sign_payload(priv, bad_dev_payload), pubkey_b64=pub_b64)

    # Expired rejected
    exp_payload = {
        **bad_dev_payload,
        "device_id": ml_vault.get_device_id(),
        "expires_at": int(time.time()) - 10,
    }
    with pytest.raises(ml_vault.VaultError, match="LICENSE_EXPIRED"):
        ml_vault.save_activated_license(exp_payload, _sign_payload(priv, exp_payload), pubkey_b64=pub_b64)

    # Valid save & load via DPAPI
    dek = os.urandom(32)
    good_payload = {
        "email": "test@example.com",
        "device_id": ml_vault.get_device_id(),
        "models": ["porgan_structure_ml:v0.4.0"],
        "deks": {"porgan_structure_ml:v0.4.0": base64.b64encode(dek).decode("ascii")},
        "issued_at": int(time.time()),
        "expires_at": int(time.time()) + 3600,
    }
    ml_vault.save_activated_license(good_payload, _sign_payload(priv, good_payload), pubkey_b64=pub_b64)

    got_dek, err = ml_vault.get_active_model_dek("porgan_structure_ml", "v0.4.0", pubkey_b64=pub_b64)
    assert err is None and got_dek == dek

    assert ml_vault.clear_activated_license() is True
    lic2, reason2 = ml_vault.load_activated_license(pubkey_b64=pub_b64)
    assert lic2 is None and reason2 == "LICENSE_LOCKED"


def test_encrypted_bundle_in_ram_fail_closed_and_unlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_dir = Path("artifacts/models/porgan_structure_ml/research/v0.4.0")
    if not (src_dir / "model.onnx").is_file():
        pytest.skip("Plaintext v0.4.0 model.onnx not present on this machine")

    monkeypatch.setenv("PORGAN_VAULT_DIR", str(tmp_path / "vault"))
    enc_dir = tmp_path / "enc_v040"
    enc_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.name != "model.onnx":
            shutil.copy2(p, enc_dir / p.name)

    # Without license -> fail-closed LICENSE_LOCKED
    ml_structure.clear_model_cache()
    b_locked, err_locked, _ = ml_structure.validate_and_load_artifact_bundle(
        str(enc_dir), allow_research_models=True
    )
    assert b_locked is None and err_locked == "LICENSE_LOCKED"

    # Encrypt with ephemeral DEK and load in RAM via dek_override
    plain = (src_dir / "model.onnx").read_bytes()
    plain_sha = hashlib.sha256(plain).hexdigest().lower()
    dek = os.urandom(32)
    enc_bytes = ml_vault.encrypt_model_bytes(
        plain, dek, model_id="porgan_structure_ml", model_version="v0.4.0", plain_sha256=plain_sha
    )
    (enc_dir / "model.onnx.enc").write_bytes(enc_bytes)

    # Update manifest + checksums for this ephemeral copy
    manifest = json.loads((enc_dir / "model_manifest.json").read_text(encoding="utf-8"))
    manifest["model_sha256"] = plain_sha
    manifest["encrypted_model_file"] = "model.onnx.enc"
    manifest["encrypted_model_sha256"] = hashlib.sha256(enc_bytes).hexdigest().lower()
    (enc_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    chk = []
    for f in sorted(enc_dir.iterdir()):
        if f.is_file() and f.name != "checksums.sha256":
            chk.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    (enc_dir / "checksums.sha256").write_text("\n".join(chk) + "\n", encoding="utf-8")

    assert not (enc_dir / "model.onnx").exists()
    ml_structure.clear_model_cache()
    b_ok, err_ok, _ = ml_structure.validate_and_load_artifact_bundle(
        str(enc_dir), allow_research_models=True, dek_override=dek
    )
    assert err_ok is None and b_ok is not None
    assert not (enc_dir / "model.onnx").exists(), "Plaintext model.onnx must never be written to disk!"


def test_encrypted_backup_export_and_direct_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PORGAN_USER_MODELS_DIR", str(tmp_path / "user_models"))

    src_bundle = tmp_path / "src_bundle"
    src_bundle.mkdir()
    (src_bundle / "model.onnx.enc").write_bytes(b"PGMV1-FAKE-ENC")
    (src_bundle / "model.onnx").write_bytes(b"SHOULD-NOT-EXTRACT-PLAINTEXT")
    (src_bundle / "model_manifest.json").write_text(
        json.dumps({"model_id": "porgan_structure_ml", "model_version": "v0.4.0"}),
        encoding="utf-8",
    )

    bak_path = tmp_path / "test.porgan-vault"
    entries = [
        ("model_bundle", str(src_bundle / "model.onnx.enc")),
        ("model_bundle", str(src_bundle / "model.onnx")),
        ("model_bundle", str(src_bundle / "model_manifest.json")),
    ]
    res = ml_vault.export_encrypted_backup(str(bak_path), "StrongPass123!", entries)
    assert res["file_count"] == 3 and bak_path.is_file()

    # Wrong passphrase rejected
    with pytest.raises(ml_vault.VaultError) as exc_info:
        ml_vault.import_encrypted_backup(str(bak_path), "WrongPass123!", install_as_model=True)
    assert exc_info.value.code == "BACKUP_DECRYPT_FAILED"

    # Direct import installs model_bundle without plaintext model.onnx
    imp = ml_vault.import_encrypted_backup(str(bak_path), "StrongPass123!", install_as_model=True)
    inst = Path(imp["installed_dir"])
    assert (inst / "model.onnx.enc").is_file()
    assert (inst / "model_manifest.json").is_file()
    assert not (inst / "model.onnx").exists()

    # Path traversal guard
    with pytest.raises(ml_vault.VaultError) as exc_trav:
        ml_vault._safe_rel_path("../../evil.txt")
    assert exc_trav.value.code == "UNSAFE_ARCHIVE_PATH"


def test_totp_rfc6238_known_vector():
    # RFC 6238 SHA1 test vector for secret "12345678901234567890" at t=59 -> 94287082 -> 287082
    secret_b32 = base64.b32encode(b"12345678901234567890").decode("ascii")
    assert ml_vault.generate_totp_code(secret_b32, for_time=59) == "287082"
