"""
Porgan ML Vault CLI — Provision Ed25519 + AES-256-GCM keys, enroll Gmail accounts
with Google Authenticator TOTP + QR codes, encrypt ONNX bundles, and run
encrypted `.porgan-vault` backup/import operations.

NEVER store outputs from `init-vault` or `add-email` inside the git repository;
keep all private credentials under `D:\\porgan_data\\porgan_vault_private\\`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.dsp.ml_vault import (  # noqa: E402
    build_otpauth_uri,
    encrypt_model_bytes,
    export_encrypted_backup,
    generate_totp_code,
    import_encrypted_backup,
    worker_admin_add_email,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_qr_png(uri: str, out_png: Path) -> None:
    import qrcode

    img = qrcode.make(uri, box_size=10, border=4)
    img.save(str(out_png))


def _safe_email_slug(email: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in email.strip().lower()).strip("_")


def _new_user_record(email: str) -> dict[str, str]:
    clean = email.strip().lower()
    personal_key = f"PORGAN-{secrets.token_hex(4).upper()}-{secrets.token_hex(4).upper()}-{secrets.token_hex(4).upper()}"
    key_hash = hashlib.sha256(personal_key.encode("utf-8")).hexdigest()
    totp_b32 = base64.b32encode(os.urandom(20)).decode("ascii").rstrip("=")
    return {
        "email": clean,
        "personal_key": personal_key,
        "personal_key_hash": key_hash,
        "totp_secret_b32": totp_b32,
        "otpauth_uri": build_otpauth_uri(clean, totp_b32),
    }


def _write_private_outputs(
    private_dir: Path,
    admin_secrets: dict[str, Any],
) -> None:
    private_dir.mkdir(parents=True, exist_ok=True)
    (private_dir / "vault_admin_secrets.json").write_text(
        json.dumps(admin_secrets, indent=2),
        encoding="utf-8",
    )

    worker_users = {
        u["email"]: {
            "personal_key_hash": u["personal_key_hash"],
            "totp_secret_b32": u["totp_secret_b32"],
            "active": True,
        }
        for u in admin_secrets["users"]
    }
    worker_secrets = {
        "AUTH_USERS_JSON": json.dumps(worker_users, separators=(",", ":")),
        "MODEL_DEKS_JSON": json.dumps(admin_secrets["model_deks"], separators=(",", ":")),
        "ISSUER_ED25519_PKCS8_B64": admin_secrets["ed25519_pkcs8_b64"],
        "ADMIN_API_TOKEN": admin_secrets["admin_api_token"],
        "GMAIL_SMTP_USER": admin_secrets.get("gmail_smtp_user", ""),
    }
    (private_dir / "worker_secrets.json").write_text(
        json.dumps(worker_secrets, indent=2),
        encoding="utf-8",
    )

    lines = [
        "PORGAN HYBRID ML VAULT — PRIVATE CREDENTIALS (DO NOT COMMIT TO GIT)",
        "=" * 72,
        f"Worker URL        : {admin_secrets['worker_url']}",
        f"Ed25519 Public Key: {admin_secrets['ed25519_pubkey_b64']}",
        f"Admin API Token   : {admin_secrets['admin_api_token']}",
        f"Model ID/Version  : {admin_secrets['model_key']}",
        "",
        "AUTHORIZED GMAIL ACCOUNTS (Personal Key + Google Authenticator):",
        "-" * 72,
    ]
    for u in admin_secrets["users"]:
        qr_name = f"qr_{_safe_email_slug(u['email'])}.png"
        _write_qr_png(u["otpauth_uri"], private_dir / qr_name)
        lines.extend(
            [
                f"Email        : {u['email']}",
                f"Personal Key : {u['personal_key']}",
                f"TOTP Secret  : {u['totp_secret_b32']}",
                f"QR PNG       : {private_dir / qr_name}",
                f"otpauth URI  : {u['otpauth_uri']}",
                "-" * 72,
            ]
        )
    if admin_secrets.get("master_backup_passphrase"):
        lines.append(f"Master Backup Passphrase: {admin_secrets['master_backup_passphrase']}")
    (private_dir / "credentials_sheet.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_init_vault(args: argparse.Namespace) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    model_dir = Path(args.model_dir).resolve()
    private_dir = Path(args.private_dir).resolve()
    plain_onnx = model_dir / "model.onnx"
    manifest_path = model_dir / "model_manifest.json"
    checksums_path = model_dir / "checksums.sha256"

    if not plain_onnx.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Expected model.onnx and model_manifest.json in {model_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_id = str(manifest.get("model_id") or "porgan_structure_ml")
    model_version = str(manifest.get("model_version") or "v0.4.0")
    plain_bytes = plain_onnx.read_bytes()
    plain_sha = hashlib.sha256(plain_bytes).hexdigest().lower()

    dek = os.urandom(32)
    dek_b64 = base64.b64encode(dek).decode("ascii")
    enc_bytes = encrypt_model_bytes(
        plain_bytes,
        dek,
        model_id=model_id,
        model_version=model_version,
        plain_sha256=plain_sha,
    )
    enc_path = model_dir / "model.onnx.enc"
    enc_path.write_bytes(enc_bytes)
    enc_sha = hashlib.sha256(enc_bytes).hexdigest().lower()

    manifest["model_sha256"] = plain_sha
    manifest["encrypted_model_file"] = "model.onnx.enc"
    manifest["encrypted_model_sha256"] = enc_sha
    manifest["vault_format"] = "PGMV1"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Rebuild checksums.sha256 covering model.onnx.enc + all JSON metadata
    chk_lines = []
    for p in sorted(model_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in ("checksums.sha256", "model.onnx"):
            continue
        chk_lines.append(f"{_sha256_file(p)}  {p.name}")
    checksums_path.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    pkcs8_der = priv.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    pkcs8_b64 = base64.b64encode(pkcs8_der).decode("ascii")

    emails = [e.strip().lower() for e in args.emails.split(",") if e.strip()]
    users = [_new_user_record(e) for e in emails]
    model_key = f"{model_id}:{model_version}"

    admin_secrets = {
        "worker_url": args.worker_url.rstrip("/"),
        "model_key": model_key,
        "model_deks": {model_key: dek_b64, "default": dek_b64},
        "ed25519_pubkey_b64": pub_b64,
        "ed25519_pkcs8_b64": pkcs8_b64,
        "admin_api_token": secrets.token_hex(32),
        "gmail_smtp_user": emails[0] if emails else "",
        "users": users,
    }
    _write_private_outputs(private_dir, admin_secrets)

    print(
        json.dumps(
            {
                "ok": True,
                "ed25519_pubkey_b64": pub_b64,
                "encrypted_model": str(enc_path),
                "encrypted_sha256": enc_sha,
                "private_dir": str(private_dir),
                "enrolled_count": len(users),
            },
            indent=2,
        )
    )


def cmd_add_email(args: argparse.Namespace) -> None:
    private_dir = Path(args.private_dir).resolve()
    admin_path = private_dir / "vault_admin_secrets.json"
    admin_secrets = json.loads(admin_path.read_text(encoding="utf-8"))
    clean = args.email.strip().lower()

    if args.sync_worker:
        res = worker_admin_add_email(
            admin_secrets["admin_api_token"],
            clean,
            worker_url=admin_secrets["worker_url"],
        )
        rec = {
            "email": res["email"],
            "personal_key": res["personal_key"],
            "personal_key_hash": hashlib.sha256(res["personal_key"].encode("utf-8")).hexdigest(),
            "totp_secret_b32": res["totp_secret_b32"],
            "otpauth_uri": res["otpauth_uri"],
        }
    else:
        rec = _new_user_record(clean)

    admin_secrets["users"] = [u for u in admin_secrets["users"] if u["email"] != clean]
    admin_secrets["users"].append(rec)
    _write_private_outputs(private_dir, admin_secrets)
    print(
        json.dumps(
            {
                "ok": True,
                "email": clean,
                "qr_png": str(private_dir / f"qr_{_safe_email_slug(clean)}.png"),
                "synced_worker": bool(args.sync_worker),
            },
            indent=2,
        )
    )


def cmd_backup(args: argparse.Namespace) -> None:
    entries: list[tuple[str, str]] = []
    if args.model_dir:
        mdir = Path(args.model_dir).resolve()
        for p in sorted(mdir.iterdir()):
            if p.is_file() and p.name != "model.onnx":
                entries.append(("model_bundle", str(p)))
    if args.kaggle_dir:
        kdir = Path(args.kaggle_dir).resolve()
        for name in ("porgan_structure_ml_v040.zip", "checkpoints_v040.zip", "porgan-structure-ml-train.log"):
            p = kdir / name
            if p.is_file():
                entries.append(("training_kaggle", str(p)))
    if args.local_a4_dir:
        ldir = Path(args.local_a4_dir).resolve()
        a4 = ldir / "a4_segcnn"
        splits = ldir / "splits.json"
        if a4.is_dir():
            entries.append(("training_local/a4_segcnn", str(a4)))
        if splits.is_file():
            entries.append(("training_local", str(splits)))
    if args.private_dir:
        pdir = Path(args.private_dir).resolve()
        for p in sorted(pdir.iterdir()):
            if p.is_file() and not p.name.endswith(".porgan-vault"):
                entries.append(("vault_private", str(p)))

    res = export_encrypted_backup(args.out, args.passphrase, entries)
    print(json.dumps({"ok": True, **res}, indent=2))


def cmd_import(args: argparse.Namespace) -> None:
    res = import_encrypted_backup(
        args.infile,
        args.passphrase,
        dest_dir=args.dest,
        install_as_model=bool(args.install_model),
    )
    print(json.dumps({"ok": True, **res}, indent=2))


def cmd_totp_now(args: argparse.Namespace) -> None:
    print(generate_totp_code(args.secret))


def main() -> None:
    parser = argparse.ArgumentParser(description="Porgan ML Vault management CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-vault")
    p_init.add_argument("--model-dir", required=True)
    p_init.add_argument("--private-dir", required=True)
    p_init.add_argument("--emails", required=True)
    p_init.add_argument("--worker-url", default="https://porgan-vault-auth.4wards-music.workers.dev")
    p_init.set_defaults(func=cmd_init_vault)

    p_add = sub.add_parser("add-email")
    p_add.add_argument("--private-dir", required=True)
    p_add.add_argument("--email", required=True)
    p_add.add_argument("--sync-worker", action="store_true")
    p_add.set_defaults(func=cmd_add_email)

    p_bak = sub.add_parser("backup")
    p_bak.add_argument("--out", required=True)
    p_bak.add_argument("--passphrase", required=True)
    p_bak.add_argument("--model-dir", default=None)
    p_bak.add_argument("--kaggle-dir", default=None)
    p_bak.add_argument("--local-a4-dir", default=None)
    p_bak.add_argument("--private-dir", default=None)
    p_bak.set_defaults(func=cmd_backup)

    p_imp = sub.add_parser("import")
    p_imp.add_argument("--in", dest="infile", required=True)
    p_imp.add_argument("--passphrase", required=True)
    p_imp.add_argument("--dest", default=None)
    p_imp.add_argument("--install-model", action="store_true")
    p_imp.set_defaults(func=cmd_import)

    p_totp = sub.add_parser("totp-now")
    p_totp.add_argument("--secret", required=True)
    p_totp.set_defaults(func=cmd_totp_now)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
