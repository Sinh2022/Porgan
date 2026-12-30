import React, { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";

interface VaultStatusData {
  unlocked: boolean;
  email?: string | null;
  expires_at?: number | null;
  device_id?: string;
  lock_reason?: string | null;
  is_encrypted_model?: boolean;
  worker_url?: string;
  worker_health?: { ok?: boolean; mail_configured?: boolean; mail_provider?: string | null } | null;
}

interface AddedEmailResult {
  email: string;
  personal_key: string;
  totp_secret_b32: string;
  otpauth_uri: string;
  qr_svg?: string;
}

export const VaultLicensePanel: React.FC<{ isVi: boolean }> = ({ isVi }) => {
  const [status, setStatus] = useState<VaultStatusData | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ kind: "ok" | "err" | "info"; text: string } | null>(null);

  const [email, setEmail] = useState("");
  const [personalKey, setPersonalKey] = useState("");
  const [totpCode, setTotpCode] = useState("");
  const [challengeId, setChallengeId] = useState("");
  const [otpCode, setOtpCode] = useState("");

  const [backupPass, setBackupPass] = useState("");
  const [showAdmin, setShowAdmin] = useState(false);
  const [adminToken, setAdminToken] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [addedUser, setAddedUser] = useState<AddedEmailResult | null>(null);

  const refreshStatus = useCallback(async (checkWorker = false) => {
    try {
      const res = await invoke<VaultStatusData>("vault_status", {
        payload: { check_worker: checkWorker },
      });
      setStatus(res);
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    }
  }, []);

  useEffect(() => {
    void refreshStatus(false);
  }, [refreshStatus]);

  const handleRequestOtp = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const res = await invoke<{ challenge_id: string; masked_email: string; expires_in: number }>(
        "vault_request_otp",
        {
          payload: {
            email: email.trim(),
            personal_key: personalKey.trim(),
            totp_code: totpCode.trim(),
          },
        }
      );
      setChallengeId(res.challenge_id);
      setMsg({
        kind: "info",
        text: isVi
          ? `Đã gửi OTP về ${res.masked_email} (hiệu lực ${res.expires_in}s). Hãy nhập mã 6 số từ Gmail.`
          : `OTP sent to ${res.masked_email} (valid ${res.expires_in}s). Enter the 6-digit code from Gmail.`,
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyOtp = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const res = await invoke<{ email: string; model_version: string }>("vault_verify_otp", {
        payload: {
          challenge_id: challengeId,
          email: email.trim(),
          otp: otpCode.trim(),
        },
      });
      setChallengeId("");
      setOtpCode("");
      setTotpCode("");
      setPersonalKey("");
      await refreshStatus(false);
      setMsg({
        kind: "ok",
        text: isVi
          ? `Đã kích hoạt Hybrid ML ${res.model_version} vào RAM cho ${res.email}!`
          : `Unlocked Hybrid ML ${res.model_version} in RAM for ${res.email}!`,
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleDeactivate = async () => {
    setBusy(true);
    setMsg(null);
    try {
      await invoke("vault_deactivate");
      await refreshStatus(false);
      setMsg({
        kind: "info",
        text: isVi ? "Đã khóa lại Vault trên máy này." : "Vault locked on this machine.",
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleExportBackup = async () => {
    if (backupPass.length < 8) {
      setMsg({
        kind: "err",
        text: isVi ? "Mật khẩu backup phải có ít nhất 8 ký tự." : "Backup passphrase must be at least 8 characters.",
      });
      return;
    }
    const target = await save({
      title: isVi ? "Xuất gói Backup mã hóa (.porgan-vault)" : "Export Encrypted Backup (.porgan-vault)",
      defaultPath: "porgan_model_v040.porgan-vault",
      filters: [{ name: "Porgan Vault Backup", extensions: ["porgan-vault"] }],
    });
    if (typeof target !== "string" || !target) return;
    setBusy(true);
    setMsg(null);
    try {
      const res = await invoke<{ out_path: string; file_count: number }>("vault_export_backup", {
        payload: { out_path: target, passphrase: backupPass },
      });
      setMsg({
        kind: "ok",
        text: isVi
          ? `Đã xuất backup mã hóa (${res.file_count} file) -> ${res.out_path}`
          : `Exported encrypted backup (${res.file_count} files) -> ${res.out_path}`,
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleImportBackup = async () => {
    if (backupPass.length < 8) {
      setMsg({
        kind: "err",
        text: isVi ? "Nhập mật khẩu backup (>= 8 ký tự) trước khi nhập." : "Enter backup passphrase (>= 8 chars) first.",
      });
      return;
    }
    const picked = await open({
      title: isVi ? "Chọn file Backup (.porgan-vault)" : "Select Backup (.porgan-vault)",
      multiple: false,
      filters: [{ name: "Porgan Vault Backup", extensions: ["porgan-vault"] }],
    });
    if (typeof picked !== "string" || !picked) return;
    setBusy(true);
    setMsg(null);
    try {
      const res = await invoke<{ installed_dir: string; files_count: number; model_version: string }>(
        "vault_import_backup",
        { payload: { in_path: picked, passphrase: backupPass, install_as_model: true } }
      );
      await refreshStatus(false);
      setMsg({
        kind: "ok",
        text: isVi
          ? `Đã nhập model ${res.model_version} (${res.files_count} file) vào ${res.installed_dir}`
          : `Imported model ${res.model_version} (${res.files_count} files) into ${res.installed_dir}`,
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleAddEmail = async () => {
    setBusy(true);
    setMsg(null);
    setAddedUser(null);
    try {
      const res = await invoke<AddedEmailResult>("vault_add_email", {
        payload: { admin_token: adminToken.trim(), email: newEmail.trim() },
      });
      setAddedUser(res);
      setNewEmail("");
      setMsg({
        kind: "ok",
        text: isVi
          ? `Đã thêm ${res.email} lên Cloudflare Worker. Hãy quét mã QR vào Google Authenticator và lưu Personal Key.`
          : `Added ${res.email} to Cloudflare Worker. Scan the QR in Google Authenticator and save the Personal Key.`,
      });
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const expText =
    status?.expires_at ? new Date(status.expires_at * 1000).toLocaleDateString() : "";

  return (
    <div
      style={{
        marginTop: 14,
        padding: "12px 14px",
        borderRadius: 8,
        border: "1px solid var(--border-subtle, rgba(255,255,255,0.12))",
        background: "var(--surface-card, rgba(255,255,255,0.03))",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <strong style={{ fontSize: 13 }}>
            {isVi ? "Bảo mật Model Vault (AES-256-GCM In-RAM + 3FA Gmail)" : "Model Vault Security (AES-256-GCM In-RAM + 3FA)"}
          </strong>
          <div style={{ fontSize: 12, opacity: 0.8, marginTop: 2 }}>
            {status?.unlocked
              ? isVi
                ? `Đã kích hoạt: ${status.email} • Hạn: ${expText} • Giải mã trực tiếp trong RAM`
                : `Unlocked: ${status.email} • Expires: ${expText} • In-RAM decryption active`
              : isVi
              ? `Đang khóa (${status?.lock_reason ?? "LICENSE_LOCKED"}) • Model mã hóa không lộ file gốc trên đĩa`
              : `Locked (${status?.lock_reason ?? "LICENSE_LOCKED"}) • Encrypted ONNX protected on disk`}
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" className="win-btn compact" disabled={busy} onClick={() => void refreshStatus(true)}>
            {isVi ? "Kiểm tra Server" : "Check Server"}
          </button>
          {status?.unlocked && (
            <button type="button" className="win-btn compact" disabled={busy} onClick={handleDeactivate}>
              {isVi ? "Khóa / Đổi máy" : "Lock / Sign Out"}
            </button>
          )}
        </div>
      </div>

      {status?.worker_health && (
        <div style={{ fontSize: 11, opacity: 0.78, marginTop: 6 }}>
          Worker: {status.worker_url} •{" "}
          {status.worker_health.ok
            ? status.worker_health.mail_configured
              ? `Mail ready (${status.worker_health.mail_provider})`
              : isVi
              ? "Server online (chưa cấu hình GMAIL_APP_PASSWORD)"
              : "Server online (GMAIL_APP_PASSWORD not set)"
            : "Offline"}
        </div>
      )}

      {!status?.unlocked && (
        <div style={{ display: "grid", gap: 8, marginTop: 10 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 140px", gap: 8 }}>
            <input
              type="email"
              className="win-input"
              placeholder="Gmail (vd: your.name@gmail.com)"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
            <input
              type="password"
              className="win-input"
              placeholder="Personal Key (PORGAN-...)"
              value={personalKey}
              onChange={(e) => setPersonalKey(e.target.value)}
            />
            <input
              type="text"
              className="win-input"
              placeholder="TOTP (6 số)"
              maxLength={6}
              value={totpCode}
              onChange={(e) => setTotpCode(e.target.value)}
            />
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <button type="button" className="win-btn" disabled={busy} onClick={handleRequestOtp}>
              {isVi ? "1. Gửi mã OTP về Gmail" : "1. Send Gmail OTP"}
            </button>
            {challengeId && (
              <>
                <input
                  type="text"
                  className="win-input"
                  style={{ width: 140 }}
                  placeholder={isVi ? "OTP Gmail (6 số)" : "Gmail OTP (6 digits)"}
                  maxLength={6}
                  value={otpCode}
                  onChange={(e) => setOtpCode(e.target.value)}
                />
                <button type="button" className="win-btn" disabled={busy} onClick={handleVerifyOtp}>
                  {isVi ? "2. Xác minh & Kích hoạt RAM" : "2. Verify & Unlock RAM"}
                </button>
              </>
            )}
          </div>
        </div>
      )}

      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginTop: 10 }}>
        <input
          type="password"
          className="win-input"
          style={{ width: 220 }}
          placeholder={isVi ? "Mật khẩu Backup (>= 8 ký tự)" : "Backup passphrase (>= 8 chars)"}
          value={backupPass}
          onChange={(e) => setBackupPass(e.target.value)}
        />
        <button type="button" className="win-btn compact" disabled={busy} onClick={handleExportBackup}>
          {isVi ? "Xuất Backup (.porgan-vault)" : "Export Backup"}
        </button>
        <button type="button" className="win-btn compact" disabled={busy} onClick={handleImportBackup}>
          {isVi ? "Nhập Backup / Model trực tiếp" : "Direct Import Backup"}
        </button>
        <button
          type="button"
          className="win-link-btn"
          onClick={() => setShowAdmin((v) => !v)}
          style={{ marginLeft: "auto", fontSize: 12 }}
        >
          {showAdmin
            ? isVi
              ? "Ẩn quản lý Gmail ▲"
              : "Hide Gmail Admin ▲"
            : isVi
            ? "+ Thêm Gmail xác thực ▼"
            : "+ Add Authorized Gmail ▼"}
        </button>
      </div>

      {showAdmin && (
        <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px dashed rgba(255,255,255,0.12)", display: "grid", gap: 8 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr auto", gap: 8 }}>
            <input
              type="password"
              className="win-input"
              placeholder="Admin API Token"
              value={adminToken}
              onChange={(e) => setAdminToken(e.target.value)}
            />
            <input
              type="email"
              className="win-input"
              placeholder={isVi ? "Gmail mới cần cấp quyền" : "New Gmail to authorize"}
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
            />
            <button type="button" className="win-btn compact" disabled={busy} onClick={handleAddEmail}>
              {isVi ? "Tạo Key + QR" : "Mint Key + QR"}
            </button>
          </div>
          {addedUser && (
            <div style={{ fontSize: 12, padding: 10, borderRadius: 6, background: "rgba(0,0,0,0.22)" }}>
              <div><strong>Email:</strong> {addedUser.email}</div>
              <div><strong>Personal Key:</strong> <code>{addedUser.personal_key}</code></div>
              <div><strong>TOTP Secret (Base32):</strong> <code>{addedUser.totp_secret_b32}</code></div>
              {addedUser.qr_svg && (
                <div
                  style={{ marginTop: 8, width: 140, height: 140, background: "#fff", padding: 6, borderRadius: 6 }}
                  dangerouslySetInnerHTML={{ __html: addedUser.qr_svg }}
                />
              )}
            </div>
          )}
        </div>
      )}

      {msg && (
        <div
          style={{
            marginTop: 8,
            fontSize: 12,
            color: msg.kind === "err" ? "#f87171" : msg.kind === "ok" ? "#4ade80" : "#93c5fd",
          }}
        >
          {msg.text}
        </div>
      )}
    </div>
  );
};
