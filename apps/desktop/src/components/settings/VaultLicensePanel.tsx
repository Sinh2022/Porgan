import React, { useCallback, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { invoke } from "@tauri-apps/api/core";

interface VaultStatusData {
  unlocked: boolean;
  email?: string | null;
  expires_at?: number | null;
  lock_reason?: string | null;
}

interface VaultLicensePanelProps {
  isVi: boolean;
  onVaultStatusChange: (unlocked: boolean) => void;
  onActivated: () => void;
  onLocked: () => void;
}

export const VaultLicensePanel: React.FC<VaultLicensePanelProps> = ({
  isVi,
  onVaultStatusChange,
  onActivated,
  onLocked,
}) => {
  const [status, setStatus] = useState<VaultStatusData | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ kind: "ok" | "err" | "info"; text: string } | null>(null);

  const [email, setEmail] = useState("");
  const [totpCode, setTotpCode] = useState("");

  const [otpModalOpen, setOtpModalOpen] = useState(false);
  const [challengeId, setChallengeId] = useState("");
  const [maskedEmail, setMaskedEmail] = useState("");
  const [otpCode, setOtpCode] = useState("");

  const refreshStatus = useCallback(async () => {
    try {
      const res = await invoke<VaultStatusData>("vault_status", {
        payload: { check_worker: false },
      });
      setStatus(res);
      onVaultStatusChange(Boolean(res.unlocked));
    } catch (e) {
      setMsg({ kind: "err", text: String(e) });
    }
  }, [onVaultStatusChange]);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  const handleSubmitAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setMsg(null);
    try {
      const res = await invoke<{ challenge_id: string; masked_email: string; expires_in: number }>(
        "vault_request_otp",
        {
          payload: {
            email: email.trim(),
            totp_code: totpCode.trim(),
          },
        }
      );
      setChallengeId(res.challenge_id);
      setMaskedEmail(res.masked_email || email.trim());
      setOtpCode("");
      setOtpModalOpen(true);
      setMsg({
        kind: "info",
        text: isVi
          ? `Đã gửi mã OTP 16 ký tự tới ${res.masked_email}. Hãy nhập mã vào cửa sổ xác minh.`
          : `Sent 16-character OTP to ${res.masked_email}. Enter it in the verification popup.`,
      });
    } catch (err) {
      setMsg({ kind: "err", text: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault();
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
      setOtpModalOpen(false);
      setChallengeId("");
      setOtpCode("");
      setTotpCode("");
      await refreshStatus();
      onActivated();
      setMsg({
        kind: "ok",
        text: isVi
          ? `Xác minh thành công cho ${res.email}. Hybrid ML (${res.model_version}) đã được bật!`
          : `Verified for ${res.email}. Hybrid ML (${res.model_version}) is now enabled!`,
      });
    } catch (err) {
      setMsg({ kind: "err", text: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleDeactivate = async () => {
    setBusy(true);
    setMsg(null);
    try {
      await invoke("vault_deactivate");
      await refreshStatus();
      onLocked();
      setMsg({
        kind: "info",
        text: isVi ? "Đã khóa lại Hybrid ML trên máy này." : "Hybrid ML locked on this machine.",
      });
    } catch (err) {
      setMsg({ kind: "err", text: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const expText = status?.expires_at ? new Date(status.expires_at * 1000).toLocaleDateString() : "";

  return (
    <div
      style={{
        marginTop: 10,
        padding: "12px 14px",
        borderRadius: 8,
        border: "1px solid var(--border-subtle, rgba(255,255,255,0.12))",
        background: "var(--surface-card, rgba(255,255,255,0.03))",
      }}
    >
      {status?.unlocked ? (
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ fontSize: 12 }}>
            <strong style={{ color: "#4ade80" }}>
              {isVi ? `Đã xác minh: ${status.email}` : `Verified: ${status.email}`}
            </strong>
            <span style={{ opacity: 0.78 }}>
              {expText ? ` • ${isVi ? "Hạn" : "Expires"}: ${expText}` : ""}
              {" • "}
              {isVi ? "Giải mã trực tiếp trong RAM" : "In-RAM AES-256-GCM"}
            </span>
          </div>
          <button type="button" className="win-btn compact" disabled={busy} onClick={handleDeactivate}>
            {isVi ? "Khóa / Đổi tài khoản" : "Lock / Switch Account"}
          </button>
        </div>
      ) : (
        <form onSubmit={handleSubmitAuth} style={{ display: "grid", gap: 8 }}>
          <div style={{ fontSize: 12, opacity: 0.82 }}>
            {isVi
              ? "Xác minh Email + Google Authenticator để nhận mã OTP 16 ký tự và kích hoạt Hybrid ML."
              : "Verify Email + Google Authenticator to receive a 16-character Email OTP and enable Hybrid ML."}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 180px auto", gap: 8, alignItems: "center" }}>
            <input
              type="email"
              className="win-input"
              placeholder="Email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
            <input
              type="text"
              className="win-input"
              placeholder="Authenticator Code"
              maxLength={6}
              value={totpCode}
              onChange={(e) => setTotpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
              required
            />
            <button type="submit" className="win-btn" disabled={busy}>
              {busy ? (isVi ? "Đang gửi..." : "Sending...") : "Submit"}
            </button>
          </div>
        </form>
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

      {otpModalOpen &&
        createPortal(
          <div
            role="dialog"
            aria-modal="true"
            style={{
              position: "fixed",
              inset: 0,
              zIndex: 9999,
              background: "rgba(0, 0, 0, 0.68)",
              backdropFilter: "blur(6px)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: 16,
            }}
          >
            <form
              onSubmit={handleVerifyOtp}
              style={{
                width: "100%",
                maxWidth: 440,
                background: "var(--bg-surface, #1f242d)",
                border: "1px solid var(--border-subtle, rgba(255,255,255,0.16))",
                borderRadius: 12,
                padding: "20px 22px",
                boxShadow: "0 20px 50px rgba(0,0,0,0.55)",
                display: "grid",
                gap: 12,
                color: "var(--text-primary, #f3f4f6)",
              }}
            >
              <div style={{ fontSize: 16, fontWeight: 600 }}>
                {isVi ? "Xác minh OTP Email (16 ký tự)" : "Email OTP Verification (16 characters)"}
              </div>
              <div style={{ fontSize: 12.5, opacity: 0.85, lineHeight: 1.45 }}>
                {isVi
                  ? `Mã OTP 16 ký tự đã được gửi tới ${maskedEmail}. Nhập chính xác mã (có hoặc không có dấu gạch ngang) để kích hoạt Hybrid ML.`
                  : `A 16-character OTP was sent to ${maskedEmail}. Enter it below (with or without hyphens) to enable Hybrid ML.`}
              </div>
              <input
                type="text"
                autoFocus
                className="win-input"
                placeholder="XXXX-XXXX-XXXX-XXXX"
                maxLength={24}
                value={otpCode}
                onChange={(e) => setOtpCode(e.target.value.toUpperCase())}
                style={{
                  fontFamily: "Consolas, monospace",
                  fontSize: 15,
                  letterSpacing: "0.08em",
                  textAlign: "center",
                  padding: "10px 12px",
                }}
                required
              />
              {msg && msg.kind === "err" && (
                <div style={{ fontSize: 12, color: "#f87171" }}>{msg.text}</div>
              )}
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
                <button
                  type="button"
                  className="win-btn compact"
                  disabled={busy}
                  onClick={() => {
                    setOtpModalOpen(false);
                    setOtpCode("");
                  }}
                >
                  {isVi ? "Hủy" : "Cancel"}
                </button>
                <button type="submit" className="win-btn" disabled={busy}>
                  {busy
                    ? isVi
                      ? "Đang xác minh..."
                      : "Verifying..."
                    : isVi
                    ? "Xác minh & Bật Hybrid ML"
                    : "Verify & Enable Hybrid ML"}
                </button>
              </div>
            </form>
          </div>,
          document.body
        )}
    </div>
  );
};
