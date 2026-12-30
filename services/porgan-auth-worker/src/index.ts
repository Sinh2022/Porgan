import { detectMailProvider, MailEnv, sendOtpEmail } from "./mailer.ts";
import { timingSafeEqualAscii, verifyTotp } from "./totp.ts";

interface WorkerEnv extends MailEnv {
  AUTH_KV: KVNamespace;
  AUTH_USERS_JSON: string;
  MODEL_DEKS_JSON: string;
  ISSUER_ED25519_PKCS8_B64: string;
  ADMIN_API_TOKEN: string;
  GMAIL_SMTP_USER: string;
}

interface UserRecord {
  personal_key_hash: string;
  totp_secret_b32: string;
  active: boolean;
}

interface OtpChallenge {
  otp_hash: string;
  email: string;
  attempts: number;
  device_label: string;
}

function jsonResp(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function sha256Hex(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function maskEmail(email: string): string {
  const [local, dom] = email.split("@");
  if (!local || !dom) return "***";
  const head = local.slice(0, 2);
  return `${head}***@${dom}`;
}

async function loadUsers(env: WorkerEnv): Promise<Record<string, UserRecord>> {
  const base: Record<string, UserRecord> = {};
  try {
    const parsed = JSON.parse(env.AUTH_USERS_JSON || "{}");
    for (const [k, v] of Object.entries(parsed)) {
      base[k.trim().toLowerCase()] = v as UserRecord;
    }
  } catch {
    // ignore malformed static secret
  }
  const dynRaw = await env.AUTH_KV.get("users:dynamic");
  if (dynRaw) {
    try {
      const dyn = JSON.parse(dynRaw);
      for (const [k, v] of Object.entries(dyn)) {
        base[k.trim().toLowerCase()] = v as UserRecord;
      }
    } catch {
      // ignore malformed dynamic KV record
    }
  }
  return base;
}

function canonicalJson(obj: Record<string, unknown>): Uint8Array {
  const sortKeys = (val: unknown): unknown => {
    if (Array.isArray(val)) return val.map(sortKeys);
    if (val && typeof val === "object") {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(val as Record<string, unknown>).sort()) {
        out[k] = sortKeys((val as Record<string, unknown>)[k]);
      }
      return out;
    }
    return val;
  };
  return new TextEncoder().encode(JSON.stringify(sortKeys(obj)));
}

function b64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64.trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function bytesToB64(bytes: Uint8Array): string {
  let bin = "";
  for (const b of bytes) {
    bin += String.fromCharCode(b);
  }
  return btoa(bin);
}

async function signLicensePayload(
  payload: Record<string, unknown>,
  pkcs8B64: string
): Promise<string> {
  const key = await crypto.subtle.importKey(
    "pkcs8",
    b64ToBytes(pkcs8B64),
    { name: "Ed25519" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("Ed25519", key, canonicalJson(payload));
  return bytesToB64(new Uint8Array(sig));
}

async function checkRateLimit(kv: KVNamespace, key: string, maxReq = 5, ttlSec = 600): Promise<boolean> {
  const raw = await kv.get(key);
  const count = raw ? Number(raw) : 0;
  if (count >= maxReq) return false;
  await kv.put(key, String(count + 1), { expirationTtl: ttlSec });
  return true;
}

export default {
  async fetch(request: Request, env: WorkerEnv): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method.toUpperCase();

    console.log(JSON.stringify({ message: "incoming request", method, path }));

    if (method === "GET" && path === "/health") {
      const provider = detectMailProvider(env);
      return jsonResp(200, {
        ok: true,
        service: "porgan-vault-auth",
        version: "1.0.0",
        mail_configured: provider !== null,
        mail_provider: provider,
      });
    }

    if (method === "POST" && path === "/auth/request-otp") {
      let body: Record<string, unknown>;
      try {
        body = (await request.json()) as Record<string, unknown>;
      } catch {
        return jsonResp(400, { error: "BAD_JSON", message: "Invalid JSON body." });
      }

      const email = String(body.email || "").trim().toLowerCase();
      const personalKey = String(body.personal_key || "").trim();
      const totpCode = String(body.totp_code || "").trim();
      const deviceLabel = String(body.device_label || "Porgan Desktop").slice(0, 64);
      const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";

      if (!email || !personalKey || !totpCode) {
        return jsonResp(400, { error: "MISSING_FIELDS", message: "Vui lòng nhập đủ Gmail, Personal Key và mã Google Authenticator." });
      }

      const allowedIp = await checkRateLimit(env.AUTH_KV, `rl:ip:${clientIp}`, 10, 600);
      const allowedEmail = await checkRateLimit(env.AUTH_KV, `rl:email:${email}`, 5, 600);
      if (!allowedIp || !allowedEmail) {
        return jsonResp(429, { error: "RATE_LIMITED", message: "Quá nhiều yêu cầu OTP. Vui lòng thử lại sau vài phút." });
      }

      const users = await loadUsers(env);
      const user = users[email];
      if (!user || !user.active) {
        return jsonResp(401, { error: "UNAUTHORIZED_EMAIL", message: "Gmail chưa được cấp quyền hoặc đã bị thu hồi." });
      }

      const keyHash = await sha256Hex(personalKey);
      if (!timingSafeEqualAscii(keyHash, String(user.personal_key_hash || "").toLowerCase())) {
        return jsonResp(401, { error: "INVALID_PERSONAL_KEY", message: "Personal Key không khớp với Gmail này." });
      }

      const totpRes = await verifyTotp(user.totp_secret_b32, totpCode, 1);
      if (!totpRes.valid || totpRes.matchedStep === null) {
        return jsonResp(401, { error: "INVALID_TOTP", message: "Mã Google Authenticator không đúng hoặc đã hết hạn." });
      }

      const replayKey = `totp_used:${email}:${totpRes.matchedStep}`;
      if (await env.AUTH_KV.get(replayKey)) {
        return jsonResp(401, { error: "TOTP_REPLAYED", message: "Mã Google Authenticator này vừa được sử dụng. Hãy đợi mã 30s mới." });
      }
      await env.AUTH_KV.put(replayKey, "1", { expirationTtl: 90 });

      const randBytes = new Uint8Array(4);
      crypto.getRandomValues(randBytes);
      const otpNum =
        ((randBytes[0] << 24) | (randBytes[1] << 16) | (randBytes[2] << 8) | randBytes[3]) >>> 0;
      const otpCode = String(otpNum % 1_000_000).padStart(6, "0");
      const challengeId = crypto.randomUUID();
      const otpHash = await sha256Hex(otpCode);

      try {
        await sendOtpEmail(env, email, otpCode, deviceLabel);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error(JSON.stringify({ message: "otp send failed", error: msg }));
        if (msg.includes("MAIL_PROVIDER_NOT_CONFIGURED")) {
          return jsonResp(503, {
            error: "MAIL_PROVIDER_NOT_CONFIGURED",
            message: "Server chưa cấu hình GMAIL_APP_PASSWORD để gửi email OTP.",
          });
        }
        return jsonResp(502, { error: "MAIL_SEND_FAILED", message: `Không gửi được email OTP: ${msg}` });
      }

      const challenge: OtpChallenge = {
        otp_hash: otpHash,
        email,
        attempts: 0,
        device_label: deviceLabel,
      };
      await env.AUTH_KV.put(`otp:${challengeId}`, JSON.stringify(challenge), { expirationTtl: 300 });

      return jsonResp(200, {
        ok: true,
        challenge_id: challengeId,
        expires_in: 300,
        masked_email: maskEmail(email),
      });
    }

    if (method === "POST" && path === "/auth/verify-otp") {
      let body: Record<string, unknown>;
      try {
        body = (await request.json()) as Record<string, unknown>;
      } catch {
        return jsonResp(400, { error: "BAD_JSON", message: "Invalid JSON body." });
      }

      const challengeId = String(body.challenge_id || "").trim();
      const email = String(body.email || "").trim().toLowerCase();
      const otp = String(body.otp || "").trim();
      const deviceId = String(body.device_id || "").trim();

      if (!challengeId || !email || !/^\d{6}$/.test(otp) || !deviceId) {
        return jsonResp(400, { error: "MISSING_FIELDS", message: "Thiếu challenge_id, Gmail, OTP hoặc device_id." });
      }

      const kvKey = `otp:${challengeId}`;
      const raw = await env.AUTH_KV.get(kvKey);
      if (!raw) {
        return jsonResp(401, { error: "OTP_EXPIRED", message: "Mã OTP không tồn tại hoặc đã hết hạn." });
      }

      const challenge = JSON.parse(raw) as OtpChallenge;
      if (challenge.email !== email) {
        return jsonResp(401, { error: "OTP_EMAIL_MISMATCH", message: "Email không khớp với phiên OTP." });
      }

      const otpHash = await sha256Hex(otp);
      if (!timingSafeEqualAscii(otpHash, challenge.otp_hash)) {
        const nextAttempts = challenge.attempts + 1;
        if (nextAttempts >= 5) {
          await env.AUTH_KV.delete(kvKey);
          return jsonResp(401, { error: "OTP_MAX_ATTEMPTS", message: "Nhập sai OTP quá 5 lần. Hãy yêu cầu mã mới." });
        }
        challenge.attempts = nextAttempts;
        await env.AUTH_KV.put(kvKey, JSON.stringify(challenge), { expirationTtl: 300 });
        return jsonResp(401, { error: "INVALID_OTP", message: `Mã OTP không đúng (còn ${5 - nextAttempts} lần thử).` });
      }

      await env.AUTH_KV.delete(kvKey);

      const deks = JSON.parse(env.MODEL_DEKS_JSON || "{}") as Record<string, string>;
      const nowSec = Math.floor(Date.now() / 1000);
      const licensePayload: Record<string, unknown> = {
        email,
        device_id: deviceId,
        models: Object.keys(deks).filter((k) => k !== "default"),
        deks,
        issued_at: nowSec,
        expires_at: nowSec + 365 * 24 * 3600,
      };
      const signatureB64 = await signLicensePayload(licensePayload, env.ISSUER_ED25519_PKCS8_B64);

      return jsonResp(200, {
        ok: true,
        license_payload: licensePayload,
        signature_b64: signatureB64,
      });
    }

    if (method === "POST" && path === "/admin/users") {
      const auth = request.headers.get("Authorization") || "";
      const token = auth.startsWith("Bearer ") ? auth.slice(7).trim() : "";
      if (!token || !timingSafeEqualAscii(token, env.ADMIN_API_TOKEN || "")) {
        return jsonResp(401, { error: "UNAUTHORIZED_ADMIN", message: "Invalid Admin API token." });
      }

      let body: Record<string, unknown>;
      try {
        body = (await request.json()) as Record<string, unknown>;
      } catch {
        return jsonResp(400, { error: "BAD_JSON", message: "Invalid JSON body." });
      }

      const action = String(body.action || "upsert").trim().toLowerCase();
      const email = String(body.email || "").trim().toLowerCase();
      if (!email || !email.includes("@")) {
        return jsonResp(400, { error: "INVALID_EMAIL", message: "Invalid email." });
      }

      const dynRaw = await env.AUTH_KV.get("users:dynamic");
      const dyn: Record<string, UserRecord> = dynRaw ? JSON.parse(dynRaw) : {};

      if (action === "revoke") {
        if (dyn[email]) {
          dyn[email].active = false;
        } else {
          dyn[email] = { personal_key_hash: "", totp_secret_b32: "", active: false };
        }
        await env.AUTH_KV.put("users:dynamic", JSON.stringify(dyn));
        return jsonResp(200, { ok: true, email, active: false });
      }

      const keyHash = String(body.personal_key_hash || "").trim().toLowerCase();
      const totpB32 = String(body.totp_secret_b32 || "").trim().toUpperCase();
      if (!keyHash || !totpB32) {
        return jsonResp(400, { error: "MISSING_FIELDS", message: "personal_key_hash and totp_secret_b32 are required." });
      }
      dyn[email] = {
        personal_key_hash: keyHash,
        totp_secret_b32: totpB32,
        active: true,
      };
      await env.AUTH_KV.put("users:dynamic", JSON.stringify(dyn));
      return jsonResp(200, { ok: true, email, active: true });
    }

    return jsonResp(404, { error: "NOT_FOUND", message: "Route not found." });
  },
} satisfies ExportedHandler<WorkerEnv>;
