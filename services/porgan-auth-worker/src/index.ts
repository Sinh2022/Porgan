import { detectMailProvider, MailEnv, sendOtpEmail } from "./mailer.ts";
import { timingSafeEqualAscii, verifyTotp } from "./totp.ts";

interface WorkerEnv extends MailEnv {
  AUTH_KV: KVNamespace;
  AUTH_USERS_JSON: string;
  MODEL_DEKS_JSON: string;
  ISSUER_ED25519_PKCS8_B64: string;
  GMAIL_SMTP_USER: string;
}

interface UserRecord {
  personal_key_hash: string;
  totp_secret_b32: string;
  active: boolean;
}

interface OtpChallenge {
  otp_mac: string;
  email: string;
  attempts: number;
  device_label: string;
}

const OTP_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

function jsonResp(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function hmacSha256Hex(keyText: string, dataText: string): Promise<string> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(keyText),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(dataText));
  return Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function generateOtp16(): { raw: string; formatted: string } {
  const rand = new Uint8Array(16);
  crypto.getRandomValues(rand);
  let raw = "";
  for (let i = 0; i < 16; i++) {
    raw += OTP_ALPHABET[rand[i] & 31];
  }
  const formatted = `${raw.slice(0, 4)}-${raw.slice(4, 8)}-${raw.slice(8, 12)}-${raw.slice(12, 16)}`;
  return { raw, formatted };
}

function maskEmail(email: string): string {
  const [local, dom] = email.split("@");
  if (!local || !dom) return "***";
  const head = local.slice(0, 2);
  return `${head}***@${dom}`;
}

function loadServerUsers(env: WorkerEnv): Record<string, UserRecord> {
  const base: Record<string, UserRecord> = {};
  try {
    const parsed = JSON.parse(env.AUTH_USERS_JSON || "{}");
    for (const [k, v] of Object.entries(parsed)) {
      base[k.trim().toLowerCase()] = v as UserRecord;
    }
  } catch {
    // ignore malformed static secret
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
        version: "1.1.0",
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
      const totpCode = String(body.totp_code || "").trim();
      const deviceLabel = String(body.device_label || "Porgan Desktop").slice(0, 64);
      const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";

      if (!email || !totpCode) {
        return jsonResp(400, {
          error: "MISSING_FIELDS",
          message: "Vui lòng nhập đủ Email và mã Google Authenticator (6 chữ số).",
        });
      }

      const allowedIp = await checkRateLimit(env.AUTH_KV, `rl:ip:${clientIp}`, 10, 600);
      const allowedEmail = await checkRateLimit(env.AUTH_KV, `rl:email:${email}`, 5, 600);
      if (!allowedIp || !allowedEmail) {
        return jsonResp(429, {
          error: "RATE_LIMITED",
          message: "Quá nhiều yêu cầu xác minh. Vui lòng thử lại sau vài phút.",
        });
      }

      const users = loadServerUsers(env);
      const user = users[email];
      if (!user || !user.active || !user.personal_key_hash) {
        return jsonResp(401, {
          error: "UNAUTHORIZED_EMAIL",
          message: "Email chưa được cấp quyền hoặc Personal Key chưa cấu hình trên server.",
        });
      }

      const totpRes = await verifyTotp(user.totp_secret_b32, totpCode, 1);
      if (!totpRes.valid || totpRes.matchedStep === null) {
        return jsonResp(401, {
          error: "INVALID_TOTP",
          message: "Mã Google Authenticator không đúng hoặc đã hết hạn.",
        });
      }

      const replayKey = `totp_used:${email}:${totpRes.matchedStep}`;
      if (await env.AUTH_KV.get(replayKey)) {
        return jsonResp(401, {
          error: "TOTP_REPLAYED",
          message: "Mã Google Authenticator này vừa được sử dụng. Hãy đợi mã 30s mới.",
        });
      }
      await env.AUTH_KV.put(replayKey, "1", { expirationTtl: 90 });

      const { raw: otpRaw, formatted: otpFormatted } = generateOtp16();
      const challengeId = crypto.randomUUID();
      const otpMac = await hmacSha256Hex(String(user.personal_key_hash).toLowerCase(), otpRaw);

      try {
        await sendOtpEmail(env, email, otpFormatted, deviceLabel);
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
        otp_mac: otpMac,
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
        otp_length: 16,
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
      const cleanOtp = String(body.otp || "").replace(/[\s-]+/g, "").toUpperCase();
      const deviceId = String(body.device_id || "").trim();

      if (!challengeId || !email || !/^[A-Z2-9]{16}$/.test(cleanOtp) || !deviceId) {
        return jsonResp(400, {
          error: "MISSING_FIELDS",
          message: "Thiếu thông tin hoặc mã OTP không đủ 16 ký tự hợp lệ.",
        });
      }

      const users = loadServerUsers(env);
      const user = users[email];
      if (!user || !user.active || !user.personal_key_hash) {
        return jsonResp(401, { error: "UNAUTHORIZED_EMAIL", message: "Email không hợp lệ trên server." });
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

      const expectedMac = await hmacSha256Hex(String(user.personal_key_hash).toLowerCase(), cleanOtp);
      if (!timingSafeEqualAscii(expectedMac, challenge.otp_mac)) {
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

    return jsonResp(404, { error: "NOT_FOUND", message: "Route not found." });
  },
} satisfies ExportedHandler<WorkerEnv>;
