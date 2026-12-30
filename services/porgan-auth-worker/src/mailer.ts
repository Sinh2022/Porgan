import { connect } from "cloudflare:sockets";

export interface MailEnv {
  GMAIL_SMTP_USER?: string;
  GMAIL_APP_PASSWORD?: string;
  MAIL_WEBHOOK_URL?: string;
  MAIL_WEBHOOK_SECRET?: string;
  BREVO_API_KEY?: string;
  RESEND_API_KEY?: string;
}

export type MailProviderName = "gmail_smtp" | "webhook" | "brevo" | "resend" | null;

export function detectMailProvider(env: MailEnv): MailProviderName {
  if (env.GMAIL_SMTP_USER?.trim() && env.GMAIL_APP_PASSWORD?.trim()) return "gmail_smtp";
  if (env.MAIL_WEBHOOK_URL?.trim()) return "webhook";
  if (env.BREVO_API_KEY?.trim()) return "brevo";
  if (env.RESEND_API_KEY?.trim()) return "resend";
  return null;
}

class SmtpLineReader {
  private reader: ReadableStreamDefaultReader<Uint8Array>;
  private decoder = new TextDecoder();
  private buffer = "";

  constructor(readable: ReadableStream<Uint8Array>) {
    this.reader = readable.getReader();
  }

  async readResponse(): Promise<{ code: number; text: string }> {
    const lines: string[] = [];
    while (true) {
      let nlIdx = this.buffer.indexOf("\n");
      while (nlIdx === -1) {
        const { value, done } = await this.reader.read();
        if (done) {
          throw new Error("SMTP connection closed unexpectedly");
        }
        this.buffer += this.decoder.decode(value, { stream: true });
        nlIdx = this.buffer.indexOf("\n");
      }
      const line = this.buffer.slice(0, nlIdx).replace(/\r$/, "");
      this.buffer = this.buffer.slice(nlIdx + 1);
      lines.push(line);
      if (line.length >= 4 && line[3] === " ") {
        const code = Number(line.slice(0, 3));
        return { code, text: lines.join("\n") };
      }
    }
  }
}

async function sendViaGmailSmtp(
  user: string,
  appPassword: string,
  toEmail: string,
  subject: string,
  textBody: string
): Promise<void> {
  const socket = connect(
    { hostname: "smtp.gmail.com", port: 465 },
    { secureTransport: "on", allowHalfOpen: false }
  );
  const writer = socket.writable.getWriter();
  const reader = new SmtpLineReader(socket.readable);
  const enc = new TextEncoder();

  const sendLine = async (line: string) => {
    await writer.write(enc.encode(line + "\r\n"));
  };
  const expect = async (okCodes: number[], stage: string) => {
    const resp = await reader.readResponse();
    if (!okCodes.includes(resp.code)) {
      throw new Error(`SMTP ${stage} failed (${resp.code}): ${resp.text}`);
    }
    return resp;
  };

  try {
    await expect([220], "greeting");
    await sendLine("EHLO porgan-vault-auth.workers.dev");
    await expect([250], "EHLO");
    await sendLine("AUTH LOGIN");
    await expect([334], "AUTH LOGIN");
    await sendLine(btoa(user));
    await expect([334], "AUTH USER");
    await sendLine(btoa(appPassword.replace(/\s+/g, "")));
    await expect([235], "AUTH PASS");
    await sendLine(`MAIL FROM:<${user}>`);
    await expect([250], "MAIL FROM");
    await sendLine(`RCPT TO:<${toEmail}>`);
    await expect([250, 251], "RCPT TO");
    await sendLine("DATA");
    await expect([354], "DATA");
    const msg = [
      `From: "Porgan Vault" <${user}>`,
      `To: <${toEmail}>`,
      `Subject: ${subject}`,
      `MIME-Version: 1.0`,
      `Content-Type: text/plain; charset=UTF-8`,
      ``,
      textBody,
      `.`,
    ].join("\r\n");
    await writer.write(enc.encode(msg + "\r\n"));
    await expect([250], "BODY");
    await sendLine("QUIT");
    await expect([221], "QUIT").catch(() => undefined);
  } finally {
    try {
      await writer.close();
    } catch {
      // ignore close errors
    }
    try {
      await socket.close();
    } catch {
      // ignore close errors
    }
  }
}

export async function sendOtpEmail(
  env: MailEnv,
  toEmail: string,
  otpCode: string,
  deviceLabel: string
): Promise<MailProviderName> {
  const provider = detectMailProvider(env);
  if (!provider) {
    throw new Error("MAIL_PROVIDER_NOT_CONFIGURED");
  }

  const subject = `[Porgan] Ma OTP kich hoat Hybrid ML: ${otpCode}`;
  const textBody = [
    `Ma xac minh OTP (16 ky tu) cua ban la: ${otpCode}`,
    `Thiet bi yeu cau: ${deviceLabel || "Porgan Desktop"}`,
    `Ma co hieu luc trong 5 phut. Nhap ma nay vao cua so xac minh trong Porgan de bat Hybrid ML.`,
    `Khong chia se ma nay cho bat ky ai.`,
  ].join("\n\n");

  if (provider === "gmail_smtp") {
    await sendViaGmailSmtp(
      env.GMAIL_SMTP_USER!.trim(),
      env.GMAIL_APP_PASSWORD!.trim(),
      toEmail,
      subject,
      textBody
    );
    return provider;
  }

  if (provider === "webhook") {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (env.MAIL_WEBHOOK_SECRET?.trim()) {
      headers["X-Porgan-Webhook-Secret"] = env.MAIL_WEBHOOK_SECRET.trim();
    }
    const resp = await fetch(env.MAIL_WEBHOOK_URL!.trim(), {
      method: "POST",
      headers,
      body: JSON.stringify({ to: toEmail, subject, text: textBody, otp: otpCode }),
    });
    if (!resp.ok) {
      throw new Error(`Mail webhook HTTP ${resp.status}`);
    }
    return provider;
  }

  if (provider === "brevo") {
    const sender = env.GMAIL_SMTP_USER?.trim() || toEmail;
    const resp = await fetch("https://api.brevo.com/v3/smtp/email", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "api-key": env.BREVO_API_KEY!.trim(),
      },
      body: JSON.stringify({
        sender: { name: "Porgan Vault", email: sender },
        to: [{ email: toEmail }],
        subject,
        textContent: textBody,
      }),
    });
    if (!resp.ok) {
      throw new Error(`Brevo HTTP ${resp.status}`);
    }
    return provider;
  }

  const resp = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${env.RESEND_API_KEY!.trim()}`,
    },
    body: JSON.stringify({
      from: "Porgan Vault <onboarding@resend.dev>",
      to: [toEmail],
      subject,
      text: textBody,
    }),
  });
  if (!resp.ok) {
    throw new Error(`Resend HTTP ${resp.status}`);
  }
  return provider;
}
