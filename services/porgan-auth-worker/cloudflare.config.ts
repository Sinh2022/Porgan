import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
  worker: {
    name: "porgan-vault-auth",
    entrypoint,
    compatibilityDate: "2026-12-30",
    compatibilityFlags: ["nodejs_compat"],
    observability: {
      enabled: true,
      logs: { enabled: true, headSamplingRate: 1 },
      traces: { enabled: true, headSamplingRate: 1 },
    },
    env: {
      AUTH_KV: bindings.kv({ id: "3a9110bccf874056ac214d92c2f3a0b4" }),
      AUTH_USERS_JSON: bindings.secret(),
      MODEL_DEKS_JSON: bindings.secret(),
      ISSUER_ED25519_PKCS8_B64: bindings.secret(),
      ADMIN_API_TOKEN: bindings.secret(),
      GMAIL_SMTP_USER: bindings.secret(),
    },
  },
});
