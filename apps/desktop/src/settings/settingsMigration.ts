import { mergeBusConfigs } from "../busCatalog";
import { isSupportedLanguage } from "../i18n/locales";
import {
  AppSettings,
  CustomBusConfig,
  GainStageConfigState,
  SilenceConfigState,
  SystemSettings,
} from "../types";
import { WRITABLE_DAW_ID_SET } from "./dawCapabilities";
import {
  CURRENT_SCHEMA_VERSION,
  DEFAULT_GAINSTAGE,
  DEFAULT_SILENCE,
  DEFAULT_SYSTEM_SETTINGS,
  createDefaultSettings,
} from "./settingsDefaults";
import { normalizeHexColor } from "./settingsValidation";

export interface MigrationResult {
  settings: AppSettings;
  migratedFrom: number;
  needsPersist: boolean;
  warnings: string[];
}

function finiteOrDefault(val: unknown, fallback: number, min: number, max: number): number {
  if (typeof val !== "number" || !Number.isFinite(val)) return fallback;
  if (val < min || val > max) return fallback;
  return val;
}

function sanitizeBusKeywords(rawKw: unknown): string[] {
  if (!Array.isArray(rawKw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of rawKw) {
    const clean = String(item ?? "").trim();
    if (!clean) continue;
    const low = clean.toLowerCase();
    if (!seen.has(low)) {
      seen.add(low);
      out.push(clean);
    }
  }
  return out;
}

function migrateBusList(rawBuses: unknown, groupVocals: boolean): CustomBusConfig[] {
  const input = Array.isArray(rawBuses) ? (rawBuses as CustomBusConfig[]) : undefined;
  const merged = mergeBusConfigs(input, groupVocals);
  return merged.map((b) => ({
    ...b,
    hex_color: normalizeHexColor(b.hex_color, "#60CDFF"),
    keywords: sanitizeBusKeywords((b as CustomBusConfig).keywords),
  }));
}

function migrateSilence(raw: unknown): SilenceConfigState {
  const s = (raw && typeof raw === "object" ? raw : {}) as Partial<SilenceConfigState>;
  const validPresets = new Set(["natural", "standard", "tight", "custom"]);
  const validGrids = new Set(["bar", "half_bar", "beat", "half_beat", "off"]);

  return {
    enabled: typeof s.enabled === "boolean" ? s.enabled : DEFAULT_SILENCE.enabled,
    preset: validPresets.has(String(s.preset)) ? (s.preset as SilenceConfigState["preset"]) : DEFAULT_SILENCE.preset,
    threshold_db: finiteOrDefault(s.threshold_db, DEFAULT_SILENCE.threshold_db, -96, -10),
    min_silence_sec: finiteOrDefault(s.min_silence_sec, DEFAULT_SILENCE.min_silence_sec, 0.2, 60),
    pad_pre_sec: finiteOrDefault(s.pad_pre_sec, DEFAULT_SILENCE.pad_pre_sec, 0, 1.0),
    pad_post_sec: finiteOrDefault(s.pad_post_sec, DEFAULT_SILENCE.pad_post_sec, 0, 2.0),
    fade_in_ms: finiteOrDefault(s.fade_in_ms, DEFAULT_SILENCE.fade_in_ms, 0, 2000),
    fade_out_ms: finiteOrDefault(s.fade_out_ms, DEFAULT_SILENCE.fade_out_ms, 0, 2000),
    align_window_sec: finiteOrDefault(s.align_window_sec, DEFAULT_SILENCE.align_window_sec, 0, 30),
    grid_snap: validGrids.has(String(s.grid_snap)) ? (s.grid_snap as SilenceConfigState["grid_snap"]) : DEFAULT_SILENCE.grid_snap,
    auto_tempo: typeof s.auto_tempo === "boolean" ? s.auto_tempo : DEFAULT_SILENCE.auto_tempo,
    bpm_override: typeof s.bpm_override === "string" ? s.bpm_override : "",
  };
}

function migrateGainStage(raw: unknown): GainStageConfigState {
  const g = (raw && typeof raw === "object" ? raw : {}) as Partial<GainStageConfigState>;
  const winBars = typeof g.window_bars === "number" && [0, 4, 8].includes(g.window_bars)
    ? g.window_bars
    : DEFAULT_GAINSTAGE.window_bars;
  const targetPeak = finiteOrDefault(g.target_peak_db, DEFAULT_GAINSTAGE.target_peak_db, -24, 0);
  const ceiling = finiteOrDefault(g.peak_ceiling_db, DEFAULT_GAINSTAGE.peak_ceiling_db, -12, 0);
  return {
    target_lufs: finiteOrDefault(g.target_lufs, DEFAULT_GAINSTAGE.target_lufs, -36, -6),
    target_peak_db: targetPeak <= ceiling ? targetPeak : DEFAULT_GAINSTAGE.target_peak_db,
    peak_ceiling_db: targetPeak <= ceiling ? ceiling : DEFAULT_GAINSTAGE.peak_ceiling_db,
    window_bars: winBars,
    min_gain_diff_db: finiteOrDefault(g.min_gain_diff_db, DEFAULT_GAINSTAGE.min_gain_diff_db, 0, 12),
    phrase_hold_diff_db: finiteOrDefault(g.phrase_hold_diff_db, DEFAULT_GAINSTAGE.phrase_hold_diff_db, 0, 18),
    fade_ms: finiteOrDefault(g.fade_ms, DEFAULT_GAINSTAGE.fade_ms, 0, 200),
    phrase_safe: typeof g.phrase_safe === "boolean" ? g.phrase_safe : DEFAULT_GAINSTAGE.phrase_safe,
  };
}

function migrateSystem(raw: unknown): SystemSettings {
  const sys = (raw && typeof raw === "object" ? raw : {}) as Partial<SystemSettings>;
  const gen = (sys.general || {}) as Partial<SystemSettings["general"]>;
  const notif = (sys.notifications || {}) as Partial<SystemSettings["notifications"]>;
  const net = (sys.network || {}) as Partial<SystemSettings["network"]>;
  const cp = (net.customProxy || {}) as Partial<SystemSettings["network"]["customProxy"]>;
  const upd = (sys.updates || {}) as Partial<SystemSettings["updates"]>;
  const priv = (sys.privacy || {}) as Partial<SystemSettings["privacy"]>;

  return {
    general: {
      launchAtStartup: typeof gen.launchAtStartup === "boolean" ? gen.launchAtStartup : DEFAULT_SYSTEM_SETTINGS.general.launchAtStartup,
      minimizeToTray: typeof gen.minimizeToTray === "boolean" ? gen.minimizeToTray : DEFAULT_SYSTEM_SETTINGS.general.minimizeToTray,
      rememberWindowBounds: typeof gen.rememberWindowBounds === "boolean" ? gen.rememberWindowBounds : DEFAULT_SYSTEM_SETTINGS.general.rememberWindowBounds,
      disableAnimations: typeof gen.disableAnimations === "boolean" ? gen.disableAnimations : DEFAULT_SYSTEM_SETTINGS.general.disableAnimations,
      skipUAC: typeof gen.skipUAC === "boolean" ? gen.skipUAC : DEFAULT_SYSTEM_SETTINGS.general.skipUAC,
      language: isSupportedLanguage(gen.language) ? gen.language : DEFAULT_SYSTEM_SETTINGS.general.language,
      theme: gen.theme === "light" || gen.theme === "dark" || gen.theme === "system" ? gen.theme : DEFAULT_SYSTEM_SETTINGS.general.theme,
      density: gen.density === "compact" || gen.density === "comfortable" ? gen.density : DEFAULT_SYSTEM_SETTINGS.general.density,
      transparency: finiteOrDefault(gen.transparency, DEFAULT_SYSTEM_SETTINGS.general.transparency, 0, 50),
    },
    notifications: {
      silentMode: typeof notif.silentMode === "boolean" ? notif.silentMode : DEFAULT_SYSTEM_SETTINGS.notifications.silentMode,
      autoSilentOnFullscreen: typeof notif.autoSilentOnFullscreen === "boolean" ? notif.autoSilentOnFullscreen : DEFAULT_SYSTEM_SETTINGS.notifications.autoSilentOnFullscreen,
      showTrayNotifications: typeof notif.showTrayNotifications === "boolean" ? notif.showTrayNotifications : DEFAULT_SYSTEM_SETTINGS.notifications.showTrayNotifications,
      playSounds: typeof notif.playSounds === "boolean" ? notif.playSounds : DEFAULT_SYSTEM_SETTINGS.notifications.playSounds,
    },
    network: {
      proxyMode: net.proxyMode === "none" || net.proxyMode === "system" || net.proxyMode === "custom" ? net.proxyMode : DEFAULT_SYSTEM_SETTINGS.network.proxyMode,
      customProxy: {
        protocol: cp.protocol === "http" || cp.protocol === "socks4" || cp.protocol === "socks5" ? cp.protocol : DEFAULT_SYSTEM_SETTINGS.network.customProxy.protocol,
        host: typeof cp.host === "string" ? cp.host : "",
        port: typeof cp.port === "number" && Number.isInteger(cp.port) && cp.port >= 1 && cp.port <= 65535 ? cp.port : 8080,
        auth: typeof cp.auth === "boolean" ? cp.auth : false,
        username: typeof cp.username === "string" ? cp.username : "",
        password: typeof cp.password === "string" ? cp.password : "",
      },
    },
    updates: {
      frequency: upd.frequency === "auto" || upd.frequency === "notify" || upd.frequency === "manual" ? upd.frequency : DEFAULT_SYSTEM_SETTINGS.updates.frequency,
      autoCheck: typeof upd.autoCheck === "boolean" ? upd.autoCheck : DEFAULT_SYSTEM_SETTINGS.updates.autoCheck,
      autoDownload: typeof upd.autoDownload === "boolean" ? upd.autoDownload : DEFAULT_SYSTEM_SETTINGS.updates.autoDownload,
      betaChannel: typeof upd.betaChannel === "boolean" ? upd.betaChannel : DEFAULT_SYSTEM_SETTINGS.updates.betaChannel,
    },
    privacy: {
      sendCrashReports: typeof priv.sendCrashReports === "boolean" ? priv.sendCrashReports : DEFAULT_SYSTEM_SETTINGS.privacy.sendCrashReports,
      githubToken: typeof priv.githubToken === "string" ? priv.githubToken : "",
    },
  };
}

function sanitizeDefaultTemplates(raw: unknown): Record<string, string | null> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const out: Record<string, string | null> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    const dawId = String(k || "").trim().toLowerCase();
    if (!WRITABLE_DAW_ID_SET.has(dawId)) continue;
    if (v === null) {
      out[dawId] = null;
    } else if (typeof v === "string" && v.trim()) {
      out[dawId] = v.trim();
    }
  }
  return out;
}

function sanitizeStringList(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(trimmed);
    }
  }
  return out;
}

export function migrateSettings(raw: unknown, defaultOutDir = ""): MigrationResult {
  const def = createDefaultSettings(defaultOutDir);
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return {
      settings: def,
      migratedFrom: 0,
      needsPersist: false,
      warnings: [],
    };
  }

  const saved = raw as Record<string, unknown>;
  const rawVer = typeof saved.schemaVersion === "number" ? saved.schemaVersion : 0;
  const warnings: string[] = [];

  // v1 -> v2 changed groupVocals default to true
  const effectiveGroupVocals =
    rawVer < 2
      ? true
      : typeof saved.groupVocals === "boolean"
      ? saved.groupVocals
      : true;

  // Strip removed legacy DAWs (e.g. protools) and ensure valid target DAWs
  const rawTargets = Array.isArray(saved.mtTargetDaws) ? saved.mtTargetDaws : def.mtTargetDaws;
  const cleanTargets = rawTargets
    .map((d) => String(d ?? "").trim().toLowerCase())
    .filter((d) => WRITABLE_DAW_ID_SET.has(d));
  if (rawTargets.length > 0 && cleanTargets.length !== rawTargets.length) {
    warnings.push("Removed unsupported legacy DAW targets from mtTargetDaws.");
  }

  const merged: AppSettings = {
    schemaVersion: CURRENT_SCHEMA_VERSION,
    quickRunOnDrop: typeof saved.quickRunOnDrop === "boolean" ? saved.quickRunOnDrop : def.quickRunOnDrop,
    colorChildren: typeof saved.colorChildren === "boolean" ? saved.colorChildren : def.colorChildren,
    groupVocals: effectiveGroupVocals,
    overwriteExisting: typeof saved.overwriteExisting === "boolean" ? saved.overwriteExisting : def.overwriteExisting,
    detectMarkers: typeof saved.detectMarkers === "boolean" ? saved.detectMarkers : def.detectMarkers,
    useHybridMlStructure:
      typeof saved.useHybridMlStructure === "boolean" ? saved.useHybridMlStructure : def.useHybridMlStructure,
    mtOutDir: typeof saved.mtOutDir === "string" && saved.mtOutDir.trim() ? saved.mtOutDir : defaultOutDir,
    mtCreateSubfolder: typeof saved.mtCreateSubfolder === "boolean" ? saved.mtCreateSubfolder : def.mtCreateSubfolder,
    mtCopyAudio: typeof saved.mtCopyAudio === "boolean" ? saved.mtCopyAudio : def.mtCopyAudio,
    mtTargetDaws: cleanTargets.length > 0 ? cleanTargets : [...def.mtTargetDaws],
    busConfigs: migrateBusList(saved.busConfigs, effectiveGroupVocals),
    silence: migrateSilence(saved.silence),
    gainstage: migrateGainStage(saved.gainstage),
    system: migrateSystem(saved.system),
    windowBounds:
      saved.windowBounds && typeof saved.windowBounds === "object"
        ? (saved.windowBounds as AppSettings["windowBounds"])
        : undefined,
    recent: Array.isArray(saved.recent) ? (saved.recent as AppSettings["recent"]) : [],
    defaultTemplates: sanitizeDefaultTemplates(saved.defaultTemplates),
    customTemplateDirs: sanitizeStringList(saved.customTemplateDirs),
    pinnedTemplates: sanitizeStringList(saved.pinnedTemplates),
    includeFactoryTemplates: typeof saved.includeFactoryTemplates === "boolean" ? saved.includeFactoryTemplates : false,
    onboardingCompleted: typeof saved.onboardingCompleted === "boolean" ? saved.onboardingCompleted : true,
  };

  return {
    settings: merged,
    migratedFrom: rawVer,
    needsPersist: rawVer < CURRENT_SCHEMA_VERSION || warnings.length > 0 || !saved.system,
    warnings,
  };
}

export function validateImportedSettings(
  raw: unknown,
  defaultOutDir = ""
): { ok: true; settings: AppSettings; warnings: string[] } | { ok: false; error: string } {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, error: "Imported file is not a valid JSON settings object." };
  }
  const obj = raw as Record<string, unknown>;
  const knownKeys = [
    "schemaVersion",
    "silence",
    "gainstage",
    "busConfigs",
    "mtTargetDaws",
    "system",
    "quickRunOnDrop",
    "colorChildren",
    "groupVocals",
    "overwriteExisting",
    "detectMarkers",
    "useHybridMlStructure",
    "mtOutDir",
  ];
  if (!knownKeys.some((k) => k in obj)) {
    return {
      ok: false,
      error: "JSON file does not appear to be a valid Porgan settings export.",
    };
  }
  const res = migrateSettings(obj, defaultOutDir);
  return { ok: true, settings: res.settings, warnings: res.warnings };
}
