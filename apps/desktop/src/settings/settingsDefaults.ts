import { BUILTIN_BUS_DEFAULTS, mergeBusConfigs } from "../busCatalog";
import {
  AppSettings,
  GainStageConfigState,
  SettingsCategoryId,
  SilenceConfigState,
  SystemSettings,
} from "../types";

export const CURRENT_SCHEMA_VERSION = 9;

export const SONG_STRUCTURE_LABELS = [
  "INTRO",
  "VERSE",
  "PRE",
  "CHORUS",
  "POST",
  "BRIDGE",
  "FINAL CHORUS",
  "OUTRO",
  "INSTRUMENTAL",
  "TRANSITION",
  "UNKNOWN",
] as const;

export const BUS_DESCRIPTIONS: Record<string, string> = {
  "DRUM BUS": "Kick, snare, hi-hat, overheads, rooms, and drum kit shells.",
  "PERCUSSION BUS": "Shakers, tambourine, congas, bongos, and auxiliary percussion.",
  "BASS BUS": "Electric bass, synth bass, 808 sub, upright & double bass.",
  "GUITAR BUS": "Acoustic, electric, clean, crunch, lead, and rhythm guitars.",
  "KEY BUS": "Acoustic piano, Rhodes, Wurlitzer, organ, clavinet, and mallets.",
  "SYNTH BUS": "Pads, plucks, leads, arps, risers, and electronic synthesizers.",
  "STRINGS BUS": "Violins, violas, cellos, harp, orchestral & chamber strings.",
  "BRASS BUS": "Trumpets, French horns, trombones, tuba, and brass ensembles.",
  "WOODWINDS BUS": "Flute, clarinet, oboe, saxophone, bassoon, and woodwinds.",
  "CHOIR BUS": "Choirs, soprano/alto/tenor ensembles, chants, and vocal pads.",
  "WORLD BUS": "Ethnic, folk, sitar, erhu, koto, dan tranh, ukulele, accordion.",
  "FX BUS": "Catch-all bus for sound effects, transitions, and unmatched tracks.",
  "VOCAL BUS": "Lead vocals, harmonies, doubles, adlibs, and rap (synced with Vocal grouping).",
};

export const SILENCE_PRESETS: Record<
  "natural" | "standard" | "tight",
  {
    label: string;
    labelVi: string;
    desc: string;
    values: Pick<
      SilenceConfigState,
      | "preset"
      | "threshold_db"
      | "min_silence_sec"
      | "fade_in_ms"
      | "fade_out_ms"
      | "align_window_sec"
      | "grid_snap"
    >;
  }
> = {
  natural: {
    label: "Natural",
    labelVi: "Tự nhiên",
    desc: "-65 dB • 5.0 s • 20/40 ms • 1 Bar",
    values: {
      preset: "natural",
      threshold_db: -65,
      min_silence_sec: 5.0,
      fade_in_ms: 20,
      fade_out_ms: 40,
      align_window_sec: 4.5,
      grid_snap: "bar",
    },
  },
  standard: {
    label: "Standard",
    labelVi: "Tiêu chuẩn",
    desc: "-60 dB • 4.0 s • 15/30 ms • 1 Bar",
    values: {
      preset: "standard",
      threshold_db: -60,
      min_silence_sec: 4.0,
      fade_in_ms: 15,
      fade_out_ms: 30,
      align_window_sec: 4.0,
      grid_snap: "bar",
    },
  },
  tight: {
    label: "Tight",
    labelVi: "Gọn gàng",
    desc: "-54 dB • 2.0 s • 10/20 ms • 1/2 Bar",
    values: {
      preset: "tight",
      threshold_db: -54,
      min_silence_sec: 2.0,
      fade_in_ms: 10,
      fade_out_ms: 20,
      align_window_sec: 2.5,
      grid_snap: "half_bar",
    },
  },
};

export const DEFAULT_SILENCE: SilenceConfigState = {
  enabled: true,
  preset: "standard",
  threshold_db: -60,
  min_silence_sec: 4.0,
  pad_pre_sec: 0.05,
  pad_post_sec: 0.15,
  fade_in_ms: 15,
  fade_out_ms: 30,
  align_window_sec: 4.0,
  grid_snap: "bar",
  auto_tempo: true,
  bpm_override: "",
};

export const DEFAULT_GAINSTAGE: GainStageConfigState = {
  target_lufs: -18,
  target_peak_db: -8,
  peak_ceiling_db: -3,
  window_bars: 8,
  min_gain_diff_db: 1.5,
  phrase_hold_diff_db: 4.0,
  fade_ms: 10,
  phrase_safe: true,
};

export const DEFAULT_SYSTEM_SETTINGS: SystemSettings = {
  general: {
    launchAtStartup: false,
    minimizeToTray: true,
    rememberWindowBounds: true,
    disableAnimations: false,
    skipUAC: false,
    language: "en-US",
    theme: "dark",
    density: "compact",
    transparency: 0,
  },
  notifications: {
    silentMode: false,
    autoSilentOnFullscreen: true,
    showTrayNotifications: true,
    playSounds: true,
  },
  network: {
    proxyMode: "system",
    customProxy: {
      protocol: "http",
      host: "",
      port: 8080,
      auth: false,
      username: "",
      password: "",
    },
  },
  updates: {
    frequency: "notify",
    autoCheck: true,
    autoDownload: false,
    betaChannel: false,
  },
  privacy: {
    sendCrashReports: true,
    githubToken: "",
  },
};

export function createDefaultSettings(defaultOutDir = ""): AppSettings {
  return {
    schemaVersion: CURRENT_SCHEMA_VERSION,
    quickRunOnDrop: false,
    colorChildren: true,
    groupVocals: true,
    overwriteExisting: false,
    detectMarkers: true,
    useHybridMlStructure: false,
    mtOutDir: defaultOutDir,
    mtCreateSubfolder: true,
    mtCopyAudio: false,
    mtTargetDaws: ["nuendo", "flstudio"],
    busConfigs: BUILTIN_BUS_DEFAULTS.map((b) => ({ ...b, keywords: [] })),
    silence: { ...DEFAULT_SILENCE },
    gainstage: { ...DEFAULT_GAINSTAGE },
    system: JSON.parse(JSON.stringify(DEFAULT_SYSTEM_SETTINGS)) as SystemSettings,
    recent: [],
    defaultTemplates: {},
    customTemplateDirs: [],
    pinnedTemplates: [],
    includeFactoryTemplates: false,
    onboardingCompleted: false,
  };
}

export const DEFAULT_SETTINGS: AppSettings = createDefaultSettings("");

export function resetCategorySettings(
  current: AppSettings,
  categoryId: SettingsCategoryId,
  defaultOutDir = ""
): AppSettings {
  const def = createDefaultSettings(defaultOutDir);
  switch (categoryId) {
    case "general":
      return {
        ...current,
        quickRunOnDrop: def.quickRunOnDrop,
        system: {
          ...current.system,
          general: { ...def.system.general },
          notifications: { ...def.system.notifications },
        },
      };
    case "safety":
      return {
        ...current,
        overwriteExisting: def.overwriteExisting,
      };
    case "dawExport":
      return {
        ...current,
        mtOutDir: def.mtOutDir,
        mtCreateSubfolder: def.mtCreateSubfolder,
        mtCopyAudio: def.mtCopyAudio,
        mtTargetDaws: [...def.mtTargetDaws],
        defaultTemplates: {},
        overwriteExisting: def.overwriteExisting,
      };
    case "buses":
      return {
        ...current,
        groupVocals: def.groupVocals,
        colorChildren: def.colorChildren,
        busConfigs: mergeBusConfigs([], def.groupVocals),
      };
    case "tempo":
      return {
        ...current,
        detectMarkers: def.detectMarkers,
        useHybridMlStructure: def.useHybridMlStructure,
        silence: {
          ...current.silence,
          auto_tempo: def.silence.auto_tempo,
          bpm_override: def.silence.bpm_override,
        },
      };
    case "silence":
      return {
        ...current,
        silence: {
          ...def.silence,
          auto_tempo: current.silence.auto_tempo,
          bpm_override: current.silence.bpm_override,
        },
      };
    case "markers":
      return {
        ...current,
        detectMarkers: def.detectMarkers,
        useHybridMlStructure: def.useHybridMlStructure,
      };
    case "gainstage":
      return {
        ...current,
        gainstage: { ...def.gainstage },
      };
    case "networkUpdates":
      return {
        ...current,
        system: {
          ...current.system,
          network: JSON.parse(JSON.stringify(def.system.network)),
          updates: { ...def.system.updates },
        },
      };
    case "diagnostics":
      return {
        ...current,
        system: {
          ...current.system,
          privacy: { ...def.system.privacy },
        },
      };
    case "compatibility":
    default:
      return current;
  }
}

export function resetAllPreferences(
  current: AppSettings,
  defaultOutDir = "",
  preserveRecent = true
): AppSettings {
  const def = createDefaultSettings(defaultOutDir);
  return {
    ...def,
    windowBounds: current.windowBounds,
    recent: preserveRecent ? [...(current.recent || [])] : [],
    customTemplateDirs: current.customTemplateDirs || [],
    pinnedTemplates: current.pinnedTemplates || [],
    onboardingCompleted: true,
  };
}
