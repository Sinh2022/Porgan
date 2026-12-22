import { BUILTIN_BUS_DEFAULTS, mergeBusConfigs } from "../busCatalog";
import { AppSettings, CustomBusConfig, StudioProfile } from "../types";

export const BUILTIN_PROFILES: StudioProfile[] = [
  {
    id: "pop_vocal",
    name: "Pop / Modern Vocal",
    description: "Balanced 13-Bus layout with Standard silence cutting and -18 LUFS / -8 dBFS mix prep.",
    isBuiltin: true,
    groupVocals: true,
    colorChildren: true,
    detectMarkers: true,
    enabledBusIds: BUILTIN_BUS_DEFAULTS.map((b) => b.id),
    silence: {
      enabled: true,
      preset: "standard",
      threshold_db: -60,
      min_silence_sec: 4.0,
      fade_in_ms: 15,
      fade_out_ms: 30,
      align_window_sec: 4.0,
      grid_snap: "bar",
      pad_pre_sec: 0.05,
      pad_post_sec: 0.15,
    },
    gainstage: {
      target_lufs: -18,
      target_peak_db: -8,
      peak_ceiling_db: -3,
      window_bars: 8,
      phrase_safe: true,
    },
  },
  {
    id: "rock_band",
    name: "Rock / Live Band",
    description: "Focused band Buses (Drums, Perc, Bass, Guitar, Keys, Synth, Vocal, FX) with Tight silence trimming.",
    isBuiltin: true,
    groupVocals: true,
    colorChildren: true,
    detectMarkers: true,
    enabledBusIds: [
      "DRUM BUS",
      "PERCUSSION BUS",
      "BASS BUS",
      "GUITAR BUS",
      "KEY BUS",
      "SYNTH BUS",
      "VOCAL BUS",
      "FX BUS",
    ],
    silence: {
      enabled: true,
      preset: "tight",
      threshold_db: -54,
      min_silence_sec: 2.0,
      fade_in_ms: 10,
      fade_out_ms: 20,
      align_window_sec: 2.5,
      grid_snap: "half_bar",
      pad_pre_sec: 0.04,
      pad_post_sec: 0.12,
    },
    gainstage: {
      target_lufs: -18,
      target_peak_db: -8,
      peak_ceiling_db: -3,
      window_bars: 8,
      phrase_safe: true,
    },
  },
  {
    id: "orchestral",
    name: "Orchestral / Acoustic",
    description: "Full 13-Bus ensemble with Natural reverb-tail preservation and Full-Section phrase-safe leveling.",
    isBuiltin: true,
    groupVocals: true,
    colorChildren: true,
    detectMarkers: true,
    enabledBusIds: BUILTIN_BUS_DEFAULTS.map((b) => b.id),
    silence: {
      enabled: true,
      preset: "natural",
      threshold_db: -65,
      min_silence_sec: 5.0,
      fade_in_ms: 20,
      fade_out_ms: 40,
      align_window_sec: 4.5,
      grid_snap: "bar",
      pad_pre_sec: 0.08,
      pad_post_sec: 0.3,
    },
    gainstage: {
      target_lufs: -18,
      target_peak_db: -10,
      peak_ceiling_db: -3,
      window_bars: 0,
      phrase_safe: true,
    },
  },
  {
    id: "edm_electronic",
    name: "EDM / Electronic",
    description: "Punchy electronic stems (Drums, Perc, Bass, Synth, Keys, Vocal, FX) with tight 1/2 Bar grid cuts.",
    isBuiltin: true,
    groupVocals: true,
    colorChildren: true,
    detectMarkers: true,
    enabledBusIds: [
      "DRUM BUS",
      "PERCUSSION BUS",
      "BASS BUS",
      "SYNTH BUS",
      "KEY BUS",
      "VOCAL BUS",
      "FX BUS",
    ],
    silence: {
      enabled: true,
      preset: "tight",
      threshold_db: -54,
      min_silence_sec: 2.0,
      fade_in_ms: 8,
      fade_out_ms: 15,
      align_window_sec: 2.0,
      grid_snap: "half_bar",
      pad_pre_sec: 0.03,
      pad_post_sec: 0.1,
    },
    gainstage: {
      target_lufs: -16,
      target_peak_db: -6,
      peak_ceiling_db: -2,
      window_bars: 4,
      phrase_safe: false,
    },
  },
];

export function getAllProfiles(settings: AppSettings): StudioProfile[] {
  return [...BUILTIN_PROFILES, ...(settings.customProfiles || [])];
}

export function applyProfileToSettings(current: AppSettings, profile: StudioProfile): AppSettings {
  let nextBusConfigs: CustomBusConfig[];
  if (profile.busConfigs && profile.busConfigs.length > 0) {
    nextBusConfigs = mergeBusConfigs(profile.busConfigs, profile.groupVocals);
  } else if (profile.enabledBusIds && profile.enabledBusIds.length > 0) {
    const allowed = new Set(profile.enabledBusIds);
    allowed.add("FX BUS");
    const base = mergeBusConfigs(current.busConfigs, profile.groupVocals);
    nextBusConfigs = base.map((b) => {
      if (b.isCustom) return b;
      if (b.id === "FX BUS") return { ...b, enabled: true };
      if (b.id === "VOCAL BUS") return { ...b, enabled: profile.groupVocals };
      return { ...b, enabled: allowed.has(b.id) };
    });
  } else {
    nextBusConfigs = mergeBusConfigs(current.busConfigs, profile.groupVocals);
  }

  return {
    ...current,
    activeProfileId: profile.id,
    groupVocals: profile.groupVocals,
    colorChildren: profile.colorChildren,
    detectMarkers: profile.detectMarkers,
    busConfigs: nextBusConfigs,
    silence: {
      ...current.silence,
      ...profile.silence,
    },
    gainstage: {
      ...current.gainstage,
      ...profile.gainstage,
    },
    mtTargetDaws:
      profile.mtTargetDaws && profile.mtTargetDaws.length > 0
        ? [...profile.mtTargetDaws]
        : current.mtTargetDaws,
  };
}

export function createCustomProfileFromSettings(
  name: string,
  description: string,
  current: AppSettings
): StudioProfile {
  const cleanName = name.trim() || "Custom Profile";
  const cleanDesc =
    description.trim() ||
    `Saved snapshot (${(current.busConfigs || []).filter((b) => b.enabled !== false).length} Buses, ${current.silence.preset} silence).`;
  return {
    id: `custom_${Date.now()}`,
    name: cleanName,
    description: cleanDesc,
    isBuiltin: false,
    groupVocals: current.groupVocals,
    colorChildren: current.colorChildren,
    detectMarkers: current.detectMarkers,
    busConfigs: (current.busConfigs || []).map((b) => ({
      ...b,
      keywords: b.keywords ? [...b.keywords] : [],
    })),
    silence: { ...current.silence },
    gainstage: { ...current.gainstage },
    mtTargetDaws: [...(current.mtTargetDaws || [])],
  };
}
