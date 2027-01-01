import { CustomBusConfig } from "./types";

export const BUILTIN_BUS_DEFAULTS: CustomBusConfig[] = [
  { id: "DRUM BUS", name: "DRUM BUS", hex_color: "#E87A24", isCustom: false, enabled: true },
  { id: "PERCUSSION BUS", name: "PERCUSSION BUS", hex_color: "#D97706", isCustom: false, enabled: true },
  { id: "BASS BUS", name: "BASS BUS", hex_color: "#2E9E6B", isCustom: false, enabled: true },
  { id: "GUITAR BUS", name: "GUITAR BUS", hex_color: "#3B82F6", isCustom: false, enabled: true },
  { id: "KEY BUS", name: "KEY BUS", hex_color: "#8B5CF6", isCustom: false, enabled: true },
  { id: "SYNTH BUS", name: "SYNTH BUS", hex_color: "#A855F7", isCustom: false, enabled: true },
  { id: "STRINGS BUS", name: "STRINGS BUS", hex_color: "#EC4899", isCustom: false, enabled: true },
  { id: "BRASS BUS", name: "BRASS BUS", hex_color: "#F59E0B", isCustom: false, enabled: true },
  { id: "WOODWINDS BUS", name: "WOODWINDS BUS", hex_color: "#06B6D4", isCustom: false, enabled: true },
  { id: "CHOIR BUS", name: "CHOIR BUS", hex_color: "#F472B6", isCustom: false, enabled: true },
  { id: "WORLD BUS", name: "WORLD BUS", hex_color: "#84CC16", isCustom: false, enabled: true },
  { id: "FX BUS", name: "FX BUS", hex_color: "#14B8A6", isCustom: false, enabled: true },
  { id: "VOCAL BUS", name: "VOCAL BUS", hex_color: "#EF4444", isCustom: false, enabled: true },
];

export const BUS_COLOR_PALETTE: string[] = [
  "#E87A24",
  "#D97706",
  "#F59E0B",
  "#84CC16",
  "#2E9E6B",
  "#14B8A6",
  "#06B6D4",
  "#3B82F6",
  "#6366F1",
  "#8B5CF6",
  "#A855F7",
  "#EC4899",
  "#F472B6",
  "#EF4444",
];

const BUILTIN_IDS = new Set(BUILTIN_BUS_DEFAULTS.map((b) => b.id));

export function mergeBusConfigs(
  saved?: CustomBusConfig[],
  groupVocals: boolean = true
): CustomBusConfig[] {
  const byId = new Map<string, CustomBusConfig>();
  const customList: CustomBusConfig[] = [];

  if (Array.isArray(saved)) {
    for (const item of saved) {
      if (!item || typeof item.id !== "string" || !item.name?.trim()) continue;
      if (BUILTIN_IDS.has(item.id) && !item.isCustom) {
        byId.set(item.id, item);
      } else {
        customList.push({
          id: item.id,
          name: item.name.trim(),
          hex_color: item.hex_color || "#60CDFF",
          isCustom: true,
          enabled: item.enabled !== false,
        });
      }
    }
  }

  const mergedBuiltins = BUILTIN_BUS_DEFAULTS.map((def) => {
    const s = byId.get(def.id);
    const enabled =
      def.id === "FX BUS"
        ? true
        : def.id === "VOCAL BUS"
        ? groupVocals
        : s?.enabled ?? true;
    return {
      id: def.id,
      name: s?.name?.trim() || def.name,
      hex_color: s?.hex_color || def.hex_color,
      isCustom: false,
      enabled,
    };
  });

  // Insert custom buses right before FX BUS (catch-all)
  const fxIndex = mergedBuiltins.findIndex((b) => b.id === "FX BUS");
  if (fxIndex >= 0 && customList.length > 0) {
    return [
      ...mergedBuiltins.slice(0, fxIndex),
      ...customList,
      ...mergedBuiltins.slice(fxIndex),
    ];
  }
  return [...mergedBuiltins, ...customList];
}

const SHORT_MAP: Record<string, string> = {
  "DRUM BUS": "DRUM",
  "PERCUSSION BUS": "PERC",
  "BASS BUS": "BASS",
  "GUITAR BUS": "GUITAR",
  "KEY BUS": "KEY",
  "SYNTH BUS": "SYNTH",
  "STRINGS BUS": "STRINGS",
  "BRASS BUS": "BRASS",
  "WOODWINDS BUS": "WINDS",
  "CHOIR BUS": "CHOIR",
  "WORLD BUS": "WORLD",
  "FX BUS": "FX",
  "VOCAL BUS": "VOCAL",
};

export function shortBusLabel(name: string): string {
  if (SHORT_MAP[name]) return SHORT_MAP[name];
  const stripped = name.replace(/\s+BUS$/i, "").trim();
  return stripped.length > 9 ? stripped.slice(0, 8) + "…" : stripped || name;
}

export function getFallbackBusName(configs: CustomBusConfig[]): string {
  return configs.find((b) => b.id === "FX BUS")?.name || "FX BUS";
}

export function getVocalBusName(configs: CustomBusConfig[]): string {
  return configs.find((b) => b.id === "VOCAL BUS")?.name || "VOCAL BUS";
}
