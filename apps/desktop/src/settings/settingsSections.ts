import { SettingsCategoryId } from "../types";

export interface SettingsCategoryMeta {
  id: SettingsCategoryId;
  titleKey: string;
  descKey: string;
  priority: "P0" | "P1" | "P2";
}

export const SETTINGS_CATEGORIES: SettingsCategoryMeta[] = [
  { id: "general", titleKey: "settings.cat.general", descKey: "settings.cat.general.desc", priority: "P0" },
  { id: "dawExport", titleKey: "settings.cat.dawExport", descKey: "settings.cat.dawExport.desc", priority: "P0" },
  { id: "buses", titleKey: "settings.cat.buses", descKey: "settings.cat.buses.desc", priority: "P0" },
  { id: "tempo", titleKey: "settings.cat.tempo", descKey: "settings.cat.tempo.desc", priority: "P1" },
  { id: "silence", titleKey: "settings.cat.silence", descKey: "settings.cat.silence.desc", priority: "P1" },
  { id: "gainstage", titleKey: "settings.cat.gainstage", descKey: "settings.cat.gainstage.desc", priority: "P1" },
  { id: "compatibility", titleKey: "settings.cat.compatibility", descKey: "settings.cat.compatibility.desc", priority: "P1" },
  { id: "networkUpdates", titleKey: "settings.cat.networkUpdates", descKey: "settings.cat.networkUpdates.desc", priority: "P2" },
  { id: "diagnostics", titleKey: "settings.cat.diagnostics", descKey: "settings.cat.diagnostics.desc", priority: "P2" },
];

export interface SearchableSettingItem {
  id: string;
  category: SettingsCategoryId;
  label: string;
  key: string;
  description: string;
  keywords: string[];
}

export const SETTINGS_SEARCH_INDEX: SearchableSettingItem[] = [
  {
    id: "quickRunOnDrop",
    category: "general",
    label: "Run immediately when files are dropped",
    key: "quickRunOnDrop",
    description: "Skip Bus Preview Board and process automatically upon drop.",
    keywords: ["drop", "1-click", "quick", "auto"],
  },
  {
    id: "colorChildren",
    category: "buses",
    label: "Sync child-track colors with Bus colors",
    key: "colorChildren",
    description: "Apply parent Bus colors to child tracks and clips.",
    keywords: ["color", "track", "bus", "sync"],
  },
  {
    id: "language",
    category: "general",
    label: "Language",
    key: "system.general.language",
    description: "Choose display language across 36 supported locales (English default).",
    keywords: ["locale", "i18n", "tieng viet", "japanese", "chinese", "rtl", "arabic"],
  },
  {
    id: "theme",
    category: "general",
    label: "Theme / Transparency / Animations",
    key: "system.general.theme",
    description: "Dark, Light, or System theme, Mica transparency, and motion reduction.",
    keywords: ["dark", "light", "mica", "transparency", "animation"],
  },
  {
    id: "startupTray",
    category: "general",
    label: "Windows Startup, System Tray & Window Bounds",
    key: "system.general.minimizeToTray",
    description: "Launch at login, minimize to tray, remember window position.",
    keywords: ["startup", "tray", "bounds", "window"],
  },
  {
    id: "notifications",
    category: "general",
    label: "Silent Mode & Sound Notifications",
    key: "system.notifications.silentMode",
    description: "Suppress banners and audio feedback tones.",
    keywords: ["silent", "sound", "banner", "tray", "fullscreen"],
  },
  {
    id: "overwriteExisting",
    category: "dawExport",
    label: "Overwrite the original project",
    key: "overwriteExisting",
    description: "Replace original project after creating and verifying a .bak backup.",
    keywords: ["bak", "backup", "overwrite", "safety", "destructive"],
  },
  {
    id: "mtOutDir",
    category: "dawExport",
    label: "Default project output folder",
    key: "mtOutDir",
    description: "Destination directory for newly created multitrack DAW projects.",
    keywords: ["folder", "output", "path", "destination", "writable"],
  },
  {
    id: "mtTargetDaws",
    category: "dawExport",
    label: "Default target DAWs",
    key: "mtTargetDaws",
    description: "Select DAW formats created during multitrack export.",
    keywords: ["nuendo", "cubase", "fl studio", "reaper", "ableton", "dawproject", "ardour", "waveform"],
  },
  {
    id: "mtCreateSubfolder",
    category: "dawExport",
    label: "Create a project-named subfolder",
    key: "mtCreateSubfolder",
    description: "Create a dedicated folder using the sanitized project name.",
    keywords: ["subfolder", "folder", "multitrack"],
  },
  {
    id: "mtCopyAudio",
    category: "dawExport",
    label: "Copy WAV files into the project Audio/ folder",
    key: "mtCopyAudio",
    description: "Copy stems into Audio/ for self-contained project portability.",
    keywords: ["copy", "wav", "audio", "portable", "bytes"],
  },
  {
    id: "groupVocals",
    category: "buses",
    label: "Group Vocals into VOCAL BUS",
    key: "groupVocals",
    description: "Toggle VOCAL BUS in Built-in Buses to route Vocal tracks into VOCAL BUS.",
    keywords: ["vocal", "bus", "group"],
  },
  {
    id: "busManager",
    category: "buses",
    label: "Bus Manager & Custom Classifier Keywords",
    key: "busConfigs",
    description: "Enable/disable 13 built-in Buses, create custom Buses, edit HEX colors & keywords.",
    keywords: ["bus", "hex", "color", "custom", "keywords", "classifier", "fx bus"],
  },
  {
    id: "autoTempo",
    category: "tempo",
    label: "Auto-detect tempo on factory default",
    key: "silence.auto_tempo",
    description: "Detect BPM from WAV stems when project is at default 120/130 BPM.",
    keywords: ["bpm", "tempo", "120", "130", "detect"],
  },
  {
    id: "bpmOverride",
    category: "tempo",
    label: "Manual BPM override",
    key: "silence.bpm_override",
    description: "Override detected/project tempo (20–300 BPM, supports decimals).",
    keywords: ["bpm", "manual", "override", "tempo"],
  },
  {
    id: "silenceEnabled",
    category: "silence",
    label: "Enable silence cutting & Presets",
    key: "silence.enabled",
    description: "Trim silent gaps, align Bus boundaries, snap to grid, and write fades.",
    keywords: ["silence", "cut", "preset", "natural", "standard", "tight"],
  },
  {
    id: "silenceParams",
    category: "silence",
    label: "Threshold, Min Silence, Align Window, Grid Snap & Fades",
    key: "silence.threshold_db",
    description: "Configure dB threshold, min gap seconds, group align, grid, fade-in/out.",
    keywords: ["threshold_db", "min_silence_sec", "align_window_sec", "grid_snap", "fade_in_ms", "fade_out_ms"],
  },
  {
    id: "silencePadding",
    category: "silence",
    label: "Pre/Post Cut Padding (Advanced)",
    key: "silence.pad_pre_sec",
    description: "Preserve audio margins before (pad_pre_sec) and after (pad_post_sec) cuts.",
    keywords: ["pad_pre_sec", "pad_post_sec", "padding", "reverb", "tail"],
  },
  {
    id: "detectMarkers",
    category: "tempo",
    label: "Detect song structure automatically",
    key: "detectMarkers",
    description: "Detect INTRO, VERSE, PRE, CHORUS, POST, BRIDGE, FINAL CHORUS, OUTRO markers.",
    keywords: ["marker", "structure", "intro", "chorus", "verse"],
  },
  {
    id: "useHybridMlStructure",
    category: "tempo",
    label: "Hybrid ML",
    key: "useHybridMlStructure",
    description:
      "Trained with a Multi-Level CNN + Transformer neural network (M-Level SSL + Hybrid A3) to improve song structure segmentation accuracy.",
    keywords: ["ml", "ai", "hybrid", "onnx", "structure", "marker", "segmentation", "transformer", "cnn"],
  },
  {
    id: "gainstageBasic",
    category: "gainstage",
    label: "LUFS Target, Transient Peak, Peak Ceiling & Window",
    key: "gainstage.target_lufs",
    description: "0 VU = -18 LUFS, Peak -8 dBFS, ceiling -3 dBFS, 8/4/Full Section window.",
    keywords: ["lufs", "peak", "ceiling", "window_bars", "phrase_safe", "vu"],
  },
  {
    id: "gainstageAdvanced",
    category: "gainstage",
    label: "Advanced Gain-Staging (min_gain_diff_db, phrase_hold_diff_db, fade_ms)",
    key: "gainstage.min_gain_diff_db",
    description: "Minimum gain change threshold, phrase-hold dB threshold, and clip boundary fade.",
    keywords: ["min_gain_diff_db", "phrase_hold_diff_db", "fade_ms", "advanced"],
  },
  {
    id: "dawCompatibility",
    category: "compatibility",
    label: "DAW Compatibility Matrix",
    key: "dawCapabilities",
    description: "Full/Partial/Read-only support across Nuendo, Cubase, FL Studio, DAWproject, REAPER, Ableton, Waveform, Ardour, Studio One.",
    keywords: ["compatibility", "matrix", "studio one", "fl studio", "nuendo", "dawproject"],
  },
  {
    id: "proxyAndUpdates",
    category: "networkUpdates",
    label: "Proxy & GitHub Release Updates",
    key: "system.network.proxyMode",
    description: "Configure proxy server and check GitHub Releases for new versions.",
    keywords: ["proxy", "socks5", "http", "update", "beta", "github"],
  },
  {
    id: "diagnosticsBundle",
    category: "diagnostics",
    label: "Import/Export, Rollback, Diagnostics & GitHub Reporting",
    key: "diagnostics",
    description: "Export/import JSON, restore previous settings, export sanitized bundle, clear cache, reset.",
    keywords: ["import", "export", "restore", "diagnostics", "github", "cache", "reset", "logs"],
  },
];
