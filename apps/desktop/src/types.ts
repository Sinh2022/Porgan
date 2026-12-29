export type AppView = "multitrack" | "existing" | "templates" | "recent" | "settings";

export type OrganizeMode = "bus" | "gainstage";

export type LanguageCode =
  | "en-US"
  | "vi-VN"
  | "zh-CN"
  | "zh-TW"
  | "ja-JP"
  | "ko-KR"
  | "es-ES"
  | "fr-FR"
  | "de-DE"
  | "pt-BR"
  | "pt-PT"
  | "ru-RU"
  | "it-IT"
  | "nl-NL"
  | "pl-PL"
  | "tr-TR"
  | "ar-SA"
  | "hi-IN"
  | "th-TH"
  | "id-ID"
  | "ms-MY"
  | "fil-PH"
  | "uk-UA"
  | "cs-CZ"
  | "sv-SE"
  | "da-DK"
  | "fi-FI"
  | "nb-NO"
  | "el-GR"
  | "he-IL"
  | "hu-HU"
  | "ro-RO"
  | "sk-SK"
  | "bg-BG"
  | "hr-HR"
  | "fa-IR";

export type ThemeMode = "dark" | "light" | "system";
export type DensityMode = "compact" | "comfortable";
export type ProxyMode = "none" | "system" | "custom";
export type ProxyProtocol = "http" | "socks4" | "socks5";
export type UpdateFrequency = "auto" | "notify" | "manual";
export type GitHubReportKind = "bug" | "feature" | "log";
export type SaveStatus = "idle" | "dirty" | "saving" | "saved" | "error";

export type SettingsCategoryId =
  | "general"
  | "safety"
  | "dawExport"
  | "buses"
  | "tempo"
  | "silence"
  | "markers"
  | "gainstage"
  | "compatibility"
  | "networkUpdates"
  | "diagnostics";

export interface WindowBounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SystemSettings {
  general: {
    launchAtStartup: boolean;
    minimizeToTray: boolean;
    rememberWindowBounds: boolean;
    disableAnimations: boolean;
    skipUAC: boolean;
    language: LanguageCode;
    theme: ThemeMode;
    density: DensityMode;
    transparency: number;
  };
  notifications: {
    silentMode: boolean;
    autoSilentOnFullscreen: boolean;
    showTrayNotifications: boolean;
    playSounds: boolean;
  };
  network: {
    proxyMode: ProxyMode;
    customProxy: {
      protocol: ProxyProtocol;
      host: string;
      port: number;
      auth: boolean;
      username: string;
      password: string;
    };
  };
  updates: {
    frequency: UpdateFrequency;
    autoCheck: boolean;
    autoDownload: boolean;
    betaChannel: boolean;
  };
  privacy: {
    sendCrashReports: boolean;
    githubToken: string;
  };
}

export interface SectionEvidence {
  novelty?: number;
  repetition?: number;
  energy_contrast?: number;
  role_contrast?: number;
  harmonic_contrast?: number;
}

export interface TempoMapSummary {
  source: string;
  is_variable_tempo: boolean;
  tempo_range_bpm: [number, number];
  downbeat_offset_sec: number;
  global_confidence: number;
  mean_residual_ms: number;
}

export interface TempoMapEvent {
  beat_position_qn: number;
  bpm_qn: number;
  interpolation?: string;
  confidence?: number;
  source?: string;
}

export interface MeterMapEvent {
  beat_position_qn: number;
  numerator: number;
  denominator: number;
  confidence?: number;
  source?: string;
}

export interface TempoMapCompact {
  schema_version?: number;
  source: string;
  project_start_sec: number;
  first_downbeat_sec?: number | null;
  duration_sec: number;
  global_confidence: number;
  is_variable_tempo: boolean;
  tempo_range_bpm: [number, number];
  downbeat_offset_sec: number;
  mean_residual_ms: number;
  warnings?: string[];
  tempo_events: TempoMapEvent[];
  meter_events: MeterMapEvent[];
}

export interface SongSection {
  label: string;
  start_bar: number;
  end_bar: number;
  start_sec: number;
  end_sec: number;
  color_hex: string;
  energy?: number;
  stem_density?: number;
  boundary_confidence?: number;
  label_confidence?: number;
  boundary_score?: number;
  boundary_probability?: number | null;
  label_score?: number;
  label_source?: string;
  evidence?: SectionEvidence;
  warnings?: string[];
  cluster_id?: number;
  source?: "detected" | "user_edited" | "imported" | string;
  boundary_offset_sec?: number;
  raw_start_sec?: number;
  raw_end_sec?: number;
  snap_mode?: string;
  snap_delta_ms?: number;
  start_beat_qn?: number;
  end_beat_qn?: number;
  offset_from_nearest_beat_ms?: number;
  tempo_map_confidence?: number;
  ml_boundary_score?: number | null;
  ml_boundary_probability?: number | null;
  ml_pair_relation?: string | null;
  ml_pair_probs?: { same_segment?: number; same_section?: number; different_section?: number } | null;
  ml_pair_disagreement?: boolean;
  ml_suggested_label?: string | null;
  ml_suggested_score?: number | null;
  chunk_seam_nearby?: boolean;
  phrase_prior_note?: string | null;
}

export interface GainStageConfigState {
  target_lufs: number;
  target_peak_db: number;
  peak_ceiling_db: number;
  window_bars: number;
  min_gain_diff_db: number;
  phrase_hold_diff_db: number;
  fade_ms: number;
  phrase_safe: boolean;
}

export interface GainSegmentPlan {
  label: string;
  start_bar: number;
  end_bar: number;
  start_sec: number;
  end_sec: number;
  offset_sec: number;
  gain_db: number;
  lufs: number;
  peak_db: number;
  fade_in_s: number;
  fade_out_s: number;
}

export interface GainStageTrackPlan {
  track_id: string;
  track_name: string;
  bus: string;
  wav_path: string;
  sr: number;
  duration_sec: number;
  mode: "lufs" | "peak";
  mode_reason: string;
  measured_lufs: number;
  measured_peak_db: number;
  crest_factor_db: number;
  is_silent: boolean;
  split_count: number;
  avg_gain_db: number;
  segments: GainSegmentPlan[];
}

export interface GainStageAnalysis {
  daw: string;
  ext: string;
  path: string;
  project_name: string;
  bpm: number;
  time_sig: string;
  duration_sec: number;
  native_clip_gain_supported: boolean;
  arrangement_mode?: string;
  structure_warnings?: string[];
  tempo_map_summary?: TempoMapSummary;
  tempo_map?: TempoMapCompact | null;
  tempo_map_hash?: string;
  analysis_engine?: "hybrid" | "dsp" | string;
  ml_requested?: boolean;
  ml_status?: "used" | "fallback" | "disabled" | "shadow" | string;
  ml_model_version?: string | null;
  ml_model_sha256?: string | null;
  ml_license_tier?: string | null;
  fusion_profile?: string | null;
  calibration_version?: string | null;
  fallback_reason?: string | null;
  sections: SongSection[];
  tracks: GainStageTrackPlan[];
}

export interface GainStageRunResult {
  daw: string;
  output_path: string;
  backup_path?: string;
  tracks_processed: number;
  total_clips: number;
  markers_written: number;
  native_clip_gain_supported: boolean;
  note: string;
  analysis?: GainStageAnalysis;
}

export interface BusDef {
  id?: string;
  name: string;
  hex_color: string;
  is_custom?: boolean;
  enabled?: boolean;
}

export interface CustomBusConfig {
  id: string;
  name: string;
  hex_color: string;
  isCustom?: boolean;
  enabled?: boolean;
  keywords?: string[];
}

export interface TrackItem {
  id: string;
  name: string;
  auto_bus: string | null;
  bus: string | null;
  hex_color: string;
  wav_path?: string | null;
  filename?: string;
  duration_sec?: number;
  sr?: number;
  size_bytes?: number;
}

export interface InspectedProject {
  daw: string;
  ext: string;
  path: string;
  project_name: string;
  bpm: number | null;
  bpm_is_default: boolean;
  time_sig: string;
  wav_paths: string[];
  tracks: TrackItem[];
  buses: BusDef[];
}

export interface InspectedMultitrack {
  wav_count: number;
  total_wav_bytes?: number;
  source_dir: string;
  fallback_out_dir: string;
  default_out_dir: string;
  default_project_name: string;
  wav_paths: string[];
  tracks: TrackItem[];
  buses: BusDef[];
  target_daws: Record<string, [string, string]>;
}

export interface SilenceConfigState {
  enabled: boolean;
  preset: "natural" | "standard" | "tight" | "custom";
  threshold_db: number;
  min_silence_sec: number;
  pad_pre_sec: number;
  pad_post_sec: number;
  fade_in_ms: number;
  fade_out_ms: number;
  align_window_sec: number;
  grid_snap: "bar" | "half_bar" | "beat" | "half_beat" | "off";
  auto_tempo: boolean;
  bpm_override: string;
}

export interface RecentItem {
  kind: "existing" | "multitrack";
  title: string;
  subtitle: string;
  path: string;
  output_path: string;
  bpm: number | null;
  timestamp: string;
}

export interface DawTemplateItem {
  id: string;
  name: string;
  filename: string;
  daw_id: string;
  daw_label: string;
  ext: string;
  path: string;
  source: "user" | "factory" | "custom" | "pinned";
  folder_hint: string;
  size_bytes: number;
  modified_ts: number;
  writable: boolean;
}

export interface TemplateDiscoveryResult {
  templates: DawTemplateItem[];
  scanned_dirs: string[];
}

export interface AppSettings {
  schemaVersion?: number;
  quickRunOnDrop: boolean;
  colorChildren: boolean;
  groupVocals: boolean;
  overwriteExisting: boolean;
  detectMarkers: boolean;
  useHybridMlStructure: boolean;
  mtOutDir: string;
  mtCreateSubfolder: boolean;
  mtCopyAudio: boolean;
  mtTargetDaws: string[];
  busConfigs?: CustomBusConfig[];
  silence: SilenceConfigState;
  gainstage: GainStageConfigState;
  system: SystemSettings;
  windowBounds?: WindowBounds;
  recent: RecentItem[];
  defaultTemplates: Record<string, string | null>;
  customTemplateDirs: string[];
  pinnedTemplates: string[];
  includeFactoryTemplates: boolean;
  onboardingCompleted?: boolean;
}

export interface EngineProgress {
  type: "progress";
  step: string;
  pct: number;
  msg: string;
}

export interface LogEntry {
  id: string;
  time: string;
  level: "info" | "success" | "warn" | "error" | "bus";
  text: string;
  color?: string;
}

export interface AudioAnalysisResult {
  bpm: number;
  score: number;
  confidence: number;
  alt_bpm: number;
  key: string | null;
  key_short: string | null;
  camelot: string | null;
  key_confidence: number;
  a4_hz: number | null;
  alt_key: string | null;
  alt_short: string | null;
  alt_camelot: string | null;
  sections?: SongSection[] | null;
  arrangement_mode?: string;
  structure_warnings?: string[];
  tempo_map_summary?: TempoMapSummary;
  tempo_map?: TempoMapCompact | null;
  tempo_map_hash?: string;
  analysis_engine?: "hybrid" | "dsp" | string;
  ml_requested?: boolean;
  ml_status?: "used" | "fallback" | "disabled" | "shadow" | string;
  ml_model_version?: string | null;
  fallback_reason?: string | null;
}

export interface OrganizeResult {
  daw: string;
  output_path: string;
  backup_path?: string;
  note: string;
  groups: Record<string, string[]>;
  markers?: SongSection[];
  silence_stats?: {
    bpm?: number;
    bpm_old?: number;
    tempo_updated?: boolean;
    tracks_split?: number;
    total_segments?: number;
    silence_removed_sec?: number;
    grid_snap?: string;
    grid_sec?: number;
    time_sig?: string;
  };
}

export interface CreateResult {
  bpm: number;
  bpm_source: string;
  wav_count: number;
  converted_count?: number;
  out_dir: string;
  project_name: string;
  audio_copied: boolean;
  copy_verified?: { files: number; bytes: number } | null;
  audio_dir: string;
  markers?: SongSection[];
  outputs: OrganizeResult[];
}
