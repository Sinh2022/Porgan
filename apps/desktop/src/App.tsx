import React, { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  BUILTIN_BUS_DEFAULTS,
  getFallbackBusName,
} from "./busCatalog";
import { BusPreviewBoard } from "./components/BusPreviewBoard";
import { ConfigModal } from "./components/ConfigModal";
import { DawTemplatesView } from "./components/DawTemplatesView";
import { ExportPreviewModal } from "./components/ExportPreviewModal";
import { FirstRunModal } from "./components/FirstRunModal";
import { GainStagePromptModal } from "./components/GainStagePromptModal";
import { GainStageView } from "./components/GainStageView";
import { GitHubReportModal } from "./components/GitHubReportModal";
import { ClearIcon, FolderIcon, LayersIcon, MeterIcon, MusicNoteIcon, SlidersIcon, TerminalIcon } from "./components/Icons";
import { LogDrawer } from "./components/LogDrawer";
import { SettingsView } from "./components/SettingsView";
import { Sidebar } from "./components/Sidebar";
import { TitleBar } from "./components/TitleBar";
import { createT, getLanguageMeta } from "./i18n";
import { DEFAULT_SYSTEM_SETTINGS } from "./settings/settingsDefaults";
import { validateBpmOverride, validateGainStageConfig, validateSilenceConfig } from "./settings/settingsValidation";
import { useSettingsStore } from "./settings/useSettingsStore";
import {
  AppSettings,
  AppView,
  AudioAnalysisResult,
  CreateResult,
  CustomBusConfig,
  DawTemplateItem,
  EngineProgress,
  GainStageAnalysis,
  GainStageConfigState,
  GainStageRunResult,
  GitHubReportKind,
  InspectedMultitrack,
  InspectedProject,
  LanguageCode,
  LogEntry,
  OrganizeMode,
  OrganizeResult,
  SettingsCategoryId,
  SilenceConfigState,
  SongSection,
  TemplateDiscoveryResult,
  TrackItem,
} from "./types";

const DAW_FILTERS = [
  {
    name: "Supported DAW Projects",
    extensions: ["npr", "cpr", "dawproject", "als", "rpp", "flp", "tracktionedit", "ardour", "song"],
  },
];

const AUDIO_EXTENSIONS = [
  "wav",
  "aif",
  "aiff",
  "aifc",
  "flac",
  "mp3",
  "m4a",
  "aac",
  "ogg",
  "opus",
  "wma",
  "caf",
  "w64",
];

const AUDIO_EXT_RE = /\.(wav|aif|aiff|aifc|flac|mp3|m4a|aac|ogg|opus|wma|caf|w64)$/i;

function playFeedbackTone(kind: "ok" | "error") {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(kind === "ok" ? 660 : 320, ctx.currentTime);
    if (kind === "ok") {
      osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.09);
    } else {
      osc.frequency.exponentialRampToValueAtTime(220, ctx.currentTime + 0.14);
    }
    gain.gain.setValueAtTime(0.05, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.17);
  } catch {
    // ignore WebAudio restrictions
  }
}

const trackKeyOf = (t: TrackItem) => t.wav_path || t.id;

interface SceneEntry {
  view: AppView;
  loaded: boolean;
}

interface LastRunSummary {
  title: string;
  subtitle: string;
  files: { daw: string; path: string }[];
}

function nowTimeStr(): string {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<AppView>("multitrack");
  const [defaultOutDir, setDefaultOutDir] = useState<string>("");
  const [engineVersion, setEngineVersion] = useState<string>("2.3.0");
  const [settingsCategory, setSettingsCategory] = useState<SettingsCategoryId>("general");

  const {
    settings,
    settingsRef,
    settingsLoaded,
    saveStatus,
    saveError,
    lastSavedAt,
    hasPrevSettings,
    loadFromDisk,
    updateSettings: storeUpdateSettings,
    retrySave,
    resetCategory,
    resetAll,
    importSettingsJson,
    restorePreviousSettings,
  } = useSettingsStore(defaultOutDir);

  const [inspectedProject, setInspectedProject] = useState<InspectedProject | null>(null);
  const [inspectedMt, setInspectedMt] = useState<InspectedMultitrack | null>(null);
  const [mtInputs, setMtInputs] = useState<string[]>([]);
  const [mtProjectName, setMtProjectName] = useState("");
  const [mtDetectedBpm, setMtDetectedBpm] = useState<number | null>(null);
  const [bpmConfidence, setBpmConfidence] = useState<number | null>(null);
  const [audioKey, setAudioKey] = useState<{
    key: string;
    short: string;
    camelot: string;
    confidence: number;
    a4_hz: number | null;
    alt_key: string | null;
    alt_camelot: string | null;
  } | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);

  const [busOverrides, setBusOverrides] = useState<Record<string, string | null>>({});
  const [excludedTrackKeys, setExcludedTrackKeys] = useState<Set<string>>(new Set());
  const [existingExcludedTrackKeys, setExistingExcludedTrackKeys] = useState<Set<string>>(new Set());
  const [sceneHistory, setSceneHistory] = useState<SceneEntry[]>([]);
  const [isBusy, setIsBusy] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [statusKind, setStatusKind] = useState<"ready" | "busy" | "error">("ready");
  const [statusText, setStatusText] = useState("Ready — Drop a DAW project or multitrack WAV folder to begin");
  const [lastOutputPath, setLastOutputPath] = useState<string | null>(null);
  const [lastRunSummary, setLastRunSummary] = useState<LastRunSummary | null>(null);

  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [logOpen, setLogOpen] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [reportModal, setReportModal] = useState<{
    open: boolean;
    kind: GitHubReportKind;
    title?: string;
    description?: string;
  }>({ open: false, kind: "bug" });
  const [sidebarOverride, setSidebarOverride] = useState<boolean | null>(null);
  const [configOpen, setConfigOpen] = useState(false);
  const [overwriteConfirm, setOverwriteConfirm] = useState<{
    kind: "organize" | "gainstage";
    targetPath: string;
    onConfirm: () => void;
  } | null>(null);

  const [detectedSections, setDetectedSections] = useState<SongSection[]>([]);
  const [gsAnalysis, setGsAnalysis] = useState<GainStageAnalysis | null>(null);
  const [gsModeOverrides, setGsModeOverrides] = useState<Record<string, "lufs" | "peak">>({});
  const [gsUpdateMarkers, setGsUpdateMarkers] = useState(true);
  const [gsOverwrite, setGsOverwrite] = useState(false);
  const [gsLastResult, setGsLastResult] = useState<GainStageRunResult | null>(null);
  const [gsPrompt, setGsPrompt] = useState<{
    open: boolean;
    projectName: string;
    dawLabel: string;
    bpm: number | null;
    markerCount: number;
    outputPath: string;
    exportedFiles?: { daw: string; path: string }[];
    summaryNote?: string;
    backupPath?: string | null;
    supportsGainStage?: boolean;
  } | null>(null);
  const [exportPreviewOpen, setExportPreviewOpen] = useState(false);
  const [onboardingOpen, setOnboardingOpen] = useState(false);
  const [recentFilter, setRecentFilter] = useState("");
  const [recentSort, setRecentSort] = useState<"recent" | "name" | "daw">("recent");
  const [organizeMode, setOrganizeMode] = useState<OrganizeMode>("bus");
  const [discoveredTemplates, setDiscoveredTemplates] = useState<DawTemplateItem[]>([]);
  const [scannedTemplateDirs, setScannedTemplateDirs] = useState<string[]>([]);
  const [templatesLoading, setTemplatesLoading] = useState(false);
  const [mtTemplateOverrides, setMtTemplateOverrides] = useState<Record<string, string | null>>({});
  const onboardingCheckedRef = useRef(false);

  const isBusyRef = useRef(isBusy);
  isBusyRef.current = isBusy;
  const analysisLoadingRef = useRef(analysisLoading);
  analysisLoadingRef.current = analysisLoading;
  const lastActivityRef = useRef<number>(Date.now());
  const idleScanInFlightRef = useRef(false);
  const lastIdleScanRef = useRef<number>(0);
  const sceneStateRef = useRef({ activeView, inspectedProject, inspectedMt });
  sceneStateRef.current = { activeView, inspectedProject, inspectedMt };

  const pushCurrentSceneToHistory = useCallback(() => {
    const cur = sceneStateRef.current;
    const loaded =
      (cur.activeView === "existing" && cur.inspectedProject !== null) ||
      (cur.activeView === "multitrack" && cur.inspectedMt !== null);
    setSceneHistory((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.view === cur.activeView && last.loaded === loaded) {
        return prev;
      }
      return [...prev.slice(-24), { view: cur.activeView, loaded }];
    });
  }, []);

  const navigateToView = useCallback(
    (nextView: AppView) => {
      if (nextView === sceneStateRef.current.activeView) return;
      pushCurrentSceneToHistory();
      setLastRunSummary(null);
      setActiveView(nextView);
    },
    [pushCurrentSceneToHistory]
  );

  const pushLog = useCallback((text: string, level: LogEntry["level"] = "info", color?: string) => {
    const time = nowTimeStr();
    setLogs((prev) => [
      ...prev.slice(-250),
      { id: `${Date.now()}_${Math.random()}`, time, level, text, color },
    ]);
    invoke("append_log_file", { line: `[${time}] [${level.toUpperCase()}] ${text}` }).catch(() => {});
    const sys = settingsRef.current.system || DEFAULT_SYSTEM_SETTINGS;
    if (!sys.notifications.silentMode && sys.notifications.playSounds) {
      if (level === "error") playFeedbackTone("error");
      else if (level === "success") playFeedbackTone("ok");
    }
  }, []);

  useEffect(() => {
    const markActive = () => {
      lastActivityRef.current = Date.now();
    };
    const evts = ["mousemove", "mousedown", "keydown", "wheel", "touchstart"] as const;
    evts.forEach((ev) => window.addEventListener(ev, markActive, { passive: true }));
    const timer = window.setInterval(() => {
      const now = Date.now();
      if (
        isBusyRef.current ||
        analysisLoadingRef.current ||
        idleScanInFlightRef.current ||
        now - lastActivityRef.current < 60_000 ||
        now - lastIdleScanRef.current < 300_000
      ) {
        return;
      }
      idleScanInFlightRef.current = true;
      lastIdleScanRef.current = now;
      invoke<{
        updated?: number;
        stabilized?: number;
        recent_finetune_ready?: number;
      }>("feedback_idle_scan", { payload: { max_projects: 2 } })
        .then((res) => {
          if (res && (res.updated || 0) > 0) {
            pushLog(
              `[Adaptive ML] Đã học cập nhật từ ${res.updated} project đã chỉnh sửa thủ công (mẫu gần đây: ${res.recent_finetune_ready ?? 0}).`,
              "info"
            );
          }
        })
        .catch(() => {})
        .finally(() => {
          idleScanInFlightRef.current = false;
        });
    }, 30_000);
    return () => {
      evts.forEach((ev) => window.removeEventListener(ev, markActive));
      window.clearInterval(timer);
    };
  }, [pushLog]);

  const persistSettings = useCallback(
    (next: AppSettings, immediate = true) => {
      storeUpdateSettings(() => next, { immediate });
    },
    [storeUpdateSettings]
  );

  const updateSettings = useCallback(
    (
      updater: Partial<AppSettings> | ((prev: AppSettings) => AppSettings),
      opts?: { immediate?: boolean }
    ) => {
      storeUpdateSettings(updater, opts);
    },
    [storeUpdateSettings]
  );

  const activeBusConfigs = settings.busConfigs ?? BUILTIN_BUS_DEFAULTS;

  const handleAddCustomBus = useCallback(
    (rawName: string, hexColor: string, keywords?: string[]): CustomBusConfig | null => {
      const cleanName = rawName.trim();
      if (!cleanName) return null;
      const curList = settingsRef.current.busConfigs ?? BUILTIN_BUS_DEFAULTS;
      const existing = curList.find((b) => b.name.toLowerCase() === cleanName.toLowerCase());
      if (existing) return null;
      const created: CustomBusConfig = {
        id: `custom_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        name: cleanName,
        hex_color: hexColor || "#60CDFF",
        isCustom: true,
        enabled: true,
        keywords: keywords?.filter((k) => k.trim()) || [],
      };
      const fxIdx = curList.findIndex((b) => b.id === "FX BUS");
      const nextList =
        fxIdx >= 0
          ? [...curList.slice(0, fxIdx), created, ...curList.slice(fxIdx)]
          : [...curList, created];
      persistSettings({ ...settingsRef.current, busConfigs: nextList });
      return created;
    },
    [persistSettings]
  );

  const handleUpdateBusConfig = useCallback(
    (
      id: string,
      patch: Partial<Pick<CustomBusConfig, "name" | "hex_color" | "enabled" | "keywords">>
    ): boolean => {
      const curList = settingsRef.current.busConfigs ?? BUILTIN_BUS_DEFAULTS;
      const target = curList.find((b) => b.id === id);
      if (!target) return false;

      const oldName = target.name;
      const nextName = patch.name !== undefined ? patch.name.trim() : oldName;
      if (!nextName) return false;
      if (
        nextName.toLowerCase() !== oldName.toLowerCase() &&
        curList.some((b) => b.id !== id && b.name.toLowerCase() === nextName.toLowerCase())
      ) {
        return false;
      }

      const nextEnabled =
        id === "FX BUS" ? true : patch.enabled !== undefined ? patch.enabled : target.enabled !== false;

      const nextList = curList.map((b) =>
        b.id === id
          ? {
              ...b,
              name: nextName,
              hex_color: patch.hex_color || b.hex_color,
              enabled: nextEnabled,
              keywords: patch.keywords !== undefined ? patch.keywords : b.keywords,
            }
          : b
      );

      let nextGroupVocals = settingsRef.current.groupVocals;
      if (id === "VOCAL BUS" && patch.enabled !== undefined) {
        nextGroupVocals = patch.enabled;
      }

      if (nextName !== oldName) {
        setBusOverrides((prev) => {
          let changed = false;
          const out: Record<string, string | null> = {};
          for (const [k, v] of Object.entries(prev)) {
            if (v === oldName) {
              out[k] = nextName;
              changed = true;
            } else {
              out[k] = v;
            }
          }
          return changed ? out : prev;
        });
        setInspectedProject((prev) =>
          prev
            ? {
                ...prev,
                tracks: prev.tracks.map((t) => ({
                  ...t,
                  auto_bus: t.auto_bus === oldName ? nextName : t.auto_bus,
                  bus: t.bus === oldName ? nextName : t.bus,
                })),
              }
            : prev
        );
        setInspectedMt((prev) =>
          prev
            ? {
                ...prev,
                tracks: prev.tracks.map((t) => ({
                  ...t,
                  auto_bus: t.auto_bus === oldName ? nextName : t.auto_bus,
                  bus: t.bus === oldName ? nextName : t.bus,
                })),
              }
            : prev
        );
      }

      if (!nextEnabled && id !== "VOCAL BUS") {
        const fbName = getFallbackBusName(nextList);
        setBusOverrides((prev) => {
          let changed = false;
          const out: Record<string, string | null> = {};
          for (const [k, v] of Object.entries(prev)) {
            if (v === nextName) {
              out[k] = fbName;
              changed = true;
            } else {
              out[k] = v;
            }
          }
          return changed ? out : prev;
        });
        setInspectedProject((prev) =>
          prev
            ? {
                ...prev,
                tracks: prev.tracks.map((t) =>
                  t.bus === nextName ? { ...t, bus: fbName, auto_bus: fbName } : t
                ),
              }
            : prev
        );
        setInspectedMt((prev) =>
          prev
            ? {
                ...prev,
                tracks: prev.tracks.map((t) =>
                  t.bus === nextName ? { ...t, bus: fbName, auto_bus: fbName } : t
                ),
              }
            : prev
        );
      }

      persistSettings({
        ...settingsRef.current,
        groupVocals: nextGroupVocals,
        busConfigs: nextList,
      });
      return true;
    },
    [persistSettings]
  );

  const handleDeleteCustomBus = useCallback(
    (id: string) => {
      const curList = settingsRef.current.busConfigs ?? BUILTIN_BUS_DEFAULTS;
      const target = curList.find((b) => b.id === id && b.isCustom);
      if (!target) return;
      const nextList = curList.filter((b) => b.id !== id);
      const fbName = getFallbackBusName(nextList);
      setBusOverrides((prev) => {
        const out: Record<string, string | null> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (v !== target.name) {
            out[k] = v;
          }
        }
        return out;
      });
      setInspectedProject((prev) =>
        prev
          ? {
              ...prev,
              tracks: prev.tracks.map((t) =>
                t.bus === target.name ? { ...t, bus: t.auto_bus ?? fbName } : t
              ),
            }
          : prev
      );
      setInspectedMt((prev) =>
        prev
          ? {
              ...prev,
              tracks: prev.tracks.map((t) =>
                t.bus === target.name ? { ...t, bus: t.auto_bus ?? fbName } : t
              ),
            }
          : prev
      );
      persistSettings({ ...settingsRef.current, busConfigs: nextList });
    },
    [persistSettings]
  );

  const updateSilence = useCallback(
    (patch: Partial<SilenceConfigState>, immediate = true) => {
      persistSettings(
        {
          ...settingsRef.current,
          silence: { ...settingsRef.current.silence, ...patch },
        },
        immediate
      );
    },
    [persistSettings]
  );

  const updateGainStage = useCallback(
    (patch: Partial<GainStageConfigState>, immediate = true) => {
      persistSettings(
        {
          ...settingsRef.current,
          gainstage: { ...settingsRef.current.gainstage, ...patch },
        },
        immediate
      );
    },
    [persistSettings]
  );

  const addRecent = useCallback(
    (item: AppSettings["recent"][number]) => {
      const filtered = settingsRef.current.recent.filter((r) => r.output_path !== item.output_path);
      persistSettings({ ...settingsRef.current, recent: [item, ...filtered].slice(0, 12) });
    },
    [persistSettings]
  );

  const buildSilencePayload = useCallback(() => {
    const s = settingsRef.current.silence;
    const bpmCheck = validateBpmOverride(s.bpm_override);
    return {
      enabled: s.enabled,
      threshold_db: s.threshold_db,
      min_silence_sec: s.min_silence_sec,
      pad_pre_sec: s.pad_pre_sec,
      pad_post_sec: s.pad_post_sec,
      fade_in_ms: s.fade_in_ms,
      fade_out_ms: s.fade_out_ms,
      align_window_sec: s.align_window_sec,
      grid_snap: s.grid_snap,
      auto_tempo: s.auto_tempo,
      bpm_override: bpmCheck.valid ? bpmCheck.value : null,
    };
  }, []);

  const executeOrganize = useCallback(
    async (
      projectPath: string,
      overridesSnap: Record<string, string | null>,
      excludedNames: string[] = []
    ) => {
      const silErrs = validateSilenceConfig(settingsRef.current.silence);
      delete silErrs.bpm_override;
      if (settingsRef.current.silence.enabled && Object.keys(silErrs).length > 0) {
        const firstErr = Object.values(silErrs)[0];
        setStatusKind("error");
        setStatusText(firstErr);
        pushLog(`[VALIDATION] ${firstErr}`, "error");
        return;
      }
      setIsBusy(true);
      setProgressPct(10);
      setStatusKind("busy");
      setStatusText(`Đang sắp xếp: ${projectPath}`);
      pushLog(`Bắt đầu xử lý Project: ${projectPath}`, "info");
      const effectiveOverrides: Record<string, string | null> = { ...overridesSnap };
      for (const name of excludedNames) {
        effectiveOverrides[name] = null;
      }
      try {
        const res = await invoke<OrganizeResult>("run_organize", {
          payload: {
            path: projectPath,
            color_children: settingsRef.current.colorChildren,
            group_vocals: settingsRef.current.groupVocals,
            overwrite: settingsRef.current.overwriteExisting,
            bus_overrides: effectiveOverrides,
            excluded_tracks: excludedNames,
            custom_buses: settingsRef.current.busConfigs,
            silence_cfg: buildSilencePayload(),
            detect_markers: settingsRef.current.detectMarkers,
            markers_override: settingsRef.current.detectMarkers && detectedSections.length > 0 ? detectedSections : undefined,
            ml_mode: settingsRef.current.useHybridMlStructure ? "hybrid" : "off",
            allow_research_models: Boolean(settingsRef.current.useHybridMlStructure),
          },
        });
        setLastOutputPath(res.output_path);
        setStatusKind("ready");
        setProgressPct(100);
        const tempoMsg = res.silence_stats?.tempo_updated
          ? ` • Tempo ${res.silence_stats.bpm_old} -> ${res.silence_stats.bpm} BPM`
          : res.silence_stats?.bpm
          ? ` • ${res.silence_stats.bpm} BPM`
          : "";
        const isVi = (settingsRef.current.system?.general?.language || "en-US") === "vi-VN";
        setStatusText(
          isVi
            ? `Hoàn tất (${res.daw})${tempoMsg} -> ${res.output_path}`
            : `Exported (${res.daw})${tempoMsg} -> ${res.output_path}`
        );
        setLastRunSummary({
          title: isVi ? `Xuất thành công (${res.daw})${tempoMsg}` : `Exported (${res.daw})${tempoMsg}`,
          subtitle: res.output_path,
          files: [{ daw: res.daw, path: res.output_path }],
        });
        pushLog(`[OK] ${res.daw} -> ${res.output_path}`, "success");
        if (res.markers && res.markers.length > 0) {
          pushLog(`Markers: ${res.markers.length}`, "info");
        }
        if (res.silence_stats && (res.silence_stats.tracks_split || 0) > 0) {
          pushLog(
            `Silence cut: ${res.silence_stats.tracks_split} track(s) -> ${res.silence_stats.total_segments} clips (-${res.silence_stats.silence_removed_sec}s)`,
            "info"
          );
        }
        addRecent({
          kind: "existing",
          title: projectPath.split(/[\\/]/).pop() || projectPath,
          subtitle: res.daw,
          path: projectPath,
          output_path: res.output_path,
          bpm: res.silence_stats?.bpm ?? null,
          timestamp: nowTimeStr(),
        });
        if (!settingsRef.current.quickRunOnDrop) {
          const supportsGs = /\.(npr|cpr|rpp|als|dawproject|tracktionedit|ardour)$/i.test(res.output_path);
          setGsPrompt({
            open: true,
            projectName: projectPath.split(/[\\/]/).pop() || projectPath,
            dawLabel: res.daw,
            bpm: res.silence_stats?.bpm ?? null,
            markerCount: res.markers?.length ?? 0,
            outputPath: res.output_path,
            exportedFiles: [{ daw: res.daw, path: res.output_path }],
            summaryNote: res.note,
            backupPath: res.backup_path || null,
            supportsGainStage: supportsGs,
          });
        }
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Lỗi: ${msg}`);
        pushLog(`[LỖI] ${msg}`, "error");
        setLogOpen(true);
      } finally {
        setIsBusy(false);
        setTimeout(() => setProgressPct(0), 1200);
      }
    },
    [addRecent, buildSilencePayload, detectedSections, pushLog]
  );

  const executeCreateMultitrack = useCallback(
    async (
      inputsSnap: string[],
      projNameSnap: string,
      overridesSnap: Record<string, string | null>
    ) => {
      const targets = settingsRef.current.mtTargetDaws;
      if (!targets.length) {
        setStatusKind("error");
        setStatusText("Hãy chọn ít nhất 1 DAW đích trước khi xuất.");
        return;
      }
      const targetOutDir = settingsRef.current.mtOutDir || defaultOutDir;
      if (targetOutDir.trim()) {
        try {
          const dirCheck = await invoke<{ writable: boolean; warning?: string | null }>(
            "check_dir_writable",
            { path: targetOutDir }
          );
          if (!dirCheck.writable) {
            const msg = dirCheck.warning || `Output folder is not writable: ${targetOutDir}`;
            setStatusKind("error");
            setStatusText(msg);
            pushLog(`[LỖI THƯ MỤC] ${msg}`, "error");
            return;
          }
        } catch {
          // ignore if check command unavailable
        }
      }
      setIsBusy(true);
      setProgressPct(10);
      setStatusKind("busy");
      setStatusText(`Đang tạo ${targets.length} Project DAW từ Multitrack...`);
      pushLog(`Tạo Project mới '${projNameSnap}' cho: ${targets.join(", ")}`, "info");
      try {
        const effTemplatePaths: Record<string, string> = {};
        for (const dawId of targets) {
          const picked =
            mtTemplateOverrides[dawId] !== undefined
              ? mtTemplateOverrides[dawId]
              : settingsRef.current.defaultTemplates?.[dawId] ?? null;
          if (picked) {
            effTemplatePaths[dawId] = picked;
          }
        }
        const res = await invoke<CreateResult>("run_create_multitrack", {
          payload: {
            inputs: inputsSnap,
            target_daws: targets,
            out_dir: settingsRef.current.mtOutDir || defaultOutDir,
            project_name: projNameSnap || undefined,
            create_subfolder: settingsRef.current.mtCreateSubfolder,
            copy_audio: settingsRef.current.mtCopyAudio,
            color_children: settingsRef.current.colorChildren,
            group_vocals: settingsRef.current.groupVocals,
            bus_overrides: overridesSnap,
            custom_buses: settingsRef.current.busConfigs,
            silence_cfg: buildSilencePayload(),
            detect_markers: settingsRef.current.detectMarkers,
            markers_override: settingsRef.current.detectMarkers && detectedSections.length > 0 ? detectedSections : undefined,
            template_paths: Object.keys(effTemplatePaths).length > 0 ? effTemplatePaths : undefined,
            ml_mode: settingsRef.current.useHybridMlStructure ? "hybrid" : "off",
            allow_research_models: Boolean(settingsRef.current.useHybridMlStructure),
          },
        });
        if (res.outputs.length > 0) {
          setLastOutputPath(res.outputs[res.outputs.length - 1].output_path);
        }
        setStatusKind("ready");
        setProgressPct(100);
        const isVi = (settingsRef.current.system?.general?.language || "en-US") === "vi-VN";
        setStatusText(
          isVi
            ? `Đã tạo ${res.outputs.length} Project (${res.wav_count} file • ${res.bpm} BPM) -> ${res.out_dir}`
            : `Created ${res.outputs.length} project(s) (${res.wav_count} files • ${res.bpm} BPM) -> ${res.out_dir}`
        );
        setLastRunSummary({
          title: isVi
            ? `Đã tạo ${res.outputs.length} Project (${res.wav_count} file • ${res.bpm} BPM)`
            : `Created ${res.outputs.length} project(s) (${res.wav_count} files • ${res.bpm} BPM)`,
          subtitle: res.out_dir,
          files: res.outputs.map((o) => ({ daw: o.daw, path: o.output_path })),
        });
        pushLog(`[OK] ${res.wav_count} Audio @ ${res.bpm} BPM -> ${res.out_dir}`, "success");
        if (res.converted_count && res.converted_count > 0) {
          pushLog(`Converted ${res.converted_count} non-WAV audio file(s) to WAV in Audio/`, "info");
        }
        if (res.copy_verified) {
          const mb = (res.copy_verified.bytes / (1024 * 1024)).toFixed(1);
          pushLog(`Copied & verified ${res.copy_verified.files} audio file(s) (${mb} MB) into Audio/`, "info");
        }
        if (res.markers && res.markers.length > 0) {
          pushLog(`Markers: ${res.markers.length}`, "info");
        }
        for (const o of res.outputs) {
          pushLog(`  • ${o.daw} -> ${o.output_path}`, "info");
        }
        if (res.outputs.length > 0) {
          addRecent({
            kind: "multitrack",
            title: res.project_name,
            subtitle: `${res.outputs.length} DAW • ${res.wav_count} WAV`,
            path: inspectedMt?.source_dir || inputsSnap[0],
            output_path: res.outputs[res.outputs.length - 1].output_path,
            bpm: res.bpm,
            timestamp: nowTimeStr(),
          });
          const gsTarget =
            res.outputs.find((o) => /\.(npr|cpr|rpp|als|dawproject|tracktionedit|ardour)$/i.test(o.output_path)) ||
            res.outputs[0];
          if (!settingsRef.current.quickRunOnDrop && gsTarget) {
            const supportsGs = /\.(npr|cpr|rpp|als|dawproject|tracktionedit|ardour)$/i.test(gsTarget.output_path);
            setGsPrompt({
              open: true,
              projectName: res.project_name,
              dawLabel: gsTarget.daw,
              bpm: res.bpm,
              markerCount: res.markers?.length ?? 0,
              outputPath: gsTarget.output_path,
              exportedFiles: res.outputs.map((o) => ({ daw: o.daw, path: o.output_path })),
              summaryNote: `${res.outputs.length} DAW(s) • ${res.wav_count} WAV`,
              backupPath: null,
              supportsGainStage: supportsGs,
            });
          }
        }
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Lỗi: ${msg}`);
        pushLog(`[LỖI] ${msg}`, "error");
        setLogOpen(true);
      } finally {
        setIsBusy(false);
        setTimeout(() => setProgressPct(0), 1200);
      }
    },
    [addRecent, buildSilencePayload, defaultOutDir, detectedSections, mtTemplateOverrides, pushLog]
  );

  const runAudioAnalysis = useCallback(
    (
      wavPaths: string[],
      target: "existing" | "multitrack",
      opts?: { projectPath?: string; updateExistingBpm?: boolean; logSummary?: boolean; bpmOverride?: number | null }
    ) => {
      if (!wavPaths.length) return;
      setAnalysisLoading(true);
      invoke<AudioAnalysisResult>("analyze_audio", {
        wavPaths,
        includeStructure: settingsRef.current.detectMarkers,
        bpmOverride: opts?.bpmOverride ?? null,
        mlMode: settingsRef.current.useHybridMlStructure ? "hybrid" : "off",
        allowResearchModels: Boolean(settingsRef.current.useHybridMlStructure),
      })
        .then((res) => {
          setBpmConfidence(res.confidence);
          if (res.sections && res.sections.length > 0) {
            setDetectedSections(res.sections);
          }
          if (res.key && res.key_short && res.camelot) {
            setAudioKey({
              key: res.key,
              short: res.key_short,
              camelot: res.camelot,
              confidence: res.key_confidence,
              a4_hz: res.a4_hz,
              alt_key: res.alt_key,
              alt_camelot: res.alt_camelot,
            });
          }
          if (target === "multitrack") {
            setMtDetectedBpm(res.bpm);
          } else if (opts?.updateExistingBpm && res.score > 0.18 && opts.projectPath) {
            const pPath = opts.projectPath;
            setInspectedProject((prev) =>
              prev && prev.path === pPath ? { ...prev, bpm: res.bpm, bpm_is_default: false } : prev
            );
          }
          if (opts?.logSummary) {
            const kStr = res.key ? ` • ${res.key} (${res.camelot})` : "";
            const mlStr =
              res.analysis_engine === "hybrid"
                ? ` • Hybrid ML ${res.ml_model_version ?? ""}`
                : res.ml_status === "fallback"
                ? ` • DSP fallback (${res.fallback_reason ?? "ML unavailable"})`
                : "";
            pushLog(`Đã phân tích (${wavPaths.length} WAV): ${res.bpm.toFixed(1)} BPM${kStr}${mlStr}`, "info");
          }
        })
        .catch((err) => {
          if (opts?.logSummary) {
            pushLog(`[Cảnh báo] Không phân tích được BPM/Key: ${err}`, "warn");
          }
        })
        .finally(() => setAnalysisLoading(false));
    },
    [pushLog]
  );

  const loadExistingProject = useCallback(
    async (path: string, autoRunIfQuick = false, pushHistory = true) => {
      if (pushHistory) {
        pushCurrentSceneToHistory();
      }
      setActiveView("existing");
      setBusOverrides({});
      setExistingExcludedTrackKeys(new Set());
      setAudioKey(null);
      setBpmConfidence(null);
      setLastRunSummary(null);
      setLastOutputPath(null);
      setStatusKind("busy");
      setStatusText(`Đang đọc Project: ${path}`);
      try {
        const data = await invoke<InspectedProject>("inspect_project", {
          path,
          groupVocals: settingsRef.current.groupVocals,
          customBuses: settingsRef.current.busConfigs,
        });
        const isVi = (settingsRef.current.system?.general?.language || "en-US") === "vi-VN";
        setInspectedProject(data);
        setStatusKind("ready");
        setStatusText(
          isVi
            ? `Đã nạp ${data.tracks.length} track (${data.daw}) — Kiểm tra Bus rồi bấm Xuất`
            : `Loaded ${data.tracks.length} track(s) (${data.daw}) — Review Buses and export`
        );
        pushLog(`Đã nạp ${data.project_name} (${data.daw}, ${data.tracks.length} track)`, "info");

        if (autoRunIfQuick && settingsRef.current.quickRunOnDrop) {
          await executeOrganize(path, {}, []);
          return;
        }

        if (data.wav_paths.length > 0) {
          runAudioAnalysis(data.wav_paths, "existing", {
            projectPath: path,
            updateExistingBpm: data.bpm_is_default && settingsRef.current.silence.auto_tempo,
          });
        }
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Không đọc được file: ${msg}`);
        pushLog(`[LỖI] ${msg}`, "error");
        setLogOpen(true);
      }
    },
    [executeOrganize, pushCurrentSceneToHistory, pushLog, runAudioAnalysis]
  );

  const loadMultitrack = useCallback(
    async (inputs: string[], autoRunIfQuick = false, preserveSelection = false, pushHistory = true) => {
      if (!preserveSelection && pushHistory) {
        pushCurrentSceneToHistory();
      }
      setActiveView("multitrack");
      if (!preserveSelection) {
        setBusOverrides({});
        setExcludedTrackKeys(new Set());
        setLastOutputPath(null);
      }
      setAudioKey(null);
      setBpmConfidence(null);
      setLastRunSummary(null);
      setMtInputs(inputs);
      setStatusKind("busy");
      setStatusText("Đang quét danh sách file WAV multitrack...");
      try {
        const data = await invoke<InspectedMultitrack>("inspect_multitrack", {
          inputs,
          groupVocals: settingsRef.current.groupVocals,
          customBuses: settingsRef.current.busConfigs,
        });
        setInspectedMt(data);
        if (!preserveSelection) {
          setMtProjectName(data.default_project_name);
        }
        setMtDetectedBpm(null);
        if (!settingsRef.current.mtOutDir) {
          updateSettings({ mtOutDir: data.default_out_dir });
        }
        const isVi = (settingsRef.current.system?.general?.language || "en-US") === "vi-VN";
        setStatusKind("ready");
        setStatusText(
          isVi
            ? `Đã nạp ${data.wav_count} file WAV — Chọn track, kiểm tra Bus & thư mục lưu rồi bấm Tạo Project`
            : `Loaded ${data.wav_count} WAV file(s) — Review Buses and output settings to create`
        );
        pushLog(`Đã nạp ${data.wav_count} file WAV từ ${data.source_dir}`, "info");

        if (autoRunIfQuick && settingsRef.current.quickRunOnDrop) {
          await executeCreateMultitrack(inputs, data.default_project_name, {});
          return;
        }

        const wavsForBpm = preserveSelection
          ? data.tracks
              .filter((t) => !excludedTrackKeys.has(trackKeyOf(t)))
              .map((t) => t.wav_path || t.id)
          : data.wav_paths;

        if (wavsForBpm.length > 0) {
          runAudioAnalysis(wavsForBpm, "multitrack");
        }
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Lỗi nguồn WAV: ${msg}`);
        pushLog(`[LỖI] ${msg}`, "error");
        setLogOpen(true);
      }
    },
    [excludedTrackKeys, executeCreateMultitrack, pushCurrentSceneToHistory, pushLog, runAudioAnalysis, updateSettings]
  );

  const loadGainStageProject = useCallback(
    async (
      path: string,
      opts?: {
        sectionsOverride?: SongSection[];
        modeOverrides?: Record<string, "lufs" | "peak">;
        cfgOverride?: GainStageConfigState;
        tempoMapOverride?: GainStageAnalysis["tempo_map"];
      }
    ) => {
      setActiveView("existing");
      setOrganizeMode("gainstage");
      setIsBusy(true);
      setProgressPct(20);
      setStatusKind("busy");
      setStatusText(`Đang phân tích Gain-Staging: ${path}`);
      if (!opts?.sectionsOverride) {
        setGsLastResult(null);
      }
      try {
        const res = await invoke<GainStageAnalysis>("analyze_gainstage", {
          payload: {
            path,
            gain_cfg: opts?.cfgOverride || settingsRef.current.gainstage,
            sections_override: opts?.sectionsOverride,
            tempo_map_override: opts?.tempoMapOverride ?? null,
            mode_overrides: opts?.modeOverrides ?? gsModeOverrides,
            custom_buses: settingsRef.current.busConfigs,
            ml_mode: settingsRef.current.useHybridMlStructure ? "hybrid" : "off",
            allow_research_models: Boolean(settingsRef.current.useHybridMlStructure),
          },
        });
        const isVi = (settingsRef.current.system?.general?.language || "en-US") === "vi-VN";
        setGsAnalysis(res);
        setStatusKind("ready");
        setProgressPct(100);
        setStatusText(
          isVi
            ? `Đã phân tích ${res.tracks.length} track • ${res.sections.length} Marker (${res.bpm} BPM)`
            : `Analyzed ${res.tracks.length} track(s) • ${res.sections.length} Markers (${res.bpm} BPM)`
        );
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Lỗi Gain-Staging: ${msg}`);
        pushLog(`[LỖI Gain-Staging] ${msg}`, "error");
        setLogOpen(true);
      } finally {
        setIsBusy(false);
        setTimeout(() => setProgressPct(0), 900);
      }
    },
    [gsModeOverrides, pushLog]
  );

  const executeRunGainStage = useCallback(
    async (
      targetPath: string,
      opts?: {
        sectionsOverride?: SongSection[];
        modeOverrides?: Record<string, "lufs" | "peak">;
        updateMarkers?: boolean;
        overwrite?: boolean;
      }
    ) => {
      const gsErrs = validateGainStageConfig(settingsRef.current.gainstage);
      if (Object.keys(gsErrs).length > 0) {
        const firstErr = Object.values(gsErrs)[0];
        setStatusKind("error");
        setStatusText(firstErr);
        pushLog(`[VALIDATION] ${firstErr}`, "error");
        return;
      }
      setIsBusy(true);
      setProgressPct(25);
      setStatusKind("busy");
      setStatusText(`Đang chạy Gain-Staging: ${targetPath}`);
      pushLog(`Bắt đầu Auto Gain-Staging: ${targetPath}`, "info");
      try {
        const res = await invoke<GainStageRunResult>("run_gainstage", {
          payload: {
            path: targetPath,
            gain_cfg: settingsRef.current.gainstage,
            sections_override: opts?.sectionsOverride,
            mode_overrides: opts?.modeOverrides,
            update_markers: opts?.updateMarkers ?? true,
            overwrite: opts?.overwrite ?? false,
            custom_buses: settingsRef.current.busConfigs,
          },
        });
        setGsLastResult(res);
        if (res.analysis) {
          setGsAnalysis(res.analysis);
        }
        setLastOutputPath(res.output_path);
        setStatusKind("ready");
        setProgressPct(100);
        setStatusText(`${res.note} -> ${res.output_path}`);
        pushLog(`[GAIN-STAGE] ${res.note} -> ${res.output_path}`, "success");
        setLastRunSummary({
          title: res.note,
          subtitle: res.output_path,
          files: [{ daw: res.daw, path: res.output_path }],
        });
      } catch (err) {
        const msg = String(err);
        setStatusKind("error");
        setStatusText(`Lỗi Gain-Staging: ${msg}`);
        pushLog(`[LỖI Gain-Staging] ${msg}`, "error");
        setLogOpen(true);
      } finally {
        setIsBusy(false);
        setTimeout(() => setProgressPct(0), 1000);
      }
    },
    [pushLog]
  );

  const refreshTemplates = useCallback(async () => {
    setTemplatesLoading(true);
    try {
      const res = await invoke<TemplateDiscoveryResult>("list_daw_templates", {
        payload: {
          custom_dirs: settingsRef.current.customTemplateDirs || [],
          pinned_files: settingsRef.current.pinnedTemplates || [],
          include_factory: Boolean(settingsRef.current.includeFactoryTemplates),
        },
      });
      setDiscoveredTemplates(res.templates || []);
      setScannedTemplateDirs(res.scanned_dirs || []);
    } catch {
      // ignore discovery error on startup
    } finally {
      setTemplatesLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!settingsLoaded) return;
    void refreshTemplates();
  }, [
    settingsLoaded,
    settings.customTemplateDirs,
    settings.pinnedTemplates,
    settings.includeFactoryTemplates,
    refreshTemplates,
  ]);

  const handleIncomingPaths = useCallback(
    (paths: string[], fromDrop: boolean) => {
      if (!paths.length || isBusyRef.current) return;
      const allWavOrDir = paths.every((p) => !/\.[a-z0-9]+$/i.test(p) || AUDIO_EXT_RE.test(p));
      if (!allWavOrDir && sceneStateRef.current.activeView === "existing" && organizeMode === "gainstage") {
        loadGainStageProject(paths[0]);
        return;
      }
      if (allWavOrDir) {
        loadMultitrack(paths, fromDrop);
      } else {
        loadExistingProject(paths[0], fromDrop);
      }
    },
    [loadExistingProject, loadGainStageProject, loadMultitrack, organizeMode]
  );

  useEffect(() => {
    if (!settingsLoaded || onboardingCheckedRef.current) return;
    onboardingCheckedRef.current = true;
    if (settings.onboardingCompleted === false) {
      setOnboardingOpen(true);
    }
  }, [settingsLoaded, settings.onboardingCompleted]);

  // Startup initialization
  const didInitRef = useRef(false);
  useEffect(() => {
    if (didInitRef.current) return;
    didInitRef.current = true;
    Promise.all([
      invoke<{ default_projects_dir: string; engine_version?: string }>("get_default_paths").catch(() => null),
      invoke<string | null>("get_initial_arg").catch(() => null),
    ]).then(async ([pathsData, initialArg]) => {
      const defDir = pathsData?.default_projects_dir || "";
      setDefaultOutDir(defDir);
      if (pathsData?.engine_version) {
        setEngineVersion(pathsData.engine_version);
      }
      await loadFromDisk(defDir);
      if (initialArg) {
        handleIncomingPaths([initialArg], false);
      }
    });
  }, [handleIncomingPaths, loadFromDisk]);

  // Apply theme, transparency, language/RTL, and animation hot-reload tokens
  const effectiveSystem = settings.system ?? DEFAULT_SYSTEM_SETTINGS;
  const effectiveLang = effectiveSystem.general.language;
  const t = createT(effectiveLang);

  useEffect(() => {
    const meta = getLanguageMeta(effectiveLang);
    document.documentElement.lang = meta.code;
    document.documentElement.dir = meta.dir;
  }, [effectiveLang]);

  useEffect(() => {
    const root = document.documentElement;
    const th = effectiveSystem.general.theme;
    const resolvedTheme =
      th === "system"
        ? window.matchMedia?.("(prefers-color-scheme: light)").matches
          ? "light"
          : "dark"
        : th;
    root.setAttribute("data-theme", resolvedTheme);
    root.setAttribute("data-density", effectiveSystem.general.density || "compact");
    root.setAttribute("data-reduce-motion", effectiveSystem.general.disableAnimations ? "true" : "false");
    const alpha = Math.max(0.45, Math.min(1, 1 - (effectiveSystem.general.transparency || 0) / 100));
    root.style.setProperty("--shell-bg-alpha", alpha.toFixed(2));
    invoke("set_window_theme", { theme: th }).catch(() => {});
  }, [
    effectiveSystem.general.theme,
    effectiveSystem.general.density,
    effectiveSystem.general.transparency,
    effectiveSystem.general.disableAnimations,
  ]);

  // Global uncaught error logger -> disk + GitHub reportable log
  useEffect(() => {
    const onErr = (ev: ErrorEvent) => {
      pushLog(`Uncaught UI error: ${ev.message} (${ev.filename}:${ev.lineno})`, "error");
    };
    const onRej = (ev: PromiseRejectionEvent) => {
      pushLog(`Unhandled rejection: ${String(ev.reason)}`, "error");
    };
    window.addEventListener("error", onErr);
    window.addEventListener("unhandledrejection", onRej);
    return () => {
      window.removeEventListener("error", onErr);
      window.removeEventListener("unhandledrejection", onRej);
    };
  }, [pushLog]);

  // Listen to progress + drag-and-drop events
  useEffect(() => {
    const unlistenProg = listen<EngineProgress>("engine-progress", (e) => {
      setProgressPct(e.payload.pct);
      setStatusText(e.payload.msg);
    });
    const unlistenDrop = getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === "enter" || event.payload.type === "over") {
        setIsDragging(true);
      } else if (event.payload.type === "leave") {
        setIsDragging(false);
      } else if (event.payload.type === "drop") {
        setIsDragging(false);
        handleIncomingPaths(event.payload.paths, true);
      }
    });
    return () => {
      unlistenProg.then((fn) => fn());
      unlistenDrop.then((fn) => fn());
    };
  }, [handleIncomingPaths]);

  const browseProjectFile = async () => {
    const sel = await openDialog({ multiple: false, filters: DAW_FILTERS });
    if (typeof sel === "string") {
      loadExistingProject(sel, false);
    }
  };

  const browseMultitrackFolder = async () => {
    const sel = await openDialog({ directory: true, multiple: false });
    if (typeof sel === "string") {
      loadMultitrack([sel], false);
    }
  };

  const browseMultitrackWavs = async () => {
    const sel = await openDialog({
      multiple: true,
      filters: [{ name: "Audio Files", extensions: AUDIO_EXTENSIONS }],
    });
    if (Array.isArray(sel) && sel.length > 0) {
      loadMultitrack(sel, false);
    }
  };

  const browseOutDir = async () => {
    const sel = await openDialog({
      directory: true,
      multiple: false,
      defaultPath: settings.mtOutDir || defaultOutDir || undefined,
    });
    if (typeof sel === "string") {
      updateSettings({ mtOutDir: sel });
    }
  };

  const toggleTargetDaw = (key: string) => {
    const cur = settings.mtTargetDaws;
    const next = cur.includes(key) ? cur.filter((k) => k !== key) : [...cur, key];
    updateSettings({ mtTargetDaws: next });
  };

  const selectedMtTracks = inspectedMt
    ? inspectedMt.tracks.filter((t) => !excludedTrackKeys.has(trackKeyOf(t)))
    : [];
  const selectedMtWavPaths = selectedMtTracks
    .map((t) => t.wav_path)
    .filter((p): p is string => Boolean(p));

  const selectedExistingTracks = inspectedProject
    ? inspectedProject.tracks.filter((t) => !existingExcludedTrackKeys.has(t.id))
    : [];
  const excludedExistingTrackNames = inspectedProject
    ? inspectedProject.tracks
        .filter((t) => existingExcludedTrackKeys.has(t.id))
        .map((t) => t.name)
    : [];

  const canGoBack =
    sceneHistory.length > 0 ||
    (activeView === "existing" && inspectedProject !== null) ||
    (activeView === "multitrack" && inspectedMt !== null);

  const handleBack = useCallback(() => {
    if (isBusyRef.current) return;
    if (sceneHistory.length > 0) {
      const prev = sceneHistory[sceneHistory.length - 1];
      setSceneHistory((h) => h.slice(0, -1));
      setActiveView(prev.view);
      if (!prev.loaded) {
        setAudioKey(null);
        setBpmConfidence(null);
        setLastOutputPath(null);
        setLastRunSummary(null);
        if (prev.view === "existing") {
          setInspectedProject(null);
          setBusOverrides({});
          setExistingExcludedTrackKeys(new Set());
        } else if (prev.view === "multitrack") {
          setInspectedMt(null);
          setMtInputs([]);
          setExcludedTrackKeys(new Set());
          setMtDetectedBpm(null);
          setBusOverrides({});
        }
      }
      setStatusKind("ready");
      setStatusText("Đã quay lại màn hình trước");
      return;
    }

    if (activeView === "existing" && inspectedProject) {
      setAudioKey(null);
      setBpmConfidence(null);
      setLastOutputPath(null);
      setLastRunSummary(null);
      setInspectedProject(null);
      setBusOverrides({});
      setExistingExcludedTrackKeys(new Set());
      setStatusKind("ready");
      setStatusText("Sẵn sàng • Chọn lại Project hoặc thư mục Multitrack WAV");
    } else if (activeView === "multitrack" && inspectedMt) {
      setAudioKey(null);
      setBpmConfidence(null);
      setLastOutputPath(null);
      setLastRunSummary(null);
      setInspectedMt(null);
      setMtInputs([]);
      setExcludedTrackKeys(new Set());
      setMtDetectedBpm(null);
      setBusOverrides({});
      setStatusKind("ready");
      setStatusText("Sẵn sàng • Chọn lại Project hoặc thư mục Multitrack WAV");
    }
  }, [activeView, inspectedMt, inspectedProject, sceneHistory]);

  // Alt + LeftArrow, Mouse Back button (button 3), and Ctrl+, for Configuration Modal
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey && e.key === "ArrowLeft" && canGoBack) {
        e.preventDefault();
        handleBack();
      } else if (e.ctrlKey && e.key === ",") {
        e.preventDefault();
        setConfigOpen((v) => !v);
      }
    };
    const onMouseUp = (e: MouseEvent) => {
      if (e.button === 3 && canGoBack) {
        e.preventDefault();
        handleBack();
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mouseup", onMouseUp);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mouseup", onMouseUp);
    };
  }, [canGoBack, handleBack]);

  const handleRefreshSource = () => {
    if (isBusy) return;
    if (activeView === "existing" && inspectedProject) {
      loadExistingProject(inspectedProject.path, false, false);
    } else if (activeView === "multitrack" && mtInputs.length > 0) {
      loadMultitrack(mtInputs, false, true, false);
    }
  };

  const handleOpenSourceFolder = () => {
    if (activeView === "existing" && inspectedProject) {
      invoke("reveal_in_explorer", { path: inspectedProject.path }).catch(() => {});
    } else if (activeView === "multitrack" && inspectedMt) {
      invoke("reveal_in_explorer", { path: inspectedMt.source_dir }).catch(() => {});
    }
  };

  const handleAddWavs = async () => {
    if (isBusy || !inspectedMt) return;
    const sel = await openDialog({
      multiple: true,
      filters: [{ name: "Audio Files", extensions: AUDIO_EXTENSIONS }],
    });
    if (!Array.isArray(sel) || sel.length === 0) return;
    const seen = new Set(inspectedMt.wav_paths.map((p) => p.toLowerCase()));
    const merged = [...inspectedMt.wav_paths];
    for (const p of sel) {
      if (!seen.has(p.toLowerCase())) {
        seen.add(p.toLowerCase());
        merged.push(p);
      }
    }
    await loadMultitrack(merged, false, true);
  };

  const handleReanalyzeAudio = () => {
    const existingSelectedWavs = selectedExistingTracks
      .map((t) => t.wav_path)
      .filter((p): p is string => Boolean(p));
    const wavs =
      activeView === "multitrack"
        ? selectedMtWavPaths
        : existingSelectedWavs.length > 0
        ? existingSelectedWavs
        : inspectedProject?.wav_paths || [];
    if (analysisLoading || wavs.length === 0) return;
    if (settings.silence.bpm_override) {
      updateSilence({ bpm_override: "" });
    }
    runAudioAnalysis(wavs, activeView === "multitrack" ? "multitrack" : "existing", {
      projectPath: inspectedProject?.path,
      updateExistingBpm: true,
      logSummary: true,
    });
  };

  const parsedOverrideBpm = parseFloat(settings.silence.bpm_override);
  const hasValidOverrideBpm =
    !Number.isNaN(parsedOverrideBpm) && parsedOverrideBpm >= 20 && parsedOverrideBpm <= 300;
  const effectiveExistingBpm = hasValidOverrideBpm
    ? parsedOverrideBpm
    : inspectedProject?.bpm ?? null;
  const effectiveMtBpm = hasValidOverrideBpm ? parsedOverrideBpm : mtDetectedBpm;

  const handleToggleBpmOctave = () => {
    const cur = activeView === "multitrack" ? effectiveMtBpm : effectiveExistingBpm;
    if (cur === null || cur <= 0) return;
    const nextBpm = cur < 100 ? Math.round(cur * 20) / 10 : Math.round((cur / 2) * 10) / 10;
    updateSilence({ bpm_override: String(nextBpm) });
    pushLog(`Đã chuyển BPM sang ${nextBpm.toFixed(1)} BPM`, "info");
  };

  const toggleTrackIncluded = (trackKey: string) => {
    setExcludedTrackKeys((prev) => {
      const next = new Set(prev);
      if (next.has(trackKey)) next.delete(trackKey);
      else next.add(trackKey);
      return next;
    });
  };

  const setTracksIncluded = (trackKeys: string[], included: boolean) => {
    setExcludedTrackKeys((prev) => {
      const next = new Set(prev);
      for (const k of trackKeys) {
        if (included) next.delete(k);
        else next.add(k);
      }
      return next;
    });
  };

  const invertTrackSelection = () => {
    if (!inspectedMt) return;
    setExcludedTrackKeys((prev) => {
      const next = new Set<string>();
      for (const t of inspectedMt.tracks) {
        const k = trackKeyOf(t);
        if (!prev.has(k)) next.add(k);
      }
      return next;
    });
  };

  const toggleExistingTrackIncluded = (trackKey: string) => {
    setExistingExcludedTrackKeys((prev) => {
      const next = new Set(prev);
      if (next.has(trackKey)) next.delete(trackKey);
      else next.add(trackKey);
      return next;
    });
  };

  const setExistingTracksIncluded = (trackKeys: string[], included: boolean) => {
    setExistingExcludedTrackKeys((prev) => {
      const next = new Set(prev);
      for (const k of trackKeys) {
        if (included) next.delete(k);
        else next.add(k);
      }
      return next;
    });
  };

  const invertExistingTrackSelection = () => {
    if (!inspectedProject) return;
    setExistingExcludedTrackKeys((prev) => {
      const next = new Set<string>();
      for (const t of inspectedProject.tracks) {
        if (!prev.has(t.id)) next.add(t.id);
      }
      return next;
    });
  };

  const handleCloseExisting = useCallback(() => {
    if (isBusyRef.current) return;
    setInspectedProject(null);
    setBusOverrides({});
    setExistingExcludedTrackKeys(new Set());
    setDetectedSections([]);
    setAudioKey(null);
    setBpmConfidence(null);
    setLastOutputPath(null);
    setLastRunSummary(null);
  }, []);

  const handleCloseMultitrack = useCallback(() => {
    if (isBusyRef.current) return;
    setInspectedMt(null);
    setMtInputs([]);
    setExcludedTrackKeys(new Set());
    setMtDetectedBpm(null);
    setBusOverrides({});
    setDetectedSections([]);
    setAudioKey(null);
    setBpmConfidence(null);
    setLastOutputPath(null);
    setLastRunSummary(null);
  }, []);

  const handleCloseGainStage = useCallback(() => {
    if (isBusyRef.current) return;
    setGsAnalysis(null);
    setGsLastResult(null);
    setGsModeOverrides({});
  }, []);

  const isWorkspaceLoaded =
    (activeView === "existing" &&
      ((organizeMode === "bus" && inspectedProject !== null) ||
        (organizeMode === "gainstage" && gsAnalysis !== null))) ||
    (activeView === "multitrack" && inspectedMt !== null);

  useEffect(() => {
    setSidebarOverride(null);
  }, [isWorkspaceLoaded]);

  const sidebarCollapsed = sidebarOverride !== null ? sidebarOverride : isWorkspaceLoaded;
  const isVi = effectiveLang === "vi-VN";

  const configSummary = (() => {
    const s = settings.silence;
    const enabledBuses = activeBusConfigs.filter((b) => b.enabled !== false);
    const customCount = enabledBuses.filter((b) => b.isCustom).length;
    const busText = `${enabledBuses.length} Bus${customCount > 0 ? ` (+${customCount})` : ""}`;
    if (!s.enabled) {
      return `${isVi ? "Không cắt im lặng" : "Silence off"} • ${busText}`;
    }
    const presetName =
      s.preset === "natural"
        ? isVi ? "Tự nhiên" : "Natural"
        : s.preset === "tight"
        ? isVi ? "Gọn gàng" : "Tight"
        : s.preset === "custom"
        ? isVi ? "Tùy chỉnh" : "Custom"
        : isVi ? "Tiêu chuẩn" : "Standard";
    const gridName =
      s.grid_snap === "bar"
        ? "1 Bar"
        : s.grid_snap === "half_bar"
        ? "1/2 Bar"
        : s.grid_snap === "beat"
        ? "1 Beat"
        : s.grid_snap === "half_beat"
        ? "1/2 Beat"
        : isVi ? "Tự do" : "Free";
    return `${presetName} • ${gridName} • ${busText}`;
  })();

  const runDisabledReason = isBusy
    ? isVi ? "Đang xử lý..." : "Processing..."
    : activeView === "existing"
    ? !inspectedProject
      ? isVi ? "Hãy chọn hoặc kéo thả file Project DAW trước" : "Select or drop a DAW project first"
      : selectedExistingTracks.length === 0
      ? isVi ? "Chưa chọn track nào để gom Bus" : "No tracks selected for Bus organization"
      : ""
    : activeView === "multitrack"
    ? !inspectedMt
      ? isVi ? "Hãy chọn hoặc kéo thả thư mục WAV trước" : "Select or drop a WAV folder first"
      : selectedMtWavPaths.length === 0
      ? isVi ? "Hãy chọn ít nhất 1 file WAV để tạo Project" : "Select at least 1 WAV file"
      : settings.mtTargetDaws.length === 0
      ? isVi ? "Hãy chọn ít nhất 1 DAW đích ở mục Xuất dự án" : "Select at least 1 target DAW"
      : ""
    : "";

  const canRun = !isBusy && runDisabledReason === "";

  const titleBreadcrumb =
    activeView === "existing" && organizeMode === "bus" && inspectedProject
      ? `${t("nav.existing")} › ${t("organize.modeBus")} › ${inspectedProject.project_name}`
      : activeView === "existing" && organizeMode === "gainstage" && gsAnalysis
      ? `${t("nav.existing")} › ${t("organize.modeGainstage")} › ${gsAnalysis.project_name}`
      : activeView === "multitrack" && inspectedMt
      ? `${t("nav.multitrack")} › ${mtProjectName || inspectedMt.default_project_name}`
      : activeView === "templates"
      ? t("nav.templates")
      : activeView === "recent"
      ? t("nav.recent")
      : activeView === "settings"
      ? t("nav.settings")
      : "";

  const effectiveSelectedTemplates = React.useMemo(() => {
    const out: Record<string, string | null> = {};
    for (const dawId of settings.mtTargetDaws) {
      out[dawId] =
        mtTemplateOverrides[dawId] !== undefined
          ? mtTemplateOverrides[dawId]
          : settings.defaultTemplates?.[dawId] ?? null;
    }
    return out;
  }, [settings.mtTargetDaws, settings.defaultTemplates, mtTemplateOverrides]);

  const handleBrowseTemplateForDaw = async (dawId: string) => {
    const sel = await openDialog({ multiple: false, filters: DAW_FILTERS });
    if (typeof sel === "string" && sel.trim()) {
      const p = sel.trim();
      setMtTemplateOverrides((prev) => ({ ...prev, [dawId]: p }));
      if (!settings.pinnedTemplates.includes(p)) {
        updateSettings(
          { pinnedTemplates: [...settings.pinnedTemplates, p] },
          { immediate: true }
        );
      }
    }
  };

  const handleSwitchOrganizeMode = (nextMode: OrganizeMode) => {
    if (nextMode === organizeMode) return;
    setOrganizeMode(nextMode);
    if (nextMode === "gainstage" && inspectedProject && (!gsAnalysis || gsAnalysis.path !== inspectedProject.path)) {
      void loadGainStageProject(inspectedProject.path);
    } else if (nextMode === "bus" && gsAnalysis && (!inspectedProject || inspectedProject.path !== gsAnalysis.path)) {
      void loadExistingProject(gsAnalysis.path, false, false);
    }
  };

  const handlePrimaryRun = () => {
    if (activeView === "existing" && inspectedProject) {
      if (settings.overwriteExisting) {
        setOverwriteConfirm({
          kind: "organize",
          targetPath: inspectedProject.path,
          onConfirm: () => {
            setOverwriteConfirm(null);
            void executeOrganize(inspectedProject.path, busOverrides, excludedExistingTrackNames);
          },
        });
      } else {
        void executeOrganize(inspectedProject.path, busOverrides, excludedExistingTrackNames);
      }
    } else if (activeView === "multitrack" && inspectedMt) {
      void executeCreateMultitrack(selectedMtWavPaths, mtProjectName, busOverrides);
    }
  };

  const openSettingsAt = useCallback(
    (category: SettingsCategoryId) => {
      setSettingsCategory(category);
      navigateToView("settings");
    },
    [navigateToView]
  );

  return (
    <div className="app-shell">
      <TitleBar
        canGoBack={canGoBack && !isBusy}
        onBack={handleBack}
        lang={effectiveLang}
      />

      <div className="app-body">
        <Sidebar
          activeView={activeView}
          onSelectView={navigateToView}
          recentCount={settings.recent.length}
          templateCount={discoveredTemplates.length}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarOverride(!sidebarCollapsed)}
          isBusy={isBusy}
          lang={effectiveLang}
        />

        <main className={`app-workspace ${isWorkspaceLoaded ? "board-mode" : ""}`}>
          {activeView === "existing" && (
            <div className="organize-header-strip">
              <div className="organize-header-top">
                <h1 className="ws-page-title">{isVi ? "SẮP XẾP PROJECT" : "ORGANIZE PROJECT"}</h1>
                {(inspectedProject || gsAnalysis) && (
                  <span className="organize-project-meta">
                    {organizeMode === "bus"
                      ? inspectedProject?.project_name || gsAnalysis?.project_name
                      : gsAnalysis?.project_name || inspectedProject?.project_name}
                  </span>
                )}
              </div>
              <div className="organize-mode-tabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={organizeMode === "bus"}
                  className={`organize-mode-tab ${organizeMode === "bus" ? "active" : ""}`}
                  disabled={isBusy}
                  onClick={() => handleSwitchOrganizeMode("bus")}
                >
                  <LayersIcon size={13} />
                  <span>{t("organize.modeBus")}</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={organizeMode === "gainstage"}
                  className={`organize-mode-tab ${organizeMode === "gainstage" ? "active" : ""}`}
                  disabled={isBusy}
                  onClick={() => handleSwitchOrganizeMode("gainstage")}
                >
                  <MeterIcon size={13} />
                  <span>{t("organize.modeGainstage")}</span>
                </button>
              </div>
            </div>
          )}

          {activeView === "existing" && organizeMode === "bus" && !inspectedProject && (
            <div className="ws-empty-screen">
              <div className="ws-empty-header">
                <span className="ws-section-label">{isVi ? "NGUỒN PROJECT" : "SOURCE"}</span>
                <div className="ws-header-actions">
                  <button type="button" className="win-btn accent" onClick={browseProjectFile}>
                    <FolderIcon size={14} /> {t("hero.chooseProject")}
                  </button>
                  <button type="button" className="win-btn" onClick={browseMultitrackFolder}>
                    <MusicNoteIcon size={14} /> {t("hero.chooseFolder")}
                  </button>
                  <button
                    type="button"
                    className="win-btn subtle"
                    onClick={() => setConfigOpen(true)}
                    title="Ctrl+,"
                  >
                    <SlidersIcon size={13} /> {t("cmd.config")}
                  </button>
                </div>
              </div>

              <button
                type="button"
                className="ws-dropzone"
                onClick={browseProjectFile}
              >
                <FolderIcon size={18} />
                <span>
                  {isVi ? "Kéo thả file Project DAW hoặc bấm để chọn" : "Drop DAW project file or click to browse"}
                </span>
              </button>

              {settings.recent.length > 0 && (
                <div className="ws-recent-block">
                  <div className="ws-section-label">{isVi ? "PROJECT GẦN ĐÂY" : "RECENT PROJECTS"}</div>
                  <div className="ws-table-wrap">
                    <table className="ws-table">
                      <thead>
                        <tr>
                          <th>{isVi ? "Project" : "Project Name"}</th>
                          <th>DAW</th>
                          <th className="num">{isVi ? "Cập nhật" : "Last Opened"}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {settings.recent.slice(0, 6).map((r) => (
                          <tr
                            key={r.output_path + r.timestamp}
                            className="ws-table-row-click"
                            onClick={() =>
                              r.kind === "existing"
                                ? loadExistingProject(r.path, false)
                                : loadMultitrack([r.path], false)
                            }
                          >
                            <td className="ws-td-strong">{r.title}</td>
                            <td className="ws-td-muted">{r.subtitle}</td>
                            <td className="num ws-td-muted">{r.timestamp}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeView === "existing" && organizeMode === "bus" && inspectedProject && (
            <BusPreviewBoard
              mode="existing"
              lang={effectiveLang}
              title={inspectedProject.project_name}
              subtitle={inspectedProject.path}
              dawBadge={inspectedProject.daw}
              bpm={effectiveExistingBpm}
              analysisLoading={analysisLoading}
              bpmIsDefault={!hasValidOverrideBpm && inspectedProject.bpm_is_default}
              bpmConfidence={bpmConfidence}
              keyInfo={audioKey}
              tracks={inspectedProject.tracks}
              buses={inspectedProject.buses}
              busConfigs={activeBusConfigs}
              overrides={busOverrides}
              groupVocals={settings.groupVocals}
              onChangeTrackBus={(name, bus) => setBusOverrides((p) => ({ ...p, [name]: bus }))}
              onAddCustomBus={handleAddCustomBus}
              onUpdateBusConfig={handleUpdateBusConfig}
              onDeleteCustomBus={handleDeleteCustomBus}
              onResetOverrides={() => setBusOverrides({})}
              onReloadSource={browseProjectFile}
              onCloseSource={handleCloseExisting}
              onRefreshSource={handleRefreshSource}
              onOpenSourceFolder={handleOpenSourceFolder}
              onRunPrimary={handlePrimaryRun}
              onOpenPreview={() => setExportPreviewOpen(true)}
              canRun={canRun}
              runDisabledReason={runDisabledReason}
              primaryRunLabel={
                existingExcludedTrackKeys.size > 0
                  ? isVi
                    ? `Xuất Project (${selectedExistingTracks.length}/${inspectedProject.tracks.length} track)`
                    : `Export Project (${selectedExistingTracks.length}/${inspectedProject.tracks.length} tracks)`
                  : isVi
                  ? `Xuất Project (${inspectedProject.tracks.length} track)`
                  : `Export Project (${inspectedProject.tracks.length} tracks)`
              }
              excludedTrackKeys={existingExcludedTrackKeys}
              onToggleTrackIncluded={toggleExistingTrackIncluded}
              onSetTracksIncluded={setExistingTracksIncluded}
              onInvertSelection={invertExistingTrackSelection}
              lastOutputPath={lastOutputPath}
              onOpenOutputFolder={() => lastOutputPath && invoke("reveal_in_explorer", { path: lastOutputPath }).catch(() => {})}
              onOpenOutputInDaw={() => lastOutputPath && invoke("open_path_default", { path: lastOutputPath }).catch(() => {})}
              onReanalyzeAudio={inspectedProject.wav_paths.length > 0 ? handleReanalyzeAudio : undefined}
              onToggleBpmOctave={effectiveExistingBpm !== null ? handleToggleBpmOctave : undefined}
              overwriteExisting={settings.overwriteExisting}
              onToggleOverwrite={(v) => updateSettings({ overwriteExisting: v })}
              configSummary={configSummary}
              onOpenConfig={() => setConfigOpen(true)}
              sections={detectedSections}
              detectMarkers={settings.detectMarkers}
              onToggleDetectMarkers={(v) => updateSettings({ detectMarkers: v })}
              onRenameSection={(idx, label) =>
                setDetectedSections((prev) =>
                  prev.map((s, i) =>
                    i === idx ? { ...s, label, label_confidence: 1.0, source: "user_edited" } : s
                  )
                )
              }
              isBusy={isBusy}
            />
          )}

          {activeView === "multitrack" && !inspectedMt && (
            <div className="ws-empty-screen">
              <div className="ws-empty-header">
                <h1 className="ws-page-title">{isVi ? "TẠO PROJECT MỚI" : "NEW MULTITRACK PROJECT"}</h1>
                <div className="ws-header-actions">
                  <button type="button" className="win-btn accent" onClick={browseMultitrackWavs}>
                    <MusicNoteIcon size={14} /> {t("hero.chooseFiles")}
                  </button>
                  <button type="button" className="win-btn" onClick={browseMultitrackFolder}>
                    <FolderIcon size={14} /> {t("hero.chooseFolder")}
                  </button>
                  <button
                    type="button"
                    className="win-btn subtle"
                    onClick={() => setConfigOpen(true)}
                    title="Ctrl+,"
                  >
                    <SlidersIcon size={13} /> {t("cmd.config")}
                  </button>
                </div>
              </div>

              <div className="ws-section-label">{isVi ? "NGUỒN AUDIO" : "SOURCE"}</div>
              <button
                type="button"
                className="ws-dropzone"
                onClick={browseMultitrackWavs}
              >
                <MusicNoteIcon size={18} />
                <span>
                  {isVi ? "Kéo thả file audio hoặc thư mục — bấm để chọn" : "Drop audio files or folders — click to browse"}
                </span>
              </button>

              {settings.recent.length > 0 && (
                <div className="ws-recent-block">
                  <div className="ws-section-label">{isVi ? "PROJECT GẦN ĐÂY" : "RECENT PROJECTS"}</div>
                  <div className="ws-table-wrap">
                    <table className="ws-table">
                      <thead>
                        <tr>
                          <th>{isVi ? "Project" : "Project Name"}</th>
                          <th>DAW</th>
                          <th className="num">{isVi ? "Cập nhật" : "Last Opened"}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {settings.recent.slice(0, 6).map((r) => (
                          <tr
                            key={r.output_path + r.timestamp}
                            className="ws-table-row-click"
                            onClick={() =>
                              r.kind === "existing"
                                ? loadExistingProject(r.path, false)
                                : loadMultitrack([r.path], false)
                            }
                          >
                            <td className="ws-td-strong">{r.title}</td>
                            <td className="ws-td-muted">{r.subtitle}</td>
                            <td className="num ws-td-muted">{r.timestamp}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeView === "multitrack" && inspectedMt && (
            <BusPreviewBoard
              mode="multitrack"
              lang={effectiveLang}
              title={mtProjectName || inspectedMt.default_project_name}
              subtitle={`${effectiveLang === "vi-VN" ? "Nguồn" : "Source"}: ${inspectedMt.source_dir}`}
              dawBadge={`${inspectedMt.wav_count} Audio`}
              bpm={effectiveMtBpm}
              analysisLoading={analysisLoading}
              bpmConfidence={bpmConfidence}
              keyInfo={audioKey}
              tracks={inspectedMt.tracks}
              buses={inspectedMt.buses}
              busConfigs={activeBusConfigs}
              overrides={busOverrides}
              groupVocals={settings.groupVocals}
              onChangeTrackBus={(name, bus) => setBusOverrides((p) => ({ ...p, [name]: bus }))}
              onAddCustomBus={handleAddCustomBus}
              onUpdateBusConfig={handleUpdateBusConfig}
              onDeleteCustomBus={handleDeleteCustomBus}
              onResetOverrides={() => setBusOverrides({})}
              onReloadSource={browseMultitrackFolder}
              onCloseSource={handleCloseMultitrack}
              onRefreshSource={handleRefreshSource}
              onOpenSourceFolder={handleOpenSourceFolder}
              onRunPrimary={handlePrimaryRun}
              onOpenPreview={() => setExportPreviewOpen(true)}
              canRun={canRun}
              runDisabledReason={runDisabledReason}
              primaryRunLabel={
                isVi
                  ? `Tạo ${settings.mtTargetDaws.length} Project (${selectedMtWavPaths.length} file)`
                  : `Create ${settings.mtTargetDaws.length} Project(s) (${selectedMtWavPaths.length} files)`
              }
              lastOutputPath={lastOutputPath}
              onOpenOutputFolder={() => lastOutputPath && invoke("reveal_in_explorer", { path: lastOutputPath }).catch(() => {})}
              onOpenOutputInDaw={() => lastOutputPath && invoke("open_path_default", { path: lastOutputPath }).catch(() => {})}
              onAddWavs={handleAddWavs}
              onReanalyzeAudio={handleReanalyzeAudio}
              onToggleBpmOctave={effectiveMtBpm !== null ? handleToggleBpmOctave : undefined}
              excludedTrackKeys={excludedTrackKeys}
              onToggleTrackIncluded={toggleTrackIncluded}
              onSetTracksIncluded={setTracksIncluded}
              onInvertSelection={invertTrackSelection}
              mtOutDir={settings.mtOutDir || defaultOutDir}
              mtProjectName={mtProjectName}
              mtCreateSubfolder={settings.mtCreateSubfolder}
              mtCopyAudio={settings.mtCopyAudio}
              mtTargetDaws={settings.mtTargetDaws}
              targetDawLabels={inspectedMt.target_daws}
              onChangeMtOutDir={(v) => updateSettings({ mtOutDir: v })}
              onBrowseMtOutDir={browseOutDir}
              onChangeMtProjectName={setMtProjectName}
              onToggleMtSubfolder={(v) => updateSettings({ mtCreateSubfolder: v })}
              onToggleMtCopyAudio={(v) => updateSettings({ mtCopyAudio: v })}
              onToggleTargetDaw={toggleTargetDaw}
              availableTemplates={discoveredTemplates}
              selectedTemplates={effectiveSelectedTemplates}
              onChangeTemplateForDaw={(dawId, p) =>
                setMtTemplateOverrides((prev) => ({ ...prev, [dawId]: p }))
              }
              onBrowseTemplateForDaw={(dawId) => void handleBrowseTemplateForDaw(dawId)}
              sections={detectedSections}
              detectMarkers={settings.detectMarkers}
              onToggleDetectMarkers={(v) => updateSettings({ detectMarkers: v })}
              onRenameSection={(idx, label) =>
                setDetectedSections((prev) =>
                  prev.map((s, i) =>
                    i === idx ? { ...s, label, label_confidence: 1.0, source: "user_edited" } : s
                  )
                )
              }
              isBusy={isBusy}
            />
          )}

          {activeView === "existing" && organizeMode === "gainstage" && (
            <GainStageView
              lang={effectiveLang}
              analysis={gsAnalysis}
              gainConfig={settings.gainstage}
              modeOverrides={gsModeOverrides}
              updateMarkers={gsUpdateMarkers}
              overwrite={gsOverwrite}
              lastResult={gsLastResult}
              recentProjects={settings.recent}
              isBusy={isBusy}
              onUpdateConfig={(patch) => updateGainStage(patch, false)}
              onToggleModeOverride={(trackKey, nextMode) => {
                const nextOv = { ...gsModeOverrides, [trackKey]: nextMode };
                setGsModeOverrides(nextOv);
                if (gsAnalysis) {
                  loadGainStageProject(gsAnalysis.path, {
                    sectionsOverride: gsAnalysis.sections,
                    tempoMapOverride: gsAnalysis.tempo_map,
                    modeOverrides: nextOv,
                  });
                }
              }}
              onSetUpdateMarkers={setGsUpdateMarkers}
              onSetOverwrite={setGsOverwrite}
              onUpdateSections={(nextSecs) =>
                setGsAnalysis((prev) => (prev ? { ...prev, sections: nextSecs } : prev))
              }
              onBrowseProject={async () => {
                const sel = await openDialog({ multiple: false, filters: DAW_FILTERS });
                if (typeof sel === "string") {
                  loadGainStageProject(sel);
                }
              }}
              onLoadProject={(p) => loadGainStageProject(p)}
              onReanalyze={() => {
                if (gsAnalysis) {
                  loadGainStageProject(gsAnalysis.path, {
                    sectionsOverride: gsAnalysis.sections,
                    tempoMapOverride: gsAnalysis.tempo_map,
                    modeOverrides: gsModeOverrides,
                  });
                }
              }}
              onResetSections={() => {
                if (gsAnalysis) {
                  loadGainStageProject(gsAnalysis.path, {
                    modeOverrides: gsModeOverrides,
                  });
                }
              }}
              onApplyGainStage={() => {
                if (!gsAnalysis) return;
                const run = () =>
                  void executeRunGainStage(gsAnalysis.path, {
                    sectionsOverride: gsAnalysis.sections,
                    modeOverrides: gsModeOverrides,
                    updateMarkers: gsUpdateMarkers,
                    overwrite: gsOverwrite,
                  });
                if (gsOverwrite) {
                  setOverwriteConfirm({
                    kind: "gainstage",
                    targetPath: gsAnalysis.path,
                    onConfirm: () => {
                      setOverwriteConfirm(null);
                      run();
                    },
                  });
                } else {
                  run();
                }
              }}
              onOpenOutputFolder={(p) => invoke("reveal_in_explorer", { path: p }).catch(() => {})}
              onOpenInDaw={(p) => invoke("open_path_default", { path: p }).catch(() => {})}
              onOpenAdvancedSettings={() => openSettingsAt("gainstage")}
              onCloseProject={handleCloseGainStage}
              onOpenSourceFolder={(p) => invoke("reveal_in_explorer", { path: p }).catch(() => {})}
            />
          )}

          {activeView === "templates" && (
            <DawTemplatesView
              lang={effectiveLang}
              templates={discoveredTemplates}
              scannedDirs={scannedTemplateDirs}
              loading={templatesLoading}
              defaultTemplates={settings.defaultTemplates || {}}
              customTemplateDirs={settings.customTemplateDirs || []}
              pinnedTemplates={settings.pinnedTemplates || []}
              includeFactory={Boolean(settings.includeFactoryTemplates)}
              customBuses={settings.busConfigs}
              onRefresh={() => void refreshTemplates()}
              onToggleIncludeFactory={(v) =>
                updateSettings({ includeFactoryTemplates: v }, { immediate: true })
              }
              onAddCustomDir={(dir) => {
                const norm = dir.trim().replace(/\//g, "\\").toLowerCase();
                if (!norm) return;
                updateSettings(
                  (prev) => {
                    if (prev.customTemplateDirs.some((d) => d.trim().replace(/\//g, "\\").toLowerCase() === norm)) {
                      return prev;
                    }
                    return { ...prev, customTemplateDirs: [...prev.customTemplateDirs, dir.trim()] };
                  },
                  { immediate: true }
                );
              }}
              onRemoveCustomDir={(dir) => {
                const norm = dir.trim().replace(/\//g, "\\").toLowerCase();
                updateSettings(
                  (prev) => ({
                    ...prev,
                    customTemplateDirs: prev.customTemplateDirs.filter(
                      (d) => d.trim().replace(/\//g, "\\").toLowerCase() !== norm
                    ),
                  }),
                  { immediate: true }
                );
              }}
              onAddPinnedFile={(path) => {
                const norm = path.trim().replace(/\//g, "\\").toLowerCase();
                if (!norm) return;
                updateSettings(
                  (prev) => {
                    if (prev.pinnedTemplates.some((p) => p.trim().replace(/\//g, "\\").toLowerCase() === norm)) {
                      return prev;
                    }
                    return { ...prev, pinnedTemplates: [...prev.pinnedTemplates, path.trim()] };
                  },
                  { immediate: true }
                );
              }}
              onRemovePinnedFile={(path) => {
                const norm = path.trim().replace(/\//g, "\\").toLowerCase();
                updateSettings(
                  (prev) => {
                    const nextDefaults = { ...(prev.defaultTemplates || {}) };
                    for (const [dawId, defPath] of Object.entries(nextDefaults)) {
                      if (defPath && defPath.trim().replace(/\//g, "\\").toLowerCase() === norm) {
                        nextDefaults[dawId] = null;
                      }
                    }
                    return {
                      ...prev,
                      pinnedTemplates: prev.pinnedTemplates.filter(
                        (p) => p.trim().replace(/\//g, "\\").toLowerCase() !== norm
                      ),
                      defaultTemplates: nextDefaults,
                    };
                  },
                  { immediate: true }
                );
              }}
              onSetDefaultForDaw={(dawId, path) =>
                updateSettings(
                  (prev) => ({
                    ...prev,
                    defaultTemplates: {
                      ...(prev.defaultTemplates || {}),
                      [dawId]: path,
                    },
                  }),
                  { immediate: true }
                )
              }
              onUseTemplate={(tpl) => {
                if (!tpl.writable) return;
                setMtTemplateOverrides((prev) => ({ ...prev, [tpl.daw_id]: tpl.path }));
                updateSettings(
                  (prev) =>
                    prev.mtTargetDaws.includes(tpl.daw_id)
                      ? prev
                      : { ...prev, mtTargetDaws: [...prev.mtTargetDaws, tpl.daw_id] },
                  { immediate: true }
                );
                navigateToView("multitrack");
              }}
            />
          )}

          {activeView === "recent" && (
            <div className="recent-view">
              <div className="ws-empty-header">
                <h1 className="ws-page-title">{isVi ? "PROJECT GẦN ĐÂY" : "RECENT PROJECTS"}</h1>
                <div className="ws-header-actions">
                  {settings.recent.length > 0 && (
                    <>
                      <input
                        type="search"
                        className="win-input compact"
                        style={{ width: 220 }}
                        placeholder={isVi ? "Tìm project..." : "Search recent..."}
                        value={recentFilter}
                        onChange={(e) => setRecentFilter(e.target.value)}
                      />
                      <select
                        className="win-select compact"
                        aria-label={isVi ? "Sắp xếp" : "Sort"}
                        value={recentSort}
                        onChange={(e) => setRecentSort(e.target.value as "recent" | "name" | "daw")}
                      >
                        <option value="recent">{isVi ? "Mở gần đây" : "Last Opened"}</option>
                        <option value="name">{isVi ? "Tên Project" : "Name"}</option>
                        <option value="daw">DAW</option>
                      </select>
                      <button
                        className="win-btn compact subtle"
                        onClick={() => updateSettings({ recent: [] })}
                        title={isVi ? "Chỉ xóa lịch sử trong Porgan, không xóa file trên ổ đĩa" : "Clear history list only (keeps files on disk)"}
                      >
                        {t("recent.clearAll")}
                      </button>
                    </>
                  )}
                </div>
              </div>
              {settings.recent.length === 0 ? (
                <div className="templates-empty-flat">
                  <FolderIcon size={22} />
                  <span>{t("recent.empty")}</span>
                  <div className="ws-header-actions">
                    <button className="win-btn accent compact" onClick={browseProjectFile}>
                      <FolderIcon size={13} /> {t("hero.chooseProject")}
                    </button>
                    <button className="win-btn compact" onClick={browseMultitrackFolder}>
                      <MusicNoteIcon size={13} /> {t("hero.chooseFolder")}
                    </button>
                  </div>
                </div>
              ) : (
                <div className="ws-table-wrap">
                  <table className="ws-table">
                    <thead>
                      <tr>
                        <th>{isVi ? "Project" : "Project"}</th>
                        <th>DAW</th>
                        <th className="num">BPM</th>
                        <th className="num">{isVi ? "Thời gian" : "Last Opened"}</th>
                        <th>{isVi ? "Đường dẫn" : "Path"}</th>
                        <th className="num" style={{ width: 110 }} />
                      </tr>
                    </thead>
                    <tbody>
                      {settings.recent
                        .filter((r) => {
                          const q = recentFilter.trim().toLowerCase();
                          if (!q) return true;
                          return (
                            r.title.toLowerCase().includes(q) ||
                            r.subtitle.toLowerCase().includes(q) ||
                            r.output_path.toLowerCase().includes(q)
                          );
                        })
                        .slice()
                        .sort((a, b) => {
                          if (recentSort === "name") return a.title.localeCompare(b.title);
                          if (recentSort === "daw") return a.subtitle.localeCompare(b.subtitle);
                          return 0;
                        })
                        .map((r) => {
                          const targetGs = r.output_path || r.path;
                          const canGs = /\.(npr|cpr|rpp|als|dawproject|tracktionedit|ardour)$/i.test(targetGs);
                          return (
                            <tr
                              key={r.output_path + r.timestamp}
                              className="ws-table-row-click"
                              onClick={() =>
                                r.kind === "existing"
                                  ? loadExistingProject(r.path, false)
                                  : loadMultitrack([r.path], false)
                              }
                            >
                              <td className="ws-td-strong">{r.title}</td>
                              <td className="ws-td-muted">{r.subtitle}</td>
                              <td className="num ws-td-muted">{r.bpm ? r.bpm : "—"}</td>
                              <td className="num ws-td-muted">{r.timestamp}</td>
                              <td className="mono-path ws-td-path" title={r.output_path}>
                                {r.output_path}
                              </td>
                              <td className="num" onClick={(e) => e.stopPropagation()}>
                                <div className="ws-row-actions">
                                  {canGs && (
                                    <button
                                      type="button"
                                      className="win-icon-btn"
                                      onClick={() => loadGainStageProject(targetGs)}
                                      title={isVi ? "Mở trong Gain-Staging" : "Open in Gain-Staging"}
                                    >
                                      <MeterIcon size={12} />
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className="win-icon-btn"
                                    onClick={() => invoke("reveal_in_explorer", { path: r.output_path })}
                                    title={isVi ? "Mở thư mục" : "Reveal in Explorer"}
                                  >
                                    <FolderIcon size={12} />
                                  </button>
                                  <button
                                    type="button"
                                    className="win-icon-btn"
                                    aria-label={`Remove ${r.title}`}
                                    title={isVi ? "Xóa khỏi danh sách gần đây" : "Remove from recent"}
                                    onClick={() =>
                                      updateSettings({
                                        recent: settings.recent.filter(
                                          (item) => !(item.output_path === r.output_path && item.timestamp === r.timestamp)
                                        ),
                                      })
                                    }
                                  >
                                    <ClearIcon size={11} />
                                  </button>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeView === "settings" && (
            <SettingsView
              settings={settings}
              defaultOutDir={defaultOutDir}
              engineVersion={engineVersion}
              appVersion="2.3.0"
              activeCategory={settingsCategory}
              onSelectCategory={setSettingsCategory}
              saveStatus={saveStatus}
              saveError={saveError}
              lastSavedAt={lastSavedAt}
              hasPrevSettings={hasPrevSettings}
              loadedTracks={
                inspectedProject?.tracks ?? inspectedMt?.tracks ?? null
              }
              busOverrides={busOverrides}
              projectBpm={inspectedProject?.bpm ?? null}
              detectedBpm={mtDetectedBpm}
              logs={logs}
              onUpdateSettings={updateSettings}
              onUpdateSilence={updateSilence}
              onUpdateGainStage={updateGainStage}
              onAddCustomBus={handleAddCustomBus}
              onUpdateBusConfig={handleUpdateBusConfig}
              onDeleteCustomBus={handleDeleteCustomBus}
              onRetrySave={retrySave}
              onResetCategory={resetCategory}
              onResetAll={resetAll}
              onImportSettings={importSettingsJson}
              onRestorePrevious={restorePreviousSettings}
              onTestSound={() => playFeedbackTone("ok")}
              onOpenReportModal={(kind) =>
                setReportModal({
                  open: true,
                  kind,
                  title: kind === "feature" ? "" : "Porgan Diagnostic Report",
                })
              }
              onOpenGainStageWorkspace={() => {
                setOrganizeMode("gainstage");
                navigateToView("existing");
              }}
              onOpenOnboarding={() => setOnboardingOpen(true)}
            />
          )}
        </main>
      </div>

      <LogDrawer
        open={logOpen}
        entries={logs}
        lang={effectiveLang}
        onReportToGitHub={(prefill) =>
          setReportModal({
            open: true,
            kind: prefill?.kind || "log",
            title: prefill?.title || "",
            description: prefill?.errorText ? `Error encountered:\n\`\`\`\n${prefill.errorText}\n\`\`\`` : "",
          })
        }
        onClear={() => setLogs([])}
        onClose={() => setLogOpen(false)}
      />

      {lastRunSummary &&
        !effectiveSystem.notifications.silentMode &&
        effectiveSystem.notifications.showTrayNotifications && (
        <div className="result-banner">
          <span className="cmd-dot" />
          <span className="result-banner-title">{lastRunSummary.title}</span>
          <div className="result-banner-files">
            {lastRunSummary.files.map((f) => (
              <button
                key={f.path}
                type="button"
                className="win-pill bpm-pill success"
                onClick={() => invoke("reveal_in_explorer", { path: f.path })}
                title={`${effectiveLang === "vi-VN" ? "Mở trong Explorer" : "Show in Explorer"}: ${f.path}`}
              >
                {f.daw}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="win-icon-btn"
            aria-label={effectiveLang === "vi-VN" ? "Đóng thông báo kết quả" : "Dismiss result banner"}
            onClick={() => setLastRunSummary(null)}
          >
            <ClearIcon size={11} />
          </button>
        </div>
      )}

      <footer className="win-commandbar">
        <div className="cmd-progress-track">
          <div className="cmd-progress-fill" style={{ width: `${progressPct}%` }} />
        </div>

        <div className="cmd-status-group">
          <span className={`cmd-dot ${statusKind}`} />
          <span className="cmd-status-text" title={statusText}>
            {statusText}
          </span>
        </div>

        <div className="cmd-actions">
          {statusKind === "error" && (
            <button
              type="button"
              className="win-btn compact warn-report-btn"
              onClick={() =>
                setReportModal({
                  open: true,
                  kind: "bug",
                  title: statusText.slice(0, 72),
                  description: `Error reported from status bar:\n\`\`\`\n${statusText}\n\`\`\``,
                })
              }
            >
              {t("cmd.reportIssue")}
            </button>
          )}
          <button className="win-btn compact subtle" onClick={() => setLogOpen(!logOpen)}>
            <TerminalIcon size={13} /> {t("cmd.logs", { count: logs.length })}
          </button>
        </div>
      </footer>

      <ExportPreviewModal
        open={exportPreviewOpen}
        lang={effectiveLang}
        mode={activeView === "multitrack" ? "multitrack" : "existing"}
        projectName={
          activeView === "multitrack"
            ? mtProjectName || inspectedMt?.default_project_name || "Multitrack"
            : inspectedProject?.project_name || ""
        }
        destinationSummary={
          activeView === "multitrack"
            ? `${settings.mtOutDir || defaultOutDir}${settings.mtCreateSubfolder ? "\\" + (mtProjectName || inspectedMt?.default_project_name || "NewProject") : ""}`
            : settings.overwriteExisting
            ? `${inspectedProject?.path || ""} (.bak backup)`
            : (inspectedProject?.path || "").replace(/(\.[^.]+)$/, "_Organized$1")
        }
        overwriteExisting={settings.overwriteExisting}
        targetDaws={settings.mtTargetDaws}
        templateLabels={settings.mtTargetDaws.map((dawId) => {
          const p = effectiveSelectedTemplates[dawId];
          const found = discoveredTemplates.find((t) => t.path === p);
          return {
            daw: dawId,
            templateName: found ? found.name : p ? p.split(/[/\\]/).pop() || p : "Blank",
          };
        })}
        copyAudio={settings.mtCopyAudio}
        copyBytes={selectedMtTracks.reduce((acc, t) => acc + (t.size_bytes || 0), 0)}
        busSummary={(() => {
          const srcTracks = activeView === "multitrack" ? selectedMtTracks : selectedExistingTracks;
          const counts = new Map<string, number>();
          for (const t of srcTracks) {
            const b =
              t.name in busOverrides
                ? busOverrides[t.name]
                : t.auto_bus === null || t.auto_bus === "VOCAL BUS"
                ? settings.groupVocals
                  ? "VOCAL BUS"
                  : null
                : t.bus;
            if (!b) continue;
            counts.set(b, (counts.get(b) || 0) + 1);
          }
          return Array.from(counts.entries()).map(([name, count]) => ({
            name,
            count,
            color: activeBusConfigs.find((c) => c.name === name)?.hex_color || "#60CDFF",
          }));
        })()}
        trackCount={
          activeView === "multitrack"
            ? selectedMtTracks.length
            : selectedExistingTracks.length
        }
        bpm={activeView === "multitrack" ? effectiveMtBpm : effectiveExistingBpm}
        keyLabel={audioKey ? `${audioKey.key} • ${audioKey.camelot}` : null}
        silenceCfg={settings.silence}
        colorChildren={settings.colorChildren}
        detectMarkers={settings.detectMarkers}
        sections={detectedSections}
        onConfirm={() => {
          setExportPreviewOpen(false);
          handlePrimaryRun();
        }}
        onClose={() => setExportPreviewOpen(false)}
      />

      <FirstRunModal
        open={onboardingOpen}
        settings={settings}
        defaultOutDir={defaultOutDir}
        onComplete={({ language, mtTargetDaws, mtOutDir }) => {
          updateSettings(
            (prev) => ({
              ...prev,
              mtTargetDaws,
              mtOutDir,
              onboardingCompleted: true,
              system: {
                ...prev.system,
                general: {
                  ...prev.system.general,
                  language,
                },
              },
            }),
            { immediate: true }
          );
          setOnboardingOpen(false);
        }}
        onSkip={() => {
          updateSettings({ onboardingCompleted: true }, { immediate: true });
          setOnboardingOpen(false);
        }}
      />

      <ConfigModal
        open={configOpen}
        lang={effectiveLang}
        mode={activeView === "multitrack" ? "multitrack" : "existing"}
        settings={settings}
        onUpdateSettings={updateSettings}
        onUpdateSilence={updateSilence}
        onOpenSettingsCategory={openSettingsAt}
        onClose={() => setConfigOpen(false)}
      />

      {overwriteConfirm && (
        <div className="cfg-modal-backdrop" onClick={() => setOverwriteConfirm(null)}>
          <div className="cfg-modal io-confirm-dialog" onClick={(e) => e.stopPropagation()}>
            <h3 className="cfg-title" style={{ marginBottom: 8 }}>
              {t("overwrite.confirmTitle")}
            </h3>
            <p className="io-sub-muted" style={{ marginBottom: 10, lineHeight: 1.5 }}>
              {t("overwrite.confirmBody")}
            </p>
            <div className="st-confirm-paths">
              <div><strong>Source:</strong> {overwriteConfirm.targetPath}</div>
              <div><strong>Backup:</strong> {overwriteConfirm.targetPath}.bak</div>
            </div>
            <div className="io-btn-row" style={{ justifyContent: "flex-end", marginTop: 14 }}>
              <button type="button" className="win-btn" onClick={() => setOverwriteConfirm(null)}>
                {t("common.cancel")}
              </button>
              <button
                type="button"
                className="win-btn win-btn-accent"
                onClick={overwriteConfirm.onConfirm}
              >
                {t("overwrite.confirmProceed")}
              </button>
            </div>
          </div>
        </div>
      )}

      {gsPrompt && (
        <GainStagePromptModal
          open={gsPrompt.open}
          lang={effectiveLang}
          projectName={gsPrompt.projectName}
          dawLabel={gsPrompt.dawLabel}
          bpm={gsPrompt.bpm}
          markerCount={gsPrompt.markerCount}
          outputPath={gsPrompt.outputPath}
          gainConfig={settings.gainstage}
          exportedFiles={gsPrompt.exportedFiles}
          summaryNote={gsPrompt.summaryNote}
          backupPath={gsPrompt.backupPath}
          supportsGainStage={gsPrompt.supportsGainStage}
          isBusy={isBusy}
          onOpenPreview={() => {
            const p = gsPrompt.outputPath;
            setGsPrompt(null);
            loadGainStageProject(p);
          }}
          onRunNow={async () => {
            const p = gsPrompt.outputPath;
            setGsPrompt(null);
            await executeRunGainStage(p, { updateMarkers: true, overwrite: false });
          }}
          onOpenFolder={(p) => invoke("reveal_in_explorer", { path: p }).catch(() => {})}
          onOpenInDaw={(p) => {
            const target = p || gsPrompt.outputPath;
            setGsPrompt(null);
            invoke("open_path_default", { path: target }).catch(() => {});
          }}
          onClose={() => setGsPrompt(null)}
        />
      )}

      <GitHubReportModal
        open={reportModal.open}
        lang={effectiveLang}
        initialKind={reportModal.kind}
        initialTitle={reportModal.title}
        initialDescription={reportModal.description}
        logs={logs}
        activeView={activeView}
        system={effectiveSystem}
        onClose={() => setReportModal((prev) => ({ ...prev, open: false }))}
      />

      {isDragging && (
        <div className="drop-overlay">
          <div className="drop-overlay-box">
            <LayersIcon size={28} />
            <h3>
              {effectiveLang === "vi-VN"
                ? "Thả để nạp Project hoặc Audio"
                : "Drop Project or Audio Files"}
            </h3>
          </div>
        </div>
      )}
    </div>
  );
};
