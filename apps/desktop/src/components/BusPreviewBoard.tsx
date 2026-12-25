import React, { useEffect, useMemo, useRef, useState } from "react";
import { BUS_COLOR_PALETTE, getVocalBusName, shortBusLabel } from "../busCatalog";
import { BusDef, CustomBusConfig, DawTemplateItem, LanguageCode, SongSection, TrackItem } from "../types";
import {
  ClearIcon,
  EditIcon,
  ExternalIcon,
  EyeIcon,
  FolderIcon,
  FolderOpenIcon,
  GripIcon,
  PlayIcon,
  PlusIcon,
  RefreshIcon,
  ResetIcon,
  SearchIcon,
  TrashIcon,
} from "./Icons";

interface BusPreviewBoardProps {
  mode: "existing" | "multitrack";
  lang?: LanguageCode;
  title: string;
  subtitle: string;
  dawBadge: string;
  bpm: number | null;
  analysisLoading?: boolean;
  bpmIsDefault?: boolean;
  bpmConfidence?: number | null;
  keyInfo?: {
    key: string;
    short: string;
    camelot: string;
    confidence: number;
    a4_hz: number | null;
    alt_key: string | null;
    alt_camelot: string | null;
  } | null;
  tracks: TrackItem[];
  buses: BusDef[];
  busConfigs: CustomBusConfig[];
  overrides: Record<string, string | null>;
  groupVocals: boolean;
  onChangeTrackBus: (trackName: string, newBus: string | null) => void;
  onAddCustomBus: (name: string, hexColor: string) => CustomBusConfig | null;
  onUpdateBusConfig: (
    id: string,
    patch: Partial<Pick<CustomBusConfig, "name" | "hex_color" | "enabled">>
  ) => boolean;
  onDeleteCustomBus: (id: string) => void;
  onResetOverrides: () => void;
  onReloadSource: () => void;
  onCloseSource?: () => void;
  onRefreshSource: () => void;
  onOpenSourceFolder: () => void;
  onRunPrimary?: () => void;
  onOpenPreview?: () => void;
  canRun?: boolean;
  runDisabledReason?: string;
  primaryRunLabel?: string;
  lastOutputPath?: string | null;
  onOpenOutputFolder?: () => void;
  onOpenOutputInDaw?: () => void;
  onAddWavs?: () => void;
  onReanalyzeAudio?: () => void;
  onToggleBpmOctave?: () => void;
  // Mode 1 export controls
  overwriteExisting?: boolean;
  onToggleOverwrite?: (v: boolean) => void;
  configSummary?: string;
  onOpenConfig?: () => void;
  excludedTrackKeys?: Set<string>;
  onToggleTrackIncluded?: (trackKey: string) => void;
  onSetTracksIncluded?: (trackKeys: string[], included: boolean) => void;
  onInvertSelection?: () => void;
  // Mode 2 output controls
  mtOutDir?: string;
  mtProjectName?: string;
  mtCreateSubfolder?: boolean;
  mtCopyAudio?: boolean;
  mtTargetDaws?: string[];
  targetDawLabels?: Record<string, [string, string]>;
  onChangeMtOutDir?: (v: string) => void;
  onBrowseMtOutDir?: () => void;
  onChangeMtProjectName?: (v: string) => void;
  onToggleMtSubfolder?: (v: boolean) => void;
  onToggleMtCopyAudio?: (v: boolean) => void;
  onToggleTargetDaw?: (key: string) => void;
  availableTemplates?: DawTemplateItem[];
  selectedTemplates?: Record<string, string | null>;
  onChangeTemplateForDaw?: (dawId: string, path: string | null) => void;
  onBrowseTemplateForDaw?: (dawId: string) => void;
  sections?: SongSection[];
  detectMarkers?: boolean;
  onToggleDetectMarkers?: (v: boolean) => void;
  onRenameSection?: (idx: number, label: string) => void;
  isBusy?: boolean;
}

interface DragState {
  trackName: string;
  trackKey: string;
  startX: number;
  startY: number;
  x: number;
  y: number;
  active: boolean;
  hoverBus: string | null;
}

const SHORT_DAW_LABEL: Record<string, string> = {
  nuendo: "Nuendo",
  cubase: "Cubase",
  flstudio: "FL Studio",
  dawproject: "Studio One",
  reaper: "REAPER",
  ableton: "Ableton",
  waveform: "Waveform",
  ardour: "Ardour",
};

const trackKeyOf = (t: TrackItem) => t.wav_path || t.id;

function formatDuration(sec?: number): string {
  if (sec === undefined || Number.isNaN(sec)) return "";
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function resolvePreviewDest(outDir: string, projName: string, createSubfolder: boolean): string {
  const cleanOut = (outDir || "").trim().replace(/[\\/]+$/, "");
  const cleanProj = (projName || "NewProject").trim().replace(/[<>:"/\\|?*]/g, "_") || "NewProject";
  if (!cleanOut) return cleanProj;
  if (!createSubfolder) return cleanOut;
  const parts = cleanOut.split(/[\\/]/);
  const last = (parts[parts.length - 1] || "").toLowerCase();
  if (last === cleanProj.toLowerCase()) return cleanOut;
  return `${cleanOut}\\${cleanProj}`;
}

export const BusPreviewBoard: React.FC<BusPreviewBoardProps> = ({
  mode,
  lang = "en-US",
  title,
  subtitle,
  dawBadge,
  bpm,
  analysisLoading,
  bpmIsDefault,
  bpmConfidence,
  keyInfo,
  tracks,
  buses,
  busConfigs,
  overrides,
  groupVocals,
  onChangeTrackBus,
  onAddCustomBus,
  onUpdateBusConfig,
  onDeleteCustomBus,
  onResetOverrides,
  onReloadSource,
  onCloseSource,
  onRefreshSource,
  onOpenSourceFolder,
  onRunPrimary,
  onOpenPreview,
  canRun = false,
  runDisabledReason = "",
  primaryRunLabel = "",
  lastOutputPath = null,
  onOpenOutputFolder,
  onOpenOutputInDaw,
  onAddWavs,
  onReanalyzeAudio,
  onToggleBpmOctave,
  overwriteExisting = false,
  onToggleOverwrite,
  configSummary,
  onOpenConfig,
  excludedTrackKeys,
  onToggleTrackIncluded,
  onSetTracksIncluded,
  onInvertSelection,
  mtOutDir = "",
  mtProjectName = "",
  mtCreateSubfolder = true,
  mtCopyAudio = false,
  mtTargetDaws = [],
  targetDawLabels = {},
  onChangeMtOutDir,
  onBrowseMtOutDir,
  onChangeMtProjectName,
  onToggleMtSubfolder,
  onToggleMtCopyAudio,
  onToggleTargetDaw,
  availableTemplates = [],
  selectedTemplates = {},
  onChangeTemplateForDaw,
  onBrowseTemplateForDaw,
  sections = [],
  detectMarkers = true,
  onToggleDetectMarkers,
  onRenameSection,
  isBusy = false,
}) => {
  const [search, setSearch] = useState("");
  const isVi = lang === "vi-VN";
  const [onlySelected, setOnlySelected] = useState(false);
  const [dragState, setDragState] = useState<DragState | null>(null);
  const [pickerState, setPickerState] = useState<{
    track: TrackItem;
    top: number;
    left: number;
  } | null>(null);
  const [showEmptyBuses, setShowEmptyBuses] = useState(false);
  const [pinnedBusIds, setPinnedBusIds] = useState<Set<string>>(new Set());
  const [addBusOpen, setAddBusOpen] = useState(false);
  const [newBusName, setNewBusName] = useState("");
  const [newBusColor, setNewBusColor] = useState(BUS_COLOR_PALETTE[8]);
  const [addBusError, setAddBusError] = useState("");
  const [editingBusId, setEditingBusId] = useState<string | null>(null);
  const [editingBusName, setEditingBusName] = useState("");
  const [colorPopover, setColorPopover] = useState<{
    id: string;
    hex: string;
    top: number;
    left: number;
  } | null>(null);

  const overrideCount = Object.keys(overrides).length;
  const isSelectable = mode === "multitrack" && excludedTrackKeys !== undefined;

  const busMap = useMemo(() => {
    const m: Record<string, { name: string; hex_color: string; id: string; isCustom?: boolean; enabled?: boolean }> = {};
    for (const b of buses) {
      m[b.name] = { id: b.id || b.name, name: b.name, hex_color: b.hex_color, isCustom: b.is_custom, enabled: b.enabled };
    }
    for (const cfg of busConfigs) {
      m[cfg.name] = cfg;
    }
    return m;
  }, [buses, busConfigs]);

  const vocalBusName = useMemo(() => getVocalBusName(busConfigs), [busConfigs]);

  const effectiveTracks = useMemo(
    () =>
      tracks.map((t) => {
        if (t.name in overrides) {
          return { ...t, bus: overrides[t.name] };
        }
        if (t.auto_bus === null || t.auto_bus === "VOCAL BUS" || t.auto_bus === vocalBusName) {
          return { ...t, bus: groupVocals ? vocalBusName : null };
        }
        return { ...t, bus: t.bus };
      }),
    [tracks, overrides, groupVocals, vocalBusName]
  );

  const selectedCount = useMemo(() => {
    if (!isSelectable) return tracks.length;
    return tracks.filter((t) => !excludedTrackKeys.has(trackKeyOf(t))).length;
  }, [isSelectable, tracks, excludedTrackKeys]);

  const selectedCopyBytes = useMemo(() => {
    return tracks.reduce((acc, t) => {
      if (isSelectable && excludedTrackKeys.has(trackKeyOf(t))) return acc;
      return acc + (t.size_bytes || 0);
    }, 0);
  }, [isSelectable, tracks, excludedTrackKeys]);

  const { poolTracks, filteredKeys } = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list: TrackItem[] = [];
    const keys: string[] = [];
    for (const t of effectiveTracks) {
      if (q && !t.name.toLowerCase().includes(q)) continue;
      const k = trackKeyOf(t);
      if (onlySelected && isSelectable && excludedTrackKeys.has(k)) continue;
      list.push(t);
      keys.push(k);
    }
    return { poolTracks: list, filteredKeys: keys };
  }, [effectiveTracks, search, onlySelected, isSelectable, excludedTrackKeys]);

  const { busCards, hiddenEmptyBuiltins, nonEmptyBusCount } = useMemo(() => {
    const buckets: Record<string, TrackItem[]> = {};
    for (const t of effectiveTracks) {
      if (isSelectable && excludedTrackKeys.has(trackKeyOf(t))) continue;
      const key = t.bus ?? "UNGROUPED";
      if (!buckets[key]) buckets[key] = [];
      buckets[key].push(t);
    }

    const cards: {
      id: string;
      key: string;
      label: string;
      color: string;
      isCustom: boolean;
      isPinned: boolean;
      items: TrackItem[];
    }[] = [];
    const hiddenBuiltins: CustomBusConfig[] = [];
    const seenKeys = new Set<string>();

    for (const cfg of busConfigs) {
      const items = buckets[cfg.name] || [];
      const isVocal = cfg.id === "VOCAL BUS";
      const isEnabled = cfg.enabled !== false && (!isVocal || groupVocals || items.length > 0);
      if (!isEnabled) continue;

      const isPinned = pinnedBusIds.has(cfg.id);
      const shouldShow =
        showEmptyBuses || items.length > 0 || Boolean(cfg.isCustom) || isPinned;

      if (shouldShow) {
        seenKeys.add(cfg.name);
        cards.push({
          id: cfg.id,
          key: cfg.name,
          label: cfg.name,
          color: cfg.hex_color || "#60CDFF",
          isCustom: Boolean(cfg.isCustom),
          isPinned,
          items,
        });
      } else {
        hiddenBuiltins.push(cfg);
      }
    }

    // Defensive: show any non-empty bucket not in busConfigs
    for (const [bName, items] of Object.entries(buckets)) {
      if (bName === "UNGROUPED" || seenKeys.has(bName) || items.length === 0) continue;
      cards.push({
        id: bName,
        key: bName,
        label: bName,
        color: busMap[bName]?.hex_color || "#60CDFF",
        isCustom: true,
        isPinned: false,
        items,
      });
    }

    const ungroupedItems = buckets["UNGROUPED"] || [];
    if (
      ungroupedItems.length > 0 ||
      showEmptyBuses ||
      !groupVocals ||
      Boolean(dragState?.active)
    ) {
      cards.push({
        id: "UNGROUPED",
        key: "UNGROUPED",
        label: "Ngoài Bus (Top-Level)",
        color: "#F59E0B",
        isCustom: false,
        isPinned: false,
        items: ungroupedItems,
      });
    }

    const nonEmptyCount = cards.filter((c) => c.items.length > 0).length;
    return { busCards: cards, hiddenEmptyBuiltins: hiddenBuiltins, nonEmptyBusCount: nonEmptyCount };
  }, [
    effectiveTracks,
    isSelectable,
    excludedTrackKeys,
    busConfigs,
    groupVocals,
    pinnedBusIds,
    showEmptyBuses,
    busMap,
    dragState?.active,
  ]);

  const destPreview = useMemo(
    () => resolvePreviewDest(mtOutDir, mtProjectName, mtCreateSubfolder),
    [mtOutDir, mtProjectName, mtCreateSubfolder]
  );

  const allKeys = useMemo(() => tracks.map(trackKeyOf), [tracks]);
  const hasSearch = search.trim().length > 0;

  // Pointer-event Drag & Drop engine (avoids WebView2 HTML5 drag conflict with Tauri dragDropEnabled)
  const dragCallbacksRef = useRef({
    isSelectable,
    excludedTrackKeys,
    onSetTracksIncluded,
    onChangeTrackBus,
  });
  dragCallbacksRef.current = {
    isSelectable,
    excludedTrackKeys,
    onSetTracksIncluded,
    onChangeTrackBus,
  };

  useEffect(() => {
    if (!dragState) return;

    const findDropBus = (cx: number, cy: number): string | null => {
      const els = document.elementsFromPoint(cx, cy);
      for (const el of els) {
        const busTarget = (el as HTMLElement).getAttribute?.("data-drop-bus");
        if (busTarget) return busTarget;
      }
      return null;
    };

    const onMove = (e: PointerEvent) => {
      const dx = e.clientX - dragState.startX;
      const dy = e.clientY - dragState.startY;
      const distSq = dx * dx + dy * dy;
      const nowActive = dragState.active || distSq >= 25;
      const hoverBus = nowActive ? findDropBus(e.clientX, e.clientY) : null;
      setDragState((prev) =>
        prev
          ? {
              ...prev,
              x: e.clientX,
              y: e.clientY,
              active: nowActive,
              hoverBus,
            }
          : null
      );
    };

    const onUp = (e: PointerEvent) => {
      const finalBus = dragState.active ? findDropBus(e.clientX, e.clientY) : null;
      if (dragState.active && finalBus) {
        const cb = dragCallbacksRef.current;
        if (cb.isSelectable && cb.excludedTrackKeys?.has(dragState.trackKey)) {
          cb.onSetTracksIncluded?.([dragState.trackKey], true);
        }
        cb.onChangeTrackBus(dragState.trackName, finalBus === "UNGROUPED" ? null : finalBus);
      }
      setDragState(null);
    };

    const onCancel = () => setDragState(null);

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
    };
  }, [dragState !== null, dragState?.active, dragState?.trackName, dragState?.trackKey, dragState?.startX, dragState?.startY]);

  useEffect(() => {
    if (!pickerState) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPickerState(null);
    };
    const onDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target?.closest(".bus-picker-menu") && !target?.closest(".audio-bus-tag")) {
        setPickerState(null);
      }
    };
    const onScroll = () => setPickerState(null);
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [pickerState]);

  useEffect(() => {
    if (!addBusOpen && !colorPopover) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setAddBusOpen(false);
        setColorPopover(null);
      }
    };
    const onDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        addBusOpen &&
        !target?.closest(".bus-add-popover") &&
        !target?.closest(".bus-add-trigger")
      ) {
        setAddBusOpen(false);
      }
      if (
        colorPopover &&
        !target?.closest(".bus-color-popover") &&
        !target?.closest(".bus-dot-btn")
      ) {
        setColorPopover(null);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown);
    };
  }, [addBusOpen, colorPopover]);

  const handleCreateBus = () => {
    const created = onAddCustomBus(newBusName, newBusColor);
    if (!created) {
      setAddBusError("Tên Bus trống hoặc đã tồn tại.");
      return;
    }
    setNewBusName("");
    setAddBusError("");
    setAddBusOpen(false);
  };

  const commitCardRename = (busId: string, oldLabel: string) => {
    const clean = editingBusName.trim();
    setEditingBusId(null);
    if (!clean || clean === oldLabel) return;
    onUpdateBusConfig(busId, { name: clean });
  };

  const beginDrag = (e: React.PointerEvent, trk: TrackItem) => {
    if (e.button !== 0 || isBusy) return;
    const target = e.target as HTMLElement;
    if (target.closest("[data-no-drag='true']")) return;
    e.preventDefault();
    setPickerState(null);
    setDragState({
      trackName: trk.name,
      trackKey: trackKeyOf(trk),
      startX: e.clientX,
      startY: e.clientY,
      x: e.clientX,
      y: e.clientY,
      active: false,
      hoverBus: null,
    });
  };

  const handleRemoveFromGroup = (trk: TrackItem) => {
    if (isBusy) return;
    if (isSelectable) {
      onToggleTrackIncluded?.(trackKeyOf(trk));
      return;
    }
    if (trk.bus !== null) {
      onChangeTrackBus(trk.name, null);
    } else if (trk.auto_bus !== null) {
      onChangeTrackBus(trk.name, trk.auto_bus);
    }
  };

  const openBusPicker = (e: React.MouseEvent<HTMLButtonElement>, trk: TrackItem) => {
    e.stopPropagation();
    if (isBusy) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const menuH = 268;
    const top = Math.min(rect.bottom + 4, window.innerHeight - menuH);
    const left = Math.min(rect.left, window.innerWidth - 190);
    setPickerState((prev) =>
      prev && prev.track.id === trk.id ? null : { track: trk, top: Math.max(40, top), left }
    );
  };

  return (
    <div className={`preview-board ${dragState?.active ? "is-dragging-track" : ""}`}>
      {/* STAGE 1 (TOP): Import & Audio Analysis Bar */}
      <div className="stage-import-bar">
        <div className="preview-header-main">
          <div className="preview-title-block">
            <div className="preview-title-row">
              <h2 className="preview-title" title={subtitle}>
                {title}
              </h2>
              <span className="ws-meta-sep">•</span>
              {mode === "existing" ? (
                <>
                  <span className="ws-meta-item">{dawBadge}</span>
                  <span className="ws-meta-sep">•</span>
                  <span className="ws-meta-item num">
                    {isVi
                      ? `${tracks.length} track`
                      : `${tracks.length} ${tracks.length === 1 ? "track" : "tracks"}`}
                  </span>
                </>
              ) : (
                <span className={`ws-meta-item num ${selectedCount === 0 ? "warn-text" : ""}`}>
                  {selectedCount}/{tracks.length} {isVi ? "file" : "files"}
                </span>
              )}

              {analysisLoading ? (
                <>
                  <span className="ws-meta-sep">•</span>
                  <span className="ws-meta-item">
                    {isVi ? "Đang đo BPM & Key..." : "Detecting BPM & Key..."}
                  </span>
                </>
              ) : (
                <>
                  {bpm !== null && (
                    <>
                      <span className="ws-meta-sep">•</span>
                      <button
                        type="button"
                        className={`ws-meta-btn num ${bpmIsDefault ? "warn-text" : ""}`}
                        disabled={isBusy || !onReanalyzeAudio || (mode === "multitrack" && selectedCount === 0)}
                        onClick={onReanalyzeAudio}
                        aria-label={isVi ? "Đo lại BPM và Key" : "Re-analyze BPM & Key"}
                        title={
                          onReanalyzeAudio
                            ? isVi
                              ? `Bấm để đo lại BPM & Key${bpmConfidence ? ` (Tin cậy ${Math.round(bpmConfidence * 100)}%)` : ""}`
                              : `Click to re-analyze BPM & Key${bpmConfidence ? ` (${Math.round(bpmConfidence * 100)}% confidence)` : ""}`
                            : undefined
                        }
                      >
                        {bpm.toFixed(1)} BPM{bpmIsDefault ? (isVi ? " (Default)" : " (Default)") : ""}
                        {onReanalyzeAudio && <RefreshIcon size={10} />}
                      </button>
                    </>
                  )}
                  {bpm !== null && onToggleBpmOctave && (
                    <button
                      type="button"
                      className="ws-meta-btn num"
                      disabled={isBusy}
                      onClick={onToggleBpmOctave}
                      aria-label={`Đổi nhanh sang ${bpm < 100 ? (bpm * 2).toFixed(1) : (bpm / 2).toFixed(1)} BPM`}
                      title={`Đổi nhanh sang ${bpm < 100 ? (bpm * 2).toFixed(1) : (bpm / 2).toFixed(1)} BPM`}
                    >
                      {bpm < 100 ? "×2" : "÷2"}
                    </button>
                  )}
                  {keyInfo?.key && (
                    <>
                      <span className="ws-meta-sep">•</span>
                      <span
                        className="ws-meta-item"
                        title={`Key: ${keyInfo.key} (${keyInfo.camelot}) • ${Math.round(
                          keyInfo.confidence * 100
                        )}%${keyInfo.a4_hz ? ` • A4=${keyInfo.a4_hz.toFixed(1)}Hz` : ""}${
                          keyInfo.alt_key ? ` • Alt: ${keyInfo.alt_key} (${keyInfo.alt_camelot})` : ""
                        }`}
                      >
                        {keyInfo.key} ({keyInfo.camelot})
                      </span>
                    </>
                  )}
                </>
              )}
            </div>
          </div>

          <div className="preview-header-actions">
            <button
              type="button"
              className="win-icon-btn"
              disabled={isBusy}
              onClick={onRefreshSource}
              aria-label="Quét lại nguồn từ ổ đĩa"
              title="Quét lại thư mục/project từ ổ đĩa"
            >
              <RefreshIcon size={13} />
            </button>
            <button
              type="button"
              className="win-icon-btn"
              onClick={onOpenSourceFolder}
              aria-label="Mở thư mục nguồn trong Explorer"
              title={`Mở thư mục nguồn trong Explorer (${subtitle})`}
            >
              <FolderOpenIcon size={13} />
            </button>
            {mode === "multitrack" && onAddWavs && (
              <button
                type="button"
                className="win-btn compact"
                disabled={isBusy}
                onClick={onAddWavs}
                title={isVi ? "Thêm file audio vào danh sách hiện tại" : "Add audio files"}
              >
                <PlusIcon size={12} /> {isVi ? "Thêm file" : "Add Files"}
              </button>
            )}
            <button type="button" className="win-btn compact" disabled={isBusy} onClick={onReloadSource}>
              {isVi ? "Đổi nguồn" : "Change Source"}
            </button>
            {onCloseSource && (
              <button
                type="button"
                className="win-icon-btn"
                disabled={isBusy}
                onClick={onCloseSource}
                aria-label={isVi ? "Đóng project hiện tại" : "Close current project"}
                title={isVi ? "Đóng project hiện tại" : "Close current project"}
              >
                <ClearIcon size={12} />
              </button>
            )}
          </div>
        </div>

        {(sections.length > 0 || detectMarkers) && (
          <div className="structure-strip">
            <label
              className="structure-strip-toggle"
              title={isVi ? "Tạo Marker Track cấu trúc bài nhạc khi xuất" : "Write Song Structure Marker Track on export"}
            >
              <input
                type="checkbox"
                checked={detectMarkers}
                onChange={(e) => onToggleDetectMarkers?.(e.target.checked)}
              />
              <span>{isVi ? `Marker cấu trúc (${sections.length})` : `Structure Markers (${sections.length})`}</span>
            </label>
            {detectMarkers && sections.length > 0 && (
              <div className="structure-strip-pills">
                {sections.map((sec, idx) => {
                  const lConf = sec.label_confidence ?? 1.0;
                  const bConf = sec.boundary_confidence ?? 1.0;
                  const tierCls = lConf >= 0.7 ? "conf-high" : lConf >= 0.45 ? "conf-med" : "conf-low";
                  const isEd = sec.source === "user_edited";
                  return (
                    <span
                      key={`${sec.start_bar}_${idx}`}
                      className={`structure-pill ${tierCls}${isEd ? " edited" : ""}`}
                      style={{
                        borderColor: `${sec.color_hex}88`,
                        backgroundColor: `${sec.color_hex}22`,
                      }}
                      title={`${sec.label} • Bar ${sec.start_bar}..${sec.end_bar} (${sec.start_sec.toFixed(1)}s–${sec.end_sec.toFixed(1)}s) • B:${Math.round(bConf * 100)}% L:${Math.round(lConf * 100)}% • ${isEd ? "User edited" : "Detected"}`}
                      onClick={() => {
                        if (!onRenameSection) return;
                        const order = [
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
                        ];
                        const nextLbl = order[(order.indexOf(sec.label) + 1) % order.length];
                        onRenameSection(idx, nextLbl);
                      }}
                    >
                      <span className="structure-pill-dot" style={{ backgroundColor: sec.color_hex }} />
                      <span>
                        {sec.label}
                        {lConf < 0.7 && !isEd ? " ?" : ""}
                      </span>
                      <span className="structure-pill-bar">B{sec.start_bar}</span>
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>

      {/* STAGE 2 (MIDDLE): Interactive Audio List + Bus Groups Matrix */}
      <div className="board-split">
        {/* Left Pane: Master Audio / Track List */}
        <section className="audio-pool-card">
          <div className="audio-pool-header">
            <span className="audio-pool-title">
              {mode === "multitrack"
                ? isVi ? "Danh sách Audio" : "Audio List"
                : isVi ? "Danh sách Track" : "Track List"}
            </span>
            <span className="win-pill">
              {isSelectable ? `${selectedCount}/${tracks.length}` : tracks.length}
            </span>
          </div>

          <div className="bus-search-wrap audio-pool-search">
            <SearchIcon size={13} className="bus-search-icon" />
            <input
              className="win-input bus-search-input"
              placeholder={isVi ? "Lọc tên audio..." : "Filter audio..."}
              aria-label={isVi ? "Lọc tên track hoặc audio" : "Filter tracks or audio"}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {hasSearch && (
              <button
                type="button"
                className="bus-search-clear"
                aria-label={isVi ? "Xóa từ khóa lọc" : "Clear filter"}
                title={isVi ? "Xóa từ khóa lọc" : "Clear filter"}
                onClick={() => setSearch("")}
              >
                <ClearIcon size={11} />
              </button>
            )}
          </div>

          {isSelectable && (
            <div className="audio-pool-actions">
              <button
                type="button"
                className="win-link-btn"
                disabled={isBusy}
                onClick={() => onSetTracksIncluded?.(allKeys, true)}
              >
                {isVi ? "Tất cả" : "All"}
              </button>
              <button
                type="button"
                className="win-link-btn"
                disabled={isBusy}
                onClick={() => onSetTracksIncluded?.(allKeys, false)}
              >
                {isVi ? "Bỏ chọn" : "None"}
              </button>
              <button
                type="button"
                className="win-link-btn"
                disabled={isBusy}
                onClick={onInvertSelection}
              >
                {isVi ? "Đảo" : "Invert"}
              </button>
              <button
                type="button"
                className={`win-link-btn ${onlySelected ? "active-link" : ""}`}
                onClick={() => setOnlySelected(!onlySelected)}
              >
                {onlySelected ? (isVi ? "• Đã chọn" : "• Selected") : (isVi ? "Đã chọn" : "Selected")}
              </button>
              {hasSearch && filteredKeys.length > 0 && (
                <>
                  <button
                    type="button"
                    className="win-link-btn"
                    disabled={isBusy}
                    onClick={() => onSetTracksIncluded?.(filteredKeys, false)}
                  >
                    {isVi ? `Bỏ ${filteredKeys.length} mục lọc` : `Uncheck ${filteredKeys.length}`}
                  </button>
                  <button
                    type="button"
                    className="win-link-btn"
                    disabled={isBusy}
                    onClick={() => {
                      const keepSet = new Set(filteredKeys);
                      const rest = allKeys.filter((k) => !keepSet.has(k));
                      onSetTracksIncluded?.(filteredKeys, true);
                      onSetTracksIncluded?.(rest, false);
                    }}
                  >
                    {isVi ? `Chỉ giữ ${filteredKeys.length} mục lọc` : `Keep only ${filteredKeys.length}`}
                  </button>
                </>
              )}
            </div>
          )}

          <div className="audio-pool-list">
            {poolTracks.length === 0 ? (
              <div className="audio-pool-empty">
                {isVi ? "Không có audio nào khớp bộ lọc." : "No matching audio tracks."}
              </div>
            ) : (
              poolTracks.map((trk) => {
                const tKey = trackKeyOf(trk);
                const isIncluded = !isSelectable || !excludedTrackKeys.has(tKey);
                const busKey = trk.bus ?? "UNGROUPED";
                const busColor =
                  busKey === "UNGROUPED" ? "#F59E0B" : busMap[busKey]?.hex_color || "#60CDFF";
                const metaTip = [
                  trk.filename || trk.name,
                  formatDuration(trk.duration_sec),
                  trk.sr ? `${(trk.sr / 1000).toFixed(1)} kHz` : "",
                  "Kéo sang thẻ Bus hoặc bấm badge Bus để đổi nhóm",
                ]
                  .filter(Boolean)
                  .join(" • ");

                return (
                  <div
                    key={trk.id}
                    className={`audio-pool-row ${!isIncluded ? "excluded" : ""}`}
                    onPointerDown={(e) => beginDrag(e, trk)}
                    title={metaTip}
                  >
                    {isSelectable && (
                      <input
                        type="checkbox"
                        data-no-drag="true"
                        className="bus-track-check"
                        disabled={isBusy}
                        aria-label={`Chọn ${trk.name}`}
                        checked={isIncluded}
                        onChange={() => onToggleTrackIncluded?.(tKey)}
                      />
                    )}
                    <span className="bus-track-grip">
                      <GripIcon size={11} />
                    </span>
                    <span className="audio-pool-name">{trk.name}</span>
                    {isIncluded ? (
                      <button
                        type="button"
                        data-no-drag="true"
                        className="audio-bus-tag"
                        disabled={isBusy}
                        aria-haspopup="menu"
                        aria-label={`Đổi Bus cho ${trk.name} (hiện tại ${busKey === "UNGROUPED" ? "Ngoài Bus" : busKey})`}
                        title="Click to reassign Bus"
                        onClick={(e) => openBusPicker(e, trk)}
                      >
                        <span className="audio-bus-dot" style={{ backgroundColor: busColor }} />
                        <span>{shortBusLabel(busKey)}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        data-no-drag="true"
                        className="audio-bus-tag skipped"
                        disabled={isBusy}
                        title={isVi ? "Track đang bị bỏ qua — bấm để chọn Bus và đưa lại vào dự án" : "Skipped — click to assign a Bus"}
                        onClick={(e) => openBusPicker(e, trk)}
                      >
                        {isVi ? "Bỏ qua" : "Skip"}
                      </button>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </section>

        {/* Right Pane: Drag-and-Drop Bus Groups Matrix */}
        <section className="bus-groups-pane">
          <div className="bus-toolbar">
            <span className="bus-hint">
              {isVi
                ? `Đang hiển thị ${nonEmptyBusCount} Bus có track${
                    hiddenEmptyBuiltins.length > 0 && !showEmptyBuses
                      ? ` • ${hiddenEmptyBuiltins.length} Bus trống đã ẩn`
                      : ""
                  }`
                : `Showing ${nonEmptyBusCount} active Buses${
                    hiddenEmptyBuiltins.length > 0 && !showEmptyBuses
                      ? ` • ${hiddenEmptyBuiltins.length} empty hidden`
                      : ""
                  }`}
            </span>
            <div className="bus-toolbar-right">
              {overrideCount > 0 && (
                <button
                  type="button"
                  className="win-btn subtle compact"
                  disabled={isBusy}
                  onClick={onResetOverrides}
                >
                  <ResetIcon size={12} /> {isVi ? `Đặt lại ${overrideCount} track` : `Reset ${overrideCount}`}
                </button>
              )}
              {(hiddenEmptyBuiltins.length > 0 || showEmptyBuses) && (
                <button
                  type="button"
                  className={`win-btn subtle compact ${showEmptyBuses ? "active-filter" : ""}`}
                  disabled={isBusy}
                  onClick={() => setShowEmptyBuses((v) => !v)}
                  title={isVi ? "Bật/tắt hiển thị các Bus mặc định đang chưa có track" : "Show or hide empty built-in Buses"}
                >
                  {showEmptyBuses
                    ? isVi ? "Ẩn Bus trống" : "Hide empty"
                    : isVi ? `Hiện tất cả (+${hiddenEmptyBuiltins.length})` : `Show all (+${hiddenEmptyBuiltins.length})`}
                </button>
              )}
              <div className="bus-add-anchor">
                <button
                  type="button"
                  className="win-btn compact accent-outline bus-add-trigger"
                  disabled={isBusy}
                  onClick={() => {
                    setAddBusError("");
                    setAddBusOpen((v) => !v);
                  }}
                >
                  <PlusIcon size={12} /> {isVi ? "Thêm Bus" : "Add Bus"}
                </button>

                {addBusOpen && (
                  <div className="bus-add-popover" role="dialog" aria-label={isVi ? "Thêm Bus mới" : "Add Custom Bus"}>
                    <div className="bus-popover-title">{isVi ? "Tạo Bus tùy chỉnh" : "Create Custom Bus"}</div>
                    <input
                      type="text"
                      autoFocus
                      className="win-input compact"
                      placeholder={isVi ? "Tên Bus (VD: HORN, SUB, FX 2...)" : "Bus name (e.g. HORN, SUB...)"}
                      value={newBusName}
                      onChange={(e) => {
                        setNewBusName(e.target.value);
                        if (addBusError) setAddBusError("");
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") handleCreateBus();
                      }}
                    />
                    <div className="bus-swatch-grid">
                      {BUS_COLOR_PALETTE.map((hex) => (
                        <button
                          key={hex}
                          type="button"
                          className={`bus-swatch-dot ${newBusColor === hex ? "selected" : ""}`}
                          style={{ backgroundColor: hex }}
                          aria-label={`Chọn màu ${hex}`}
                          onClick={() => setNewBusColor(hex)}
                        />
                      ))}
                      <label className="bus-swatch-custom" title="Chọn màu tùy ý">
                        <input
                          type="color"
                          value={newBusColor}
                          onChange={(e) => setNewBusColor(e.target.value.toUpperCase())}
                        />
                        <span style={{ backgroundColor: newBusColor }} />
                      </label>
                    </div>
                    {addBusError && <div className="cfg-inline-warn">{addBusError}</div>}
                    <div className="bus-popover-actions">
                      <button
                        type="button"
                        className="win-btn compact accent"
                        onClick={handleCreateBus}
                      >
                        <PlusIcon size={11} /> {isVi ? "Tạo Bus" : "Create Bus"}
                      </button>
                    </div>

                    {hiddenEmptyBuiltins.length > 0 && (
                      <div className="bus-hidden-builtins">
                        <div className="bus-popover-sub">
                          {isVi ? "Hoặc hiện Bus mặc định đang ẩn:" : "Or reveal a hidden built-in Bus:"}
                        </div>
                        <div className="bus-hidden-chips">
                          {hiddenEmptyBuiltins.map((hb) => (
                            <button
                              key={hb.id}
                              type="button"
                              className="win-chip"
                              onClick={() => {
                                setPinnedBusIds((prev) => new Set(prev).add(hb.id));
                                setAddBusOpen(false);
                              }}
                            >
                              <span
                                className="win-chip-dot"
                                style={{ backgroundColor: hb.hex_color }}
                              />
                              {shortBusLabel(hb.name)}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="bus-grid-scroll">
            <div
              className="bus-grid"
              style={{
                gridTemplateColumns:
                  busCards.length <= 2
                    ? "repeat(2, minmax(0, 1fr))"
                    : busCards.length === 3
                    ? "repeat(3, minmax(0, 1fr))"
                    : undefined,
              }}
            >
              {busCards.map((group) => {
                const isDropHover = dragState?.active && dragState.hoverBus === group.key;
                const isEditable = group.key !== "UNGROUPED";
                const isEditingTitle = editingBusId === group.id;

                return (
                  <div
                    key={group.id}
                    data-drop-bus={group.key}
                    className={`win-card bus-card ${isDropHover ? "drop-target" : ""}`}
                    style={
                      isDropHover
                        ? {
                            borderColor: group.color,
                            boxShadow: `0 0 0 1px ${group.color}88, inset 0 0 24px ${group.color}18`,
                          }
                        : undefined
                    }
                  >
                    <div className="bus-card-stripe" style={{ backgroundColor: group.color }} />
                    <div className="bus-card-body">
                      <div className="bus-card-header">
                        <div className="bus-card-title-wrap">
                          {isEditable ? (
                            <button
                              type="button"
                              className="bus-dot-btn"
                              disabled={isBusy}
                              style={{ backgroundColor: group.color }}
                              title={`Đổi màu ${group.label}`}
                              aria-label={`Đổi màu ${group.label}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                const rect = e.currentTarget.getBoundingClientRect();
                                setColorPopover((prev) =>
                                  prev?.id === group.id
                                    ? null
                                    : {
                                        id: group.id,
                                        hex: group.color,
                                        top: Math.min(rect.bottom + 6, window.innerHeight - 160),
                                        left: Math.min(rect.left, window.innerWidth - 230),
                                      }
                                );
                              }}
                            />
                          ) : (
                            <span className="bus-dot" style={{ backgroundColor: group.color }} />
                          )}

                          {isEditingTitle ? (
                            <input
                              type="text"
                              autoFocus
                              className="bus-title-input"
                              value={editingBusName}
                              onChange={(e) => setEditingBusName(e.target.value)}
                              onBlur={() => commitCardRename(group.id, group.label)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  commitCardRename(group.id, group.label);
                                } else if (e.key === "Escape") {
                                  setEditingBusId(null);
                                }
                              }}
                            />
                          ) : (
                            <span
                              className={`bus-card-title ${isEditable ? "editable" : ""}`}
                              title={isEditable ? (isVi ? "Nhấp đúp để đổi tên Bus" : "Double-click to rename Bus") : group.label}
                              onDoubleClick={() => {
                                if (!isEditable || isBusy) return;
                                setEditingBusId(group.id);
                                setEditingBusName(group.label);
                              }}
                            >
                              {group.label}
                            </span>
                          )}
                        </div>

                        <div className="bus-card-header-right">
                          {isEditable && !isEditingTitle && (
                            <button
                              type="button"
                              className="bus-card-mini-btn"
                              disabled={isBusy}
                              title={`Đổi tên ${group.label}`}
                              aria-label={`Đổi tên ${group.label}`}
                              onClick={() => {
                                setEditingBusId(group.id);
                                setEditingBusName(group.label);
                              }}
                            >
                              <EditIcon size={11} />
                            </button>
                          )}
                          {(group.isCustom || (group.isPinned && group.items.length === 0)) && (
                            <button
                              type="button"
                              className="bus-card-mini-btn danger"
                              disabled={isBusy}
                              title={
                                group.isCustom
                                  ? `Xóa Bus "${group.label}"`
                                  : `Ẩn Bus trống "${group.label}"`
                              }
                              aria-label={`Xóa hoặc ẩn ${group.label}`}
                              onClick={() => {
                                if (group.isCustom) {
                                  onDeleteCustomBus(group.id);
                                } else {
                                  setPinnedBusIds((prev) => {
                                    const next = new Set(prev);
                                    next.delete(group.id);
                                    return next;
                                  });
                                }
                              }}
                            >
                              {group.isCustom ? <TrashIcon size={11} /> : <ClearIcon size={10} />}
                            </button>
                          )}
                          <span className="win-pill">{group.items.length}</span>
                        </div>
                      </div>

                      {group.items.length === 0 ? (
                        <div className="bus-empty-drop">
                          {isDropHover
                            ? isVi ? `Thả vào ${group.label}` : `Drop into ${group.label}`
                            : isVi ? "Kéo thả track vào đây" : "Drag tracks here"}
                        </div>
                      ) : (
                        <div className="bus-track-list">
                          {group.items.map((trk) => {
                            const isEdited = trk.name in overrides;
                            const isBeingDragged =
                              dragState?.active && dragState.trackKey === trackKeyOf(trk);
                            const removeLabel = isSelectable
                              ? `Bỏ "${trk.name}" khỏi dự án xuất (vẫn giữ trong Danh sách Audio)`
                              : trk.bus !== null
                              ? `Đưa "${trk.name}" ra Ngoài Bus`
                              : `Khôi phục nhóm mặc định cho "${trk.name}"`;
                            return (
                              <div
                                key={trk.id}
                                className={`bus-track-row ${isEdited ? "edited" : ""} ${
                                  isBeingDragged ? "dragging-source" : ""
                                }`}
                                onPointerDown={(e) => beginDrag(e, trk)}
                                title={`${trk.name} — Kéo thả sang thẻ Bus khác`}
                              >
                                <span className="bus-track-grip">
                                  <GripIcon size={11} />
                                </span>
                                <span className="bus-track-name" title={trk.name}>
                                  {trk.name}
                                </span>
                                {isEdited && <span className="bus-edited-tag">{isVi ? "Đã chỉnh" : "Edited"}</span>}
                                <button
                                  type="button"
                                  data-no-drag="true"
                                  disabled={isBusy}
                                  className="bus-track-remove"
                                  aria-label={removeLabel}
                                  title={removeLabel}
                                  onClick={() => handleRemoveFromGroup(trk)}
                                >
                                  <ClearIcon size={10} />
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      </div>

      {/* STAGE 3 (BOTTOM): Export / Create Project Command Bar */}
      <div className="stage-export-deck">
        {mode === "multitrack" ? (
          <>
            <div className="mt-compact-row">
              <span className="stage-export-label">{isVi ? "Xuất dự án" : "Export"}</span>
              <input
                className="win-input compact mt-name-input"
                aria-label={isVi ? "Tên Project mới" : "Project Name"}
                disabled={isBusy}
                value={mtProjectName}
                onChange={(e) => onChangeMtProjectName?.(e.target.value)}
                placeholder={isVi ? "Tên Project..." : "Project name..."}
                title={isVi ? "Tên Project mới" : "Project name"}
              />
              <div className="win-input-group mt-outdir-group">
                <input
                  className="win-input compact"
                  aria-label={isVi ? "Thư mục lưu Project mới" : "Output Folder"}
                  disabled={isBusy}
                  value={mtOutDir}
                  onChange={(e) => onChangeMtOutDir?.(e.target.value)}
                  placeholder={isVi ? "Thư mục lưu Project mới..." : "Output folder..."}
                  title={`${isVi ? "Đích xuất" : "Destination"}: ${destPreview}${mtCopyAudio ? "\\Audio" : ""}`}
                />
                <button
                  type="button"
                  className="win-btn compact"
                  disabled={isBusy}
                  onClick={onBrowseMtOutDir}
                  title={isVi ? "Chọn thư mục lưu Project mới" : "Browse output folder"}
                >
                  <FolderIcon size={13} /> {isVi ? "Chọn..." : "Browse..."}
                </button>
              </div>
              <label
                className="win-inline-check"
                title={`${isVi ? "Tạo thư mục con theo tên Project" : "Create project subfolder"} → ${destPreview}`}
              >
                <input
                  type="checkbox"
                  disabled={isBusy}
                  checked={mtCreateSubfolder}
                  onChange={(e) => onToggleMtSubfolder?.(e.target.checked)}
                />
                <span>{isVi ? "Thư mục con" : "Subfolder"}</span>
              </label>
              <label
                className="win-inline-check"
                title="Tạo bản sao WAV trong thư mục Audio/ mới và liên kết project tới bản sao (WAV gốc giữ nguyên)"
              >
                <input
                  type="checkbox"
                  disabled={isBusy}
                  checked={mtCopyAudio}
                  onChange={(e) => onToggleMtCopyAudio?.(e.target.checked)}
                />
                <span>
                  Copy WAV
                  {mtCopyAudio && selectedCopyBytes > 0
                    ? ` (~${(selectedCopyBytes / (1024 * 1024)).toFixed(1)} MB)`
                    : ""}
                </span>
              </label>
            </div>

            <div className="mt-daw-strip">
              <span className={`mt-daw-label ${mtTargetDaws.length === 0 ? "warn-text" : ""}`}>
                DAW ({mtTargetDaws.length}):
              </span>
              <div className="mt-daw-chips">
                {Object.entries(targetDawLabels).map(([key, [lbl]]) => {
                  const selected = mtTargetDaws.includes(key);
                  return (
                    <button
                      key={key}
                      type="button"
                      disabled={isBusy}
                      className={`win-chip ${selected ? "selected" : ""}`}
                      onClick={() => onToggleTargetDaw?.(key)}
                      title={lbl}
                    >
                      <span className="win-chip-dot" />
                      {SHORT_DAW_LABEL[key] || lbl}
                    </button>
                  );
                })}
              </div>
              {configSummary && onOpenConfig && (
                <button
                  type="button"
                  className="win-pill bpm-pill"
                  style={{ marginLeft: "auto" }}
                  onClick={onOpenConfig}
                  title={isVi ? "Mở Cấu hình nhanh (Ctrl+,)" : "Open Quick Settings (Ctrl+,)"}
                >
                  {configSummary}
                </button>
              )}
            </div>

            {mtTargetDaws.length > 0 && onChangeTemplateForDaw && (
              <div className="mt-template-strip">
                <span className="mt-daw-label">
                  {isVi ? "Template DAW:" : "Templates:"}
                </span>
                <div className="mt-template-selects">
                  {mtTargetDaws.map((dawId) => {
                    const matching = availableTemplates.filter((t) => t.daw_id === dawId);
                    const curPath = selectedTemplates[dawId] ?? "";
                    const hasCustomSelected = Boolean(curPath) && !matching.some((t) => t.path === curPath);
                    return (
                      <div key={dawId} className="mt-template-item">
                        <span className="mt-template-daw-tag">{SHORT_DAW_LABEL[dawId] || dawId}</span>
                        <select
                          className="win-select compact"
                          disabled={isBusy}
                          value={curPath}
                          onChange={(e) => {
                            const val = e.target.value;
                            if (val === "__browse__") {
                              onBrowseTemplateForDaw?.(dawId);
                            } else {
                              onChangeTemplateForDaw(dawId, val || null);
                            }
                          }}
                          title={curPath || (isVi ? "Project trống (Mặc định Porgan)" : "Blank (Built-in)")}
                        >
                          <option value="">{isVi ? "Blank (Mặc định)" : "Blank (Built-in)"}</option>
                          {matching.map((tpl) => (
                            <option key={tpl.id} value={tpl.path}>
                              {tpl.name} ({tpl.source === "user" ? "User" : tpl.source})
                            </option>
                          ))}
                          {hasCustomSelected && (
                            <option value={curPath}>
                              {curPath.split(/[/\\]/).pop() || curPath}
                            </option>
                          )}
                          {onBrowseTemplateForDaw && (
                            <option value="__browse__">{isVi ? "Chọn file..." : "Browse..."}</option>
                          )}
                        </select>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="mt-dest-bar">
              <span
                className="mt-dest-preview-line"
                title={`${destPreview}${mtCopyAudio ? "\\Audio" : ""}`}
              >
                → {destPreview}
                {mtCopyAudio ? "\\Audio (Copy WAV)" : ""}
              </span>
              <div className="mt-dest-alerts">
                {selectedCount === 0 && (
                  <span className="win-pill warn">{isVi ? "Chọn ít nhất 1 file" : "Select at least 1 file"}</span>
                )}
                {mtTargetDaws.length === 0 && (
                  <span className="win-pill warn">{isVi ? "Chọn ít nhất 1 DAW đích" : "Select at least 1 DAW"}</span>
                )}
              </div>
              <div className="export-cta-group">
                {lastOutputPath && onOpenOutputFolder && (
                  <button type="button" className="win-btn compact" disabled={isBusy} onClick={onOpenOutputFolder}>
                    <FolderOpenIcon size={12} /> {isVi ? "Mở thư mục" : "Open Folder"}
                  </button>
                )}
                {lastOutputPath && onOpenOutputInDaw && (
                  <button type="button" className="win-btn compact" disabled={isBusy} onClick={onOpenOutputInDaw}>
                    <ExternalIcon size={12} /> {isVi ? "Mở DAW" : "Open in DAW"}
                  </button>
                )}
                {onOpenPreview && (
                  <button
                    type="button"
                    className="win-btn compact"
                    disabled={!canRun}
                    onClick={onOpenPreview}
                    title={isVi ? "Xem trước thay đổi trước khi tạo" : "Preview changes before creating"}
                  >
                    <EyeIcon size={13} /> {isVi ? "Xem trước" : "Preview"}
                  </button>
                )}
                {onRunPrimary && (
                  <button
                    type="button"
                    className="win-btn win-btn-accent"
                    disabled={!canRun}
                    title={runDisabledReason || undefined}
                    onClick={onRunPrimary}
                  >
                    <PlayIcon size={12} />
                    <span>{primaryRunLabel}</span>
                  </button>
                )}
              </div>
            </div>
          </>
        ) : (
          <div className="existing-export-row">
            <span className="stage-export-label">{isVi ? "Xuất dự án" : "Export"}</span>
            <span className="existing-export-path" title={subtitle}>
              {overwriteExisting
                ? isVi
                  ? `Ghi đè trực tiếp file gốc (+ .bak): ${subtitle}`
                  : `Overwrite original (+ .bak): ${subtitle}`
                : isVi
                  ? `Xuất bản mới (_Organized): ${subtitle}`
                  : `Export copy (_Organized): ${subtitle}`}
            </span>
            {onToggleOverwrite && (
              <label
                className="win-inline-check"
                title={isVi ? "Tự động sao lưu .bak trước khi ghi đè file gốc" : "Automatically create a .bak backup before overwriting"}
              >
                <input
                  type="checkbox"
                  disabled={isBusy}
                  checked={overwriteExisting}
                  onChange={(e) => onToggleOverwrite(e.target.checked)}
                />
                <span>{isVi ? "Ghi đè (.bak)" : "Overwrite (.bak)"}</span>
              </label>
            )}
            <div className="export-cta-group">
              {configSummary && onOpenConfig && (
                <button
                  type="button"
                  className="win-pill bpm-pill"
                  onClick={onOpenConfig}
                  title={isVi ? "Mở Cấu hình nhanh (Ctrl+,)" : "Open Quick Settings (Ctrl+,)"}
                >
                  {configSummary}
                </button>
              )}
              {lastOutputPath && onOpenOutputFolder && (
                <button type="button" className="win-btn compact" disabled={isBusy} onClick={onOpenOutputFolder}>
                  <FolderOpenIcon size={12} /> {isVi ? "Mở thư mục" : "Open Folder"}
                </button>
              )}
              {lastOutputPath && onOpenOutputInDaw && (
                <button type="button" className="win-btn compact" disabled={isBusy} onClick={onOpenOutputInDaw}>
                  <ExternalIcon size={12} /> {isVi ? "Mở DAW" : "Open in DAW"}
                </button>
              )}
              {onOpenPreview && (
                <button
                  type="button"
                  className="win-btn compact"
                  disabled={!canRun}
                  onClick={onOpenPreview}
                  title={isVi ? "Xem trước thay đổi trước khi xuất" : "Preview changes before exporting"}
                >
                  <EyeIcon size={13} /> {isVi ? "Xem trước" : "Preview"}
                </button>
              )}
              {onRunPrimary && (
                <button
                  type="button"
                  className="win-btn win-btn-accent"
                  disabled={!canRun}
                  title={runDisabledReason || undefined}
                  onClick={onRunPrimary}
                >
                  <PlayIcon size={12} />
                  <span>{primaryRunLabel}</span>
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Click/Keyboard Bus Quick-Picker Menu */}
      {pickerState && (
        <div
          className="bus-picker-menu"
          role="menu"
          style={{ top: pickerState.top, left: pickerState.left }}
        >
          {busCards
            .filter((c) => c.key !== "UNGROUPED")
            .map((c) => {
              const isActive = (pickerState.track.bus ?? null) === c.key;
              return (
                <button
                  key={c.key}
                  type="button"
                  role="menuitem"
                  className={`bus-picker-item ${isActive ? "active" : ""}`}
                  onClick={() => {
                    const tKey = trackKeyOf(pickerState.track);
                    if (isSelectable && excludedTrackKeys?.has(tKey)) {
                      onSetTracksIncluded?.([tKey], true);
                    }
                    onChangeTrackBus(pickerState.track.name, c.key);
                    setPickerState(null);
                  }}
                >
                  <span className="bus-dot" style={{ backgroundColor: c.color }} />
                  <span>{c.label}</span>
                </button>
              );
            })}
          {hiddenEmptyBuiltins.length > 0 && (
            <>
              <div className="bus-picker-divider">{isVi ? "Nhóm nhạc cụ khác" : "Other Bus Groups"}</div>
              {hiddenEmptyBuiltins.map((hb) => {
                const isActive = (pickerState.track.bus ?? null) === hb.name;
                return (
                  <button
                    key={hb.id}
                    type="button"
                    role="menuitem"
                    className={`bus-picker-item ${isActive ? "active" : ""}`}
                    onClick={() => {
                      const tKey = trackKeyOf(pickerState.track);
                      if (isSelectable && excludedTrackKeys?.has(tKey)) {
                        onSetTracksIncluded?.([tKey], true);
                      }
                      onChangeTrackBus(pickerState.track.name, hb.name);
                      setPickerState(null);
                    }}
                  >
                    <span className="bus-dot" style={{ backgroundColor: hb.hex_color }} />
                    <span>{hb.name}</span>
                  </button>
                );
              })}
            </>
          )}
          <div className="bus-picker-divider" />
          <button
            type="button"
            role="menuitem"
            className={`bus-picker-item ${(pickerState.track.bus ?? null) === null ? "active" : ""}`}
            onClick={() => {
              const tKey = trackKeyOf(pickerState.track);
              if (isSelectable && excludedTrackKeys?.has(tKey)) {
                onSetTracksIncluded?.([tKey], true);
              }
              onChangeTrackBus(pickerState.track.name, null);
              setPickerState(null);
            }}
          >
            <span className="bus-dot" style={{ backgroundColor: "#F59E0B" }} />
            <span>{isVi ? "Ngoài Bus (Top-Level)" : "Top-Level (No Bus)"}</span>
          </button>
        </div>
      )}

      {/* Bus Card Inline Color Popover */}
      {colorPopover && (
        <div
          className="bus-color-popover"
          style={{ top: colorPopover.top, left: colorPopover.left }}
        >
          <div className="bus-popover-sub">{isVi ? "Chọn màu Bus" : "Bus Color"}</div>
          <div className="bus-swatch-grid">
            {BUS_COLOR_PALETTE.map((hex) => (
              <button
                key={hex}
                type="button"
                className={`bus-swatch-dot ${colorPopover.hex === hex ? "selected" : ""}`}
                style={{ backgroundColor: hex }}
                onClick={() => {
                  onUpdateBusConfig(colorPopover.id, { hex_color: hex });
                  setColorPopover(null);
                }}
              />
            ))}
            <label className="bus-swatch-custom" title="Màu tùy ý">
              <input
                type="color"
                value={colorPopover.hex}
                onChange={(e) => {
                  const hex = e.target.value.toUpperCase();
                  onUpdateBusConfig(colorPopover.id, { hex_color: hex });
                  setColorPopover((p) => (p ? { ...p, hex } : null));
                }}
              />
              <span style={{ backgroundColor: colorPopover.hex }} />
            </label>
          </div>
        </div>
      )}

      {/* Floating Drag Ghost */}
      {dragState?.active && (
        <div
          className="drag-ghost"
          style={{ left: dragState.x + 14, top: dragState.y + 14 }}
        >
          <GripIcon size={11} />
          <span className="drag-ghost-name">{dragState.trackName}</span>
          {dragState.hoverBus && (
            <span
              className="drag-ghost-target"
              style={{
                color:
                  dragState.hoverBus === "UNGROUPED"
                    ? "#F59E0B"
                    : busMap[dragState.hoverBus]?.hex_color || "#60CDFF",
              }}
            >
              → {dragState.hoverBus === "UNGROUPED" ? (isVi ? "Ngoài Bus" : "Top-Level") : dragState.hoverBus}
            </span>
          )}
        </div>
      )}
    </div>
  );
};
