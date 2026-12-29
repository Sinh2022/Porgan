import React, { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { validateGainStageConfig } from "../settings/settingsValidation";
import {
  GainStageAnalysis,
  GainStageConfigState,
  GainStageRunResult,
  LanguageCode,
  RecentItem,
  SongSection,
  TempoMapCompact,
} from "../types";
import {
  ClearIcon,
  ExternalIcon,
  FolderOpenIcon,
  MeterIcon,
  PlayIcon,
  PlusIcon,
  RefreshIcon,
  SlidersIcon,
  TrashIcon,
} from "./Icons";
import { SafeNumberInput } from "./settings/SettingRow";

const SECTION_LABELS = [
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

const SECTION_COLORS: Record<string, string> = {
  INTRO: "#6b8fa3",
  VERSE: "#6b9e7e",
  PRE: "#9e8a5c",
  CHORUS: "#a86e74",
  POST: "#8a79a8",
  BRIDGE: "#5e9994",
  "FINAL CHORUS": "#b08060",
  OUTRO: "#7c8797",
  INSTRUMENTAL: "#14b8a6",
  TRANSITION: "#94a3b8",
  UNKNOWN: "#6b7280",
};

function getConfTier(conf?: number): "high" | "med" | "low" {
  const c = conf ?? 1.0;
  if (c >= 0.7) return "high";
  if (c >= 0.45) return "med";
  return "low";
}

function barToSecViaTempoMap(bar1Based: number, tempoMap?: TempoMapCompact | null): { sec: number; qn: number } | null {
  if (!tempoMap || !tempoMap.tempo_events || tempoMap.tempo_events.length === 0) return null;
  const mevs = [...(tempoMap.meter_events || [{ beat_position_qn: 0, numerator: 4, denominator: 4 }])].sort(
    (a, b) => a.beat_position_qn - b.beat_position_qn
  );
  const segs: Array<{ q: number; bar: number; den: number; barQn: number }> = [];
  const fDen = Math.max(1, mevs[0].denominator || 4);
  const fNum = Math.max(1, mevs[0].numerator || 4);
  segs.push({ q: 0, bar: 1, den: fDen, barQn: Math.max(0.25, fNum * (4 / fDen)) });
  for (const m of mevs) {
    const qEv = Math.max(0, m.beat_position_qn);
    const num = Math.max(1, m.numerator || 4);
    const den = Math.max(1, m.denominator || 4);
    const bqn = Math.max(0.25, num * (4 / den));
    const last = segs[segs.length - 1];
    if (qEv <= last.q + 1e-9) {
      last.den = den;
      last.barQn = bqn;
    } else {
      const elapsed = Math.max(1, Math.ceil((qEv - last.q) / last.barQn - 1e-9));
      segs.push({ q: qEv, bar: last.bar + elapsed, den, barQn: bqn });
    }
  }
  const bTarget = Math.max(1, Math.round(bar1Based));
  let mIdx = 0;
  for (let i = 0; i < segs.length; i++) {
    if (segs[i].bar <= bTarget) mIdx = i;
  }
  const mSeg = segs[mIdx];
  let q = mSeg.q + (bTarget - mSeg.bar) * mSeg.barQn;
  if (mIdx + 1 < segs.length && q > segs[mIdx + 1].q) q = segs[mIdx + 1].q;

  const tevs = [...tempoMap.tempo_events].sort((a, b) => a.beat_position_qn - b.beat_position_qn);
  let tCur = tempoMap.project_start_sec || 0;
  let qCur = tevs[0].beat_position_qn || 0;
  let tOut = tCur;
  for (let k = 0; k < tevs.length; k++) {
    const bpmK = Math.max(20, tevs[k].bpm_qn);
    const qNext = k + 1 < tevs.length ? tevs[k + 1].beat_position_qn : Number.POSITIVE_INFINITY;
    if (q <= qNext) {
      tOut = tCur + (q - qCur) * (60 / bpmK);
      break;
    }
    tCur += Math.max(0, qNext - qCur) * (60 / bpmK);
    qCur = qNext;
  }
  return { sec: Number(Math.max(0, tOut).toFixed(4)), qn: Number(Math.max(0, q).toFixed(4)) };
}

interface GainStageViewProps {
  lang?: LanguageCode;
  analysis: GainStageAnalysis | null;
  gainConfig: GainStageConfigState;
  modeOverrides: Record<string, "lufs" | "peak">;
  updateMarkers: boolean;
  overwrite: boolean;
  lastResult: GainStageRunResult | null;
  recentProjects: RecentItem[];
  isBusy: boolean;
  onUpdateConfig: (patch: Partial<GainStageConfigState>) => void;
  onToggleModeOverride: (trackKey: string, nextMode: "lufs" | "peak") => void;
  onSetUpdateMarkers: (v: boolean) => void;
  onSetOverwrite: (v: boolean) => void;
  onUpdateSections: (next: SongSection[]) => void;
  onBrowseProject: () => void;
  onLoadProject: (path: string) => void;
  onReanalyze: () => void;
  onResetSections?: () => void;
  onApplyGainStage: () => void;
  onOpenOutputFolder: (path: string) => void;
  onOpenInDaw: (path: string) => void;
  onOpenAdvancedSettings?: () => void;
  onCloseProject?: () => void;
  onOpenSourceFolder?: (path: string) => void;
}

export const GainStageView: React.FC<GainStageViewProps> = ({
  lang = "en-US",
  analysis,
  gainConfig,
  modeOverrides,
  updateMarkers,
  overwrite,
  lastResult,
  recentProjects,
  isBusy,
  onUpdateConfig,
  onToggleModeOverride,
  onSetUpdateMarkers,
  onSetOverwrite,
  onUpdateSections,
  onBrowseProject,
  onLoadProject,
  onReanalyze,
  onResetSections,
  onApplyGainStage,
  onOpenOutputFolder,
  onOpenInDaw,
  onOpenAdvancedSettings,
  onCloseProject,
  onOpenSourceFolder,
}) => {
  const [newMarkerBar, setNewMarkerBar] = useState("1");
  const [newMarkerLabel, setNewMarkerLabel] = useState("VERSE");
  const [selectedSegIdx, setSelectedSegIdx] = useState<number | null>(null);
  const [snapPolicy, setSnapPolicy] = useState<"auto" | "off" | "beat" | "bar">("auto");
  const detectedSnapRef = useRef<{
    path: string;
    sections: Array<{ start_sec: number; end_sec: number; snap_mode?: string; snap_delta_ms?: number }>;
  } | null>(null);
  useEffect(() => {
    if (!analysis) {
      detectedSnapRef.current = null;
      return;
    }
    setSnapPolicy("auto");
    detectedSnapRef.current = {
      path: analysis.path,
      sections: analysis.sections.map((s) => ({
        start_sec: s.start_sec,
        end_sec: s.end_sec,
        snap_mode: s.snap_mode,
        snap_delta_ms: s.snap_delta_ms,
      })),
    };
  }, [analysis?.path]);
  const [undoStack, setUndoStack] = useState<SongSection[][]>([]);
  const [redoStack, setRedoStack] = useState<SongSection[][]>([]);
  const isVi = lang === "vi-VN";
  const gsErrs = useMemo(() => validateGainStageConfig(gainConfig), [gainConfig]);

  const supportedRecent = useMemo(
    () =>
      recentProjects.filter((r) =>
        /\.(npr|cpr|rpp|als|dawproject|tracktionedit|ardour|flp)$/i.test(r.output_path || r.path)
      ),
    [recentProjects]
  );

  if (!analysis) {
    return (
      <div className="ws-empty-screen">
        <div className="ws-empty-header">
          <span className="ws-section-label">{isVi ? "NGUỒN GAIN-STAGING" : "GAIN-STAGING SOURCE"}</span>
          <div className="ws-header-actions">
            <button
              type="button"
              className="win-btn accent"
              disabled={isBusy}
              onClick={onBrowseProject}
            >
              <MeterIcon size={14} />
              <span>{isVi ? "Chọn Project..." : "Choose Project..."}</span>
            </button>
          </div>
        </div>

        <button
          type="button"
          className="ws-dropzone"
          disabled={isBusy}
          onClick={onBrowseProject}
        >
          <MeterIcon size={18} />
          <span>
            {isVi ? "Kéo thả file Project DAW hoặc bấm để chọn" : "Drop DAW project file or click to browse"}
          </span>
        </button>

        {supportedRecent.length > 0 && (
          <div className="ws-recent-block">
            <div className="ws-section-label">
              {isVi ? "PROJECT GẦN ĐÂY" : "RECENT PROJECTS"}
            </div>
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
                  {supportedRecent.slice(0, 6).map((r) => {
                    const targetPath = r.output_path || r.path;
                    return (
                      <tr
                        key={targetPath}
                        className="ws-table-row-click"
                        onClick={() => !isBusy && onLoadProject(targetPath)}
                        title={targetPath}
                      >
                        <td className="ws-td-strong">{r.title}</td>
                        <td className="ws-td-muted">{r.subtitle}</td>
                        <td className="num ws-td-muted">{r.timestamp}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  const totalDur = Math.max(1, analysis.duration_sec || 1);
  const splitTracksCount = analysis.tracks.filter((t) => t.split_count > 1).length;
  const totalClipsCount = analysis.tracks.reduce((acc, t) => acc + t.split_count, 0);
  const hasLowConfMarker = analysis.sections.some(
    (s) => s.source !== "user_edited" && (s.label_confidence ?? 1.0) < 0.45
  );
  const hasLowBoundMarker = analysis.sections.some(
    (s) => s.source !== "user_edited" && (s.boundary_confidence ?? 1.0) < 0.45
  );
  const selectedSec =
    selectedSegIdx !== null && selectedSegIdx >= 0 && selectedSegIdx < analysis.sections.length
      ? analysis.sections[selectedSegIdx]
      : null;

  const commitSections = (next: SongSection[]) => {
    setUndoStack((prev) => [...prev.slice(-19), analysis.sections]);
    setRedoStack([]);
    onUpdateSections(next);
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prevSecs = undoStack[undoStack.length - 1];
    setUndoStack((s) => s.slice(0, -1));
    setRedoStack((s) => [...s, analysis.sections]);
    onUpdateSections(prevSecs);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const nextSecs = redoStack[redoStack.length - 1];
    setRedoStack((s) => s.slice(0, -1));
    setUndoStack((s) => [...s, analysis.sections]);
    onUpdateSections(nextSecs);
  };

  const dispatchBackendSectionEdit = async (
    action: "resnap" | "edit_bar" | "split" | "add",
    params: Record<string, unknown>
  ): Promise<SongSection[] | null> => {
    try {
      const res = await invoke<{ sections: SongSection[] }>("resolve_section_edits", {
        payload: {
          sections: analysis.sections,
          tempo_map: analysis.tempo_map ?? null,
          bpm: analysis.bpm,
          time_sig: analysis.time_sig,
          action,
          params,
        },
      });
      if (res && Array.isArray(res.sections)) {
        commitSections(res.sections);
        return res.sections;
      }
    } catch {
      // Standalone browser preview fallback below uses piecewise TempoMap (never scalar BPM)
    }
    return null;
  };

  const handleSnapPolicyChange = (mode: "auto" | "off" | "beat" | "bar") => {
    setSnapPolicy(mode);
    if (!detectedSnapRef.current || detectedSnapRef.current.path !== analysis.path) {
      detectedSnapRef.current = {
        path: analysis.path,
        sections: analysis.sections.map((s) => ({
          start_sec: s.start_sec,
          end_sec: s.end_sec,
          snap_mode: s.snap_mode,
          snap_delta_ms: s.snap_delta_ms,
        })),
      };
    }
    void dispatchBackendSectionEdit("resnap", {
      snap_mode: mode,
      detected_origin: detectedSnapRef.current?.sections || [],
    }).then((resolved) => {
      if (resolved) return;
      const next = analysis.sections.map((s, idx) => {
        if (s.source === "user_edited") return s;
        const rStart = s.raw_start_sec ?? s.start_sec;
        const rEnd = s.raw_end_sec ?? s.end_sec;
        const orig = detectedSnapRef.current?.sections[idx];
        let nextStart = rStart;
        let nextEnd = rEnd;
        let nextSnapMode: string = mode;
        if (mode === "auto" && orig) {
          nextStart = orig.start_sec;
          nextEnd = orig.end_sec;
          nextSnapMode = orig.snap_mode ?? "auto";
        } else if (mode === "bar") {
          const pS = barToSecViaTempoMap(s.start_bar, analysis.tempo_map);
          const pE = barToSecViaTempoMap(s.end_bar, analysis.tempo_map);
          if (pS && pE) {
            nextStart = pS.sec;
            nextEnd = Math.max(nextStart + 0.05, pE.sec);
          }
        }
        return {
          ...s,
          start_sec: Number(nextStart.toFixed(4)),
          end_sec: Number(Math.max(nextStart + 0.05, nextEnd).toFixed(4)),
          snap_mode: nextSnapMode,
          snap_delta_ms: Math.round((nextStart - rStart) * 1000),
        };
      });
      commitSections(next);
    });
  };

  const handleLabelChange = (idx: number, label: string) => {
    const next = analysis.sections.map((s, i) =>
      i === idx
        ? {
            ...s,
            label,
            color_hex: SECTION_COLORS[label] || s.color_hex,
            label_confidence: 1.0,
            label_source: "user_edited",
            source: "user_edited" as const,
          }
        : s
    );
    commitSections(next);
  };

  const handleBarChange = (idx: number, barVal: number) => {
    if (Number.isNaN(barVal) || barVal < 1) return;
    void dispatchBackendSectionEdit("edit_bar", { index: idx, start_bar: barVal }).then((resolved) => {
      if (resolved) return;
      const mapped = barToSecViaTempoMap(barVal, analysis.tempo_map);
      if (!mapped) return;
      const next = analysis.sections
        .map((s, i) =>
          i === idx
            ? {
                ...s,
                start_bar: barVal,
                start_sec: mapped.sec,
                raw_start_sec: mapped.sec,
                start_beat_qn: mapped.qn,
                boundary_confidence: 1.0,
                snap_delta_ms: 0,
                source: "user_edited" as const,
              }
            : s
        )
        .sort((a, b) => a.start_sec - b.start_sec);
      for (let i = 0; i < next.length - 1; i++) {
        next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
      }
      commitSections(next);
    });
  };

  const handleSplitSection = (idx: number) => {
    const sec = analysis.sections[idx];
    if (!sec || sec.end_bar - sec.start_bar < 2) return;
    void dispatchBackendSectionEdit("split", { index: idx }).then((resolved) => {
      if (resolved) return;
      const midBar = sec.start_bar + Math.floor((sec.end_bar - sec.start_bar) / 2);
      const mapped = barToSecViaTempoMap(midBar, analysis.tempo_map);
      if (!mapped) return;
      const left: SongSection = {
        ...sec,
        end_bar: midBar,
        end_sec: mapped.sec,
        raw_end_sec: mapped.sec,
        end_beat_qn: mapped.qn,
        source: "user_edited",
      };
      const right: SongSection = {
        ...sec,
        start_bar: midBar,
        start_sec: mapped.sec,
        raw_start_sec: mapped.sec,
        start_beat_qn: mapped.qn,
        boundary_confidence: 1.0,
        snap_delta_ms: 0,
        source: "user_edited",
      };
      commitSections([...analysis.sections.slice(0, idx), left, right, ...analysis.sections.slice(idx + 1)]);
    });
  };

  const handleMergeNext = (idx: number) => {
    if (idx < 0 || idx >= analysis.sections.length - 1) return;
    const cur = analysis.sections[idx];
    const nxt = analysis.sections[idx + 1];
    const merged: SongSection = {
      ...cur,
      end_bar: nxt.end_bar,
      end_sec: nxt.end_sec,
      raw_end_sec: nxt.raw_end_sec ?? nxt.end_sec,
      end_beat_qn: nxt.end_beat_qn,
      source: "user_edited",
    };
    const next = [...analysis.sections.slice(0, idx), merged, ...analysis.sections.slice(idx + 2)];
    commitSections(next);
  };

  const handleRemoveSection = (idx: number) => {
    if (analysis.sections.length <= 1) return;
    const next = analysis.sections.filter((_, i) => i !== idx);
    for (let i = 0; i < next.length - 1; i++) {
      next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
    }
    commitSections(next);
  };

  const handleAddSection = () => {
    const sb = Math.max(1, parseInt(newMarkerBar, 10) || 1);
    void dispatchBackendSectionEdit("add", { start_bar: sb, label: newMarkerLabel }).then((resolved) => {
      if (resolved) return;
      const pS = barToSecViaTempoMap(sb, analysis.tempo_map);
      const pE = barToSecViaTempoMap(sb + 8, analysis.tempo_map);
      if (!pS || !pE) return;
      const added: SongSection = {
        label: newMarkerLabel,
        start_bar: sb,
        end_bar: sb + 8,
        start_sec: pS.sec,
        end_sec: Math.max(pS.sec + 0.05, pE.sec),
        raw_start_sec: pS.sec,
        raw_end_sec: Math.max(pS.sec + 0.05, pE.sec),
        start_beat_qn: pS.qn,
        end_beat_qn: pE.qn,
        snap_mode: "bar",
        snap_delta_ms: 0,
        color_hex: SECTION_COLORS[newMarkerLabel] || "#64748B",
        boundary_confidence: 1.0,
        label_confidence: 1.0,
        label_source: "user_edited",
        source: "user_edited",
      };
      const next = [...analysis.sections.filter((s) => s.start_bar !== sb), added].sort(
        (a, b) => a.start_sec - b.start_sec
      );
      for (let i = 0; i < next.length - 1; i++) {
        next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
      }
      commitSections(next);
    });
  };

  return (
    <div className="gs-workspace">
      {/* Header Bar (Unified with Organize & Multitrack) */}
      <div className="stage-import-bar">
        <div className="preview-header-main">
          <div className="preview-title-block">
            <div className="preview-title-row">
              <h2 className="preview-title" title={analysis.path}>
                {analysis.project_name}
              </h2>
              <span className="ws-meta-sep">•</span>
              <span className="ws-meta-item">{analysis.daw}</span>
              <span className="ws-meta-sep">•</span>
              <span className="ws-meta-item num">{analysis.bpm} BPM</span>
              <span className="ws-meta-sep">•</span>
              <span className="ws-meta-item num">{analysis.time_sig}</span>
              <span className="ws-meta-sep">•</span>
              <span className="ws-meta-item num">
                {isVi
                  ? `${analysis.tracks.length} track • ${splitTracksCount} chia đoạn (${totalClipsCount} clip)`
                  : `${analysis.tracks.length} tracks • ${splitTracksCount} split (${totalClipsCount} clips)`}
              </span>
            </div>
          </div>
          <div className="preview-header-actions">
            <button
              type="button"
              className="win-icon-btn"
              disabled={isBusy}
              onClick={onReanalyze}
              aria-label={isVi ? "Phân tích lại" : "Re-analyze"}
              title={isVi ? "Phân tích lại" : "Re-analyze"}
            >
              <RefreshIcon size={13} />
            </button>
            {onOpenSourceFolder && (
              <button
                type="button"
                className="win-icon-btn"
                onClick={() => onOpenSourceFolder(analysis.path)}
                aria-label={isVi ? "Mở thư mục nguồn" : "Open source folder"}
                title={`${isVi ? "Mở thư mục nguồn" : "Open source folder"} (${analysis.path})`}
              >
                <FolderOpenIcon size={13} />
              </button>
            )}
            <button type="button" className="win-btn compact" disabled={isBusy} onClick={onBrowseProject}>
              {isVi ? "Đổi project" : "Change Project"}
            </button>
            {onCloseProject && (
              <button
                type="button"
                className="win-icon-btn"
                disabled={isBusy}
                onClick={onCloseProject}
                aria-label={isVi ? "Đóng project" : "Close project"}
                title={isVi ? "Đóng project" : "Close project"}
              >
                <ClearIcon size={12} />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Panel 1: Editable Song Structure Marker Timeline */}
      <div className="gs-panel">
        <div className="gs-panel-head">
          <div className="gs-panel-title">
            {isVi
              ? `Cấu trúc bài nhạc (${analysis.sections.length} Marker)`
              : `Song Structure (${analysis.sections.length} Markers)`}
            {analysis.tempo_map_summary?.is_variable_tempo && (
              <span
                className="gs-adaptive-badge"
                title={
                  isVi
                    ? `Adaptive Grid (${analysis.tempo_map_summary.tempo_range_bpm[0]}–${analysis.tempo_map_summary.tempo_range_bpm[1]} BPM, conf ${Math.round(analysis.tempo_map_summary.global_confidence * 100)}%)`
                    : `Adaptive Grid (${analysis.tempo_map_summary.tempo_range_bpm[0]}–${analysis.tempo_map_summary.tempo_range_bpm[1]} BPM, conf ${Math.round(analysis.tempo_map_summary.global_confidence * 100)}%)`
                }
              >
                Adaptive {analysis.tempo_map_summary.tempo_range_bpm[0]}–{analysis.tempo_map_summary.tempo_range_bpm[1]} BPM
              </span>
            )}
            {!analysis.tempo_map_summary?.is_variable_tempo &&
              Math.abs(analysis.tempo_map_summary?.downbeat_offset_sec ?? 0) >= 0.08 && (
                <span
                  className="gs-adaptive-badge"
                  title={isVi ? "Độ lệch pha downbeat đầu bài được bù tự động" : "Leading downbeat offset auto-aligned"}
                >
                  Offset +{Math.round((analysis.tempo_map_summary?.downbeat_offset_sec ?? 0) * 1000)}ms
                </span>
              )}
            {analysis.analysis_engine === "hybrid" && (
              <span
                className="gs-adaptive-badge"
                title={`Hybrid DSP + ML ${analysis.ml_model_version ?? ""} (${analysis.fusion_profile ?? "auto"})`}
              >
                Hybrid ML {analysis.ml_model_version ?? ""}
              </span>
            )}
            {analysis.ml_status === "fallback" && (
              <span
                className="gs-review-badge"
                title={isVi ? `Quay về DSP: ${analysis.fallback_reason ?? "UNKNOWN"}` : `DSP Fallback: ${analysis.fallback_reason ?? "UNKNOWN"}`}
              >
                DSP Fallback{analysis.fallback_reason ? `: ${analysis.fallback_reason}` : ""}
              </span>
            )}
            {hasLowBoundMarker && (
              <span
                className="gs-review-badge"
                title={
                  isVi
                    ? "Có boundary độ tin cậy thấp (<45%) — độc lập với nhãn section"
                    : "Some boundaries have low confidence (<45%) — separate from label confidence"
                }
              >
                {isVi ? "Boundary thấp" : "Low Boundary"}
              </span>
            )}
            {hasLowConfMarker && (
              <span
                className="gs-review-badge"
                title={
                  isVi
                    ? "Có đoạn độ tin cậy nhãn thấp (<45%) — nên kiểm tra lại trước khi ghi Marker"
                    : "Some sections have low label confidence (<45%) — review before committing"
                }
              >
                {isVi ? "Cần rà soát" : "Review"}
              </span>
            )}
          </div>
          <div className="gs-head-controls">
            <label className="gs-inline-check">
              <input
                type="checkbox"
                checked={updateMarkers}
                onChange={(e) => onSetUpdateMarkers(e.target.checked)}
              />
              <span>{isVi ? "Ghi / Đồng bộ Marker Track" : "Write / Sync Marker Track"}</span>
            </label>
            <select
              className="gs-marker-select"
              value={snapPolicy}
              onChange={(e) => handleSnapPolicyChange(e.target.value as "auto" | "off" | "beat" | "bar")}
              title={isVi ? "Chế độ snap boundary (Auto / Off / Beat / Bar)" : "Boundary snap policy (Auto / Off / Beat / Bar)"}
            >
              <option value="auto">Snap: Auto</option>
              <option value="off">Snap: Off</option>
              <option value="beat">Snap: Beat</option>
              <option value="bar">Snap: Bar</option>
            </select>
            <button
              type="button"
              className="win-btn compact subtle"
              disabled={undoStack.length === 0}
              onClick={handleUndo}
              title={isVi ? "Hoàn tác chỉnh sửa Marker" : "Undo marker edit"}
            >
              {isVi ? "Hoàn tác" : "Undo"}
            </button>
            <button
              type="button"
              className="win-btn compact subtle"
              disabled={redoStack.length === 0}
              onClick={handleRedo}
              title={isVi ? "Làm lại chỉnh sửa Marker" : "Redo marker edit"}
            >
              {isVi ? "Làm lại" : "Redo"}
            </button>
            {onResetSections && (
              <button
                type="button"
                className="win-btn compact subtle"
                disabled={isBusy}
                onClick={() => {
                  setUndoStack([]);
                  setRedoStack([]);
                  setSelectedSegIdx(null);
                  onResetSections();
                }}
                title={isVi ? "Tự động phân tích lại từ đầu" : "Re-run automatic detection"}
              >
                {isVi ? "Auto-detect" : "Auto-detect"}
              </button>
            )}
            <div className="gs-marker-add">
              <select
                className="gs-marker-select"
                value={newMarkerLabel}
                onChange={(e) => setNewMarkerLabel(e.target.value)}
              >
                {SECTION_LABELS.map((lbl) => (
                  <option key={lbl} value={lbl}>
                    {lbl}
                  </option>
                ))}
              </select>
              <input
                type="number"
                min={1}
                className="gs-marker-bar-input"
                value={newMarkerBar}
                onChange={(e) => setNewMarkerBar(e.target.value)}
                title={isVi ? "Bar bắt đầu" : "Start bar"}
              />
              <button type="button" className="win-btn compact subtle" onClick={handleAddSection}>
                <PlusIcon size={11} />
                <span>{isVi ? "Thêm" : "Add"}</span>
              </button>
            </div>
          </div>
        </div>

        {(analysis.arrangement_mode === "source_audio_only" || (analysis.structure_warnings && analysis.structure_warnings.length > 0)) && (
          <div className="gs-warn-banner">
            {(analysis.structure_warnings && analysis.structure_warnings.length > 0
              ? analysis.structure_warnings
              : ["Analysis uses source audio, not the complete DAW arrangement"]
            ).join(" • ")}
          </div>
        )}

        <div className="gs-timeline-bar">
          {analysis.sections.map((sec, idx) => {
            const wPct = Math.max(4, ((sec.end_sec - sec.start_sec) / totalDur) * 100);
            const bTier = getConfTier(sec.boundary_confidence);
            const lTier = getConfTier(sec.label_confidence);
            const bPct = Math.round((sec.boundary_confidence ?? 1.0) * 100);
            const lPct = Math.round((sec.label_confidence ?? 1.0) * 100);
            const isSel = selectedSegIdx === idx;
            const srcLabel = sec.source === "user_edited" ? "User edited" : "Detected";
            return (
              <div
                key={`${sec.start_bar}_${idx}`}
                className={`gs-timeline-seg conf-b-${bTier} conf-l-${lTier}${isSel ? " selected" : ""}`}
                style={{
                  width: `${wPct}%`,
                  backgroundColor: `${sec.color_hex}33`,
                  borderColor: sec.color_hex,
                }}
                role="button"
                tabIndex={0}
                aria-label={`${sec.label}, Bar ${sec.start_bar} to ${sec.end_bar}, Boundary ${bPct}%, Label ${lPct}%, ${srcLabel}`}
                title={`${sec.label}${lTier !== "high" ? "?" : ""} • Bar ${sec.start_bar}..${sec.end_bar} (${sec.start_sec.toFixed(1)}s–${sec.end_sec.toFixed(1)}s) • B:${bPct}% L:${lPct}% • ${srcLabel}`}
                onClick={() => setSelectedSegIdx(isSel ? null : idx)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSelectedSegIdx(isSel ? null : idx);
                  }
                }}
              >
                <span className="gs-timeline-lbl" style={{ color: sec.color_hex }}>
                  {sec.label}
                  {lTier !== "high" && sec.source !== "user_edited" ? " ?" : ""}
                </span>
                <span className="gs-timeline-barnum">B{sec.start_bar}</span>
              </div>
            );
          })}
        </div>

        {selectedSec && (
          <div className="gs-evidence-panel">
            <span className="gs-ev-title">
              {selectedSec.label} (B{selectedSec.start_bar}–{selectedSec.end_bar})
            </span>
            <span className="gs-ev-item">
              Boundary: {Math.round((selectedSec.boundary_confidence ?? 1.0) * 100)}%
            </span>
            <span className="gs-ev-item">
              Label: {Math.round((selectedSec.label_confidence ?? 1.0) * 100)}% ({selectedSec.label_source === "user_edited" ? "User" : "A0 DSP"})
            </span>
            <span className="gs-ev-item">
              {selectedSec.source === "user_edited" ? "User edited" : "Detected"}
            </span>
            {selectedSec.evidence && (
              <>
                <span className="gs-ev-item gs-ev-meter">
                  DSP Nov: {Math.round((selectedSec.evidence.novelty ?? 0) * 100)}%
                  <span className="gs-mini-bar">
                    <span style={{ width: `${Math.round((selectedSec.evidence.novelty ?? 0) * 100)}%` }} />
                  </span>
                </span>
                <span className="gs-ev-item">Rep: {Math.round((selectedSec.evidence.repetition ?? 0) * 100)}%</span>
                <span className="gs-ev-item">Eng: {Math.round((selectedSec.evidence.energy_contrast ?? 0) * 100)}%</span>
                <span className="gs-ev-item">Role: {Math.round((selectedSec.evidence.role_contrast ?? 0) * 100)}%</span>
                <span className="gs-ev-item">Harm: {Math.round((selectedSec.evidence.harmonic_contrast ?? 0) * 100)}%</span>
              </>
            )}
            {selectedSec.ml_boundary_score !== null && selectedSec.ml_boundary_score !== undefined && (
              <span className="gs-ev-item">
                ML Score: {selectedSec.ml_boundary_score.toFixed(2)}
                {selectedSec.ml_boundary_probability === null || selectedSec.ml_boundary_probability === undefined ? " (uncalibrated)" : ""}
              </span>
            )}
            {selectedSec.ml_boundary_probability !== null && selectedSec.ml_boundary_probability !== undefined && (
              <span className="gs-ev-item">
                ML Prob: {Math.round(selectedSec.ml_boundary_probability * 100)}%
              </span>
            )}
            {selectedSec.ml_pair_relation && (
              <span className={`gs-ev-item${selectedSec.ml_pair_disagreement ? " gs-ev-warn" : ""}`}>
                Pair: {selectedSec.ml_pair_relation}
                {selectedSec.ml_pair_disagreement ? " (disagree)" : ""}
              </span>
            )}
            {selectedSec.ml_suggested_label && selectedSec.ml_suggested_label !== selectedSec.label && (
              <span className="gs-ev-item">
                ML hint (diag): {selectedSec.ml_suggested_label}
              </span>
            )}
            {selectedSec.phrase_prior_note && (
              <span className="gs-ev-item">Phrase: {selectedSec.phrase_prior_note}</span>
            )}
            {selectedSec.cluster_id !== undefined && selectedSec.cluster_id >= 0 && (
              <span className="gs-ev-item">Group #{selectedSec.cluster_id + 1}</span>
            )}
            {selectedSec.boundary_offset_sec ? (
              <span className="gs-ev-item">Offset: {selectedSec.boundary_offset_sec > 0 ? "+" : ""}{selectedSec.boundary_offset_sec.toFixed(2)}s</span>
            ) : null}
            {selectedSec.raw_start_sec !== undefined && (
              <span className="gs-ev-item">
                Raw: {selectedSec.raw_start_sec.toFixed(2)}s
              </span>
            )}
            {selectedSec.start_beat_qn !== undefined && (
              <span className="gs-ev-item">
                QN: {selectedSec.start_beat_qn.toFixed(1)}
              </span>
            )}
            {selectedSec.snap_mode && (
              <span className="gs-ev-item">
                Snap: {selectedSec.snap_mode}
                {selectedSec.snap_delta_ms ? ` (${selectedSec.snap_delta_ms > 0 ? "+" : ""}${Math.round(selectedSec.snap_delta_ms)}ms)` : ""}
              </span>
            )}
            {selectedSec.tempo_map_confidence !== undefined && (
              <span className="gs-ev-item">
                Grid: {Math.round(selectedSec.tempo_map_confidence * 100)}%
                {analysis.tempo_map_summary?.tempo_range_bpm
                  ? ` (${analysis.tempo_map_summary.tempo_range_bpm[0]}–${analysis.tempo_map_summary.tempo_range_bpm[1]} BPM)`
                  : ""}
              </span>
            )}
            {(analysis.ml_model_version || analysis.ml_status) && (
              <span className="gs-ev-item">
                Model: {analysis.ml_model_version ?? "A0 DSP"} [{analysis.ml_status ?? "disabled"}]
                {analysis.ml_license_tier ? ` • ${analysis.ml_license_tier}` : ""}
              </span>
            )}
            {selectedSec.chunk_seam_nearby && (
              <span className="gs-ev-warn">Near chunk seam</span>
            )}
            {selectedSec.warnings && selectedSec.warnings.length > 0 && (
              <span className="gs-ev-warn">{selectedSec.warnings.join("; ")}</span>
            )}
          </div>
        )}

        <div className="gs-marker-chips">
          {analysis.sections.map((sec, idx) => {
            const lTier = getConfTier(sec.label_confidence);
            const isEdited = sec.source === "user_edited";
            return (
              <div
                key={`${sec.start_bar}_${idx}_edit`}
                className={`gs-marker-chip conf-l-${lTier}${isEdited ? " edited" : ""}`}
                style={{ borderColor: `${sec.color_hex}66` }}
                title={`Boundary ${Math.round((sec.boundary_confidence ?? 1) * 100)}% • Label ${Math.round((sec.label_confidence ?? 1) * 100)}%`}
              >
                <span className="gs-marker-dot" style={{ backgroundColor: sec.color_hex }} />
                <select
                  className="gs-marker-select"
                  value={sec.label}
                  onChange={(e) => handleLabelChange(idx, e.target.value)}
                >
                  {SECTION_LABELS.map((lbl) => (
                    <option key={lbl} value={lbl}>
                      {lbl}
                    </option>
                  ))}
                </select>
                {lTier !== "high" && !isEdited && (
                  <span className="gs-conf-q" title={isVi ? "Độ tin cậy nhãn thấp" : "Low label confidence"}>?</span>
                )}
                {isEdited && <span className="gs-edited-tag">Edited</span>}
                <span className="gs-marker-bar-lbl">Bar</span>
                <input
                  type="number"
                  min={1}
                  className="gs-marker-bar-input"
                  value={sec.start_bar}
                  onChange={(e) => handleBarChange(idx, parseInt(e.target.value, 10))}
                />
                {sec.end_bar - sec.start_bar >= 2 && (
                  <button
                    type="button"
                    className="gs-mini-btn"
                    onClick={() => handleSplitSection(idx)}
                    title={isVi ? "Chia đôi đoạn" : "Split section"}
                  >
                    ÷
                  </button>
                )}
                {idx < analysis.sections.length - 1 && (
                  <button
                    type="button"
                    className="gs-mini-btn"
                    onClick={() => handleMergeNext(idx)}
                    title={isVi ? "Gộp với đoạn sau" : "Merge with next"}
                  >
                    ⊕
                  </button>
                )}
                {analysis.sections.length > 1 && (
                  <button
                    type="button"
                    className="gs-marker-del"
                    onClick={() => handleRemoveSection(idx)}
                    title={isVi ? "Xóa Marker" : "Remove Marker"}
                  >
                    <TrashIcon size={11} />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Panel 2: Gain-Staging Parameters */}
      <div className="gs-panel gs-params-bar">
        <div className="gs-param-field">
          <label>0 VU Target (LUFS)</label>
          <SafeNumberInput
            value={gainConfig.target_lufs}
            min={-36}
            max={-6}
            step={0.5}
            className="win-input gs-num-input"
            ariaLabel="0 VU Target LUFS"
            onCommit={(v) => onUpdateConfig({ target_lufs: v })}
          />
        </div>
        <div className="gs-param-field">
          <label>Transient Peak (dBFS)</label>
          <SafeNumberInput
            value={gainConfig.target_peak_db}
            min={-24}
            max={0}
            step={0.5}
            className="win-input gs-num-input"
            ariaLabel="Transient Peak dBFS"
            onCommit={(v) => onUpdateConfig({ target_peak_db: v })}
          />
        </div>
        <div className="gs-param-field">
          <label>Peak Ceiling (dBFS)</label>
          <SafeNumberInput
            value={gainConfig.peak_ceiling_db}
            min={-12}
            max={0}
            step={0.5}
            className="win-input gs-num-input"
            ariaLabel="Peak Ceiling dBFS"
            onCommit={(v) => onUpdateConfig({ peak_ceiling_db: v })}
          />
        </div>
        <div className="gs-param-field">
          <label>{isVi ? "Cửa sổ đo" : "Window"}</label>
          <select
            className="win-select gs-win-select"
            value={gainConfig.window_bars}
            onChange={(e) => onUpdateConfig({ window_bars: Number(e.target.value) })}
          >
            <option value={8}>{isVi ? "8 Bar (Pattern)" : "8 Bars (Pattern)"}</option>
            <option value={4}>{isVi ? "4 Bar" : "4 Bars"}</option>
            <option value={0}>{isVi ? "0 = Cả Section" : "0 = Full Section"}</option>
          </select>
        </div>
        <label
          className="gs-inline-check"
          title={
            isVi
              ? "Không cắt giữa nốt ngân dài (Woodwinds, Strings, Pad...)"
              : "Prevent slicing mid-note on sustained phrases (Woodwinds, Strings, Pads...)"
          }
        >
          <input
            type="checkbox"
            checked={gainConfig.phrase_safe}
            onChange={(e) => onUpdateConfig({ phrase_safe: e.target.checked })}
          />
          <span>{isVi ? "Chống cắt giữa nốt" : "Phrase-Safe"}</span>
        </label>
        <div className="gs-params-actions">
          <button type="button" className="win-btn compact" disabled={isBusy} onClick={onReanalyze}>
            {isVi ? "Cập nhật xem trước" : "Refresh Preview"}
          </button>
          {onOpenAdvancedSettings && (
            <button type="button" className="win-btn compact subtle" onClick={onOpenAdvancedSettings}>
              <SlidersIcon size={12} />
              <span>{isVi ? "Tham số nâng cao →" : "Advanced Settings →"}</span>
            </button>
          )}
        </div>
        {gsErrs.peak_ceiling_relation && (
          <div className="st-inline-err" style={{ width: "100%" }}>
            {gsErrs.peak_ceiling_relation}
          </div>
        )}
      </div>

      {/* Panel 3: Per-Track Gain-Staging Preview Table */}
      <div className="gs-table-wrap">
        <table className="gs-table">
          <thead>
            <tr>
              <th>Track</th>
              <th>Bus</th>
              <th>{isVi ? "Chế độ đo" : "Meter Mode"}</th>
              <th>{isVi ? "Mức gốc" : "Source Level"}</th>
              <th>{isVi ? "Kế hoạch Clip Gain theo đoạn" : "Per-Segment Clip Gain Plan"}</th>
              <th>{isVi ? "Chia đoạn" : "Splits"}</th>
            </tr>
          </thead>
          <tbody>
            {analysis.tracks.map((tp) => {
              const effMode = modeOverrides[tp.track_id] || tp.mode;
              return (
                <tr key={tp.track_id}>
                  <td className="gs-td-name" title={tp.wav_path}>
                    {tp.track_name}
                  </td>
                  <td>
                    <span className="gs-bus-tag">{tp.bus}</span>
                  </td>
                  <td>
                    <button
                      type="button"
                      className={`gs-mode-btn ${effMode}`}
                      disabled={isBusy}
                      title={`${tp.mode_reason} — Bấm để đổi LUFS / Peak`}
                      onClick={() =>
                        onToggleModeOverride(tp.track_id, effMode === "lufs" ? "peak" : "lufs")
                      }
                    >
                      {effMode === "peak" ? `Peak ${gainConfig.target_peak_db}` : `LUFS ${gainConfig.target_lufs}`}
                    </button>
                  </td>
                  <td className="gs-td-level">
                    <span>{tp.measured_lufs.toFixed(1)} LUFS</span>
                    <span className="gs-td-sub">Pk {tp.measured_peak_db.toFixed(1)} dB</span>
                  </td>
                  <td>
                    <div className="gs-seg-pills">
                      {tp.segments.map((seg, si) => {
                        const cls =
                          seg.gain_db > 0.25 ? "boost" : seg.gain_db < -0.25 ? "cut" : "flat";
                        return (
                          <span
                            key={si}
                            className={`gs-gain-pill ${cls}`}
                            title={`${seg.label} (${seg.start_sec.toFixed(1)}s–${seg.end_sec.toFixed(1)}s) • LUFS ${seg.lufs.toFixed(1)} • Peak ${seg.peak_db.toFixed(1)} dB`}
                          >
                            {seg.label} B{seg.start_bar}: {seg.gain_db >= 0 ? "+" : ""}
                            {seg.gain_db.toFixed(1)} dB
                          </span>
                        );
                      })}
                    </div>
                  </td>
                  <td>
                    <span className={`gs-split-badge ${tp.split_count > 1 ? "multi" : "single"}`}>
                      {tp.split_count > 1
                        ? isVi ? `${tp.split_count} đoạn` : `${tp.split_count} segs`
                        : isVi ? "Nguyên track" : "Whole track"}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Footer Action Bar */}
      <div className="gs-footer-bar">
        <div className="gs-footer-left">
          <label className="gs-inline-check">
            <input
              type="checkbox"
              checked={overwrite}
              onChange={(e) => onSetOverwrite(e.target.checked)}
            />
            <span>{isVi ? "Ghi đè file gốc (tạo .bak)" : "Overwrite original (.bak)"}</span>
          </label>
          {!analysis.native_clip_gain_supported && (
            <span className="gs-warn-note">
              {isVi
                ? "FL Studio: sẽ ghi Marker cấu trúc & xuất bảng dB tham khảo"
                : "FL Studio: writes Song Markers & dB reference table"}
            </span>
          )}
          {lastResult && (
            <span className="gs-done-note" title={lastResult.output_path}>
              {lastResult.note}
            </span>
          )}
        </div>
        <div className="gs-footer-right">
          {lastResult && (
            <>
              <button
                type="button"
                className="win-btn"
                disabled={isBusy}
                onClick={() => onOpenOutputFolder(lastResult.output_path)}
              >
                <FolderOpenIcon size={13} />
                <span>{isVi ? "Mở thư mục" : "Open Folder"}</span>
              </button>
              <button
                type="button"
                className="win-btn"
                disabled={isBusy}
                onClick={() => onOpenInDaw(lastResult.output_path)}
              >
                <ExternalIcon size={13} />
                <span>{isVi ? "Mở bằng DAW" : "Open in DAW"}</span>
              </button>
            </>
          )}
          <button
            type="button"
            className="win-btn win-btn-accent"
            disabled={isBusy}
            onClick={onApplyGainStage}
          >
            <PlayIcon size={12} />
            <span>
              {isBusy
                ? isVi ? "Đang áp dụng..." : "Applying..."
                : isVi ? "Áp dụng Gain-Staging" : "Apply Gain-Staging"}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
};
