import React, { useMemo, useState } from "react";
import { validateGainStageConfig } from "../settings/settingsValidation";
import {
  GainStageAnalysis,
  GainStageConfigState,
  GainStageRunResult,
  LanguageCode,
  RecentItem,
  SongSection,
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
];

const SECTION_COLORS: Record<string, string> = {
  INTRO: "#64748B",
  VERSE: "#38BDF8",
  PRE: "#A78BFA",
  CHORUS: "#F97316",
  POST: "#FBBF24",
  BRIDGE: "#EC4899",
  "FINAL CHORUS": "#EF4444",
  OUTRO: "#6366F1",
};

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
  onApplyGainStage,
  onOpenOutputFolder,
  onOpenInDaw,
  onOpenAdvancedSettings,
  onCloseProject,
  onOpenSourceFolder,
}) => {
  const [newMarkerBar, setNewMarkerBar] = useState("1");
  const [newMarkerLabel, setNewMarkerLabel] = useState("VERSE");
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
      <div className="empty-state">
        <div className="win-card hero-drop-card">
          <div className="hero-icon-badge">
            <MeterIcon size={26} />
          </div>
          <h1 className="hero-title">Auto Gain-Staging &amp; Song Structure</h1>
          <p className="hero-desc">
            {isVi ? (
              <>
                Kéo thả hoặc chọn file Project DAW (<code>.npr</code>, <code>.cpr</code>, <code>.rpp</code>, <code>.als</code>, <code>.dawproject</code>, <code>.tracktionedit</code>, <code>.ardour</code>) để nhận diện cấu trúc bài nhạc và cân chỉnh Clip Gain chuẩn <strong>0 VU = -18 LUFS</strong> / <strong>Peak -8 dBFS</strong>.
              </>
            ) : (
              <>
                Drop or select a DAW Project (<code>.npr</code>, <code>.cpr</code>, <code>.rpp</code>, <code>.als</code>, <code>.dawproject</code>, <code>.tracktionedit</code>, <code>.ardour</code>) to detect song structure markers and apply 8-bar Clip Gain calibrated to <strong>0 VU = -18 LUFS</strong> / <strong>Peak -8 dBFS</strong>.
              </>
            )}
          </p>
          <div className="hero-actions">
            <button
              type="button"
              className="win-btn accent lg"
              disabled={isBusy}
              onClick={onBrowseProject}
            >
              <MeterIcon size={15} />
              <span>{isVi ? "Chọn file Project DAW..." : "Choose DAW Project..."}</span>
            </button>
          </div>
        </div>

        {supportedRecent.length > 0 && (
          <div>
            <div className="section-heading">
              {isVi ? "Mở nhanh Project gần đây" : "Quick Open Recent Project"}
            </div>
            <div className="recent-grid">
              {supportedRecent.slice(0, 4).map((r) => {
                const targetPath = r.output_path || r.path;
                return (
                  <button
                    key={targetPath}
                    type="button"
                    className="win-card recent-card"
                    disabled={isBusy}
                    onClick={() => onLoadProject(targetPath)}
                    title={targetPath}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="recent-title">{r.title}</div>
                      <div className="recent-sub">{r.subtitle}</div>
                    </div>
                    <span className="win-pill">{r.timestamp}</span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    );
  }

  const totalDur = Math.max(1, analysis.duration_sec || 1);
  const splitTracksCount = analysis.tracks.filter((t) => t.split_count > 1).length;
  const totalClipsCount = analysis.tracks.reduce((acc, t) => acc + t.split_count, 0);

  const handleLabelChange = (idx: number, label: string) => {
    const next = analysis.sections.map((s, i) =>
      i === idx ? { ...s, label, color_hex: SECTION_COLORS[label] || s.color_hex } : s
    );
    onUpdateSections(next);
  };

  const handleBarChange = (idx: number, barVal: number) => {
    if (Number.isNaN(barVal) || barVal < 1) return;
    const bps = analysis.bpm / 60.0;
    const tsParts = (analysis.time_sig || "4/4").split("/");
    const num = Math.max(1, Number(tsParts[0]) || 4);
    const den = Math.max(1, Number(tsParts[1]) || 4);
    const barSec = (1.0 / bps) * num * (4.0 / den);
    const next = analysis.sections
      .map((s, i) => (i === idx ? { ...s, start_bar: barVal, start_sec: (barVal - 1) * barSec } : s))
      .sort((a, b) => a.start_bar - b.start_bar);
    for (let i = 0; i < next.length - 1; i++) {
      next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
    }
    onUpdateSections(next);
  };

  const handleRemoveSection = (idx: number) => {
    if (analysis.sections.length <= 1) return;
    const next = analysis.sections.filter((_, i) => i !== idx);
    for (let i = 0; i < next.length - 1; i++) {
      next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
    }
    onUpdateSections(next);
  };

  const handleAddSection = () => {
    const sb = Math.max(1, parseInt(newMarkerBar, 10) || 1);
    const bps = analysis.bpm / 60.0;
    const tsParts = (analysis.time_sig || "4/4").split("/");
    const num = Math.max(1, Number(tsParts[0]) || 4);
    const den = Math.max(1, Number(tsParts[1]) || 4);
    const barSec = (1.0 / bps) * num * (4.0 / den);
    const added: SongSection = {
      label: newMarkerLabel,
      start_bar: sb,
      end_bar: sb + 8,
      start_sec: (sb - 1) * barSec,
      end_sec: (sb + 7) * barSec,
      color_hex: SECTION_COLORS[newMarkerLabel] || "#64748B",
    };
    const next = [...analysis.sections.filter((s) => s.start_bar !== sb), added].sort(
      (a, b) => a.start_bar - b.start_bar
    );
    for (let i = 0; i < next.length - 1; i++) {
      next[i] = { ...next[i], end_bar: next[i + 1].start_bar, end_sec: next[i + 1].start_sec };
    }
    onUpdateSections(next);
  };

  return (
    <div className="gs-workspace">
      {/* Header Bar (Unified with Organize & Multitrack) */}
      <div className="win-card stage-import-bar">
        <div className="preview-header-main">
          <div className="preview-title-block">
            <div className="preview-title-row">
              <h2 className="preview-title" title={analysis.path}>
                {analysis.project_name}
              </h2>
              <span className="win-pill accent">{analysis.daw}</span>
              <span className="win-pill success">{analysis.bpm} BPM</span>
              <span className="win-pill">{analysis.time_sig}</span>
              <span className="win-pill">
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

        <div className="gs-timeline-bar">
          {analysis.sections.map((sec, idx) => {
            const wPct = Math.max(4, ((sec.end_sec - sec.start_sec) / totalDur) * 100);
            return (
              <div
                key={`${sec.start_bar}_${idx}`}
                className="gs-timeline-seg"
                style={{
                  width: `${wPct}%`,
                  backgroundColor: `${sec.color_hex}33`,
                  borderColor: sec.color_hex,
                }}
                title={`${sec.label} • Bar ${sec.start_bar}..${sec.end_bar} (${sec.start_sec.toFixed(1)}s–${sec.end_sec.toFixed(1)}s)`}
              >
                <span className="gs-timeline-lbl" style={{ color: sec.color_hex }}>
                  {sec.label}
                </span>
                <span className="gs-timeline-barnum">B{sec.start_bar}</span>
              </div>
            );
          })}
        </div>

        <div className="gs-marker-chips">
          {analysis.sections.map((sec, idx) => (
            <div key={`${sec.start_bar}_${idx}_edit`} className="gs-marker-chip" style={{ borderColor: `${sec.color_hex}66` }}>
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
              <span className="gs-marker-bar-lbl">Bar</span>
              <input
                type="number"
                min={1}
                className="gs-marker-bar-input"
                value={sec.start_bar}
                onChange={(e) => handleBarChange(idx, parseInt(e.target.value, 10))}
              />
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
          ))}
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
