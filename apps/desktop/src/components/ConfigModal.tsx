import React, { useRef } from "react";
import { useModalFocusTrap } from "../hooks/useModalFocusTrap";
import { SILENCE_PRESETS } from "../settings/settingsDefaults";
import { validateBpmOverride } from "../settings/settingsValidation";
import {
  AppSettings,
  LanguageCode,
  SettingsCategoryId,
  SilenceConfigState,
} from "../types";
import { ClearIcon, SlidersIcon } from "./Icons";

interface ConfigModalProps {
  open: boolean;
  lang?: LanguageCode;
  mode: "existing" | "multitrack";
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>, opts?: { immediate?: boolean }) => void;
  onUpdateSilence: (patch: Partial<SilenceConfigState>, immediate?: boolean) => void;
  onOpenSettingsCategory: (category: SettingsCategoryId) => void;
  onClose: () => void;
}

const QuickToggleRow: React.FC<{
  label: string;
  hint?: string;
  dangerHint?: boolean;
  checked: boolean;
  onChange: (v: boolean) => void;
}> = ({ label, hint, dangerHint, checked, onChange }) => (
  <label className="win-toggle-row">
    <div className="win-toggle-text">
      <span className="win-toggle-label">{label}</span>
      {hint && (
        <span className={`win-toggle-hint ${dangerHint ? "warn-text" : ""}`}>{hint}</span>
      )}
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={`win-switch ${checked ? "on" : ""}`}
      onClick={() => onChange(!checked)}
    >
      <span className="win-switch-thumb" />
    </button>
  </label>
);

export const ConfigModal: React.FC<ConfigModalProps> = ({
  open,
  lang = "en-US",
  mode,
  settings,
  onUpdateSettings,
  onUpdateSilence,
  onOpenSettingsCategory,
  onClose,
}) => {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const s = settings.silence;
  const isVi = lang === "vi-VN";
  const bpmCheck = validateBpmOverride(s.bpm_override);
  const enabledBusCount = (settings.busConfigs || []).filter((b) => b.enabled !== false).length;

  useModalFocusTrap(open, dialogRef, onClose, { initialFocusRef: closeBtnRef });

  if (!open) return null;

  const jumpTo = (cat: SettingsCategoryId) => {
    onClose();
    onOpenSettingsCategory(cat);
  };

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="cfg-modal cfg-modal-compact"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? "Cấu hình nhanh" : "Quick Settings"}
      >
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <SlidersIcon size={15} className="cfg-title-icon" />
            <h3 className="cfg-title">{isVi ? "Cấu hình nhanh" : "Quick Settings"}</h3>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="win-icon-btn"
            onClick={onClose}
            aria-label={isVi ? "Đóng" : "Close"}
            title="Esc"
          >
            <ClearIcon size={12} />
          </button>
        </div>

        <div className="cfg-body">
          {/* Tempo & Silence Quick Controls */}
          <div className="cfg-group">
            <div className="cfg-bus-head">
              <div className="insp-section-title">
                {isVi ? "Tempo & Cắt im lặng" : "Tempo & Silence Cutting"}
              </div>
              <button
                type="button"
                className="win-link-btn"
                onClick={() => jumpTo("silence")}
              >
                {isVi ? "Chi tiết trong Cài đặt →" : "Full Silence Settings →"}
              </button>
            </div>

            <div className="cfg-grid-2">
              <div>
                <label className="win-field-label" htmlFor="cfg-bpm-input">
                  {isVi ? "BPM thủ công (20–300)" : "Manual BPM (20–300)"}
                </label>
                <div className="st-inline-actions">
                  <input
                    id="cfg-bpm-input"
                    className={`win-input ${!bpmCheck.valid ? "invalid" : ""}`}
                    placeholder={isVi ? "Tự động đo" : "Auto-detect"}
                    value={s.bpm_override}
                    onChange={(e) => onUpdateSilence({ bpm_override: e.target.value }, false)}
                  />
                  {s.bpm_override.trim() !== "" && (
                    <button
                      type="button"
                      className="win-btn compact"
                      onClick={() => onUpdateSilence({ bpm_override: "" }, true)}
                    >
                      {isVi ? "Xóa" : "Clear"}
                    </button>
                  )}
                </div>
                {!bpmCheck.valid && <div className="cfg-inline-warn">{bpmCheck.error}</div>}
              </div>

              <div>
                <label className="win-field-label" htmlFor="cfg-grid-select">
                  {isVi ? "Bám Grid" : "Grid Snap"}
                </label>
                <select
                  id="cfg-grid-select"
                  className="win-select"
                  value={s.grid_snap}
                  disabled={!s.enabled}
                  onChange={(e) =>
                    onUpdateSilence(
                      { grid_snap: e.target.value as SilenceConfigState["grid_snap"], preset: "custom" },
                      true
                    )
                  }
                >
                  <option value="bar">{isVi ? "1 Bar (Ô nhịp)" : "1 Bar"}</option>
                  <option value="half_bar">1/2 Bar</option>
                  <option value="beat">{isVi ? "1 Beat (Phách)" : "1 Beat"}</option>
                  <option value="half_beat">1/2 Beat</option>
                  <option value="off">{isVi ? "Tắt (Tự do)" : "Off (Free)"}</option>
                </select>
              </div>
            </div>

            <QuickToggleRow
              label={
                isVi
                  ? "Cắt khoảng im lặng & tạo Fade In/Out"
                  : "Cut silence & create native Fade In/Out"
              }
              checked={s.enabled}
              onChange={(v) => onUpdateSilence({ enabled: v }, true)}
            />

            <div className={`cfg-preset-grid ${!s.enabled ? "disabled" : ""}`}>
              {(["natural", "standard", "tight"] as const).map((key) => {
                const p = SILENCE_PRESETS[key];
                return (
                  <button
                    key={key}
                    type="button"
                    disabled={!s.enabled}
                    className={`cfg-preset-card ${s.preset === key ? "active" : ""}`}
                    onClick={() => onUpdateSilence(p.values, true)}
                  >
                    <span className="cfg-preset-name">{isVi ? p.labelVi : p.label}</span>
                    <span className="cfg-preset-desc">{p.desc}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Workflow & Safety Shortcuts */}
          <div className="cfg-group">
            <div className="cfg-bus-head">
              <div className="insp-section-title">
                {isVi ? "Luồng xử lý & An toàn" : "Workflow & Safety"}
              </div>
              <button
                type="button"
                className="win-link-btn"
                onClick={() => jumpTo("buses")}
              >
                {isVi ? `Quản lý ${enabledBusCount} Bus →` : `Manage ${enabledBusCount} Buses →`}
              </button>
            </div>

            <QuickToggleRow
              label={isVi ? "Đồng bộ màu track con theo Bus" : "Sync child-track colors with Bus"}
              checked={settings.colorChildren}
              onChange={(v) => onUpdateSettings({ colorChildren: v }, { immediate: true })}
            />
            <QuickToggleRow
              label={isVi ? "Tự động tạo Marker cấu trúc bài nhạc" : "Auto-detect Song Structure Markers"}
              checked={settings.detectMarkers}
              onChange={(v) => onUpdateSettings({ detectMarkers: v }, { immediate: true })}
            />
            <QuickToggleRow
              label={isVi ? "Dùng AI Hybrid ML (v0.4.0) cho cấu trúc" : "Use Hybrid ML (v0.4.0) for structure"}
              checked={settings.useHybridMlStructure}
              onChange={(v) => onUpdateSettings({ useHybridMlStructure: v }, { immediate: true })}
            />
            <QuickToggleRow
              label={isVi ? "Gom Vocal vào VOCAL BUS" : "Group Vocals into VOCAL BUS"}
              checked={settings.groupVocals}
              onChange={(v) => onUpdateSettings({ groupVocals: v }, { immediate: true })}
            />
            {mode === "existing" ? (
              <QuickToggleRow
                label={isVi ? "Ghi đè file project gốc (.bak)" : "Overwrite original project (.bak)"}
                dangerHint={settings.overwriteExisting}
                checked={settings.overwriteExisting}
                onChange={(v) => onUpdateSettings({ overwriteExisting: v }, { immediate: true })}
              />
            ) : (
              <div className="st-quick-link-row">
                <span>
                  {isVi
                    ? `Đang chọn ${settings.mtTargetDaws.length} DAW đích • Copy WAV: ${settings.mtCopyAudio ? "Bật" : "Tắt"}`
                    : `${settings.mtTargetDaws.length} target DAW(s) • Copy WAV: ${settings.mtCopyAudio ? "On" : "Off"}`}
                </span>
                <button
                  type="button"
                  className="win-link-btn"
                  onClick={() => jumpTo("dawExport")}
                >
                  {isVi ? "Chỉnh DAW & Xuất →" : "DAW & Export →"}
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="cfg-footer">
          <button
            type="button"
            className="win-btn subtle"
            onClick={() => jumpTo("general")}
          >
            {isVi ? "Mở Trung tâm Cài đặt" : "Open Full Settings"}
          </button>
          <button type="button" className="win-btn accent" onClick={onClose}>
            {isVi ? "Xong" : "Done"}
          </button>
        </div>
      </div>
    </div>
  );
};
