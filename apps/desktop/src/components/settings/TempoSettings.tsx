import React from "react";
import { SONG_STRUCTURE_LABELS } from "../../settings/settingsDefaults";
import { VaultLicensePanel } from "./VaultLicensePanel";
import { validateBpmOverride } from "../../settings/settingsValidation";
import { AppSettings, SilenceConfigState } from "../../types";
import { HelpTooltip, SettingRow, ToggleSettingRow } from "./SettingRow";

interface TempoSettingsProps {
  settings: AppSettings;
  projectBpm: number | null;
  detectedBpm: number | null;
  highlightedId: string | null;
  onUpdateSilence: (patch: Partial<SilenceConfigState>, immediate?: boolean) => void;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  onOpenGainStageWorkspace: () => void;
}

export const TempoSettings: React.FC<TempoSettingsProps> = ({
  settings,
  projectBpm,
  detectedBpm,
  highlightedId,
  onUpdateSilence,
  onUpdateSettings,
  onOpenGainStageWorkspace,
}) => {
  const isVi = settings.system.general.language === "vi-VN";
  const s = settings.silence;
  const bpmCheck = validateBpmOverride(s.bpm_override);

  const effectiveSource = bpmCheck.value !== null
    ? isVi ? "Thủ công (Manual Override)" : "Manual Override"
    : projectBpm !== null
    ? isVi ? "Từ Project DAW" : "Project Tempo"
    : detectedBpm !== null
    ? isVi ? "Đo tự động từ Audio" : "Detected from Audio"
    : isVi ? "Chờ nạp Project / Audio" : "Pending Project / Audio";

  const effectiveValue = bpmCheck.value ?? projectBpm ?? detectedBpm;
  const statusKind: "manual" | "ok" | "pending" =
    bpmCheck.value !== null
      ? "manual"
      : projectBpm !== null || detectedBpm !== null
      ? "ok"
      : "pending";
  const precedenceTip = isVi
    ? "Thứ tự ưu tiên: BPM thủ công (20–300) > Tempo gốc của Project (nếu không phải 120/130 mặc định) > Tự động đo từ WAV."
    : "Precedence rule: Valid Manual BPM Override (20–300) > Project Tempo (unless factory default 120/130 with Auto-Detect enabled) > Audio Detection.";

  return (
    <div className="st-cat-stack">
      <div className="st-status-banner">
        <span className={`st-status-dot ${statusKind}`} />
        <span>
          <strong>
            {isVi ? "Nguồn BPM hiệu lực:" : "Effective BPM source:"} {effectiveSource}
            {effectiveValue !== null ? ` (${effectiveValue} BPM)` : ""}
          </strong>
        </span>
        <HelpTooltip text={precedenceTip} />
      </div>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Thiết lập Tempo" : "Tempo Configuration"}</h3>
        <div className="st-param-grid-2">
          <ToggleSettingRow
            id="autoTempo"
            label={isVi ? "Tự đo BPM (khi ở 120 / 130)" : "Auto-detect BPM (120 / 130)"}
            description={
              isVi
                ? "Tự đo BPM từ WAV khi project đang ở tempo mặc định 120 hoặc 130 BPM."
                : "Detects BPM from WAV stems when project is at factory default 120/130 BPM."
            }
            checked={s.auto_tempo}
            highlighted={highlightedId === "autoTempo"}
            onChange={(v) => onUpdateSilence({ auto_tempo: v }, true)}
          />

          <SettingRow
            id="bpmOverride"
            label={isVi ? "BPM thủ công" : "Manual BPM"}
            unit="20–300"
            description={
              isVi
                ? "Hỗ trợ số thập phân (VD 92.5). Để trống để dùng tempo tự động/project."
                : "Supports decimals (e.g. 92.5). Leave blank to use Project or Detected tempo."
            }
            error={bpmCheck.error}
            highlighted={highlightedId === "bpmOverride"}
          >
            <div className="st-inline-actions">
              <input
                type="text"
                inputMode="decimal"
                className={`win-input st-num-input ${bpmCheck.error ? "invalid" : ""}`}
                aria-label="Manual BPM override"
                placeholder={isVi ? "Tự động" : "Auto"}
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
          </SettingRow>
        </div>
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Cấu trúc bài hát & Marker" : "Song Structure & Markers"}</h3>
        <ToggleSettingRow
          id="detectMarkers"
          label={isVi ? "Tự động nhận diện cấu trúc bài hát (Markers)" : "Detect song structure automatically"}
          description={
            isVi
              ? "Phân tích năng lượng & mật độ nhạc cụ để tạo Marker bám ô nhịp khi Sắp xếp Project hoặc Tạo từ Multitrack."
              : "Analyzes multi-stem energy and arrangement density to generate Bar-aligned structure markers during Organize Project and Multitrack Create."
          }
          checked={settings.detectMarkers}
          highlighted={highlightedId === "detectMarkers"}
          onChange={(v) => onUpdateSettings({ detectMarkers: v })}
        />
        <ToggleSettingRow
          id="useHybridMlStructure"
          label={isVi ? "Dùng AI Hybrid ML (v0.4.0) cho cấu trúc bài hát" : "Use Hybrid ML (v0.4.0) for song structure"}
          description={
            isVi
              ? "Kết hợp model ONNX v0.4.0 cục bộ với DSP để tăng độ chính xác nhận diện đoạn & Marker (tự động fallback về DSP nếu tắt hoặc lỗi)."
              : "Combines the bundled ONNX v0.4.0 model with DSP to improve section & marker accuracy (automatically falls back to DSP if disabled or unavailable)."
          }
          checked={settings.useHybridMlStructure}
          highlighted={highlightedId === "useHybridMlStructure"}
          onChange={(v) => onUpdateSettings({ useHybridMlStructure: v })}
        />
        <div className="st-marker-labels-line">
          {SONG_STRUCTURE_LABELS.join(" · ")}
        </div>
        <VaultLicensePanel isVi={isVi} />
        <div style={{ marginTop: 10 }}>
          <button type="button" className="win-btn" onClick={onOpenGainStageWorkspace}>
            {isVi ? "Mở trình chỉnh sửa Marker theo Project →" : "Open Gain-Staging Marker Timeline →"}
          </button>
        </div>
      </section>
    </div>
  );
};
