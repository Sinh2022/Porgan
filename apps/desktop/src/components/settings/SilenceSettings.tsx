import React from "react";
import { SILENCE_PRESETS } from "../../settings/settingsDefaults";
import { validateSilenceConfig } from "../../settings/settingsValidation";
import { AppSettings, SilenceConfigState } from "../../types";
import { AdvancedExpander, SafeNumberInput, SettingRow, ToggleSettingRow } from "./SettingRow";

interface SilenceSettingsProps {
  settings: AppSettings;
  highlightedId: string | null;
  onUpdateSilence: (patch: Partial<SilenceConfigState>, immediate?: boolean) => void;
}

export const SilenceSettings: React.FC<SilenceSettingsProps> = ({
  settings,
  highlightedId,
  onUpdateSilence,
}) => {
  const isVi = settings.system.general.language === "vi-VN";
  const s = settings.silence;
  const errs = validateSilenceConfig(s);

  return (
    <div className="st-cat-stack">
      <section className="st-group">
        <ToggleSettingRow
          id="silenceEnabled"
          label={isVi ? "Bật cắt khoảng im lặng" : "Enable silence cutting"}
          description={
            isVi
              ? "Cắt đoạn im lặng, gom đầu cắt theo Bus, bám Grid và tạo Fade In/Out."
              : "Trim silent gaps, align IN/OUT cuts per Bus, snap to grid, and write native fades."
          }
          checked={s.enabled}
          highlighted={highlightedId === "silenceEnabled"}
          onChange={(v) => onUpdateSilence({ enabled: v }, true)}
        />
      </section>

      <div className={`st-stack-section ${!s.enabled ? "st-disabled-block" : ""}`}>
        <section className="st-group">
          <div className="st-group-head-row">
            <h3 className="st-group-title">{isVi ? "Preset cắt im lặng" : "Presets"}</h3>
            <span className="ws-td-muted" style={{ fontSize: 11.5 }}>
              {s.preset === "custom"
                ? isVi ? "Tùy chỉnh" : "Custom"
                : SILENCE_PRESETS[s.preset]?.desc}
            </span>
          </div>

          <div className="st-segmented-bar" role="group" aria-label={isVi ? "Preset cắt im lặng" : "Silence Presets"}>
            {(["natural", "standard", "tight"] as const).map((key) => {
              const p = SILENCE_PRESETS[key];
              return (
                <button
                  key={key}
                  type="button"
                  disabled={!s.enabled}
                  className={`st-seg-btn ${s.preset === key ? "active" : ""}`}
                  title={p.desc}
                  onClick={() => onUpdateSilence(p.values, true)}
                >
                  {isVi ? p.labelVi : p.label}
                </button>
              );
            })}
          </div>
        </section>

        <section className="st-group" data-setting-id="silenceParams">
          <h3 className="st-group-title">
            {isVi ? "Tham số phát hiện & Fade" : "Detection, Alignment & Fades"}
          </h3>

          <div className="st-param-grid-2">
            <SettingRow
              label={isVi ? "Ngưỡng cắt (Threshold)" : "Threshold"}
              unit="dB"
              description={
                isVi
                  ? "Mức âm sâu hơn (VD -65 dB) bảo toàn đuôi reverb, cymbal và strings nhẹ."
                  : "Lower values (e.g. -65 dB) preserve soft reverb tails, cymbals, and sustained pads."
              }
              error={errs.threshold_db}
              highlighted={highlightedId === "silenceParams"}
            >
              <SafeNumberInput
                value={s.threshold_db}
                min={-96}
                max={-10}
                step={1}
                disabled={!s.enabled}
                ariaLabel="Silence threshold dB"
                onCommit={(v) => onUpdateSilence({ threshold_db: v, preset: "custom" }, false)}
              />
            </SettingRow>

            <SettingRow
              label={isVi ? "Im lặng tối thiểu" : "Min Silence"}
              unit="s"
              description={
                isVi
                  ? "Khoảng nghỉ ngắn hơn giá trị này sẽ không bị cắt."
                  : "Gaps shorter than this duration are preserved."
              }
              error={errs.min_silence_sec}
            >
              <SafeNumberInput
                value={s.min_silence_sec}
                min={0.2}
                max={60}
                step={0.5}
                disabled={!s.enabled}
                ariaLabel="Minimum silence duration seconds"
                onCommit={(v) => onUpdateSilence({ min_silence_sec: v, preset: "custom" }, false)}
              />
            </SettingRow>

            <SettingRow
              label={isVi ? "Gom đầu nhóm (Bus)" : "Group Align"}
              unit="s"
              description={
                isVi
                  ? "Gom điểm IN/OUT của các track cùng Bus. Đặt 0 để tắt."
                  : "Aligns IN/OUT cuts across tracks in the same Bus (0 disables)."
              }
              error={errs.align_window_sec}
            >
              <SafeNumberInput
                value={s.align_window_sec}
                min={0}
                max={30}
                step={0.5}
                disabled={!s.enabled}
                ariaLabel="Group alignment window seconds"
                onCommit={(v) => onUpdateSilence({ align_window_sec: v, preset: "custom" }, false)}
              />
            </SettingRow>

            <SettingRow
              label={isVi ? "Bám Grid" : "Grid Snap"}
              description={
                isVi
                  ? "IN lùi floor, OUT tiến ceil theo ô nhịp/phách."
                  : "Quantizes IN (floor) and OUT (ceil) to musical grid."
              }
            >
              <select
                className="win-select"
                aria-label="Musical grid snap"
                disabled={!s.enabled}
                value={s.grid_snap}
                onChange={(e) =>
                  onUpdateSilence(
                    { grid_snap: e.target.value as SilenceConfigState["grid_snap"], preset: "custom" },
                    true
                  )
                }
              >
                <option value="bar">1 Bar</option>
                <option value="half_bar">1/2 Bar</option>
                <option value="beat">1 Beat</option>
                <option value="half_beat">1/2 Beat</option>
                <option value="off">{isVi ? "Tự do (Off)" : "Off"}</option>
              </select>
            </SettingRow>

            <SettingRow label="Fade-in" unit="ms" error={errs.fade_in_ms}>
              <SafeNumberInput
                value={s.fade_in_ms}
                min={0}
                max={2000}
                step={5}
                disabled={!s.enabled}
                ariaLabel="Fade-in ms"
                onCommit={(v) => onUpdateSilence({ fade_in_ms: v, preset: "custom" }, false)}
              />
            </SettingRow>

            <SettingRow label="Fade-out" unit="ms" error={errs.fade_out_ms}>
              <SafeNumberInput
                value={s.fade_out_ms}
                min={0}
                max={2000}
                step={5}
                disabled={!s.enabled}
                ariaLabel="Fade-out ms"
                onCommit={(v) => onUpdateSilence({ fade_out_ms: v, preset: "custom" }, false)}
              />
            </SettingRow>
          </div>
        </section>

        <AdvancedExpander
          title={isVi ? "Nâng cao: Đệm biên cắt (Padding)" : "Advanced: Cut Boundary Padding"}
          summary={`Pre ${s.pad_pre_sec}s • Post ${s.pad_post_sec}s`}
        >
          <div className="st-param-grid-2">
            <SettingRow
              id="silencePadding"
              label="Pre-pad"
              unit="s"
              description={
                isVi
                  ? "Giữ thêm khoảng audio trước transient vào (pad_pre_sec)."
                  : "Margin preserved before active onset (pad_pre_sec)."
              }
              error={errs.pad_pre_sec}
              highlighted={highlightedId === "silencePadding"}
            >
              <SafeNumberInput
                value={s.pad_pre_sec}
                min={0}
                max={1.0}
                step={0.01}
                disabled={!s.enabled}
                ariaLabel="Pre-cut padding seconds"
                onCommit={(v) => onUpdateSilence({ pad_pre_sec: v }, false)}
              />
            </SettingRow>

            <SettingRow
              label="Post-pad"
              unit="s"
              description={
                isVi
                  ? "Giữ thêm khoảng đuôi âm thanh sau điểm kết thúc (pad_post_sec)."
                  : "Tail margin preserved after activity ends (pad_post_sec)."
              }
              error={errs.pad_post_sec}
            >
              <SafeNumberInput
                value={s.pad_post_sec}
                min={0}
                max={2.0}
                step={0.05}
                disabled={!s.enabled}
                ariaLabel="Post-cut padding seconds"
                onCommit={(v) => onUpdateSilence({ pad_post_sec: v }, false)}
              />
            </SettingRow>
          </div>
        </AdvancedExpander>
      </div>
    </div>
  );
};
