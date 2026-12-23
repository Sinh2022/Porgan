import React from "react";
import { invoke } from "@tauri-apps/api/core";
import { SUPPORTED_LANGUAGES } from "../../i18n/locales";
import { AppSettings, DensityMode, LanguageCode, SystemSettings, ThemeMode } from "../../types";
import { SettingRow, ToggleSettingRow } from "./SettingRow";

interface GeneralSettingsProps {
  settings: AppSettings;
  highlightedId: string | null;
  onUpdateSettings: (patch: Partial<AppSettings>, opts?: { immediate?: boolean }) => void;
  onUpdateSystem: (
    updater: (prev: SystemSettings) => SystemSettings,
    opts?: { immediate?: boolean }
  ) => void;
  onTestSound: () => void;
}

export const GeneralSettings: React.FC<GeneralSettingsProps> = ({
  settings,
  highlightedId,
  onUpdateSettings,
  onUpdateSystem,
  onTestSound,
}) => {
  const sys = settings.system;
  const isVi = sys.general.language === "vi-VN";

  const updateGen = (patch: Partial<SystemSettings["general"]>, immediate = true) => {
    onUpdateSystem(
      (prev) => ({ ...prev, general: { ...prev.general, ...patch } }),
      { immediate }
    );
  };

  const updateNotif = (patch: Partial<SystemSettings["notifications"]>) => {
    onUpdateSystem(
      (prev) => ({ ...prev, notifications: { ...prev.notifications, ...patch } }),
      { immediate: true }
    );
  };

  return (
    <div className="st-cat-stack">
      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Luồng làm việc" : "Workflow"}</h3>
        <ToggleSettingRow
          id="quickRunOnDrop"
          label={isVi ? "Chạy ngay khi kéo thả" : "Quick Run on drop"}
          description={
            isVi
              ? "Bỏ qua Bus Preview Board và xử lý ngay khi thả file."
              : "Skips Bus Preview Board and exports immediately on drop."
          }
          checked={settings.quickRunOnDrop}
          dangerHint
          highlighted={highlightedId === "quickRunOnDrop"}
          onChange={(v) => onUpdateSettings({ quickRunOnDrop: v })}
        />
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Ngôn ngữ & Giao diện" : "Language & Appearance"}</h3>
        <div className="st-param-grid-2">
          <SettingRow
            id="language"
            label={isVi ? "Ngôn ngữ" : "Language"}
            highlighted={highlightedId === "language"}
          >
            <select
              className="win-select st-lang-select"
              aria-label="Language"
              value={sys.general.language}
              onChange={(e) => updateGen({ language: e.target.value as LanguageCode })}
            >
              {SUPPORTED_LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.nativeName}
                </option>
              ))}
            </select>
          </SettingRow>

          <SettingRow
            id="theme"
            label="Theme"
            highlighted={highlightedId === "theme"}
          >
            <div className="io-radio-pills">
              {(["dark", "light", "system"] as ThemeMode[]).map((th) => (
                <label
                  key={th}
                  className={`io-radio-pill ${sys.general.theme === th ? "active" : ""}`}
                >
                  <input
                    type="radio"
                    name="st-theme"
                    checked={sys.general.theme === th}
                    onChange={() => updateGen({ theme: th })}
                  />
                  <span>
                    {th === "dark"
                      ? isVi ? "Tối" : "Dark"
                      : th === "light"
                      ? isVi ? "Sáng" : "Light"
                      : isVi ? "Hệ thống" : "System"}
                  </span>
                </label>
              ))}
            </div>
          </SettingRow>

          <SettingRow
            id="density"
            label={isVi ? "Mật độ giao diện" : "Interface Density"}
            highlighted={highlightedId === "density"}
          >
            <div className="io-radio-pills">
              {(["compact", "comfortable"] as DensityMode[]).map((d) => (
                <label
                  key={d}
                  className={`io-radio-pill ${(sys.general.density || "compact") === d ? "active" : ""}`}
                >
                  <input
                    type="radio"
                    name="st-density"
                    checked={(sys.general.density || "compact") === d}
                    onChange={() => updateGen({ density: d })}
                  />
                  <span>
                    {d === "compact"
                      ? isVi ? "Gọn (Compact)" : "Compact"
                      : isVi ? "Thoáng (Comfortable)" : "Comfortable"}
                  </span>
                </label>
              ))}
            </div>
          </SettingRow>

          <SettingRow
            label={isVi ? "Độ trong suốt" : "Transparency"}
            unit={`${sys.general.transparency}%`}
          >
            <input
              type="range"
              min={0}
              max={50}
              step={5}
              aria-label="Window Transparency"
              value={sys.general.transparency}
              onChange={(e) => updateGen({ transparency: Number(e.target.value) }, false)}
              className="io-slider"
            />
          </SettingRow>

          <ToggleSettingRow
            label={isVi ? "Tắt hiệu ứng động" : "Disable animations"}
            checked={sys.general.disableAnimations}
            onChange={(v) => updateGen({ disableAnimations: v })}
          />
        </div>
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Hệ thống & Cửa sổ" : "Window & Startup"}</h3>
        <ToggleSettingRow
          id="startupTray"
          label={isVi ? "Khởi động cùng Windows" : "Launch at startup"}
          checked={sys.general.launchAtStartup}
          highlighted={highlightedId === "startupTray"}
          onChange={(v) => {
            updateGen({ launchAtStartup: v });
            invoke("set_startup_enabled", { enabled: v }).catch(() => {});
          }}
        />
        <ToggleSettingRow
          label={isVi ? "Thu nhỏ xuống Tray khi đóng" : "Minimize to tray on close"}
          checked={sys.general.minimizeToTray}
          onChange={(v) => {
            updateGen({ minimizeToTray: v });
            invoke("set_runtime_prefs", {
              minimizeToTray: v,
              rememberBounds: sys.general.rememberWindowBounds,
            }).catch(() => {});
          }}
        />
        <ToggleSettingRow
          label={isVi ? "Nhớ vị trí & kích thước cửa sổ" : "Remember window bounds"}
          checked={sys.general.rememberWindowBounds}
          onChange={(v) => {
            updateGen({ rememberWindowBounds: v });
            invoke("set_runtime_prefs", {
              minimizeToTray: sys.general.minimizeToTray,
              rememberBounds: v,
            }).catch(() => {});
          }}
        />
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Thông báo & Âm thanh" : "Notifications & Silent Mode"}</h3>
        <ToggleSettingRow
          id="notifications"
          label={isVi ? "Bật chế độ Im lặng (Silent Mode)" : "Enable Silent Mode"}
          description={
            isVi
              ? "Tắt toàn bộ banner kết quả và âm thanh phản hồi khi đang thu âm hoặc mix."
              : "Suppress result banners and completion/error tones during critical studio work."
          }
          checked={sys.notifications.silentMode}
          highlighted={highlightedId === "notifications"}
          onChange={(v) => updateNotif({ silentMode: v })}
        />
        <ToggleSettingRow
          label={isVi ? "Hiện banner kết quả xử lý" : "Show result notification banners"}
          description={
            isVi
              ? "Hiển thị thanh tóm tắt kèm nút mở nhanh file DAW sau khi xuất xong."
              : "Display a compact summary banner with quick Explorer links after export."
          }
          checked={sys.notifications.showTrayNotifications}
          disabled={sys.notifications.silentMode}
          onChange={(v) => updateNotif({ showTrayNotifications: v })}
        />
        <SettingRow
          label={isVi ? "Âm thanh phản hồi hoàn tất / lỗi" : "Play completion and error tones"}
          description={
            isVi
              ? "Phát âm báo nhẹ khi xử lý xong hoặc khi gặp lỗi."
              : "Play a subtle WebAudio chime when tasks finish or fail."
          }
        >
          <div className="st-inline-actions">
            <button type="button" className="win-btn compact" onClick={onTestSound}>
              {isVi ? "Nghe thử" : "Test Sound"}
            </button>
            <button
              type="button"
              role="switch"
              aria-checked={sys.notifications.playSounds}
              disabled={sys.notifications.silentMode}
              className={`win-switch ${sys.notifications.playSounds ? "on" : ""}`}
              onClick={() => updateNotif({ playSounds: !sys.notifications.playSounds })}
            >
              <span className="win-switch-thumb" />
            </button>
          </div>
        </SettingRow>
      </section>
    </div>
  );
};
