import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import { DAW_CAPABILITIES } from "../../settings/dawCapabilities";
import { AppSettings, GitHubReportKind, LogEntry, SaveStatus, SystemSettings } from "../../types";
import { ResetIcon } from "../Icons";

interface DiagnosticsSettingsProps {
  settings: AppSettings;
  engineVersion: string;
  saveStatus: SaveStatus;
  saveError: string | null;
  lastSavedAt: string | null;
  hasPrevSettings: boolean;
  logs: LogEntry[];
  highlightedId: string | null;
  onImportSettings: (
    raw: unknown
  ) => { ok: true; warnings: string[] } | { ok: false; error: string };
  onRestorePrevious: () => Promise<{ ok: boolean; error?: string }>;
  onResetAll: (preserveRecent: boolean) => void;
  onUpdateSystem: (
    updater: (prev: SystemSettings) => SystemSettings,
    opts?: { immediate?: boolean }
  ) => void;
  onOpenReportModal: (kind: GitHubReportKind) => void;
  onOpenOnboarding: () => void;
}

interface AppDiagnosticsInfo {
  app_version: string;
  os: string;
  settings_path: string;
  logs_dir: string;
  engine_available: boolean;
  engine_path?: string | null;
  has_previous_settings: boolean;
}

export const DiagnosticsSettings: React.FC<DiagnosticsSettingsProps> = ({
  settings,
  engineVersion,
  saveStatus,
  saveError,
  lastSavedAt,
  hasPrevSettings,
  logs,
  highlightedId,
  onImportSettings,
  onRestorePrevious,
  onResetAll,
  onUpdateSystem,
  onOpenReportModal,
  onOpenOnboarding,
}) => {
  const isVi = settings.system.general.language === "vi-VN";
  const [diag, setDiag] = useState<AppDiagnosticsInfo | null>(null);
  const [ghStatus, setGhStatus] = useState<{ mode: string; direct_enabled: boolean; repo: string } | null>(null);
  const [showToken, setShowToken] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [confirmResetAll, setConfirmResetAll] = useState(false);

  useEffect(() => {
    invoke<AppDiagnosticsInfo>("get_app_diagnostics").then(setDiag).catch(() => {});
  }, [lastSavedAt, hasPrevSettings]);

  useEffect(() => {
    invoke<{ mode: string; direct_enabled: boolean; repo: string }>("get_github_status", {
      token: settings.system.privacy.githubToken || null,
    })
      .then(setGhStatus)
      .catch(() => {});
  }, [settings.system.privacy.githubToken]);

  const handleExportSettings = async () => {
    try {
      const target = await saveDialog({
        defaultPath: "porgan-settings.json",
        filters: [{ name: "JSON", extensions: ["json"] }],
        title: isVi ? "Xuất cấu hình Porgan" : "Export Porgan Settings",
      });
      if (typeof target !== "string" || !target) return;
      await invoke("export_settings_file", { path: target, settings });
      setFeedback({
        kind: "ok",
        text: isVi ? `Đã xuất cấu hình ra: ${target}` : `Settings exported to: ${target}`,
      });
    } catch (e) {
      setFeedback({ kind: "err", text: String(e) });
    }
  };

  const handleImportSettings = async () => {
    try {
      const selected = await openDialog({
        multiple: false,
        filters: [{ name: "JSON", extensions: ["json"] }],
        title: isVi ? "Nhập cấu hình Porgan" : "Import Porgan Settings",
      });
      if (typeof selected !== "string" || !selected) return;
      const data = await invoke<unknown>("import_settings_file", { path: selected });
      const res = onImportSettings(data);
      if (!res.ok) {
        setFeedback({ kind: "err", text: res.error });
      } else {
        setFeedback({
          kind: "ok",
          text:
            res.warnings.length > 0
              ? `Imported with notes: ${res.warnings.join(" ")}`
              : isVi
              ? "Đã nhập và kiểm tra cấu hình thành công."
              : "Settings validated and imported successfully.",
        });
      }
    } catch (e) {
      setFeedback({ kind: "err", text: String(e) });
    }
  };

  const handleRestorePrev = async () => {
    const res = await onRestorePrevious();
    if (res.ok) {
      setFeedback({
        kind: "ok",
        text: isVi
          ? "Đã khôi phục cấu hình từ bản sao lưu trước đó."
          : "Restored previous settings snapshot.",
      });
    } else {
      setFeedback({ kind: "err", text: res.error || "Restore failed." });
    }
  };

  const handleExportDiagnostics = async () => {
    try {
      const target = await saveDialog({
        defaultPath: "porgan-diagnostics-bundle.json",
        filters: [{ name: "JSON", extensions: ["json"] }],
        title: isVi ? "Xuất gói chẩn đoán (đã ẩn danh)" : "Export Sanitized Diagnostics Bundle",
      });
      if (typeof target !== "string" || !target) return;

      const sanitizedSettings = {
        schemaVersion: settings.schemaVersion,
        quickRunOnDrop: settings.quickRunOnDrop,
        colorChildren: settings.colorChildren,
        groupVocals: settings.groupVocals,
        overwriteExisting: settings.overwriteExisting,
        detectMarkers: settings.detectMarkers,
        useHybridMlStructure: settings.useHybridMlStructure,
        mtCreateSubfolder: settings.mtCreateSubfolder,
        mtCopyAudio: settings.mtCopyAudio,
        mtTargetDaws: settings.mtTargetDaws,
        silence: settings.silence,
        gainstage: settings.gainstage,
        language: settings.system.general.language,
        theme: settings.system.general.theme,
        proxyMode: settings.system.network.proxyMode,
        busCount: settings.busConfigs?.length ?? 0,
      };

      const bundle = {
        generated_at: new Date().toISOString(),
        app_version: diag?.app_version || "2.2.0",
        engine_version: engineVersion || "2.2.0",
        os: diag?.os || "windows",
        engine_available: diag?.engine_available ?? true,
        save_status: saveStatus,
        save_error: saveError,
        settings_summary: sanitizedSettings,
        daw_capabilities: DAW_CAPABILITIES.map((d) => ({
          id: d.id,
          ext: d.ext,
          writable: d.writable,
          silenceFades: d.silenceFades,
          gainStage: d.gainStage,
        })),
        recent_logs: logs.slice(-80).map((l) => `[${l.time}] [${l.level.toUpperCase()}] ${l.text}`),
      };

      await invoke("export_diagnostics_bundle", { path: target, bundle });
      setFeedback({
        kind: "ok",
        text: isVi
          ? `Đã xuất gói chẩn đoán (không chứa file audio hay token): ${target}`
          : `Sanitized diagnostics bundle saved to: ${target}`,
      });
    } catch (e) {
      setFeedback({ kind: "err", text: String(e) });
    }
  };

  const handleClearCache = async () => {
    try {
      const res = await invoke<{ deleted_files: number; freed_bytes: number }>("clear_app_cache");
      const kb = (res.freed_bytes / 1024).toFixed(1);
      setFeedback({
        kind: "ok",
        text: isVi
          ? `Đã dọn ${res.deleted_files} file tạm (${kb} KB).`
          : `Cleared ${res.deleted_files} temporary file(s) (${kb} KB).`,
      });
    } catch (e) {
      setFeedback({ kind: "err", text: String(e) });
    }
  };

  return (
    <div
      className={`st-cat-stack ${highlightedId === "diagnosticsBundle" ? "st-row-highlight" : ""}`}
      data-setting-id="diagnosticsBundle"
    >
      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Phiên bản & Lưu trữ" : "Runtime & Storage"}</h3>
        <div className="st-kv-table">
          <div className="st-kv-row">
            <span>App</span>
            <span className="mono-path num">v{diag?.app_version || "2.2.0"}</span>
          </div>
          <div className="st-kv-row">
            <span>Engine</span>
            <span className="mono-path num">
              v{engineVersion || "2.2.0"} ({diag?.engine_available ? "OK" : "Missing"})
            </span>
          </div>
          <div className="st-kv-row">
            <span>Settings</span>
            <span className="mono-path" title={diag?.settings_path || "settings.json"}>
              {diag?.settings_path || "settings.json"}
            </span>
          </div>
        </div>
        {saveError && <div className="st-inline-err">{saveError}</div>}
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Nhập / Xuất & Khôi phục cấu hình" : "Import, Export & Rollback"}</h3>
        <div className="io-btn-row">
          <button type="button" className="win-btn" onClick={handleExportSettings}>
            {isVi ? "Xuất cấu hình (.json)" : "Export Settings (.json)"}
          </button>
          <button type="button" className="win-btn" onClick={handleImportSettings}>
            {isVi ? "Nhập cấu hình (.json)" : "Import Settings (.json)"}
          </button>
          <button
            type="button"
            className="win-btn"
            disabled={!hasPrevSettings}
            onClick={handleRestorePrev}
            title={
              isVi
                ? "Khôi phục bản settings.json.prev trước khi thay đổi/nhập gần nhất"
                : "Restore previous settings snapshot (settings.json.prev)"
            }
          >
            {isVi ? "Khôi phục bản trước" : "Restore previous settings"}
          </button>
          <button type="button" className="win-btn" onClick={handleExportDiagnostics}>
            {isVi ? "Xuất gói chẩn đoán" : "Export Diagnostics Bundle"}
          </button>
        </div>
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Báo lỗi & Nhật ký lên GitHub" : "GitHub Issue & Log Reporting"}</h3>
        <label className="io-check-row">
          <input
            type="checkbox"
            checked={settings.system.privacy.sendCrashReports}
            onChange={(e) =>
              onUpdateSystem(
                (prev) => ({
                  ...prev,
                  privacy: { ...prev.privacy, sendCrashReports: e.target.checked },
                }),
                { immediate: true }
              )
            }
          />
          <span>
            {isVi
              ? "Cho phép đính kèm log chẩn đoán đã ẩn danh khi gửi báo lỗi lên GitHub"
              : "Include sanitized diagnostic logs when submitting GitHub reports"}
          </span>
        </label>

        <div className="io-status-card" style={{ marginTop: 6 }}>
          <div>
            <div className="io-sub-strong">
              {ghStatus?.mode === "token"
                ? isVi ? "Gửi trực tiếp qua GitHub Token" : "Direct Submit via GitHub Token"
                : ghStatus?.mode === "gh_cli"
                ? isVi ? "Gửi trực tiếp qua GitHub CLI (gh)" : "Direct Submit via GitHub CLI (gh)"
                : isVi ? "Mở form GitHub Issue điền sẵn trên trình duyệt" : "Pre-filled GitHub Issue Form (Browser)"}
            </div>
            <div className="io-sub-muted">Sinh2022/Porgan</div>
          </div>
          <button
            type="button"
            className="win-btn compact"
            onClick={() => setShowToken((v) => !v)}
          >
            {showToken
              ? isVi ? "Ẩn Token" : "Hide Token"
              : isVi ? "Cấu hình Token (Tùy chọn)" : "Configure Token (Optional)"}
          </button>
        </div>

        {showToken && (
          <div className="io-proxy-box">
            <input
              type="password"
              className="win-input"
              placeholder="ghp_... / github_pat_..."
              value={settings.system.privacy.githubToken}
              onChange={(e) =>
                onUpdateSystem(
                  (prev) => ({
                    ...prev,
                    privacy: { ...prev.privacy, githubToken: e.target.value.trim() },
                  }),
                  { immediate: false }
                )
              }
            />
          </div>
        )}

        <div className="io-btn-row" style={{ marginTop: 6 }}>
          <button type="button" className="win-btn" onClick={() => onOpenReportModal("bug")}>
            {isVi ? "Báo lỗi (Bug)" : "Report Bug"}
          </button>
          <button type="button" className="win-btn" onClick={() => onOpenReportModal("feature")}>
            {isVi ? "Đề xuất tính năng" : "Request Feature"}
          </button>
          <button type="button" className="win-btn" onClick={() => onOpenReportModal("log")}>
            {isVi ? "Gửi Log chẩn đoán" : "Send Logs"}
          </button>
        </div>
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Bảo trì & Đặt lại" : "Maintenance & Full Reset"}</h3>
        <div className="io-btn-row">
          <button
            type="button"
            className="win-btn"
            onClick={() => invoke("open_log_folder").catch(() => {})}
          >
            {isVi ? "Mở thư mục Log" : "Open Log Folder"}
          </button>
          <button type="button" className="win-btn" onClick={handleClearCache}>
            {isVi ? "Dọn file tạm & Cache" : "Clear Cache"}
          </button>
          <button type="button" className="win-btn" onClick={onOpenOnboarding}>
            {isVi ? "Chạy hướng dẫn thiết lập..." : "Run Setup Wizard..."}
          </button>
          <button
            type="button"
            className="win-btn danger-outline"
            onClick={() => setConfirmResetAll(true)}
          >
            <ResetIcon size={13} />
            <span>{isVi ? "Đặt lại toàn bộ Cài đặt" : "Reset All Settings"}</span>
          </button>
        </div>
        {feedback && (
          <div className={feedback.kind === "ok" ? "io-maintenance-ok" : "st-inline-err"}>
            {feedback.text}
          </div>
        )}
      </section>

      {confirmResetAll && (
        <div className="cfg-modal-backdrop" onClick={() => setConfirmResetAll(false)}>
          <div className="cfg-modal io-confirm-dialog" onClick={(e) => e.stopPropagation()}>
            <h3 className="cfg-title" style={{ marginBottom: 8 }}>
              {isVi ? "Đặt lại toàn bộ Cài đặt?" : "Reset All Settings to Defaults?"}
            </h3>
            <p className="io-sub-muted" style={{ marginBottom: 14, lineHeight: 1.5 }}>
              {isVi
                ? "Toàn bộ tùy chọn (Luồng chạy, An toàn, DAW đích, Bus, Tempo, Cắt im lặng, Gain-Staging, Ngôn ngữ, Giao diện, Proxy) sẽ trở về mặc định. Lịch sử Project gần đây (Recent Projects) vẫn được giữ nguyên."
                : "All preferences (Workflow, Safety, Target DAWs, Bus definitions, Tempo, Silence, Gain-Staging, Language, Theme, Proxy) will be reset. Your Recent Projects history will be preserved."}
            </p>
            <div className="io-btn-row" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="win-btn" onClick={() => setConfirmResetAll(false)}>
                {isVi ? "Giữ nguyên" : "Keep Current"}
              </button>
              <button
                type="button"
                className="win-btn win-btn-accent"
                onClick={() => {
                  onResetAll(true);
                  setConfirmResetAll(false);
                }}
              >
                {isVi ? "Đặt lại cài đặt" : "Reset Preferences"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
