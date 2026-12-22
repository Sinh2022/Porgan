import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { WRITABLE_DAW_CAPABILITIES } from "../../settings/dawCapabilities";
import { validateTargetDaws } from "../../settings/settingsValidation";
import { AppSettings } from "../../types";
import { FolderIcon, FolderOpenIcon } from "../Icons";
import { ToggleSettingRow } from "./SettingRow";

interface DawExportSettingsProps {
  settings: AppSettings;
  defaultOutDir: string;
  highlightedId: string | null;
  onUpdateSettings: (patch: Partial<AppSettings>, opts?: { immediate?: boolean }) => void;
}

interface DirCheckResult {
  exists: boolean;
  writable: boolean;
  resolved: string;
  warning?: string | null;
}

export const DawExportSettings: React.FC<DawExportSettingsProps> = ({
  settings,
  defaultOutDir,
  highlightedId,
  onUpdateSettings,
}) => {
  const isVi = settings.system.general.language === "vi-VN";
  const resolvedOutDir = settings.mtOutDir || defaultOutDir;
  const [dirCheck, setDirCheck] = useState<DirCheckResult | null>(null);

  useEffect(() => {
    let active = true;
    if (!resolvedOutDir.trim()) {
      setDirCheck(null);
      return;
    }
    invoke<DirCheckResult>("check_dir_writable", { path: resolvedOutDir })
      .then((res) => {
        if (active) setDirCheck(res);
      })
      .catch(() => {
        if (active) setDirCheck(null);
      });
    return () => {
      active = false;
    };
  }, [resolvedOutDir]);

  const dawError = validateTargetDaws(settings.mtTargetDaws);

  const handleBrowse = async () => {
    const selected = await openDialog({
      directory: true,
      multiple: false,
      defaultPath: resolvedOutDir || undefined,
      title: isVi ? "Chọn thư mục lưu mặc định" : "Select Default Project Output Folder",
    });
    if (typeof selected === "string" && selected) {
      onUpdateSettings({ mtOutDir: selected });
    }
  };

  const toggleDaw = (id: string) => {
    const cur = settings.mtTargetDaws || [];
    const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
    onUpdateSettings({ mtTargetDaws: next });
  };

  return (
    <div className="st-cat-stack">
      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Thư mục xuất Multitrack mặc định" : "Default Output Folder"}</h3>
        <div
          data-setting-id="mtOutDir"
          className={`st-block-card ${highlightedId === "mtOutDir" ? "st-row-highlight" : ""}`}
        >
          <div className="st-row-label-line">
            <span className="st-row-label">
              {isVi ? "Thư mục lưu Project mới" : "Default project output folder"}
            </span>
            {dirCheck && (
              <span className={`st-cap-pill ${dirCheck.writable ? "full" : "partial"}`}>
                {dirCheck.writable
                  ? isVi ? "Ghi được" : "Writable"
                  : isVi ? "Không ghi được" : "Not writable"}
              </span>
            )}
          </div>
          <div className="win-input-group">
            <input
              className="win-input"
              aria-label="Default project output folder"
              value={settings.mtOutDir}
              placeholder={defaultOutDir}
              onChange={(e) => onUpdateSettings({ mtOutDir: e.target.value }, { immediate: false })}
            />
            <button type="button" className="win-btn" onClick={handleBrowse}>
              <FolderIcon size={13} />
              <span>{isVi ? "Chọn..." : "Browse..."}</span>
            </button>
            <button
              type="button"
              className="win-btn subtle"
              disabled={!resolvedOutDir}
              onClick={() => invoke("reveal_in_explorer", { path: resolvedOutDir }).catch(() => {})}
            >
              <FolderOpenIcon size={13} />
              <span>{isVi ? "Mở" : "Open"}</span>
            </button>
            <button
              type="button"
              className="win-btn subtle"
              onClick={() => onUpdateSettings({ mtOutDir: defaultOutDir })}
            >
              {isVi ? "Mặc định" : "Default"}
            </button>
          </div>
          {dirCheck && !dirCheck.writable && (
            <div className="st-inline-err">
              {dirCheck.warning ||
                (isVi ? "Thư mục không khả dụng hoặc không có quyền ghi." : "Directory is unavailable or not writable.")}
            </div>
          )}
        </div>

        <div className="st-param-grid-2">
          <ToggleSettingRow
            id="mtCreateSubfolder"
            label={isVi ? "Tạo thư mục con theo tên Project" : "Create project subfolder"}
            checked={settings.mtCreateSubfolder}
            highlighted={highlightedId === "mtCreateSubfolder"}
            onChange={(v) => onUpdateSettings({ mtCreateSubfolder: v })}
          />

          <ToggleSettingRow
            id="mtCopyAudio"
            label={isVi ? "Copy WAV vào thư mục Audio/" : "Copy WAVs to Audio/"}
            description={
              isVi
                ? "Sao chép stem vào Audio/ để Project tự chứa độc lập (không xóa/di chuyển file gốc)."
                : "Copies stems into Audio/ for self-contained portability without moving or deleting originals."
            }
            checked={settings.mtCopyAudio}
            highlighted={highlightedId === "mtCopyAudio"}
            onChange={(v) => onUpdateSettings({ mtCopyAudio: v })}
          />
        </div>
      </section>

      <section className="st-group">
        <div className="st-group-head-row">
          <h3 className="st-group-title">
            {isVi ? "Danh sách DAW đích mặc định" : "Default Target DAWs"}
          </h3>
          <span className="win-pill accent">
            {settings.mtTargetDaws.length} / {WRITABLE_DAW_CAPABILITIES.length}{" "}
            {isVi ? "đã chọn" : "selected"}
          </span>
        </div>

        <div
          data-setting-id="mtTargetDaws"
          className={`st-daw-grid ${highlightedId === "mtTargetDaws" ? "st-row-highlight" : ""}`}
        >
          {WRITABLE_DAW_CAPABILITIES.map((daw) => {
            const checked = settings.mtTargetDaws.includes(daw.id);
            const isPartial = daw.silenceFades === "partial" || daw.gainStage === "partial";
            return (
              <label key={daw.id} className={`st-daw-card ${checked ? "selected" : ""}`} title={daw.summary}>
                <div className="st-daw-card-top">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleDaw(daw.id)}
                  />
                  <span className="st-daw-name">{daw.name}</span>
                  <span className="st-daw-ext">{daw.ext}</span>
                  {isPartial && (
                    <span className="st-cap-pill partial" title={daw.limitationNote}>
                      Partial
                    </span>
                  )}
                </div>
              </label>
            );
          })}
        </div>
        {dawError && <div className="st-inline-err">{dawError}</div>}
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Chính sách ghi đè & Sao lưu" : "Overwrite & Backup Policy"}</h3>
        <ToggleSettingRow
          id="overwriteExisting"
          label={isVi ? "Ghi đè file project gốc (.bak)" : "Overwrite original project (.bak)"}
          description={
            isVi
              ? "Organize Existing mặc định xuất bản sao _Organized. Khi bật, Porgan kiểm tra .bak trước khi ghi đè và hủy nếu sao lưu lỗi. Multitrack Create không bao giờ sửa file WAV gốc."
              : "Organize Existing writes an _Organized copy by default. When enabled, Porgan verifies <project>.bak before overwriting and aborts if backup fails. Multitrack Create never modifies source WAVs."
          }
          checked={settings.overwriteExisting}
          dangerHint
          highlighted={highlightedId === "overwriteExisting"}
          onChange={(v) => onUpdateSettings({ overwriteExisting: v })}
        />
      </section>
    </div>
  );
};
