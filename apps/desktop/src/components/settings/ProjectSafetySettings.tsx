import React from "react";
import { AppSettings } from "../../types";
import { ToggleSettingRow } from "./SettingRow";

interface ProjectSafetySettingsProps {
  settings: AppSettings;
  highlightedId: string | null;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
}

export const ProjectSafetySettings: React.FC<ProjectSafetySettingsProps> = ({
  settings,
  highlightedId,
  onUpdateSettings,
}) => {
  const isVi = settings.system.general.language === "vi-VN";

  return (
    <div className="st-cat-stack">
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
