import React, { useState } from "react";
import { BUILTIN_PROFILES } from "../settings/profiles";
import { AppSettings, LanguageCode, SettingsCategoryId, StudioProfile } from "../types";
import { PlusIcon, SlidersIcon, TemplateIcon, TrashIcon } from "./Icons";

interface ProfilesViewProps {
  lang?: LanguageCode;
  settings: AppSettings;
  onApplyProfile: (profile: StudioProfile) => void;
  onSaveCustomProfile: (name: string, desc: string) => void;
  onDeleteCustomProfile: (id: string) => void;
  onOpenSettingsCategory: (cat: SettingsCategoryId) => void;
}

export const ProfilesView: React.FC<ProfilesViewProps> = ({
  lang = "en-US",
  settings,
  onApplyProfile,
  onSaveCustomProfile,
  onDeleteCustomProfile,
  onOpenSettingsCategory,
}) => {
  const isVi = lang === "vi-VN";
  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const customProfiles = settings.customProfiles || [];

  const handleCreate = () => {
    if (!name.trim()) return;
    onSaveCustomProfile(name.trim(), desc.trim());
    setName("");
    setDesc("");
  };

  const renderCard = (p: StudioProfile, isCustom: boolean) => {
    const isActive = settings.activeProfileId === p.id;
    const busCount = p.busConfigs
      ? p.busConfigs.filter((b) => b.enabled !== false).length
      : p.enabledBusIds?.length || (settings.busConfigs || []).filter((b) => b.enabled !== false).length;
    const silencePreset = p.silence?.preset || settings.silence.preset;
    const lufs = p.gainstage?.target_lufs ?? settings.gainstage.target_lufs;
    const peak = p.gainstage?.target_peak_db ?? settings.gainstage.target_peak_db;

    return (
      <div key={p.id} className={`win-card prof-card ${isActive ? "active" : ""}`}>
        <div className="prof-card-head">
          <div className="prof-card-title-row">
            <span className="prof-card-name">{p.name}</span>
            {isActive && (
              <span className="win-pill success">{isVi ? "Đang dùng" : "Active"}</span>
            )}
          </div>
          {isCustom && (
            <button
              type="button"
              className="win-icon-btn cfg-bus-del"
              onClick={() => onDeleteCustomProfile(p.id)}
              title={isVi ? `Xóa ${p.name}` : `Delete ${p.name}`}
              aria-label={`Delete ${p.name}`}
            >
              <TrashIcon size={12} />
            </button>
          )}
        </div>

        <p className="prof-card-desc">{p.description}</p>

        <div className="prof-card-pills">
          <span className="win-pill">{busCount} Bus</span>
          <span className="win-pill">Silence: {silencePreset}</span>
          <span className="win-pill">{lufs} LUFS / Pk {peak}</span>
          <span className="win-pill">{p.detectMarkers ? "Markers ON" : "Markers OFF"}</span>
        </div>

        <div className="prof-card-actions">
          <button
            type="button"
            className={`win-btn compact ${isActive ? "subtle" : "win-btn-accent"}`}
            onClick={() => onApplyProfile(p)}
          >
            {isActive
              ? isVi ? "Áp dụng lại" : "Re-apply"
              : isVi ? "Áp dụng mẫu này" : "Apply Profile"}
          </button>
        </div>
      </div>
    );
  };

  return (
    <div className="prof-workspace">
      <div className="win-card stage-import-bar">
        <div className="preview-header-main">
          <div className="preview-title-block">
            <div className="preview-title-row">
              <TemplateIcon size={16} />
              <h2 className="preview-title">
                {isVi ? "Hồ sơ & Mẫu cấu hình (Studio Profiles)" : "Studio Profiles & Templates"}
              </h2>
              <span className="win-pill accent">
                {BUILTIN_PROFILES.length + customProfiles.length}
              </span>
            </div>
          </div>
          <div className="preview-header-actions">
            <button
              type="button"
              className="win-btn compact"
              onClick={() => onOpenSettingsCategory("buses")}
            >
              <SlidersIcon size={12} />
              <span>{isVi ? "Tùy chỉnh trong Settings →" : "Tune in Settings →"}</span>
            </button>
          </div>
        </div>
      </div>

      <div className="win-card prof-create-bar">
        <span className="prof-create-lbl">
          {isVi ? "Lưu cấu hình hiện tại:" : "Save current setup:"}
        </span>
        <input
          type="text"
          className="win-input compact"
          placeholder={isVi ? "Tên hồ sơ (VD: Ballad Mix)..." : "Profile name (e.g. Ballad Mix)..."}
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleCreate()}
        />
        <input
          type="text"
          className="win-input compact"
          placeholder={isVi ? "Mô tả ngắn (tùy chọn)..." : "Short description (optional)..."}
          value={desc}
          onChange={(e) => setDesc(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleCreate()}
        />
        <button
          type="button"
          className="win-btn compact win-btn-accent"
          disabled={!name.trim()}
          onClick={handleCreate}
        >
          <PlusIcon size={12} />
          <span>{isVi ? "Lưu hồ sơ" : "Save Profile"}</span>
        </button>
      </div>

      <div className="prof-scroll">
        <div className="prof-sec-title">
          {isVi ? "Mẫu Studio cài sẵn" : "Built-in Studio Templates"}
        </div>
        <div className="prof-grid">
          {BUILTIN_PROFILES.map((p) => renderCard(p, false))}
        </div>

        <div className="prof-sec-title" style={{ marginTop: 16 }}>
          {isVi ? `Hồ sơ của bạn (${customProfiles.length})` : `Custom Profiles (${customProfiles.length})`}
        </div>
        {customProfiles.length === 0 ? (
          <div className="win-card prof-empty-card">
            {isVi
              ? "Chưa có hồ sơ tùy chỉnh nào. Hãy tinh chỉnh Bus, Silence hoặc Gain-Staging rồi lưu lại ở thanh phía trên."
              : "No custom profiles yet. Tune your Buses, Silence, or Gain-Staging settings and save a reusable snapshot above."}
          </div>
        ) : (
          <div className="prof-grid">
            {customProfiles.map((p) => renderCard(p, true))}
          </div>
        )}
      </div>
    </div>
  );
};
