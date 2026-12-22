import React, { useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { SUPPORTED_LANGUAGES } from "../i18n/locales";
import { WRITABLE_DAW_CAPABILITIES } from "../settings/dawCapabilities";
import { BUILTIN_PROFILES } from "../settings/profiles";
import { AppSettings, LanguageCode } from "../types";
import { ClearIcon, FolderIcon, SparklesIcon } from "./Icons";

interface FirstRunModalProps {
  open: boolean;
  settings: AppSettings;
  defaultOutDir: string;
  onComplete: (patch: {
    language: LanguageCode;
    profileId: string;
    mtTargetDaws: string[];
    mtOutDir: string;
  }) => void;
  onSkip: () => void;
}

export const FirstRunModal: React.FC<FirstRunModalProps> = ({
  open,
  settings,
  defaultOutDir,
  onComplete,
  onSkip,
}) => {
  const [language, setLanguage] = useState<LanguageCode>(settings.system.general.language);
  const [profileId, setProfileId] = useState<string>(settings.activeProfileId || "pop_vocal");
  const [targetDaws, setTargetDaws] = useState<string[]>(
    settings.mtTargetDaws.length > 0 ? settings.mtTargetDaws : ["nuendo"]
  );
  const [outDir, setOutDir] = useState<string>(settings.mtOutDir || defaultOutDir);

  useEffect(() => {
    if (open) {
      setLanguage(settings.system.general.language);
      setProfileId(settings.activeProfileId || "pop_vocal");
      setTargetDaws(settings.mtTargetDaws.length > 0 ? settings.mtTargetDaws : ["nuendo"]);
      setOutDir(settings.mtOutDir || defaultOutDir);
    }
  }, [open, settings, defaultOutDir]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onSkip();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onSkip]);

  if (!open) return null;
  const isVi = language === "vi-VN";

  const toggleDaw = (id: string) => {
    setTargetDaws((prev) => {
      if (prev.includes(id)) {
        return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      }
      return [...prev, id];
    });
  };

  const handleBrowse = async () => {
    const sel = await openDialog({
      directory: true,
      multiple: false,
      defaultPath: outDir || undefined,
      title: isVi ? "Chọn thư mục lưu Project mặc định" : "Choose Default Project Output Folder",
    });
    if (typeof sel === "string" && sel) {
      setOutDir(sel);
    }
  };

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onSkip();
      }}
    >
      <div
        className="cfg-modal onboard-modal"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? "Thiết lập nhanh Porgan" : "Porgan Quick Setup"}
      >
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <SparklesIcon size={15} className="cfg-title-icon" />
            <h3 className="cfg-title">
              {isVi ? "Chào mừng đến với Porgan — Thiết lập nhanh" : "Welcome to Porgan — Quick Setup"}
            </h3>
          </div>
          <button type="button" className="win-icon-btn" onClick={onSkip} aria-label="Close">
            <ClearIcon size={12} />
          </button>
        </div>

        <div className="onboard-body">
          <div className="onboard-row-split">
            <div className="onboard-sec">
              <label className="onboard-lbl">{isVi ? "Ngôn ngữ hiển thị" : "Display Language"}</label>
              <select
                className="win-select"
                value={language}
                onChange={(e) => setLanguage(e.target.value as LanguageCode)}
              >
                {SUPPORTED_LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.nativeName}
                  </option>
                ))}
              </select>
            </div>

            <div className="onboard-sec" style={{ flex: 1.5 }}>
              <label className="onboard-lbl">
                {isVi ? "Thư mục lưu Project mới mặc định" : "Default Multitrack Output Folder"}
              </label>
              <div className="win-input-group">
                <input
                  className="win-input"
                  value={outDir}
                  placeholder={defaultOutDir}
                  onChange={(e) => setOutDir(e.target.value)}
                />
                <button type="button" className="win-btn" onClick={handleBrowse}>
                  <FolderIcon size={13} />
                  <span>{isVi ? "Chọn..." : "Browse..."}</span>
                </button>
              </div>
            </div>
          </div>

          <div className="onboard-sec">
            <label className="onboard-lbl">
              {isVi ? "Chọn mẫu Studio khởi đầu" : "Starter Studio Profile"}
            </label>
            <div className="onboard-prof-grid">
              {BUILTIN_PROFILES.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`onboard-prof-card ${profileId === p.id ? "active" : ""}`}
                  onClick={() => setProfileId(p.id)}
                >
                  <div className="onboard-prof-name">{p.name}</div>
                  <div className="onboard-prof-desc">{p.description}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="onboard-sec">
            <label className="onboard-lbl">
              {isVi ? "DAW đích chính của bạn" : "Primary Target DAW(s)"}
            </label>
            <div className="mt-daw-chips">
              {WRITABLE_DAW_CAPABILITIES.map((d) => {
                const selected = targetDaws.includes(d.id);
                return (
                  <button
                    key={d.id}
                    type="button"
                    className={`win-chip ${selected ? "selected" : ""}`}
                    onClick={() => toggleDaw(d.id)}
                  >
                    <span className="win-chip-dot" />
                    {d.name} ({d.ext})
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="cfg-footer">
          <button type="button" className="win-btn subtle" onClick={onSkip}>
            {isVi ? "Bỏ qua" : "Skip for now"}
          </button>
          <button
            type="button"
            className="win-btn win-btn-accent"
            onClick={() =>
              onComplete({
                language,
                profileId,
                mtTargetDaws: targetDaws,
                mtOutDir: outDir.trim() || defaultOutDir,
              })
            }
          >
            {isVi ? "Lưu & Bắt đầu" : "Save & Start"}
          </button>
        </div>
      </div>
    </div>
  );
};
