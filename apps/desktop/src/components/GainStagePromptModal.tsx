import React, { useEffect } from "react";
import { GainStageConfigState, LanguageCode } from "../types";
import { ClearIcon, ExternalIcon, FolderOpenIcon, MeterIcon, PlayIcon } from "./Icons";

interface GainStagePromptModalProps {
  open: boolean;
  lang?: LanguageCode;
  projectName: string;
  dawLabel: string;
  bpm: number | null;
  markerCount: number;
  outputPath: string;
  gainConfig: GainStageConfigState;
  exportedFiles?: { daw: string; path: string }[];
  summaryNote?: string;
  backupPath?: string | null;
  supportsGainStage?: boolean;
  isBusy?: boolean;
  onOpenPreview: () => void;
  onRunNow: () => void;
  onOpenFolder: (path: string) => void;
  onOpenInDaw: (path?: string) => void;
  onClose: () => void;
}

export const GainStagePromptModal: React.FC<GainStagePromptModalProps> = ({
  open,
  lang = "en-US",
  projectName,
  dawLabel,
  bpm,
  markerCount,
  outputPath,
  gainConfig,
  exportedFiles = [],
  summaryNote,
  backupPath,
  supportsGainStage = true,
  isBusy = false,
  onOpenPreview,
  onRunNow,
  onOpenFolder,
  onOpenInDaw,
  onClose,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !isBusy) {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, isBusy, onClose]);

  if (!open) return null;
  const isVi = lang === "vi-VN";

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !isBusy) onClose();
      }}
    >
      <div
        className="cfg-modal gs-prompt-modal"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? "Xuất thành công — Chuẩn bị Gain-Staging" : "Export Complete — Run Auto Gain-Staging?"}
      >
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <MeterIcon size={16} className="cfg-title-icon" />
            <h3 className="cfg-title">
              {isVi
                ? "Xuất thành công — Chuẩn bị Gain-Staging?"
                : "Export Complete — Ready for Mix Prep"}
            </h3>
          </div>
          <button
            type="button"
            className="win-icon-btn"
            disabled={isBusy}
            onClick={onClose}
            aria-label={isVi ? "Đóng" : "Close"}
          >
            <ClearIcon size={12} />
          </button>
        </div>

        <div className="gs-prompt-body">
          <div className="gs-prompt-summary">
            <div className="gs-prompt-proj">{projectName}</div>
            <div className="gs-prompt-badges">
              <span className="stage-meta-badge">{dawLabel}</span>
              {bpm ? <span className="stage-meta-badge">{bpm.toFixed(1)} BPM</span> : null}
              {markerCount > 0 ? <span className="stage-meta-badge">{markerCount} Markers</span> : null}
              <span className="stage-meta-badge">
                {backupPath ? ".bak Verified" : "-4 dB Headroom"}
              </span>
            </div>
            {summaryNote && <div className="gs-prompt-note">{summaryNote}</div>}
            <div className="gs-prompt-path" title={outputPath}>
              {outputPath}
            </div>
          </div>

          {exportedFiles.length > 1 && (
            <div className="gs-prompt-files">
              {exportedFiles.map((f) => (
                <div key={f.path} className="gs-prompt-file-row">
                  <span className="win-pill accent">{f.daw}</span>
                  <span className="gs-prompt-file-path" title={f.path}>{f.path}</span>
                  <button
                    type="button"
                    className="win-icon-btn"
                    onClick={() => onOpenFolder(f.path)}
                    title={isVi ? "Mở thư mục" : "Open Folder"}
                  >
                    <FolderOpenIcon size={12} />
                  </button>
                  <button
                    type="button"
                    className="win-icon-btn"
                    onClick={() => onOpenInDaw(f.path)}
                    title={isVi ? "Mở bằng DAW" : "Open in DAW"}
                  >
                    <ExternalIcon size={12} />
                  </button>
                </div>
              ))}
            </div>
          )}

          {supportsGainStage && (
            <>
              <p className="gs-prompt-desc">
                {isVi ? (
                  <>
                    Bạn có muốn chạy <strong>Auto Gain-Staging</strong> bám cấu trúc bài nhạc để chuẩn bị phiên Mix, hay mở thẳng Project hiện tại trong DAW?
                  </>
                ) : (
                  <>
                    Run section-aware <strong>Auto Gain-Staging</strong> to balance clip gains for mixing, or open the exported project directly in your DAW?
                  </>
                )}
              </p>

              <div className="gs-prompt-specs">
                <span className="gs-spec-pill">0 VU = {gainConfig.target_lufs} LUFS</span>
                <span className="gs-spec-pill">Transient Peak = {gainConfig.target_peak_db} dBFS</span>
                <span className="gs-spec-pill">Ceiling = {gainConfig.peak_ceiling_db} dBFS</span>
                <span className="gs-spec-pill">
                  {gainConfig.window_bars ? `${gainConfig.window_bars} Bars` : isVi ? "Cả Section" : "Full Section"}
                </span>
                <span className="gs-spec-pill">
                  Phrase-Safe: {gainConfig.phrase_safe ? "ON" : "OFF"}
                </span>
              </div>
            </>
          )}
        </div>

        <div className="gs-prompt-actions split">
          <div className="gs-prompt-act-left">
            <button
              type="button"
              className="win-btn subtle"
              disabled={isBusy}
              onClick={onClose}
            >
              {isVi ? "Đóng" : "Close"}
            </button>
            <button
              type="button"
              className="win-btn"
              disabled={isBusy}
              onClick={() => onOpenFolder(outputPath)}
            >
              <FolderOpenIcon size={13} />
              <span>{isVi ? "Mở thư mục" : "Open Folder"}</span>
            </button>
            <button
              type="button"
              className="win-btn"
              disabled={isBusy}
              onClick={() => onOpenInDaw(outputPath)}
            >
              <ExternalIcon size={13} />
              <span>{isVi ? "Mở bằng DAW" : "Open in DAW"}</span>
            </button>
          </div>

          {supportsGainStage && (
            <div className="gs-prompt-act-right">
              <button
                type="button"
                className="win-btn"
                disabled={isBusy}
                onClick={onOpenPreview}
              >
                <MeterIcon size={13} />
                <span>{isVi ? "Xem trước & Chỉnh" : "Preview & Edit"}</span>
              </button>
              <button
                type="button"
                className="win-btn win-btn-accent"
                disabled={isBusy}
                onClick={onRunNow}
              >
                <PlayIcon size={12} />
                <span>
                  {isBusy
                    ? isVi ? "Đang xử lý..." : "Processing..."
                    : isVi ? "Chạy Gain-Staging ngay" : "Run Gain-Staging Now"}
                </span>
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
