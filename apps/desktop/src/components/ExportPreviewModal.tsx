import React, { useRef } from "react";
import { useModalFocusTrap } from "../hooks/useModalFocusTrap";
import { LanguageCode, SilenceConfigState, SongSection } from "../types";
import { ClearIcon, EyeIcon, PlayIcon } from "./Icons";

interface ExportPreviewModalProps {
  open: boolean;
  lang?: LanguageCode;
  mode: "existing" | "multitrack";
  projectName: string;
  destinationSummary: string;
  overwriteExisting: boolean;
  targetDaws: string[];
  templateLabels?: { daw: string; templateName: string }[];
  copyAudio: boolean;
  copyBytes: number;
  busSummary: { name: string; color: string; count: number }[];
  trackCount: number;
  bpm: number | null;
  keyLabel?: string | null;
  silenceCfg: SilenceConfigState;
  colorChildren: boolean;
  detectMarkers: boolean;
  sections: SongSection[];
  onConfirm: () => void;
  onClose: () => void;
}

export const ExportPreviewModal: React.FC<ExportPreviewModalProps> = ({
  open,
  lang = "en-US",
  mode,
  projectName,
  destinationSummary,
  overwriteExisting,
  targetDaws,
  templateLabels = [],
  copyAudio,
  copyBytes,
  busSummary,
  trackCount,
  bpm,
  keyLabel,
  silenceCfg,
  colorChildren,
  detectMarkers,
  sections,
  onConfirm,
  onClose,
}) => {
  const isVi = lang === "vi-VN";
  const dialogRef = useRef<HTMLDivElement>(null);
  useModalFocusTrap(open, dialogRef, onClose);

  if (!open) return null;

  const dawListText = targetDaws
    .map((d) => {
      const tLbl = templateLabels.find((x) => x.daw === d)?.templateName;
      return tLbl && tLbl !== "Blank" ? `${d} (${tLbl})` : d;
    })
    .join(" · ");

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="cfg-modal preview-modal"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? "Báo cáo trước khi xuất" : "Export Preflight"}
      >
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <EyeIcon size={15} className="cfg-title-icon" />
            <h3 className="cfg-title">
              {isVi ? "Kiểm tra trước khi xuất" : "Export Preflight"}
            </h3>
          </div>
          <button
            type="button"
            className="win-icon-btn"
            onClick={onClose}
            aria-label={isVi ? "Đóng" : "Close"}
          >
            <ClearIcon size={12} />
          </button>
        </div>

        <div className="preflight-body">
          <div className="preflight-sec">
            <div className="ws-section-label">{isVi ? "ĐÍCH XUẤT" : "DESTINATION"}</div>
            <div className="preflight-kv">
              <span>{isVi ? "Project" : "Project"}</span>
              <span className="ws-td-strong">{projectName}</span>
            </div>
            <div className="preflight-kv">
              <span>{isVi ? "Đường dẫn" : "Output"}</span>
              <span className="mono-path preflight-path" title={destinationSummary}>
                {destinationSummary}
              </span>
            </div>
            <div className="preflight-kv">
              <span>{isVi ? "Chế độ" : "Mode"}</span>
              <span>
                {mode === "multitrack"
                  ? isVi ? "Tạo Project Mới" : "Create New Project"
                  : isVi ? "Sắp xếp Project" : "Organize Project"}
              </span>
            </div>
          </div>

          {mode === "multitrack" && (
            <div className="preflight-sec">
              <div className="ws-section-label">{isVi ? "DAW ĐÍCH" : "DAW TARGETS"}</div>
              <div className="preflight-kv">
                <span>Targets</span>
                <span>{dawListText || "—"}</span>
              </div>
            </div>
          )}

          <div className="preflight-sec">
            <div className="ws-section-label">AUDIO</div>
            <div className="preflight-kv">
              <span>Tracks</span>
              <span className="num">{trackCount}</span>
            </div>
            <div className="preflight-kv">
              <span>Bus Groups</span>
              <span className="num">
                {busSummary.length} ({busSummary.map((b) => `${b.name}: ${b.count}`).join(", ")})
              </span>
            </div>
            <div className="preflight-kv">
              <span>{isVi ? "Đồng bộ màu" : "Color Sync"}</span>
              <span>{colorChildren ? (isVi ? "Bật" : "Enabled") : isVi ? "Tắt" : "Disabled"}</span>
            </div>
            {mode === "multitrack" && (
              <div className="preflight-kv">
                <span>Copy Audio</span>
                <span className="num">
                  {copyAudio
                    ? `Yes (~${(copyBytes / (1024 * 1024)).toFixed(1)} MB)`
                    : isVi ? "Không — Liên kết file gốc" : "No — Link original audio"}
                </span>
              </div>
            )}
          </div>

          <div className="preflight-sec">
            <div className="ws-section-label">{isVi ? "PHÂN TÍCH & XỬ LÝ" : "ANALYSIS"}</div>
            <div className="preflight-kv">
              <span>Tempo</span>
              <span className="num">{bpm !== null ? `${bpm.toFixed(1)} BPM` : "Auto"}</span>
            </div>
            {keyLabel && (
              <div className="preflight-kv">
                <span>Key</span>
                <span>{keyLabel}</span>
              </div>
            )}
            <div className="preflight-kv">
              <span>Markers</span>
              <span className="num">
                {detectMarkers ? (sections.length > 0 ? sections.length : "Auto") : "Disabled"}
              </span>
            </div>
            <div className="preflight-kv">
              <span>Silence Cut</span>
              <span className="num">
                {silenceCfg.enabled
                  ? `${silenceCfg.threshold_db} dB · ${silenceCfg.grid_snap} · ${silenceCfg.fade_in_ms}/${silenceCfg.fade_out_ms} ms`
                  : "Disabled"}
              </span>
            </div>
          </div>

          {mode === "existing" && (
            <div className="preflight-sec">
              <div className="ws-section-label">{isVi ? "AN TOÀN FILE" : "SAFETY"}</div>
              <div className="preflight-kv">
                <span>Overwrite</span>
                <span className={overwriteExisting ? "warn-text" : undefined}>
                  {overwriteExisting ? "Enabled (.bak verified)" : "Disabled (_Organized copy)"}
                </span>
              </div>
            </div>
          )}
        </div>

        <div className="cfg-footer">
          <button type="button" className="win-btn subtle" onClick={onClose}>
            {isVi ? "Quay lại" : "Cancel"}
          </button>
          <button type="button" className="win-btn win-btn-accent" onClick={onConfirm}>
            <PlayIcon size={12} />
            <span>{isVi ? "Xác nhận & Xuất" : "Confirm & Export"}</span>
          </button>
        </div>
      </div>
    </div>
  );
};
