import React, { useEffect } from "react";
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

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="cfg-modal preview-modal"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? "Xem trước thay đổi trước khi xuất" : "Pre-Flight Export Summary"}
      >
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <EyeIcon size={15} className="cfg-title-icon" />
            <h3 className="cfg-title">
              {isVi ? "Xem trước thay đổi (Dry-Run)" : "Pre-Flight Export Summary"}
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

        <div className="preview-modal-body">
          <div className="preview-modal-sec">
            <div className="preview-modal-sec-title">
              {isVi ? "1. Đích xuất & An toàn file" : "1. Destination & File Safety"}
            </div>
            <div className="preview-modal-kv">
              <span className="preview-modal-k">{isVi ? "Project:" : "Project:"}</span>
              <span className="preview-modal-v"><strong>{projectName}</strong></span>
            </div>
            <div className="preview-modal-kv">
              <span className="preview-modal-k">{isVi ? "Đường dẫn:" : "Output:"}</span>
              <span className="preview-modal-v path">{destinationSummary}</span>
            </div>
            {mode === "existing" ? (
              <div className="preview-modal-badges">
                <span className={`win-pill ${overwriteExisting ? "warn" : "success"}`}>
                  {overwriteExisting
                    ? isVi ? "Ghi đè gốc + Kiểm tra .bak" : "Overwrite original + Verify .bak"
                    : isVi ? "An toàn: Xuất bản sao _Organized" : "Safe: Writes _Organized copy"}
                </span>
              </div>
            ) : (
              <div className="preview-modal-badges">
                {targetDaws.map((d) => {
                  const tLbl = templateLabels.find((x) => x.daw === d)?.templateName;
                  return (
                    <span key={d} className="win-pill accent">
                      {d}{tLbl ? ` • ${tLbl}` : ""}
                    </span>
                  );
                })}
                <span className="win-pill">
                  {copyAudio
                    ? `Copy WAV (~${(copyBytes / (1024 * 1024)).toFixed(1)} MB)`
                    : isVi ? "Liên kết WAV gốc" : "Link original WAVs"}
                </span>
              </div>
            )}
          </div>

          <div className="preview-modal-sec">
            <div className="preview-modal-sec-title">
              {isVi
                ? `2. Phân nhóm Bus (${trackCount} track → ${busSummary.length} Bus)`
                : `2. Bus Routing Plan (${trackCount} tracks → ${busSummary.length} Buses)`}
            </div>
            <div className="preview-modal-badges">
              {busSummary.map((b) => (
                <span key={b.name} className="preview-bus-pill">
                  <span className="bus-dot" style={{ backgroundColor: b.color }} />
                  <span>{b.name}</span>
                  <strong>{b.count}</strong>
                </span>
              ))}
            </div>
            <div className="preview-modal-note">
              {isVi ? "Đồng bộ màu track con:" : "Sync child-track colors:"}{" "}
              <strong>{colorChildren ? (isVi ? "Bật" : "ON") : isVi ? "Tắt" : "OFF"}</strong>
            </div>
          </div>

          <div className="preview-modal-sec">
            <div className="preview-modal-sec-title">
              {isVi ? "3. Audio, Cắt im lặng & Markers" : "3. Audio, Silence & Markers"}
            </div>
            <div className="preview-modal-badges">
              {bpm !== null && <span className="win-pill success">{bpm.toFixed(1)} BPM</span>}
              {keyLabel && <span className="win-pill key-pill">{keyLabel}</span>}
              <span className="win-pill">
                {silenceCfg.enabled
                  ? `${isVi ? "Cắt im lặng" : "Silence"}: ${silenceCfg.threshold_db} dB • ${silenceCfg.grid_snap} • ${silenceCfg.fade_in_ms}/${silenceCfg.fade_out_ms} ms`
                  : isVi ? "Cắt im lặng: Tắt" : "Silence Cutting: OFF"}
              </span>
              <span className="win-pill">
                {detectMarkers
                  ? `${isVi ? "Markers" : "Markers"}: ${sections.length > 0 ? sections.length : isVi ? "Tự động" : "Auto"}`
                  : isVi ? "Markers: Tắt" : "Markers: OFF"}
              </span>
            </div>
          </div>
        </div>

        <div className="cfg-footer">
          <button type="button" className="win-btn subtle" onClick={onClose}>
            {isVi ? "Quay lại chỉnh" : "Back to Edit"}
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
