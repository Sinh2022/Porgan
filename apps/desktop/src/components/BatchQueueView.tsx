import React from "react";
import { BatchQueueItem, LanguageCode } from "../types";
import {
  ClearIcon,
  ExternalIcon,
  FolderIcon,
  FolderOpenIcon,
  MusicNoteIcon,
  PlayIcon,
  QueueIcon,
  SlidersIcon,
  TemplateIcon,
} from "./Icons";

interface BatchQueueViewProps {
  lang?: LanguageCode;
  items: BatchQueueItem[];
  isRunning: boolean;
  activeProfileName: string;
  configSummary: string;
  onAddProjects: () => void;
  onAddFolders: () => void;
  onRemoveItem: (id: string) => void;
  onClearDone: () => void;
  onClearAll: () => void;
  onRunQueue: () => void;
  onCancelQueue: () => void;
  onOpenConfig: () => void;
  onOpenProfiles: () => void;
  onOpenFolder: (path: string) => void;
  onOpenInDaw: (path: string) => void;
}

export const BatchQueueView: React.FC<BatchQueueViewProps> = ({
  lang = "en-US",
  items,
  isRunning,
  activeProfileName,
  configSummary,
  onAddProjects,
  onAddFolders,
  onRemoveItem,
  onClearDone,
  onClearAll,
  onRunQueue,
  onCancelQueue,
  onOpenConfig,
  onOpenProfiles,
  onOpenFolder,
  onOpenInDaw,
}) => {
  const isVi = lang === "vi-VN";
  const doneCount = items.filter((i) => i.status === "done").length;
  const errCount = items.filter((i) => i.status === "error").length;
  const pendingCount = items.filter((i) => i.status === "queued" || i.status === "error").length;

  if (items.length === 0) {
    return (
      <div className="empty-state">
        <div className="win-card hero-drop-card">
          <div className="hero-icon-badge">
            <QueueIcon size={26} />
          </div>
          <h1 className="hero-title">
            {isVi ? "Xử lý hàng loạt (Batch Queue)" : "Batch Queue Processing"}
          </h1>
          <p className="hero-desc">
            {isVi
              ? "Kéo thả hoặc thêm nhiều file Project DAW và thư mục Multitrack WAV vào hàng đợi để sắp xếp Bus, cắt im lặng, tạo Marker và xuất đồng loạt theo cấu hình hiện tại."
              : "Drop or queue multiple DAW projects and multitrack WAV folders to classify Buses, cut silence, detect markers, and export sequentially using your active profile."}
          </p>
          <div className="hero-actions">
            <button type="button" className="win-btn accent lg" onClick={onAddProjects}>
              <FolderIcon size={15} />
              <span>{isVi ? "Thêm nhiều Project DAW..." : "Add DAW Projects..."}</span>
            </button>
            <button type="button" className="win-btn lg" onClick={onAddFolders}>
              <MusicNoteIcon size={15} />
              <span>{isVi ? "Thêm thư mục WAV..." : "Add WAV Folders..."}</span>
            </button>
          </div>
          <div className="batch-hero-chips">
            <button type="button" className="hero-config-chip" onClick={onOpenProfiles}>
              <TemplateIcon size={12} />
              <span>{isVi ? `Hồ sơ: ${activeProfileName}` : `Profile: ${activeProfileName}`}</span>
            </button>
            <button type="button" className="hero-config-chip" onClick={onOpenConfig}>
              <SlidersIcon size={12} />
              <span>{configSummary}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="batch-workspace">
      <div className="win-card stage-import-bar">
        <div className="preview-header-main">
          <div className="preview-title-block">
            <div className="preview-title-row">
              <h2 className="preview-title">
                {isVi ? "Hàng đợi xử lý hàng loạt" : "Batch Queue"}
              </h2>
              <span className="win-pill accent">{items.length}</span>
              {doneCount > 0 && (
                <span className="win-pill success">
                  {doneCount} {isVi ? "xong" : "done"}
                </span>
              )}
              {errCount > 0 && (
                <span className="win-pill warn">
                  {errCount} {isVi ? "lỗi" : "error"}
                </span>
              )}
            </div>
          </div>

          <div className="preview-header-actions">
            <button type="button" className="win-btn compact" disabled={isRunning} onClick={onAddProjects}>
              <FolderIcon size={12} />
              <span>{isVi ? "+ Project" : "+ Projects"}</span>
            </button>
            <button type="button" className="win-btn compact" disabled={isRunning} onClick={onAddFolders}>
              <MusicNoteIcon size={12} />
              <span>{isVi ? "+ Thư mục WAV" : "+ WAV Folders"}</span>
            </button>
            {doneCount > 0 && (
              <button type="button" className="win-btn compact subtle" disabled={isRunning} onClick={onClearDone}>
                {isVi ? "Xóa đã xong" : "Clear Done"}
              </button>
            )}
            <button type="button" className="win-btn compact subtle" disabled={isRunning} onClick={onClearAll}>
              {isVi ? "Xóa tất cả" : "Clear All"}
            </button>
          </div>
        </div>
      </div>

      <div className="batch-list-wrap">
        {items.map((item) => (
          <div key={item.id} className={`win-card batch-row status-${item.status}`}>
            <span className={`win-pill ${item.kind === "existing" ? "accent" : ""}`}>
              {item.kind === "existing" ? "Project" : "Multitrack"}
            </span>
            <div className="batch-row-info">
              <div className="batch-row-title">{item.title}</div>
              <div className="batch-row-path" title={item.path}>
                {item.summary || item.error || item.path}
              </div>
            </div>
            <span className={`batch-status-pill ${item.status}`}>
              {item.status === "queued"
                ? isVi ? "Chờ" : "Queued"
                : item.status === "running"
                ? isVi ? "Đang chạy..." : "Running..."
                : item.status === "done"
                ? isVi ? "Hoàn tất" : "Done"
                : isVi ? "Lỗi" : "Error"}
            </span>
            {item.status === "done" && item.outputPath && (
              <div className="batch-row-actions">
                <button
                  type="button"
                  className="win-btn compact"
                  onClick={() => onOpenFolder(item.outputPath!)}
                  title={isVi ? "Mở thư mục" : "Open Folder"}
                >
                  <FolderOpenIcon size={12} />
                </button>
                <button
                  type="button"
                  className="win-btn compact"
                  onClick={() => onOpenInDaw(item.outputPath!)}
                  title={isVi ? "Mở bằng DAW" : "Open in DAW"}
                >
                  <ExternalIcon size={12} />
                </button>
              </div>
            )}
            <button
              type="button"
              className="win-icon-btn"
              disabled={isRunning && item.status === "running"}
              onClick={() => onRemoveItem(item.id)}
              aria-label={`Remove ${item.title}`}
              title={isVi ? "Xóa khỏi hàng đợi" : "Remove from queue"}
            >
              <ClearIcon size={11} />
            </button>
          </div>
        ))}
      </div>

      <div className="win-card stage-export-deck batch-footer-deck">
        <div className="batch-footer-left">
          <button type="button" className="win-pill bpm-pill" onClick={onOpenProfiles}>
            {activeProfileName}
          </button>
          <button type="button" className="win-pill bpm-pill" onClick={onOpenConfig}>
            {configSummary}
          </button>
          <span className="batch-footer-progress">
            {doneCount}/{items.length} {isVi ? "hoàn tất" : "completed"}
          </span>
        </div>

        <div className="export-cta-group">
          {isRunning ? (
            <button type="button" className="win-btn danger-outline" onClick={onCancelQueue}>
              {isVi ? "Dừng sau mục hiện tại" : "Cancel Queue"}
            </button>
          ) : (
            <button
              type="button"
              className="win-btn win-btn-accent"
              disabled={pendingCount === 0}
              onClick={onRunQueue}
            >
              <PlayIcon size={12} />
              <span>
                {isVi
                  ? `Chạy hàng đợi (${pendingCount})`
                  : `Run Queue (${pendingCount})`}
              </span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
