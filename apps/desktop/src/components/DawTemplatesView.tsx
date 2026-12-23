import React, { useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { WRITABLE_DAW_CAPABILITIES } from "../settings/dawCapabilities";
import { CustomBusConfig, DawTemplateItem, InspectedProject, LanguageCode, TrackItem } from "../types";
import {
  ClearIcon,
  EyeIcon,
  FolderIcon,
  FolderOpenIcon,
  PlayIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  StarIcon,
  TemplateIcon,
  TrashIcon,
} from "./Icons";

interface DawTemplatesViewProps {
  lang?: LanguageCode;
  templates: DawTemplateItem[];
  scannedDirs: string[];
  loading: boolean;
  defaultTemplates: Record<string, string | null>;
  customTemplateDirs: string[];
  pinnedTemplates: string[];
  includeFactory: boolean;
  customBuses?: CustomBusConfig[];
  onRefresh: () => void;
  onToggleIncludeFactory: (v: boolean) => void;
  onAddCustomDir: (dir: string) => void;
  onRemoveCustomDir: (dir: string) => void;
  onAddPinnedFile: (path: string) => void;
  onRemovePinnedFile: (path: string) => void;
  onSetDefaultForDaw: (dawId: string, path: string | null) => void;
  onUseTemplate: (template: DawTemplateItem) => void;
}

const TEMPLATE_FILTER_EXTS = [
  "npr",
  "cpr",
  "flp",
  "dawproject",
  "rpp",
  "als",
  "tracktionedit",
  "ardour",
];

function formatBytes(bytes: number): string {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function normPath(p?: string | null): string {
  return (p || "").trim().replace(/\//g, "\\").toLowerCase();
}

export const DawTemplatesView: React.FC<DawTemplatesViewProps> = ({
  lang = "en-US",
  templates,
  scannedDirs,
  loading,
  defaultTemplates,
  customTemplateDirs,
  includeFactory,
  customBuses,
  onRefresh,
  onToggleIncludeFactory,
  onAddCustomDir,
  onRemoveCustomDir,
  onAddPinnedFile,
  onRemovePinnedFile,
  onSetDefaultForDaw,
  onUseTemplate,
}) => {
  const isVi = lang === "vi-VN";
  const [dawFilter, setDawFilter] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [inspectingId, setInspectingId] = useState<string | null>(null);
  const [inspectedMap, setInspectedMap] = useState<Record<string, InspectedProject>>({});
  const [inspectErrMap, setInspectErrMap] = useState<Record<string, string>>({});
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const dawCounts = useMemo(() => {
    const map: Record<string, number> = { all: templates.length };
    for (const t of templates) {
      map[t.daw_id] = (map[t.daw_id] || 0) + 1;
    }
    return map;
  }, [templates]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return templates.filter((t) => {
      if (dawFilter !== "all" && t.daw_id !== dawFilter) return false;
      if (!q) return true;
      return (
        t.name.toLowerCase().includes(q) ||
        t.daw_label.toLowerCase().includes(q) ||
        t.folder_hint.toLowerCase().includes(q) ||
        t.filename.toLowerCase().includes(q)
      );
    });
  }, [templates, dawFilter, query]);

  const handleBrowseFolder = async () => {
    const sel = await openDialog({
      directory: true,
      multiple: false,
      title: isVi ? "Chọn thư mục chứa Template DAW" : "Select DAW Template Folder",
    });
    if (typeof sel === "string" && sel.trim()) {
      onAddCustomDir(sel.trim());
    }
  };

  const handleBrowseFile = async () => {
    const sel = (await openDialog({
      multiple: true,
      filters: [{ name: "DAW Templates", extensions: TEMPLATE_FILTER_EXTS }],
      title: isVi ? "Thêm file Template DAW" : "Add DAW Template File",
    })) as string | string[] | null;
    if (typeof sel === "string" && sel.trim()) {
      onAddPinnedFile(sel.trim());
    } else if (Array.isArray(sel)) {
      for (const p of sel) {
        if (typeof p === "string" && p.trim()) onAddPinnedFile(p.trim());
      }
    }
  };

  const handleInspect = async (tpl: DawTemplateItem) => {
    if (expandedId === tpl.id && inspectedMap[tpl.id]) {
      setExpandedId(null);
      return;
    }
    setExpandedId(tpl.id);
    if (inspectedMap[tpl.id]) return;
    setInspectingId(tpl.id);
    setInspectErrMap((p) => {
      const n = { ...p };
      delete n[tpl.id];
      return n;
    });
    try {
      const res = await invoke<InspectedProject>("inspect_project", {
        path: tpl.path,
        groupVocals: true,
        customBuses: customBuses ?? [],
      });
      setInspectedMap((p) => ({ ...p, [tpl.id]: res }));
    } catch (e) {
      setInspectErrMap((p) => ({ ...p, [tpl.id]: String(e) }));
    } finally {
      setInspectingId(null);
    }
  };

  const sourceBadgeLabel = (src: DawTemplateItem["source"]) => {
    if (src === "user") return isVi ? "DAW User" : "User";
    if (src === "factory") return isVi ? "Mặc định DAW" : "Factory";
    if (src === "custom") return isVi ? "Thư mục thêm" : "Custom Dir";
    return isVi ? "Đã ghim" : "Pinned";
  };

  return (
    <div className="templates-view">
      <div className="bus-toolbar">
        <div>
          <h2 className="preview-title">
            {isVi ? "DAW Templates gốc" : "Native DAW Templates"}
          </h2>
          <p className="view-subtitle-inline">
            {isVi
              ? "Tự động quét template bạn đã tạo sẵn trong DAW (giữ nguyên routing, Control Room & VST/FX)."
              : "Discovered from your DAW template folders on disk — preserves routing, Control Room & VST/FX chains."}
          </p>
        </div>
        <div className="bus-toolbar-right">
          <button type="button" className="win-btn compact" onClick={handleBrowseFolder}>
            <FolderIcon size={12} /> {isVi ? "+ Thêm thư mục" : "+ Add Folder"}
          </button>
          <button type="button" className="win-btn compact" onClick={handleBrowseFile}>
            <PlusIcon size={12} /> {isVi ? "+ Thêm file" : "+ Add File"}
          </button>
          <button
            type="button"
            className="win-btn compact"
            disabled={loading}
            onClick={onRefresh}
            title={isVi ? "Quét lại template" : "Rescan template folders"}
          >
            <RefreshIcon size={12} /> {loading ? (isVi ? "Đang quét..." : "Scanning...") : (isVi ? "Làm mới" : "Refresh")}
          </button>
        </div>
      </div>

      <div className="templates-filter-bar">
        <div className="templates-daw-pills">
          <button
            type="button"
            className={`win-chip compact ${dawFilter === "all" ? "selected" : ""}`}
            onClick={() => setDawFilter("all")}
          >
            {isVi ? "Tất cả" : "All"} ({dawCounts.all || 0})
          </button>
          {WRITABLE_DAW_CAPABILITIES.map((d) => {
            const cnt = dawCounts[d.id] || 0;
            if (cnt === 0 && dawFilter !== d.id) return null;
            return (
              <button
                key={d.id}
                type="button"
                className={`win-chip compact ${dawFilter === d.id ? "selected" : ""}`}
                onClick={() => setDawFilter(d.id)}
              >
                {d.name} ({cnt})
              </button>
            );
          })}
        </div>

        <div className="templates-filter-right">
          <label className="win-inline-check">
            <input
              type="checkbox"
              checked={includeFactory}
              onChange={(e) => onToggleIncludeFactory(e.target.checked)}
            />
            <span>{isVi ? "Gồm Factory" : "Include Factory"}</span>
          </label>
          <div className="templates-search-wrap">
            <SearchIcon size={12} />
            <input
              type="search"
              className="win-input compact"
              placeholder={isVi ? "Tìm template..." : "Search templates..."}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>
      </div>

      {customTemplateDirs.length > 0 && (
        <div className="templates-custom-dirs">
          <span className="templates-custom-lbl">{isVi ? "Thư mục riêng:" : "Custom folders:"}</span>
          {customTemplateDirs.map((dir) => (
            <span key={dir} className="win-pill templates-dir-pill" title={dir}>
              <span>{dir}</span>
              <button
                type="button"
                className="templates-pill-x"
                onClick={() => onRemoveCustomDir(dir)}
                title={isVi ? "Bỏ thư mục" : "Remove folder"}
              >
                <ClearIcon size={10} />
              </button>
            </span>
          ))}
        </div>
      )}

      {filtered.length === 0 ? (
        <div className="win-card templates-empty-card">
          <TemplateIcon size={28} />
          <h3>
            {templates.length === 0
              ? isVi
                ? "Chưa tìm thấy DAW Template nào trên máy"
                : "No DAW Templates Found Yet"
              : isVi
                ? "Không có template khớp bộ lọc"
                : "No Matching Templates"}
          </h3>
          <p>
            {isVi
              ? "Hãy lưu template trong Nuendo / Cubase / FL Studio / REAPER / Ableton, hoặc bấm + Thêm thư mục / + Thêm file ở trên để trỏ tới file template của bạn."
              : "Save your routing & plugin templates inside Nuendo, Cubase, FL Studio, REAPER, or Ableton, or click + Add Folder / + Add File above to link any template."}
          </p>
          {scannedDirs.length > 0 && (
            <div className="templates-scanned-note">
              {isVi ? "Đã quét:" : "Scanned:"} {scannedDirs.join(" • ")}
            </div>
          )}
        </div>
      ) : (
        <div className="templates-grid">
          {filtered.map((tpl) => {
            const isDefault =
              tpl.writable && normPath(defaultTemplates[tpl.daw_id]) === normPath(tpl.path);
            const isExpanded = expandedId === tpl.id;
            const inspected = inspectedMap[tpl.id];
            const inspErr = inspectErrMap[tpl.id];
            const isInspecting = inspectingId === tpl.id;
            const readOnlyHint = isVi
              ? "Định dạng chỉ đọc (.song) — hãy xuất .dawproject từ Studio One để dùng tạo Project mới"
              : "Read-only format (.song) — export .dawproject from Studio One to use in Create Project";

            return (
              <div key={tpl.id} className={`win-card template-card ${isDefault ? "is-default" : ""}`}>
                <div className="template-card-head">
                  <div className="template-card-badges">
                    <span className="win-pill daw-pill">{tpl.daw_label}</span>
                    <span className={`win-pill source-pill src-${tpl.source}`}>
                      {sourceBadgeLabel(tpl.source)}
                    </span>
                  </div>
                  <button
                    type="button"
                    className={`win-icon-btn ${isDefault ? "star-active" : ""}`}
                    disabled={!tpl.writable}
                    onClick={() => {
                      if (!tpl.writable) return;
                      onSetDefaultForDaw(tpl.daw_id, isDefault ? null : tpl.path);
                    }}
                    title={
                      !tpl.writable
                        ? readOnlyHint
                        : isDefault
                          ? isVi
                            ? "Bỏ mặc định cho DAW này"
                            : "Unset default for this DAW"
                          : isVi
                            ? "Đặt làm Template mặc định khi tạo Project mới"
                            : "Set as default template for this DAW"
                    }
                  >
                    <StarIcon size={13} />
                  </button>
                </div>

                <div className="template-card-title" title={tpl.name}>
                  {tpl.name}
                </div>
                <div className="template-card-meta" title={tpl.path}>
                  <span>{tpl.folder_hint}</span>
                  <span>•</span>
                  <span>{formatBytes(tpl.size_bytes)}</span>
                </div>

                {isExpanded && (
                  <div className="template-inspect-box">
                    {isInspecting && (
                      <div className="template-inspect-loading">
                        {isVi ? "Đang đọc cấu trúc template..." : "Inspecting template..."}
                      </div>
                    )}
                    {inspErr && <div className="template-inspect-err">{inspErr}</div>}
                    {inspected && (
                      <div className="template-inspect-details">
                        <div className="template-inspect-stats">
                          <span>{inspected.bpm !== null ? `${Math.round(inspected.bpm)} BPM` : "Auto BPM"}</span>
                          <span>•</span>
                          <span>{inspected.time_sig}</span>
                          <span>•</span>
                          <span>
                            {inspected.tracks.length} {isVi ? "track" : "tracks"}
                          </span>
                        </div>
                        {inspected.tracks.length > 0 && (
                          <div className="template-inspect-tracks">
                            {inspected.tracks.slice(0, 8).map((tr: TrackItem, i: number) => (
                              <span key={`${tr.name}-${i}`} className="win-pill">
                                {tr.name}
                              </span>
                            ))}
                            {inspected.tracks.length > 8 && (
                              <span className="win-pill">+{inspected.tracks.length - 8}</span>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}

                <div className="template-card-actions">
                  <button
                    type="button"
                    className="win-btn win-btn-accent compact"
                    disabled={!tpl.writable}
                    onClick={() => {
                      if (tpl.writable) onUseTemplate(tpl);
                    }}
                    title={!tpl.writable ? readOnlyHint : undefined}
                  >
                    <PlayIcon size={11} />
                    <span>{isVi ? "Dùng để tạo Project" : "Use in Create Project"}</span>
                  </button>
                  <button
                    type="button"
                    className="win-btn compact"
                    onClick={() => void handleInspect(tpl)}
                    title={isVi ? "Xem track & BPM bên trong template" : "Inspect tracks & BPM inside template"}
                  >
                    <EyeIcon size={12} />
                  </button>
                  <button
                    type="button"
                    className="win-btn compact"
                    onClick={() => invoke("reveal_in_explorer", { path: tpl.path }).catch(() => {})}
                    title={isVi ? "Mở thư mục chứa file" : "Reveal in Explorer"}
                  >
                    <FolderOpenIcon size={12} />
                  </button>
                  {tpl.source === "pinned" && (
                    <button
                      type="button"
                      className="win-btn compact subtle"
                      onClick={() => onRemovePinnedFile(tpl.path)}
                      title={isVi ? "Bỏ ghim template" : "Remove pinned template"}
                    >
                      <TrashIcon size={12} />
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
