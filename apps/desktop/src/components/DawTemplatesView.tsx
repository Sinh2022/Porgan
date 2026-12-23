import React, { useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { WRITABLE_DAW_CAPABILITIES } from "../settings/dawCapabilities";
import { CustomBusConfig, DawTemplateItem, InspectedProject, LanguageCode, TrackItem } from "../types";
import {
  ClearIcon,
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
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [inspectingId, setInspectingId] = useState<string | null>(null);
  const [inspectedMap, setInspectedMap] = useState<Record<string, InspectedProject>>({});
  const [inspectErrMap, setInspectErrMap] = useState<Record<string, string>>({});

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

  const selectedTpl = useMemo(
    () => filtered.find((t) => t.id === selectedId) || filtered[0] || null,
    [filtered, selectedId]
  );

  useEffect(() => {
    if (!selectedTpl) return;
    if (selectedId !== selectedTpl.id) {
      setSelectedId(selectedTpl.id);
    }
    if (inspectedMap[selectedTpl.id] || inspectErrMap[selectedTpl.id] || inspectingId === selectedTpl.id) {
      return;
    }
    let active = true;
    setInspectingId(selectedTpl.id);
    invoke<InspectedProject>("inspect_project", {
      path: selectedTpl.path,
      groupVocals: true,
      customBuses: customBuses ?? [],
    })
      .then((res) => {
        if (active) setInspectedMap((p) => ({ ...p, [selectedTpl.id]: res }));
      })
      .catch((e) => {
        if (active) setInspectErrMap((p) => ({ ...p, [selectedTpl.id]: String(e) }));
      })
      .finally(() => {
        if (active) setInspectingId(null);
      });
    return () => {
      active = false;
    };
  }, [selectedTpl, selectedId, inspectedMap, inspectErrMap, inspectingId, customBuses]);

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

  const sourceBadgeLabel = (src: DawTemplateItem["source"]) => {
    if (src === "user") return "User";
    if (src === "factory") return "Factory";
    if (src === "custom") return "Custom";
    return "Pinned";
  };

  const selectedIsDefault = Boolean(
    selectedTpl &&
      selectedTpl.writable &&
      normPath(defaultTemplates[selectedTpl.daw_id]) === normPath(selectedTpl.path)
  );
  const selectedInspected = selectedTpl ? inspectedMap[selectedTpl.id] : undefined;
  const selectedInspectErr = selectedTpl ? inspectErrMap[selectedTpl.id] : undefined;
  const selectedInspecting = Boolean(selectedTpl && inspectingId === selectedTpl.id);
  const readOnlyHint = isVi
    ? "Định dạng chỉ đọc (.song) — xuất .dawproject từ Studio One để dùng tạo Project"
    : "Read-only format (.song) — export .dawproject from Studio One to use";

  return (
    <div className="templates-view">
      <div className="ws-empty-header">
        <h1 className="ws-page-title">{isVi ? "DAW TEMPLATES" : "DAW TEMPLATES"}</h1>
        <div className="ws-header-actions">
          <select
            className="win-select compact"
            aria-label={isVi ? "Lọc theo DAW" : "Filter by DAW"}
            value={dawFilter}
            onChange={(e) => setDawFilter(e.target.value)}
          >
            <option value="all">{isVi ? "Tất cả DAW" : "All DAWs"} ({dawCounts.all || 0})</option>
            {WRITABLE_DAW_CAPABILITIES.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({dawCounts[d.id] || 0})
              </option>
            ))}
          </select>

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

          <label className="win-inline-check">
            <input
              type="checkbox"
              checked={includeFactory}
              onChange={(e) => onToggleIncludeFactory(e.target.checked)}
            />
            <span>Factory</span>
          </label>

          <button type="button" className="win-btn compact" onClick={handleBrowseFolder}>
            <FolderIcon size={12} /> {isVi ? "+ Thư mục" : "+ Folder"}
          </button>
          <button type="button" className="win-btn compact" onClick={handleBrowseFile}>
            <PlusIcon size={12} /> {isVi ? "+ File" : "+ File"}
          </button>
          <button
            type="button"
            className="win-btn compact subtle"
            disabled={loading}
            onClick={onRefresh}
            title={isVi ? "Quét lại template" : "Rescan template folders"}
          >
            <RefreshIcon size={12} />
          </button>
        </div>
      </div>

      {customTemplateDirs.length > 0 && (
        <div className="templates-custom-dirs">
          <span className="templates-custom-lbl">{isVi ? "Thư mục riêng:" : "Custom folders:"}</span>
          {customTemplateDirs.map((dir) => (
            <span key={dir} className="templates-dir-item" title={dir}>
              <span className="mono-path">{dir}</span>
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
        <div className="templates-empty-flat">
          <TemplateIcon size={22} />
          <span>
            {templates.length === 0
              ? isVi
                ? "Không tìm thấy template nào"
                : "No templates found"
              : isVi
                ? "Không có template khớp bộ lọc"
                : "No matching templates"}
          </span>
          <div className="ws-header-actions">
            <button type="button" className="win-btn compact" onClick={handleBrowseFolder}>
              <FolderIcon size={12} /> {isVi ? "Thêm thư mục" : "Add Folder"}
            </button>
            <button type="button" className="win-btn compact" onClick={handleBrowseFile}>
              <PlusIcon size={12} /> {isVi ? "Thêm file" : "Add File"}
            </button>
          </div>
          {scannedDirs.length > 0 && (
            <div className="templates-scanned-note mono-path">
              {scannedDirs.join(" • ")}
            </div>
          )}
        </div>
      ) : (
        <div className="templates-split">
          {/* Left 65%: Template Library Table */}
          <div className="templates-list-pane">
            <table className="ws-table">
              <thead>
                <tr>
                  <th>{isVi ? "Tên Template" : "Name"}</th>
                  <th>DAW</th>
                  <th>{isVi ? "Nguồn" : "Source"}</th>
                  <th className="num">{isVi ? "Kích thước" : "Size"}</th>
                  <th className="num" style={{ width: 32 }} />
                </tr>
              </thead>
              <tbody>
                {filtered.map((tpl) => {
                  const isDefault =
                    tpl.writable && normPath(defaultTemplates[tpl.daw_id]) === normPath(tpl.path);
                  const isSelected = selectedTpl?.id === tpl.id;
                  return (
                    <tr
                      key={tpl.id}
                      className={`ws-table-row-click ${isSelected ? "selected" : ""}`}
                      onClick={() => setSelectedId(tpl.id)}
                      onDoubleClick={() => {
                        if (tpl.writable) onUseTemplate(tpl);
                      }}
                    >
                      <td className="ws-td-strong" title={tpl.path}>
                        {tpl.name}
                      </td>
                      <td className="ws-td-muted">{tpl.daw_label}</td>
                      <td className="ws-td-muted">{sourceBadgeLabel(tpl.source)}</td>
                      <td className="num ws-td-muted">{formatBytes(tpl.size_bytes)}</td>
                      <td className="num">
                        {isDefault && <StarIcon size={12} className="tpl-default-star" />}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Right 35%: Template Inspector */}
          {selectedTpl && (
            <aside className="templates-inspector">
              <div className="tpl-insp-header">
                <div className="tpl-insp-title" title={selectedTpl.name}>
                  {selectedTpl.name}
                </div>
                <button
                  type="button"
                  className={`win-icon-btn ${selectedIsDefault ? "star-active" : ""}`}
                  disabled={!selectedTpl.writable}
                  onClick={() => {
                    if (!selectedTpl.writable) return;
                    onSetDefaultForDaw(selectedTpl.daw_id, selectedIsDefault ? null : selectedTpl.path);
                  }}
                  title={
                    !selectedTpl.writable
                      ? readOnlyHint
                      : selectedIsDefault
                        ? isVi
                          ? "Bỏ mặc định cho DAW này"
                          : "Unset default for this DAW"
                        : isVi
                          ? "Đặt làm Template mặc định"
                          : "Set as default template"
                  }
                >
                  <StarIcon size={13} />
                </button>
              </div>

              <div className="tpl-insp-kv">
                <div className="tpl-insp-row">
                  <span>DAW</span>
                  <span>{selectedTpl.daw_label}</span>
                </div>
                <div className="tpl-insp-row">
                  <span>{isVi ? "Nguồn" : "Source"}</span>
                  <span>{sourceBadgeLabel(selectedTpl.source)}</span>
                </div>
                <div className="tpl-insp-row">
                  <span>{isVi ? "Kích thước" : "Size"}</span>
                  <span className="num">{formatBytes(selectedTpl.size_bytes)}</span>
                </div>
                <div className="tpl-insp-row">
                  <span>{isVi ? "Đường dẫn" : "Path"}</span>
                  <span className="mono-path tpl-insp-path" title={selectedTpl.path}>
                    {selectedTpl.path}
                  </span>
                </div>
                <div className="tpl-insp-row">
                  <span>BPM</span>
                  <span className="num">
                    {selectedInspecting
                      ? "..."
                      : selectedInspected
                        ? selectedInspected.bpm !== null
                          ? Math.round(selectedInspected.bpm)
                          : "Auto"
                        : "—"}
                  </span>
                </div>
                <div className="tpl-insp-row">
                  <span>Time Sig</span>
                  <span className="num">{selectedInspected ? selectedInspected.time_sig : "—"}</span>
                </div>
                <div className="tpl-insp-row">
                  <span>Tracks</span>
                  <span className="num">{selectedInspected ? selectedInspected.tracks.length : "—"}</span>
                </div>
              </div>

              {selectedInspectErr && <div className="template-inspect-err">{selectedInspectErr}</div>}

              {selectedInspected && selectedInspected.tracks.length > 0 && (
                <div className="tpl-insp-tracks-block">
                  <div className="ws-section-label">{isVi ? "TRACKS TRONG TEMPLATE" : "TEMPLATE TRACKS"}</div>
                  <div className="tpl-insp-track-list">
                    {selectedInspected.tracks.slice(0, 18).map((tr: TrackItem, i: number) => (
                      <div key={`${tr.name}-${i}`} className="tpl-insp-track-item">
                        <span>{tr.name}</span>
                        <span className="ws-td-muted">{tr.bus || "—"}</span>
                      </div>
                    ))}
                    {selectedInspected.tracks.length > 18 && (
                      <div className="ws-td-muted" style={{ fontSize: 11.5, paddingTop: 4 }}>
                        +{selectedInspected.tracks.length - 18} more
                      </div>
                    )}
                  </div>
                </div>
              )}

              <div className="tpl-insp-actions">
                <button
                  type="button"
                  className="win-btn win-btn-accent"
                  disabled={!selectedTpl.writable}
                  onClick={() => {
                    if (selectedTpl.writable) onUseTemplate(selectedTpl);
                  }}
                  title={!selectedTpl.writable ? readOnlyHint : undefined}
                >
                  <PlayIcon size={11} />
                  <span>{isVi ? "Dùng Template" : "Use Template"}</span>
                </button>
                <button
                  type="button"
                  className="win-btn"
                  onClick={() => invoke("reveal_in_explorer", { path: selectedTpl.path }).catch(() => {})}
                  title={isVi ? "Mở thư mục chứa file" : "Reveal in Explorer"}
                >
                  <FolderOpenIcon size={12} />
                </button>
                {selectedTpl.source === "pinned" && (
                  <button
                    type="button"
                    className="win-btn subtle"
                    onClick={() => onRemovePinnedFile(selectedTpl.path)}
                    title={isVi ? "Bỏ ghim template" : "Remove pinned template"}
                  >
                    <TrashIcon size={12} />
                  </button>
                )}
              </div>
            </aside>
          )}
        </div>
      )}
    </div>
  );
};
