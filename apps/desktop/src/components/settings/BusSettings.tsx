import React, { useMemo, useState } from "react";
import { BUS_COLOR_PALETTE } from "../../busCatalog";
import { BUS_DESCRIPTIONS } from "../../settings/settingsDefaults";
import { isValidHexColor } from "../../settings/settingsValidation";
import { AppSettings, CustomBusConfig, TrackItem } from "../../types";
import { PlusIcon, TrashIcon } from "../Icons";
import { HelpTooltip, ToggleSettingRow } from "./SettingRow";

interface BusSettingsProps {
  settings: AppSettings;
  loadedTracks: TrackItem[] | null;
  busOverrides: Record<string, string | null>;
  highlightedId: string | null;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  onAddCustomBus: (name: string, hexColor: string, keywords?: string[]) => CustomBusConfig | null;
  onUpdateBusConfig: (
    id: string,
    patch: Partial<Pick<CustomBusConfig, "name" | "hex_color" | "enabled" | "keywords">>
  ) => boolean;
  onDeleteCustomBus: (id: string) => void;
}

const BusManagerRow: React.FC<{
  bus: CustomBusConfig;
  isVi: boolean;
  trackCount: number | null;
  highlighted?: boolean;
  onUpdate: BusSettingsProps["onUpdateBusConfig"];
  onRequestDelete: (bus: CustomBusConfig) => void;
}> = ({ bus, isVi, trackCount, highlighted, onUpdate, onRequestDelete }) => {
  const [nameDraft, setNameDraft] = useState(bus.name);
  const [hexDraft, setHexDraft] = useState(bus.hex_color);
  const [kwOpen, setKwOpen] = useState(false);
  const [kwDraft, setKwDraft] = useState((bus.keywords || []).join(", "));
  const [rowErr, setRowErr] = useState<string | null>(null);

  React.useEffect(() => {
    setNameDraft(bus.name);
    setHexDraft(bus.hex_color);
    setKwDraft((bus.keywords || []).join(", "));
  }, [bus.name, bus.hex_color, bus.keywords]);

  const isCatchAll = bus.id === "FX BUS";
  const isEnabled = bus.enabled !== false;
  const desc = bus.isCustom
    ? isVi
      ? "Bus tùy chỉnh do người dùng tạo."
      : "User-created custom Bus category."
    : BUS_DESCRIPTIONS[bus.id] || "";

  const commitName = () => {
    const clean = nameDraft.trim();
    if (!clean) {
      setNameDraft(bus.name);
      return;
    }
    if (clean === bus.name) return;
    const ok = onUpdate(bus.id, { name: clean });
    if (!ok) {
      setRowErr(isVi ? `Tên Bus "${clean}" đã tồn tại.` : `Duplicate Bus name "${clean}".`);
      setNameDraft(bus.name);
    } else {
      setRowErr(null);
    }
  };

  const commitHex = (raw: string) => {
    setHexDraft(raw);
    const trimmed = raw.trim();
    if (isValidHexColor(trimmed)) {
      setRowErr(null);
      onUpdate(bus.id, { hex_color: trimmed.toUpperCase() });
    } else {
      setRowErr(isVi ? "Mã màu HEX phải có dạng #RRGGBB." : "HEX color must be #RRGGBB.");
    }
  };

  const commitKeywords = () => {
    const list = kwDraft
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    onUpdate(bus.id, { keywords: list });
  };

  return (
    <div
      data-setting-id={bus.id === "VOCAL BUS" ? "groupVocals" : undefined}
      className={`st-bus-row ${!isEnabled ? "disabled" : ""} ${highlighted ? "st-row-highlight" : ""}`}
      title={desc}
    >
      <div className="st-bus-main">
        <label className="cfg-color-swatch" style={{ backgroundColor: bus.hex_color }}>
          <input
            type="color"
            className="cfg-color-native"
            aria-label={`Color for ${bus.name}`}
            value={isValidHexColor(bus.hex_color) ? bus.hex_color : "#60CDFF"}
            onChange={(e) => {
              const hex = e.target.value.toUpperCase();
              setHexDraft(hex);
              setRowErr(null);
              onUpdate(bus.id, { hex_color: hex });
            }}
          />
        </label>

        <div className="st-bus-fields">
          <div className="st-bus-top-line">
            <input
              type="text"
              className="cfg-bus-name-input"
              aria-label={`Bus name ${bus.name}`}
              value={nameDraft}
              onChange={(e) => setNameDraft(e.target.value)}
              onBlur={commitName}
              onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
            />
            <input
              type="text"
              className="st-hex-input"
              aria-label={`HEX color for ${bus.name}`}
              value={hexDraft}
              maxLength={7}
              onChange={(e) => commitHex(e.target.value)}
            />
            <span className={`cfg-bus-badge ${bus.isCustom ? "custom" : ""}`}>
              {bus.isCustom ? (isVi ? "Tùy chỉnh" : "Custom") : isVi ? "Mặc định" : "Built-in"}
            </span>
            {bus.id === "VOCAL BUS" && (
              <HelpTooltip
                text={
                  isVi
                    ? "Gom các track Vocal vào VOCAL BUS. Tắt để giữ track Vocal ở cấp ngoài cùng."
                    : "Routes classified vocal tracks into VOCAL BUS. Disable to keep vocal tracks ungrouped at top level."
                }
              />
            )}
            {trackCount !== null && (
              <span className="st-bus-count">{trackCount} trk</span>
            )}
          </div>
          {rowErr && <div className="st-inline-err">{rowErr}</div>}
        </div>

        <div className="st-bus-actions">
          <button
            type="button"
            className="win-btn compact st-kw-btn"
            onClick={() => setKwOpen((v) => !v)}
            title={isVi ? "Từ khóa phân loại tự động" : "Classifier keywords"}
          >
            {isVi ? "Từ khóa" : "Keywords"}
            {(bus.keywords?.length || 0) > 0 ? ` (${bus.keywords!.length})` : ""}
          </button>

          {bus.isCustom ? (
            <button
              type="button"
              className="win-icon-btn cfg-bus-del"
              onClick={() => onRequestDelete(bus)}
              aria-label={`Delete ${bus.name}`}
              title={isVi ? `Xóa ${bus.name}` : `Delete ${bus.name}`}
            >
              <TrashIcon size={12} />
            </button>
          ) : isCatchAll ? (
            <span className="cfg-bus-locked st-bus-always-on">{isVi ? "Luôn bật" : "Always on"}</span>
          ) : (
            <button
              type="button"
              role="switch"
              aria-checked={isEnabled}
              aria-label={`Toggle ${bus.name}`}
              className={`win-switch compact-switch ${isEnabled ? "on" : ""}`}
              onClick={() => onUpdate(bus.id, { enabled: !isEnabled })}
            >
              <span className="win-switch-thumb" />
            </button>
          )}
        </div>
      </div>

      {kwOpen && (
        <div className="st-bus-kw-box">
          <input
            type="text"
            className="win-input compact"
            placeholder={
              isVi
                ? "Nhập từ khóa cách nhau bởi dấu phẩy (VD: sax, solo horn, sub808)"
                : "Comma-separated track keywords (e.g. sax, solo horn, sub808)"
            }
            title={
              isVi
                ? "Khớp trực tiếp trong Python classifier khi nạp hoặc xuất project."
                : "Matched directly by the Python classifier during inspect and export."
            }
            value={kwDraft}
            onChange={(e) => setKwDraft(e.target.value)}
            onBlur={commitKeywords}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          />
        </div>
      )}
    </div>
  );
};

export const BusSettings: React.FC<BusSettingsProps> = ({
  settings,
  loadedTracks,
  busOverrides,
  highlightedId,
  onUpdateSettings,
  onAddCustomBus,
  onUpdateBusConfig,
  onDeleteCustomBus,
}) => {
  const isVi = settings.system.general.language === "vi-VN";
  const buses = settings.busConfigs || [];
  const builtinBuses = buses.filter((b) => !b.isCustom);
  const customBuses = buses.filter((b) => b.isCustom);

  const [newName, setNewName] = useState("");
  const [newColor, setNewColor] = useState(BUS_COLOR_PALETTE[8]);
  const [newKw, setNewKw] = useState("");
  const [addErr, setAddErr] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<CustomBusConfig | null>(null);

  const trackCounts = useMemo(() => {
    if (!loadedTracks) return null;
    const map = new Map<string, number>();
    for (const t of loadedTracks) {
      const b = busOverrides[t.name] !== undefined ? busOverrides[t.name] : t.bus;
      if (b) map.set(b, (map.get(b) || 0) + 1);
    }
    return map;
  }, [loadedTracks, busOverrides]);

  const handleAdd = () => {
    const clean = newName.trim();
    if (!clean) {
      setAddErr(isVi ? "Tên Bus không được để trống." : "Bus name cannot be empty.");
      return;
    }
    const kws = newKw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const created = onAddCustomBus(clean, newColor, kws);
    if (!created) {
      setAddErr(isVi ? `Bus "${clean}" đã tồn tại.` : `Bus "${clean}" already exists.`);
    } else {
      setNewName("");
      setNewKw("");
      setAddErr(null);
    }
  };

  const handleDeleteRequest = (bus: CustomBusConfig) => {
    const isReferenced =
      Object.values(busOverrides).includes(bus.name) ||
      (bus.keywords && bus.keywords.length > 0);
    if (isReferenced) {
      setConfirmDelete(bus);
    } else {
      onDeleteCustomBus(bus.id);
    }
  };

  return (
    <div className="st-cat-stack">
      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Quy tắc gom nhóm" : "Organization Rules"}</h3>
        <ToggleSettingRow
          id="colorChildren"
          label={isVi ? "Đồng bộ màu track con theo màu Bus" : "Sync child-track colors with Bus colors"}
          description={
            isVi
              ? "Áp dụng màu Bus cho tất cả track con nằm trong Bus đó."
              : "Apply parent Bus colors to child tracks and clips."
          }
          checked={settings.colorChildren}
          highlighted={highlightedId === "colorChildren"}
          onChange={(v) => onUpdateSettings({ colorChildren: v })}
        />
      </section>

      <section className="st-group" data-setting-id="busManager">
        <div className="st-group-head-row">
          <h3 className="st-group-title">
            {isVi ? "Quản lý Bus & Từ khóa" : "Bus Manager & Classifier Keywords"}
          </h3>
        </div>

        <div className="st-add-bus-card">
          <label className="cfg-color-swatch" style={{ backgroundColor: newColor }}>
            <input
              type="color"
              className="cfg-color-native"
              aria-label="New Custom Bus Color"
              value={newColor}
              onChange={(e) => setNewColor(e.target.value.toUpperCase())}
            />
          </label>
          <input
            type="text"
            className="win-input compact"
            placeholder={isVi ? "Tên Bus tùy chỉnh (VD: SUB, HORN)" : "New custom Bus name (e.g. SUB, HORN)"}
            value={newName}
            onChange={(e) => {
              setNewName(e.target.value);
              if (addErr) setAddErr(null);
            }}
            onKeyDown={(e) => e.key === "Enter" && handleAdd()}
          />
          <input
            type="text"
            className="win-input compact"
            placeholder={isVi ? "Từ khóa (tùy chọn, dấu phẩy)" : "Keywords (optional, comma-separated)"}
            value={newKw}
            onChange={(e) => setNewKw(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleAdd()}
          />
          <button type="button" className="win-btn compact win-btn-accent" onClick={handleAdd}>
            <PlusIcon size={12} />
            <span>{isVi ? "Thêm Bus" : "Add Bus"}</span>
          </button>
        </div>
        {addErr && <div className="st-inline-err">{addErr}</div>}

        {customBuses.length > 0 && (
          <div className="st-bus-subsec">
            <div className="st-subsec-label">
              {isVi ? `Bus tùy chỉnh (${customBuses.length})` : `Custom Buses (${customBuses.length})`}
            </div>
            <div className="st-bus-list">
              {customBuses.map((b) => (
                <BusManagerRow
                  key={b.id}
                  bus={b}
                  isVi={isVi}
                  trackCount={trackCounts ? trackCounts.get(b.name) || 0 : null}
                  onUpdate={onUpdateBusConfig}
                  onRequestDelete={handleDeleteRequest}
                />
              ))}
            </div>
          </div>
        )}

        <div className="st-bus-subsec">
          <div className="st-subsec-label">
            {isVi ? `Bus mặc định (${builtinBuses.length})` : `Built-in Buses (${builtinBuses.length})`}
          </div>
          <div className="st-bus-list">
            {builtinBuses.map((b) => (
              <BusManagerRow
                key={b.id}
                bus={b}
                isVi={isVi}
                trackCount={trackCounts ? trackCounts.get(b.name) || 0 : null}
                highlighted={b.id === "VOCAL BUS" && highlightedId === "groupVocals"}
                onUpdate={onUpdateBusConfig}
                onRequestDelete={handleDeleteRequest}
              />
            ))}
          </div>
        </div>
      </section>

      {confirmDelete && (
        <div className="cfg-modal-backdrop" onClick={() => setConfirmDelete(null)}>
          <div className="cfg-modal io-confirm-dialog" onClick={(e) => e.stopPropagation()}>
            <h3 className="cfg-title" style={{ marginBottom: 8 }}>
              {isVi ? `Xóa Bus "${confirmDelete.name}"?` : `Delete Custom Bus "${confirmDelete.name}"?`}
            </h3>
            <p className="io-sub-muted" style={{ marginBottom: 14, lineHeight: 1.5 }}>
              {isVi
                ? "Bus này đang có từ khóa phân loại hoặc được gán cho track hiện tại. Xóa định nghĩa Bus sẽ không xóa track DAW hay file WAV của bạn."
                : "This custom Bus has active classification rules or project overrides. Deleting a Bus definition will not delete any DAW tracks or WAV files."}
            </p>
            <div className="io-btn-row" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="win-btn" onClick={() => setConfirmDelete(null)}>
                {isVi ? "Hủy" : "Cancel"}
              </button>
              <button
                type="button"
                className="win-btn win-btn-accent"
                onClick={() => {
                  onDeleteCustomBus(confirmDelete.id);
                  setConfirmDelete(null);
                }}
              >
                {isVi ? "Xóa Bus" : "Delete Bus"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
