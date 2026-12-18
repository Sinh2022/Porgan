import React, { useEffect, useMemo, useRef, useState } from "react";
import { createT } from "../../i18n";
import {
  SETTINGS_CATEGORIES,
  SETTINGS_SEARCH_INDEX,
  SearchableSettingItem,
} from "../../settings/settingsSections";
import { validateAppSettings } from "../../settings/settingsValidation";
import {
  AppSettings,
  CustomBusConfig,
  GainStageConfigState,
  GitHubReportKind,
  LogEntry,
  SaveStatus,
  SettingsCategoryId,
  SilenceConfigState,
  SystemSettings,
  TrackItem,
} from "../../types";
import { ResetIcon, SearchIcon } from "../Icons";
import { BusSettings } from "./BusSettings";
import { CompatibilitySettings } from "./CompatibilitySettings";
import { DawExportSettings } from "./DawExportSettings";
import { DiagnosticsSettings } from "./DiagnosticsSettings";
import { GainStageSettings } from "./GainStageSettings";
import { GeneralSettings } from "./GeneralSettings";
import { MarkerSettings } from "./MarkerSettings";
import { NetworkUpdatesSettings } from "./NetworkUpdatesSettings";
import { ProjectSafetySettings } from "./ProjectSafetySettings";
import { SilenceSettings } from "./SilenceSettings";
import { TempoSettings } from "./TempoSettings";

export interface SettingsViewProps {
  settings: AppSettings;
  defaultOutDir: string;
  engineVersion: string;
  appVersion: string;
  activeCategory: SettingsCategoryId;
  onSelectCategory: (cat: SettingsCategoryId) => void;
  saveStatus: SaveStatus;
  saveError: string | null;
  lastSavedAt: string | null;
  hasPrevSettings: boolean;
  loadedTracks: TrackItem[] | null;
  busOverrides: Record<string, string | null>;
  projectBpm: number | null;
  detectedBpm: number | null;
  logs: LogEntry[];
  onUpdateSettings: (
    updater: Partial<AppSettings> | ((prev: AppSettings) => AppSettings),
    opts?: { immediate?: boolean }
  ) => void;
  onUpdateSilence: (patch: Partial<SilenceConfigState>, immediate?: boolean) => void;
  onUpdateGainStage: (patch: Partial<GainStageConfigState>, immediate?: boolean) => void;
  onAddCustomBus: (name: string, hexColor: string, keywords?: string[]) => CustomBusConfig | null;
  onUpdateBusConfig: (
    id: string,
    patch: Partial<Pick<CustomBusConfig, "name" | "hex_color" | "enabled" | "keywords">>
  ) => boolean;
  onDeleteCustomBus: (id: string) => void;
  onRetrySave: () => Promise<boolean>;
  onResetCategory: (cat: SettingsCategoryId) => void;
  onResetAll: (preserveRecent: boolean) => void;
  onImportSettings: (
    raw: unknown
  ) => { ok: true; warnings: string[] } | { ok: false; error: string };
  onRestorePrevious: () => Promise<{ ok: boolean; error?: string }>;
  onTestSound: () => void;
  onOpenReportModal: (kind: GitHubReportKind) => void;
  onOpenGainStageWorkspace: () => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  settings,
  defaultOutDir,
  engineVersion,
  appVersion,
  activeCategory,
  onSelectCategory,
  saveStatus,
  saveError,
  lastSavedAt,
  hasPrevSettings,
  loadedTracks,
  busOverrides,
  projectBpm,
  detectedBpm,
  logs,
  onUpdateSettings,
  onUpdateSilence,
  onUpdateGainStage,
  onAddCustomBus,
  onUpdateBusConfig,
  onDeleteCustomBus,
  onRetrySave,
  onResetCategory,
  onResetAll,
  onImportSettings,
  onRestorePrevious,
  onTestSound,
  onOpenReportModal,
  onOpenGainStageWorkspace,
}) => {
  const lang = settings.system.general.language;
  const t = useMemo(() => createT(lang), [lang]);
  const [searchQuery, setSearchQuery] = useState("");
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const contentRef = useRef<HTMLDivElement>(null);

  const validation = useMemo(() => validateAppSettings(settings), [settings]);

  const searchResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    return SETTINGS_SEARCH_INDEX.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.key.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q) ||
        item.keywords.some((k) => k.toLowerCase().includes(q))
    ).slice(0, 10);
  }, [searchQuery]);

  const jumpToSearchResult = (item: SearchableSettingItem) => {
    onSelectCategory(item.category);
    setSearchQuery("");
    setHighlightedId(item.id);
    window.setTimeout(() => {
      const el = contentRef.current?.querySelector(`[data-setting-id="${item.id}"]`);
      if (el instanceof HTMLElement) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 60);
  };

  useEffect(() => {
    if (!highlightedId) return;
    const timer = window.setTimeout(() => setHighlightedId(null), 1800);
    return () => window.clearTimeout(timer);
  }, [highlightedId]);

  const updateSystem = (
    updater: (prev: SystemSettings) => SystemSettings,
    opts?: { immediate?: boolean }
  ) => {
    onUpdateSettings(
      (prev) => ({ ...prev, system: updater(prev.system) }),
      opts
    );
  };

  const activeCatMeta =
    SETTINGS_CATEGORIES.find((c) => c.id === activeCategory) || SETTINGS_CATEGORIES[0];

  const saveLabel =
    saveStatus === "saving"
      ? t("settings.save.saving")
      : saveStatus === "error"
      ? t("settings.save.error")
      : saveStatus === "dirty"
      ? t("settings.save.dirty")
      : saveStatus === "saved"
      ? t("settings.save.saved")
      : t("settings.save.idle");

  return (
    <div className="io-settings-shell">
      {/* Top Header Bar: Title + Search + Save State */}
      <header className="st-topbar">
        <div className="st-topbar-title">
          <h1 className="st-h1">{t("settings.title")}</h1>
        </div>

        <div className="st-topbar-right">
          <div className="st-search-wrap">
            <SearchIcon size={13} className="st-search-icon" />
            <input
              type="search"
              className="win-input st-search-input"
              placeholder={t("settings.searchPlaceholder")}
              aria-label={t("settings.searchPlaceholder")}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            {searchQuery.trim() !== "" && (
              <div className="st-search-dropdown" role="listbox">
                {searchResults.length === 0 ? (
                  <div className="st-search-empty">{t("settings.searchNoResults")}</div>
                ) : (
                  searchResults.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className="st-search-item"
                      onClick={() => jumpToSearchResult(item)}
                    >
                      <div className="st-search-item-top">
                        <span className="st-search-item-lbl">{item.label}</span>
                        <span className="st-search-item-cat">
                          {t(
                            SETTINGS_CATEGORIES.find((c) => c.id === item.category)?.titleKey ||
                              "settings.title"
                          )}
                        </span>
                      </div>
                    </button>
                  ))
                )}
              </div>
            )}
          </div>

          <div
            className={`st-save-pill ${saveStatus}`}
            title={saveError || (lastSavedAt ? `Last saved: ${lastSavedAt}` : undefined)}
          >
            <span className="st-save-dot" />
            <span>{saveLabel}</span>
            {saveStatus === "error" && (
              <button
                type="button"
                className="st-retry-link"
                onClick={() => void onRetrySave()}
              >
                {t("settings.save.retry")}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Responsive Narrow Category Selector */}
      <div className="st-mobile-cat-bar">
        <select
          className="win-select"
          aria-label="Settings Category"
          value={activeCategory}
          onChange={(e) => onSelectCategory(e.target.value as SettingsCategoryId)}
        >
          {SETTINGS_CATEGORIES.map((cat) => (
            <option key={cat.id} value={cat.id}>
              {t(cat.titleKey)}
            </option>
          ))}
        </select>
      </div>

      {/* Main Split Workspace */}
      <div className="io-settings-main">
        <nav className="io-settings-nav" aria-label="Settings Categories">
          {SETTINGS_CATEGORIES.map((cat) => {
            const hasErr = Boolean(
              validation.byCategory[cat.id] &&
                Object.keys(validation.byCategory[cat.id]!).length > 0
            );
            return (
              <button
                key={cat.id}
                type="button"
                className={`io-settings-tab ${activeCategory === cat.id ? "active" : ""}`}
                onClick={() => onSelectCategory(cat.id)}
              >
                <span className="io-tab-pill" />
                <span className="st-nav-label">{t(cat.titleKey)}</span>
                {hasErr && <span className="io-tab-err">!</span>}
              </button>
            );
          })}
        </nav>

        <div ref={contentRef} className="io-settings-content">
          <div className="st-cat-header">
            <h2 className="st-cat-title">{t(activeCatMeta.titleKey)}</h2>
            {activeCategory !== "compatibility" && (
              <button
                type="button"
                className="win-btn compact subtle"
                onClick={() => onResetCategory(activeCategory)}
              >
                <ResetIcon size={12} />
                <span>{t("settings.resetCategory")}</span>
              </button>
            )}
          </div>

          {activeCategory === "general" && (
            <GeneralSettings
              settings={settings}
              highlightedId={highlightedId}
              onUpdateSettings={onUpdateSettings}
              onUpdateSystem={updateSystem}
              onTestSound={onTestSound}
            />
          )}

          {activeCategory === "safety" && (
            <ProjectSafetySettings
              settings={settings}
              highlightedId={highlightedId}
              onUpdateSettings={(p) => onUpdateSettings(p, { immediate: true })}
            />
          )}

          {activeCategory === "dawExport" && (
            <DawExportSettings
              settings={settings}
              defaultOutDir={defaultOutDir}
              highlightedId={highlightedId}
              onUpdateSettings={onUpdateSettings}
            />
          )}

          {activeCategory === "buses" && (
            <BusSettings
              settings={settings}
              loadedTracks={loadedTracks}
              busOverrides={busOverrides}
              highlightedId={highlightedId}
              onUpdateSettings={(p) => onUpdateSettings(p, { immediate: true })}
              onAddCustomBus={onAddCustomBus}
              onUpdateBusConfig={onUpdateBusConfig}
              onDeleteCustomBus={onDeleteCustomBus}
            />
          )}

          {activeCategory === "tempo" && (
            <TempoSettings
              settings={settings}
              projectBpm={projectBpm}
              detectedBpm={detectedBpm}
              highlightedId={highlightedId}
              onUpdateSilence={onUpdateSilence}
            />
          )}

          {activeCategory === "silence" && (
            <SilenceSettings
              settings={settings}
              highlightedId={highlightedId}
              onUpdateSilence={onUpdateSilence}
            />
          )}

          {activeCategory === "markers" && (
            <MarkerSettings
              settings={settings}
              highlightedId={highlightedId}
              onUpdateSettings={(p) => onUpdateSettings(p, { immediate: true })}
              onOpenGainStageWorkspace={onOpenGainStageWorkspace}
            />
          )}

          {activeCategory === "gainstage" && (
            <GainStageSettings
              settings={settings}
              highlightedId={highlightedId}
              onUpdateGainStage={onUpdateGainStage}
            />
          )}

          {activeCategory === "compatibility" && <CompatibilitySettings lang={lang} />}

          {activeCategory === "networkUpdates" && (
            <NetworkUpdatesSettings
              settings={settings}
              appVersion={appVersion}
              highlightedId={highlightedId}
              onUpdateSystem={updateSystem}
            />
          )}

          {activeCategory === "diagnostics" && (
            <DiagnosticsSettings
              settings={settings}
              engineVersion={engineVersion}
              saveStatus={saveStatus}
              saveError={saveError}
              lastSavedAt={lastSavedAt}
              hasPrevSettings={hasPrevSettings}
              logs={logs}
              highlightedId={highlightedId}
              onImportSettings={onImportSettings}
              onRestorePrevious={onRestorePrevious}
              onResetAll={onResetAll}
              onUpdateSystem={updateSystem}
              onOpenReportModal={onOpenReportModal}
            />
          )}
        </div>
      </div>
    </div>
  );
};
