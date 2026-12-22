import React from "react";
import { createT } from "../i18n";
import { AppView, LanguageCode } from "../types";
import { ClockIcon, LayersIcon, MenuIcon, MusicNoteIcon, SettingsIcon, TemplateIcon } from "./Icons";

interface SidebarProps {
  activeView: AppView;
  onSelectView: (v: AppView) => void;
  recentCount: number;
  templateCount?: number;
  collapsed: boolean;
  onToggleCollapse: () => void;
  isBusy?: boolean;
  lang?: LanguageCode;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onSelectView,
  recentCount,
  templateCount = 0,
  collapsed,
  onToggleCollapse,
  isBusy = false,
  lang = "en-US",
}) => {
  const t = createT(lang);
  const topItems: { id: AppView; label: string; icon: React.ReactNode; badge?: number }[] = [
    { id: "multitrack", label: t("nav.multitrack"), icon: <MusicNoteIcon size={16} /> },
    { id: "existing", label: t("nav.existing"), icon: <LayersIcon size={16} /> },
    { id: "templates", label: t("nav.templates"), icon: <TemplateIcon size={16} />, badge: templateCount || undefined },
    { id: "recent", label: t("nav.recent"), icon: <ClockIcon size={16} />, badge: recentCount || undefined },
  ];

  return (
    <aside className={`win-sidebar ${collapsed ? "collapsed" : ""}`}>
      <div className="win-nav-section">
        <div className="win-nav-toggle-row">
          <button
            type="button"
            className="win-nav-toggle"
            onClick={onToggleCollapse}
            aria-label={collapsed ? t("nav.expand") : t("nav.collapse")}
            title={collapsed ? t("nav.expand") : t("nav.collapse")}
          >
            <MenuIcon size={15} />
          </button>
        </div>
        {!collapsed && <div className="win-nav-header">{t("app.workspace")}</div>}
        {topItems.map((item) => {
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              className={`win-nav-item ${active ? "active" : ""}`}
              disabled={isBusy}
              onClick={() => onSelectView(item.id)}
              aria-label={item.label}
              title={item.label}
            >
              <span className="win-nav-pill" />
              <span className="win-nav-icon">{item.icon}</span>
              {!collapsed && <span className="win-nav-label">{item.label}</span>}
              {!collapsed && item.badge !== undefined && (
                <span className="win-nav-badge">{item.badge}</span>
              )}
            </button>
          );
        })}
      </div>

      <div className="win-nav-footer">
        <button
          className={`win-nav-item ${activeView === "settings" ? "active" : ""}`}
          disabled={isBusy}
          onClick={() => onSelectView("settings")}
          aria-label={t("nav.settings")}
          title={t("nav.settings")}
        >
          <span className="win-nav-pill" />
          <span className="win-nav-icon">
            <SettingsIcon size={16} />
          </span>
          {!collapsed && <span className="win-nav-label">{t("nav.settings")}</span>}
        </button>
      </div>
    </aside>
  );
};
