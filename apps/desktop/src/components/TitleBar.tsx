import React, { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { createT } from "../i18n";
import { LanguageCode } from "../types";
import { BackIcon, WinCloseIcon, WinMaxIcon, WinMinIcon } from "./Icons";

interface TitleBarProps {
  canGoBack: boolean;
  onBack: () => void;
  breadcrumb?: string;
  lang?: LanguageCode;
}

export const TitleBar: React.FC<TitleBarProps> = ({ canGoBack, onBack, breadcrumb, lang = "en-US" }) => {
  const [maximized, setMaximized] = useState(false);
  const appWindow = getCurrentWindow();
  const t = createT(lang);

  useEffect(() => {
    appWindow.isMaximized().then(setMaximized).catch(() => {});
  }, []);

  const handleMaximize = async () => {
    await appWindow.toggleMaximize();
    setMaximized(await appWindow.isMaximized());
  };

  return (
    <header className="win-titlebar" data-tauri-drag-region>
      <div className="win-titlebar-left" data-tauri-drag-region>
        {canGoBack && (
          <button
            className="win-titlebar-back"
            onClick={onBack}
            aria-label={t("title.back")}
            title={t("title.back")}
          >
            <BackIcon size={13} />
          </button>
        )}
        <div className="win-brand-bars" data-tauri-drag-region>
          <span style={{ background: "#E87A24" }} />
          <span style={{ background: "#2E9E6B" }} />
          <span style={{ background: "#3B82F6" }} />
          <span style={{ background: "#8B5CF6" }} />
        </div>
        <span className="win-title-text" data-tauri-drag-region>
          Porgan
        </span>
        <span className="win-version-pill" data-tauri-drag-region>
          v2.2
        </span>
        {breadcrumb && (
          <span className="win-breadcrumb" data-tauri-drag-region title={breadcrumb}>
            {breadcrumb}
          </span>
        )}
      </div>

      <div className="win-caption-group">
        <button
          className="win-caption-btn"
          aria-label={t("title.minimize")}
          title={t("title.minimize")}
          onClick={() => appWindow.minimize()}
        >
          <WinMinIcon />
        </button>
        <button
          className="win-caption-btn"
          aria-label={maximized ? t("title.restore") : t("title.maximize")}
          title={maximized ? t("title.restore") : t("title.maximize")}
          onClick={handleMaximize}
        >
          <WinMaxIcon maximized={maximized} />
        </button>
        <button
          className="win-caption-btn win-close"
          aria-label={t("title.close")}
          title={t("title.close")}
          onClick={() => appWindow.close()}
        >
          <WinCloseIcon />
        </button>
      </div>
    </header>
  );
};
