import React, { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { createT } from "../i18n";
import { LanguageCode } from "../types";
import { BackIcon, WinCloseIcon, WinMaxIcon, WinMinIcon } from "./Icons";

interface TitleBarProps {
  canGoBack: boolean;
  onBack: () => void;
  lang?: LanguageCode;
}

export const TitleBar: React.FC<TitleBarProps> = ({ canGoBack, onBack, lang = "en-US" }) => {
  const [maximized, setMaximized] = useState(false);
  const appWindow = getCurrentWindow();
  const t = createT(lang);

  useEffect(() => {
    let active = true;
    const syncMaximized = () => {
      appWindow.isMaximized().then((m) => {
        if (active) setMaximized(m);
      }).catch(() => {});
    };
    syncMaximized();
    let unlisten: (() => void) | undefined;
    appWindow.onResized(syncMaximized).then((fn) => {
      if (active) {
        unlisten = fn;
      } else {
        fn();
      }
    }).catch(() => {});
    return () => {
      active = false;
      unlisten?.();
    };
  }, [appWindow]);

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
        <div className="win-brand-mark" data-tauri-drag-region aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <span className="win-title-text" data-tauri-drag-region>
          Porgan
        </span>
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
