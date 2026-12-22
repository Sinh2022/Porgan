import React, { useEffect } from "react";
import { createT } from "../i18n";
import { GitHubReportKind, LanguageCode, LogEntry } from "../types";

interface LogDrawerProps {
  open: boolean;
  entries: LogEntry[];
  lang?: LanguageCode;
  onReportToGitHub: (prefill?: { kind: GitHubReportKind; title?: string; errorText?: string }) => void;
  onClear: () => void;
  onClose: () => void;
}

export const LogDrawer: React.FC<LogDrawerProps> = ({
  open,
  entries,
  lang = "en-US",
  onReportToGitHub,
  onClear,
  onClose,
}) => {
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
  const t = createT(lang);

  return (
    <div className="log-drawer">
      <div className="log-drawer-header">
        <span className="log-drawer-title">{t("log.title", { count: entries.length })}</span>
        <div className="log-drawer-actions">
          <button
            type="button"
            className="win-link-btn"
            onClick={() =>
              onReportToGitHub({
                kind: "log",
                title: "Diagnostic log report",
              })
            }
          >
            {t("log.reportAll")}
          </button>
          <button type="button" className="win-link-btn" onClick={onClear}>
            {t("log.clear")}
          </button>
          <button type="button" className="win-link-btn" onClick={onClose}>
            {t("log.close")}
          </button>
        </div>
      </div>
      <div className="log-drawer-body">
        {entries.length === 0 ? (
          <div className="log-empty">{t("log.empty")}</div>
        ) : (
          entries.map((entry) => (
            <div
              key={entry.id}
              className={`log-line level-${entry.level}`}
              style={entry.color ? { color: entry.color } : undefined}
            >
              <span className="log-time">{entry.time}</span>
              <span className="log-msg">{entry.text}</span>
              {entry.level === "error" && (
                <button
                  type="button"
                  className="win-link-btn log-report-inline"
                  onClick={() =>
                    onReportToGitHub({
                      kind: "bug",
                      title: entry.text.slice(0, 72),
                      errorText: entry.text,
                    })
                  }
                >
                  {t("log.reportLine")}
                </button>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
