import React, { useEffect, useMemo, useRef, useState } from "react";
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

const HEIGHT_KEY = "porgan.logDrawerHeight";
const MIN_H = 120;
const MAX_H = 380;

export const LogDrawer: React.FC<LogDrawerProps> = ({
  open,
  entries,
  lang = "en-US",
  onReportToGitHub,
  onClear,
  onClose,
}) => {
  const isVi = lang === "vi-VN";
  const [levelFilter, setLevelFilter] = useState<"all" | LogEntry["level"]>("all");
  const [copied, setCopied] = useState(false);
  const [height, setHeight] = useState<number>(() => {
    try {
      const saved = Number(window.sessionStorage.getItem(HEIGHT_KEY));
      if (Number.isFinite(saved) && saved >= MIN_H && saved <= MAX_H) return saved;
    } catch {
      // ignore sessionStorage error
    }
    return 190;
  });
  const dragRef = useRef<{ startY: number; startH: number } | null>(null);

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

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (!dragRef.current) return;
      const dy = dragRef.current.startY - e.clientY;
      const next = Math.max(MIN_H, Math.min(MAX_H, dragRef.current.startH + dy));
      setHeight(next);
    };
    const onUp = () => {
      if (!dragRef.current) return;
      dragRef.current = null;
      try {
        window.sessionStorage.setItem(HEIGHT_KEY, String(height));
      } catch {
        // ignore
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [height]);

  const filtered = useMemo(
    () => (levelFilter === "all" ? entries : entries.filter((e) => e.level === levelFilter)),
    [entries, levelFilter]
  );

  if (!open) return null;
  const t = createT(lang);

  const handleCopy = () => {
    const txt = filtered
      .map((e) => `${e.time}  ${e.level.toUpperCase().padEnd(7)}  ${e.text}`)
      .join("\n");
    navigator.clipboard?.writeText(txt).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    }).catch(() => {});
  };

  return (
    <div className="log-drawer" style={{ height }}>
      <div
        className="log-resize-handle"
        onPointerDown={(e) => {
          e.preventDefault();
          dragRef.current = { startY: e.clientY, startH: height };
        }}
        title={isVi ? "Kéo để chỉnh chiều cao" : "Drag to resize"}
      />
      <div className="log-drawer-header">
        <div className="log-drawer-left">
          <span className="log-drawer-title">{t("log.title", { count: filtered.length })}</span>
          <div className="log-filter-pills">
            {(["all", "info", "warn", "error", "success"] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                className={`log-filter-btn ${levelFilter === lvl ? "active" : ""}`}
                onClick={() => setLevelFilter(lvl)}
              >
                {lvl.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
        <div className="log-drawer-actions">
          <button type="button" className="win-link-btn" onClick={handleCopy}>
            {copied ? (isVi ? "Đã chép" : "Copied") : isVi ? "Chép" : "Copy"}
          </button>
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
        {filtered.length === 0 ? (
          <div className="log-empty">{t("log.empty")}</div>
        ) : (
          filtered.map((entry) => (
            <div
              key={entry.id}
              className={`log-line level-${entry.level}`}
              style={entry.color ? { color: entry.color } : undefined}
            >
              <span className="log-time num">{entry.time}</span>
              <span className={`log-sev sev-${entry.level}`}>{entry.level.toUpperCase()}</span>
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
