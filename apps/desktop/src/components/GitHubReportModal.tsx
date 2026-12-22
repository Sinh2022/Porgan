import React, { useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { createT } from "../i18n";
import { GitHubReportKind, LanguageCode, LogEntry, SystemSettings } from "../types";
import { ClearIcon, ExternalIcon } from "./Icons";

interface GitHubReportModalProps {
  open: boolean;
  lang: LanguageCode;
  initialKind: GitHubReportKind;
  initialTitle?: string;
  initialDescription?: string;
  logs: LogEntry[];
  activeView: string;
  system: SystemSettings;
  onClose: () => void;
}

export const GitHubReportModal: React.FC<GitHubReportModalProps> = ({
  open,
  lang,
  initialKind,
  initialTitle = "",
  initialDescription = "",
  logs,
  activeView,
  system,
  onClose,
}) => {
  const t = useMemo(() => createT(lang), [lang]);
  const [kind, setKind] = useState<GitHubReportKind>(initialKind);
  const [title, setTitle] = useState(initialTitle);
  const [description, setDescription] = useState(initialDescription);
  const [includeLogs, setIncludeLogs] = useState(initialKind !== "feature");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<{
    submitted: boolean;
    mode: string;
    issue_number?: number;
    issue_url: string;
    error?: string;
  } | null>(null);

  useEffect(() => {
    if (open) {
      setKind(initialKind);
      setTitle(initialTitle);
      setDescription(initialDescription);
      setIncludeLogs(initialKind !== "feature");
      setResult(null);
    }
  }, [open, initialKind, initialTitle, initialDescription]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !submitting) {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, submitting, onClose]);

  if (!open) return null;

  const formattedLogs = logs.map((l) => `[${l.time}] [${l.level.toUpperCase()}] ${l.text}`);

  const handleSubmit = async (preferBrowser: boolean) => {
    setSubmitting(true);
    setResult(null);
    try {
      const res = await invoke<{
        submitted: boolean;
        mode: string;
        issue_number?: number;
        issue_url: string;
        error?: string;
      }>("submit_github_issue", {
        payload: {
          kind,
          title: title.trim() || "Porgan User Report",
          description: description.trim(),
          logs: includeLogs && system.privacy.sendCrashReports ? formattedLogs : [],
          app_version: "2.2.0",
          system_info: {
            os: navigator.platform || "Windows",
            view: activeView,
          },
          token: system.privacy.githubToken || null,
          proxy: system.network,
          prefer_browser: preferBrowser,
        },
      });
      setResult(res);
      if (!res.submitted && res.issue_url) {
        await invoke("open_external_url", { url: res.issue_url });
      }
    } catch (err: unknown) {
      setResult({
        submitted: false,
        mode: "error",
        issue_url: "https://github.com/Sinh2022/Porgan/issues/new",
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="cfg-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !submitting) onClose();
      }}
    >
      <div className="cfg-modal gh-report-modal" role="dialog" aria-modal="true" aria-label={t("report.modalTitle")}>
        <div className="cfg-header">
          <div className="cfg-title-wrap">
            <h3 className="cfg-title">{t("report.modalTitle")}</h3>
          </div>
          <button
            type="button"
            className="win-icon-btn"
            disabled={submitting}
            onClick={onClose}
            aria-label={t("report.cancel")}
          >
            <ClearIcon size={12} />
          </button>
        </div>

        <div className="gh-report-body">
          <div className="gh-kind-tabs">
            {(
              [
                { id: "bug", label: t("report.typeBug") },
                { id: "feature", label: t("report.typeFeature") },
                { id: "log", label: t("report.typeLog") },
              ] as { id: GitHubReportKind; label: string }[]
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                className={`gh-kind-btn ${kind === item.id ? "active" : ""}`}
                onClick={() => setKind(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>

          <label className="win-num-field">
            <span>{t("report.titleLabel")}</span>
            <input
              className="win-input"
              placeholder={t("report.titlePlaceholder")}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
            />
          </label>

          <label className="win-num-field">
            <span>{t("report.descLabel")}</span>
            <textarea
              className="win-input gh-textarea"
              rows={4}
              placeholder={t("report.descPlaceholder")}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>

          <label className="io-check-row">
            <input
              type="checkbox"
              checked={includeLogs}
              onChange={(e) => setIncludeLogs(e.target.checked)}
            />
            <span>{t("report.includeLogs", { count: formattedLogs.length })}</span>
          </label>

          {result && (
            <div className={`gh-result-box ${result.submitted ? "ok" : "info"}`}>
              <div className="gh-result-title">
                {result.submitted
                  ? `${t("report.successTitle")} ${result.issue_number ? `#${result.issue_number}` : ""}`
                  : result.error
                    ? result.error
                    : "Opened pre-filled GitHub Issue in browser."}
              </div>
              {result.issue_url && (
                <button
                  type="button"
                  className="win-link-btn"
                  onClick={() => invoke("open_external_url", { url: result.issue_url })}
                >
                  <ExternalIcon size={12} />
                  <span>{result.issue_url}</span>
                </button>
              )}
            </div>
          )}
        </div>

        <div className="gh-report-actions">
          <button type="button" className="win-btn subtle" disabled={submitting} onClick={onClose}>
            {t("report.cancel")}
          </button>
          <button
            type="button"
            className="win-btn"
            disabled={submitting}
            onClick={() => handleSubmit(true)}
          >
            <ExternalIcon size={12} />
            <span>{t("report.openBrowser")}</span>
          </button>
          <button
            type="button"
            className="win-btn win-btn-accent"
            disabled={submitting}
            onClick={() => handleSubmit(false)}
          >
            <span>{submitting ? t("report.submitting") : t("report.submit")}</span>
          </button>
        </div>
      </div>
    </div>
  );
};
