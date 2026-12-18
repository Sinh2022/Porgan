import React, { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { validateProxy } from "../../settings/settingsValidation";
import { AppSettings, ProxyProtocol, SystemSettings, UpdateFrequency } from "../../types";
import { ExternalIcon } from "../Icons";
import { SafeNumberInput } from "./SettingRow";

interface NetworkUpdatesSettingsProps {
  settings: AppSettings;
  appVersion: string;
  highlightedId: string | null;
  onUpdateSystem: (
    updater: (prev: SystemSettings) => SystemSettings,
    opts?: { immediate?: boolean }
  ) => void;
}

export const NetworkUpdatesSettings: React.FC<NetworkUpdatesSettingsProps> = ({
  settings,
  appVersion,
  highlightedId,
  onUpdateSystem,
}) => {
  const sys = settings.system;
  const isVi = sys.general.language === "vi-VN";
  const proxyErr = validateProxy(sys.network);

  const [checking, setChecking] = useState(false);
  const [updateErr, setUpdateErr] = useState<string | null>(null);
  const [updateInfo, setUpdateInfo] = useState<{
    has_update: boolean;
    latest_version: string;
    current_version: string;
    release_url: string;
    asset_url?: string | null;
  } | null>(null);

  const updateNet = (patch: Partial<SystemSettings["network"]>, immediate = true) => {
    onUpdateSystem(
      (prev) => ({ ...prev, network: { ...prev.network, ...patch } }),
      { immediate }
    );
  };

  const updateCustomProxy = (
    patch: Partial<SystemSettings["network"]["customProxy"]>,
    immediate = false
  ) => {
    onUpdateSystem(
      (prev) => ({
        ...prev,
        network: {
          ...prev.network,
          customProxy: { ...prev.network.customProxy, ...patch },
        },
      }),
      { immediate }
    );
  };

  const updateUpdates = (patch: Partial<SystemSettings["updates"]>) => {
    onUpdateSystem(
      (prev) => ({ ...prev, updates: { ...prev.updates, ...patch } }),
      { immediate: true }
    );
  };

  const handleCheckUpdates = async () => {
    setChecking(true);
    setUpdateErr(null);
    try {
      const res = await invoke<{
        has_update: boolean;
        latest_version: string;
        current_version: string;
        release_url: string;
        asset_url?: string | null;
      }>("check_updates", {
        payload: {
          current_version: appVersion,
          beta_channel: sys.updates.betaChannel,
          proxy: sys.network,
        },
      });
      setUpdateInfo(res);
    } catch (e) {
      setUpdateErr(e instanceof Error ? e.message : String(e));
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="st-cat-stack">
      <section
        className={`st-group ${highlightedId === "proxyAndUpdates" ? "st-row-highlight" : ""}`}
        data-setting-id="proxyAndUpdates"
      >
        <h3 className="st-group-title">{isVi ? "Cấu hình Proxy mạng" : "Proxy Configuration"}</h3>
        <div className="io-radio-stack">
          <label className="io-radio-row">
            <input
              type="radio"
              name="st-proxy"
              checked={sys.network.proxyMode === "none"}
              onChange={() => updateNet({ proxyMode: "none" })}
            />
            <span>{isVi ? "Không dùng Proxy (Kết nối trực tiếp)" : "No proxy (Direct connection)"}</span>
          </label>
          <label className="io-radio-row">
            <input
              type="radio"
              name="st-proxy"
              checked={sys.network.proxyMode === "system"}
              onChange={() => updateNet({ proxyMode: "system" })}
            />
            <span>{isVi ? "Dùng Proxy mặc định của Windows" : "Use Windows system proxy settings"}</span>
          </label>
          <label className="io-radio-row">
            <input
              type="radio"
              name="st-proxy"
              checked={sys.network.proxyMode === "custom"}
              onChange={() => updateNet({ proxyMode: "custom" })}
            />
            <span>{isVi ? "Proxy thủ công (Custom proxy)" : "Custom proxy"}</span>
          </label>
        </div>

        {sys.network.proxyMode === "custom" && (
          <div className="io-proxy-box">
            <div className="io-proxy-grid">
              <label className="win-num-field">
                <span>Protocol</span>
                <select
                  className="win-select"
                  value={sys.network.customProxy.protocol}
                  onChange={(e) =>
                    updateCustomProxy({ protocol: e.target.value as ProxyProtocol }, true)
                  }
                >
                  <option value="http">HTTP</option>
                  <option value="socks4">SOCKS4</option>
                  <option value="socks5">SOCKS5</option>
                </select>
              </label>
              <label className="win-num-field">
                <span>Host / IP</span>
                <input
                  className="win-input"
                  placeholder="127.0.0.1"
                  value={sys.network.customProxy.host}
                  onChange={(e) => updateCustomProxy({ host: e.target.value }, false)}
                />
              </label>
              <label className="win-num-field">
                <span>Port (1–65535)</span>
                <SafeNumberInput
                  value={sys.network.customProxy.port}
                  min={1}
                  max={65535}
                  step={1}
                  ariaLabel="Proxy Port"
                  onCommit={(p) => updateCustomProxy({ port: p }, false)}
                />
              </label>
            </div>

            <label className="io-check-row" style={{ marginTop: 6 }}>
              <input
                type="checkbox"
                checked={sys.network.customProxy.auth}
                onChange={(e) => updateCustomProxy({ auth: e.target.checked }, true)}
              />
              <span>{isVi ? "Yêu cầu xác thực (Username / Password)" : "Requires authentication"}</span>
            </label>

            {sys.network.customProxy.auth && (
              <div className="io-proxy-auth-grid">
                <label className="win-num-field">
                  <span>Username</span>
                  <input
                    className="win-input"
                    value={sys.network.customProxy.username}
                    onChange={(e) => updateCustomProxy({ username: e.target.value }, false)}
                  />
                </label>
                <label className="win-num-field">
                  <span>Password</span>
                  <input
                    type="password"
                    className="win-input"
                    value={sys.network.customProxy.password}
                    onChange={(e) => updateCustomProxy({ password: e.target.value }, false)}
                  />
                </label>
              </div>
            )}

            {proxyErr && <div className="st-inline-err">{proxyErr}</div>}
          </div>
        )}
      </section>

      <section className="st-group">
        <h3 className="st-group-title">{isVi ? "Kiểm tra cập nhật" : "Software Updates"}</h3>
        <div className="io-radio-stack">
          {(
            [
              {
                id: "notify",
                en: "Check & notify when updates are available (Recommended)",
                vi: "Kiểm tra và thông báo khi có bản mới (Khuyên dùng)",
              },
              {
                id: "manual",
                en: "Manual check only",
                vi: "Chỉ kiểm tra thủ công",
              },
            ] as { id: UpdateFrequency; en: string; vi: string }[]
          ).map((opt) => (
            <label key={opt.id} className="io-radio-row">
              <input
                type="radio"
                name="st-upd"
                checked={
                  opt.id === "manual"
                    ? sys.updates.frequency === "manual"
                    : sys.updates.frequency !== "manual"
                }
                onChange={() =>
                  updateUpdates({
                    frequency: opt.id,
                    autoCheck: opt.id !== "manual",
                    autoDownload: false,
                  })
                }
              />
              <span>{isVi ? opt.vi : opt.en}</span>
            </label>
          ))}
        </div>

        <label className="io-check-row" style={{ marginTop: 6 }}>
          <input
            type="checkbox"
            checked={sys.updates.betaChannel}
            onChange={(e) => updateUpdates({ betaChannel: e.target.checked })}
          />
          <span>{isVi ? "Nhận bản thử nghiệm (Beta / Pre-release)" : "Receive beta / pre-release updates"}</span>
        </label>

        <div className="io-status-card" style={{ marginTop: 8 }}>
          <div className="io-sub-strong">Porgan v{appVersion}</div>
          <button
            type="button"
            className="win-btn win-btn-accent"
            disabled={checking}
            onClick={handleCheckUpdates}
          >
            {checking
              ? isVi ? "Đang kiểm tra..." : "Checking..."
              : isVi ? "Kiểm tra ngay" : "Check for Updates"}
          </button>
        </div>

        {updateErr && <div className="st-inline-err">{updateErr}</div>}
        {updateInfo && (
          <div className="io-status-card">
            <span>
              {updateInfo.has_update
                ? isVi
                  ? `Đã có phiên bản mới v${updateInfo.latest_version}!`
                  : `New version v${updateInfo.latest_version} is available!`
                : isVi
                ? `Bạn đang dùng phiên bản mới nhất (v${updateInfo.current_version}).`
                : `You are up to date (v${updateInfo.current_version}).`}
            </span>
            <button
              type="button"
              className="win-btn compact"
              onClick={() =>
                invoke("open_external_url", {
                  url: updateInfo.asset_url || updateInfo.release_url,
                })
              }
            >
              <ExternalIcon size={12} />
              <span>{updateInfo.has_update ? (isVi ? "Tải về" : "Download") : "Releases"}</span>
            </button>
          </div>
        )}
      </section>
    </div>
  );
};
