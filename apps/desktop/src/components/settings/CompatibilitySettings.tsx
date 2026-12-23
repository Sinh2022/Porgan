import React from "react";
import { CapabilityStatus, DAW_CAPABILITIES } from "../../settings/dawCapabilities";

interface CompatibilitySettingsProps {
  lang: string;
}

const CapCell: React.FC<{ status: CapabilityStatus }> = ({ status }) => {
  if (status === "full") {
    return (
      <span className="st-cap-check" title="Full support">
        ✓
      </span>
    );
  }
  if (status === "partial") {
    return (
      <span className="st-cap-text partial" title="Partial support">
        Partial
      </span>
    );
  }
  if (status === "read_only") {
    return (
      <span className="st-cap-text read_only" title="Read-only inspection">
        Read
      </span>
    );
  }
  return <span className="st-cap-dash" title="Unsupported">—</span>;
};

export const CompatibilitySettings: React.FC<CompatibilitySettingsProps> = ({ lang }) => {
  const isVi = lang === "vi-VN";
  return (
    <div className="st-cat-stack" data-setting-id="dawCompatibility">
      <div className="gs-table-wrap">
        <table className="gs-table st-compat-table">
          <thead>
            <tr>
              <th>DAW</th>
              <th>{isVi ? "Đọc" : "Inspect"}</th>
              <th>{isVi ? "Sắp xếp" : "Organize"}</th>
              <th>{isVi ? "Tạo mới" : "Create"}</th>
              <th>Bus</th>
              <th>{isVi ? "Màu" : "Color"}</th>
              <th>Tempo</th>
              <th>{isVi ? "Cắt" : "Silence"}</th>
              <th>Markers</th>
              <th>Gain</th>
            </tr>
          </thead>
          <tbody>
            {DAW_CAPABILITIES.map((d) => (
              <tr key={d.id}>
                <td className="st-compat-daw-cell">
                  <span className="st-compat-name">{d.name}</span>
                  <span className="st-compat-ext">{d.ext}</span>
                </td>
                <td><CapCell status={d.inspect} /></td>
                <td><CapCell status={d.organize} /></td>
                <td><CapCell status={d.createMultitrack} /></td>
                <td><CapCell status={d.busRouting} /></td>
                <td><CapCell status={d.colorSync} /></td>
                <td><CapCell status={d.tempoWrite} /></td>
                <td><CapCell status={d.silenceFades} /></td>
                <td><CapCell status={d.markersWrite} /></td>
                <td><CapCell status={d.gainStage} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="st-compat-legend">
        <span><strong className="st-cap-check">✓</strong> {isVi ? "Hỗ trợ đầy đủ" : "Full"}</span>
        <span><strong className="st-cap-text partial">Partial</strong> {isVi ? "Hỗ trợ một phần" : "Partial"}</span>
        <span><strong className="st-cap-text read_only">Read</strong> {isVi ? "Chỉ đọc" : "Read-only"}</span>
        <span><strong className="st-cap-dash">—</strong> {isVi ? "Không hỗ trợ" : "Unsupported"}</span>
      </div>

      <div className="st-notes-list">
        {DAW_CAPABILITIES.filter((d) => d.limitationNote).map((d) => (
          <div key={d.id} className="st-info-card">
            <div className="st-info-card-title">
              {d.name} ({d.ext})
            </div>
            <p className="st-info-card-body">{d.limitationNote}</p>
          </div>
        ))}
      </div>
    </div>
  );
};
