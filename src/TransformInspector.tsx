import { CanvasReferenceInput } from "./CanvasReferencePicker";
import { useState } from "react";
import { InspectorHint } from "./InspectorHint";
import { NumberInput } from "./NumberInput";
import { identityTransform, type Transform, type TransformTargetRule } from "./fileRegistry";

const thStyle: React.CSSProperties = {
  textAlign: "left",
  padding: "6px 8px",
  borderBottom: "1px solid #2d3c44",
  fontSize: "10px",
  textTransform: "uppercase",
  color: "#98acb6",
  letterSpacing: "0.04em",
};

const tdStyle: React.CSSProperties = {
  padding: "4px 6px",
  borderBottom: "1px solid #1d2b32",
  verticalAlign: "middle",
};

const inputStyle: React.CSSProperties = {
  width: "100%",
  boxSizing: "border-box",
  background: "#0b1418",
  color: "#dce6eb",
  border: "1px solid #2b3d46",
  borderRadius: "3px",
  padding: "4px 6px",
  fontSize: "11px",
  fontFamily: "monospace",
};

function TransformFields({ value, driven, disabled, onChange }: {
  value: Transform;
  driven?: ReadonlySet<string>;
  disabled?: boolean;
  onChange: (value: Transform) => void;
}) {
  return <>
    {([['translation', 'Translation · m'], ['rotation', 'Rotation · °'], ['scale', 'Scale']] as const).map(([field, label]) => (
      <div key={field}>
        <span className="vector-label">{label}</span>
        <div className="vector-input inspector-vector">
          {['X', 'Y', 'Z'].map((axis, index) => (
            <label key={axis}>{axis}<NumberInput aria-label={`${label} ${axis}`}
              driven={driven?.has(`${field}.${index}`)} disabled={disabled} step={field === 'rotation' ? 1 : 0.1}
              value={value[field][index]} onChange={e => {
                const next: [number, number, number] = [...value[field]];
                const entered = Number(e.target.value);
                next[index] = Number.isFinite(entered) ? entered : value[field][index];
                onChange({ ...value, [field]: next });
              }} />
            </label>
          ))}
        </div>
      </div>
    ))}
    <button type="button" disabled={disabled} onClick={() => onChange(structuredClone(identityTransform))}>Reset transform</button>
  </>;
}

export function TransformInspector({
  value,
  drivenParameters,
  targets,
  selectedPrim,
  selectedRows,
  multipleRows,
  rowSelectionEnabled,
  onSelectRows,
  onPreviewNode,
  sharedTransform,
  onSharedTransformChange,
  sharedDrivers,
  onTransformChange,
  onTargetsChange,
  onSnapCentre,
  onPickSurface,
  pickingSurface,
  placementBusy,
  placementDisabled,
  surfacePickDisabled,
}: {
  value?: Transform;
  drivenParameters?: ReadonlySet<string>;
  targets?: TransformTargetRule[];
  selectedPrim?: string;
  selectedRows: string[];
  multipleRows: boolean;
  rowSelectionEnabled: boolean;
  onSelectRows: (rowIds: string[]) => void;
  onPreviewNode: () => void;
  sharedTransform?: Transform;
  onSharedTransformChange: (transform: Transform) => void;
  sharedDrivers?: ReadonlySet<string>;
  onTransformChange: (next: Transform) => void;
  onTargetsChange: (next: TransformTargetRule[]) => void;
  onSnapCentre: () => void;
  onPickSurface: () => void;
  pickingSurface: boolean;
  placementBusy: boolean;
  placementDisabled?: string;
  surfacePickDisabled?: string;
}) {
  const [draftPattern, setDraftPattern] = useState("");
  const current = value || identityTransform;
  const rows = targets || [];

  function addPatternRow(rawPattern: string) {
    const pattern = rawPattern.trim() || "*";
    onTargetsChange([
      ...rows,
      { id: crypto.randomUUID(), enabled: true, independent: true, pattern },
    ]);
  }

  function addSelectedPrim() {
    const prim = (selectedPrim || "").trim();
    if (!prim) return;
    const existing = rows.find((r) => r.pattern.trim() === prim);
    if (existing) {
      if (!existing.enabled) {
        onTargetsChange(rows.map((r) => (r.id === existing.id ? { ...r, enabled: true } : r)));
      }
      return;
    }
    onTargetsChange([
      ...rows,
      { id: crypto.randomUUID(), enabled: true, independent: true, pattern: prim, paths: [prim] },
    ]);
  }

  function updateRow(id: string, patch: Partial<TransformTargetRule>) {
    onTargetsChange(rows.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  }

  function removeRow(id: string) {
    onTargetsChange(rows.filter((r) => r.id !== id));
  }

  return (
    <div className="transform-settings">
      <h3 className="field-label">
        {selectedRows.length || selectedPrim ? "Selection transform" : "Scene transform"}
        <InspectorHint text="Applied after merging incoming stages. Translation is in metres; rotation uses XYZ order in degrees." />
      </h3>
      <TransformFields value={current} driven={drivenParameters} disabled={multipleRows} onChange={onTransformChange} />
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }}>
        <button type="button" disabled={placementBusy || Boolean(placementDisabled)}
          title={placementDisabled ?? "Set the pivot to the centre of the filtered input bounds"} onClick={onSnapCentre}>
          {placementBusy ? "Updating…" : "Snap origin to centre"}
        </button>
        <button type="button" disabled={placementBusy || Boolean(placementDisabled || surfacePickDisabled)} aria-pressed={pickingSurface}
          title={placementDisabled ?? surfacePickDisabled ?? "Move the transformed geometry so its pivot lands on a viewport surface"} onClick={onPickSurface}>
          {pickingSurface ? "Cancel surface pick" : "Pick surface position"}
        </button>
      </div>
      {sharedTransform && <details>
        <summary>Shared filter transform</summary>
        <TransformFields value={sharedTransform} driven={sharedDrivers} onChange={onSharedTransformChange} />
      </details>}

      <div style={{ display: "grid", gap: 6, marginTop: 8 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
          <h3 className="field-label" style={{ margin: 0 }}>
            Transform targets
            <InspectorHint text="Click an object in the viewport or select rows here to use a selection gizmo. Clear the selection to transform the whole scene. Patterns support wildcards, comma-separated terms and !exclusions." />
          </h3>
          <button
            type="button"
            disabled={!selectedPrim}
            title={selectedPrim ? `Add ${selectedPrim} to selection` : "Select a prim in the viewport or scene overview first"}
            onClick={addSelectedPrim}
          >
            Add to selection
          </button>
        </div>
        {(selectedRows.length > 0 || selectedPrim) && <button type="button" onClick={() => onSelectRows([])}>Clear selection</button>}
        {!rowSelectionEnabled && <button type="button" onClick={onPreviewNode}>Preview this Transform</button>}

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <CanvasReferenceInput multiplePrims
            type="text"
            style={inputStyle}
            placeholder="/Scene/* or *Mesh*"
            value={draftPattern}
            onValueChange={path => setDraftPattern(path)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                addPatternRow(draftPattern);
                setDraftPattern("");
              }
            }}
          />
          <button
            type="button"
            style={{ whiteSpace: "nowrap" }}
            onClick={() => {
              addPatternRow(draftPattern);
              setDraftPattern("");
            }}
          >
            Add row
          </button>
        </div>

        <div style={{ border: "1px solid #28363e", borderRadius: 4, overflowX: "auto", background: "#0e181c" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
            <thead>
              <tr style={{ background: "#162329" }}>
                <th style={thStyle}>Select</th>
                <th style={{ ...thStyle, width: 32, textAlign: "center" }}>On</th>
                <th style={thStyle}>Prim / Pattern</th>
                <th style={{ ...thStyle, width: 28 }}></th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={4} style={{ padding: 10, color: "#98acb6", textAlign: "center", fontSize: 11 }}>
                    Drag an object’s gizmo to add its transform here.
                  </td>
                </tr>
              ) : (
                rows.map((row) => (
                  <tr key={row.id} style={{ opacity: row.enabled ? 1 : 0.55, background: selectedRows.includes(row.id) ? "#213b48" : undefined }}
                    onClick={event => {
                      if (!rowSelectionEnabled || !row.enabled || !(event.target instanceof Element) || event.target.closest('input, button')) return;
                      if (!event.ctrlKey && !event.metaKey && !event.shiftKey) onSelectRows([row.id]);
                      else onSelectRows(selectedRows.includes(row.id) ? selectedRows.filter(id => id !== row.id) : [...selectedRows, row.id]);
                    }}>
                    <td style={{ ...tdStyle, textAlign: "center" }}>
                      <input type="checkbox" aria-label={`Select ${row.pattern}`} checked={selectedRows.includes(row.id)}
                        disabled={!rowSelectionEnabled || !row.enabled}
                        onChange={e => onSelectRows(e.target.checked ? [...selectedRows, row.id] : selectedRows.filter(id => id !== row.id))} />
                    </td>
                    <td style={{ ...tdStyle, textAlign: "center" }}>
                      <input
                        type="checkbox"
                        checked={row.enabled}
                        onChange={(e) => updateRow(row.id, { enabled: e.target.checked })}
                      />
                    </td>
                    <td style={tdStyle}>
                      <CanvasReferenceInput multiplePrims
                        type="text"
                        style={inputStyle}
                        placeholder="/Scene/* or *Mesh*"
                        value={row.pattern}
                        onValueChange={path => updateRow(row.id, { pattern: path, paths: undefined })}
                      />
                    </td>
                    <td style={{ ...tdStyle, textAlign: "center" }}>
                      <button
                        type="button"
                        className="danger"
                        style={{ padding: "2px 6px", fontSize: 10 }}
                        title="Remove row"
                        onClick={() => removeRow(row.id)}
                      >
                        ✕
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
