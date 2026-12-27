import { useEffect, useState } from "react";
import { InspectorHint } from "./InspectorHint";
import { NumberInput } from "./NumberInput";
import { identityTransform, type Transform } from "./fileRegistry";
import {
  defaultGroupRemapPrefixes,
  sanitizeGroupIdentifier,
  type DownstreamRemapPlan,
  type GroupMode,
} from "./downstreamPathRemap";

export function GroupInspector({
  nodeId,
  groupName,
  groupMode,
  transform,
  onGroupNameChange,
  onGroupModeChange,
  onTransformChange,
  previewRemap,
  onRemapDownstream,
}: {
  nodeId?: string;
  groupName?: string;
  groupMode?: GroupMode;
  transform?: Transform;
  onGroupNameChange?: (next: string) => void;
  onGroupModeChange?: (next: GroupMode) => void;
  onTransformChange: (next: Transform) => void;
  previewRemap?: (fromPrefix: string, toPrefix: string) => DownstreamRemapPlan;
  onRemapDownstream?: (fromPrefix: string, toPrefix: string) => DownstreamRemapPlan;
}) {
  const current = transform || identityTransform;
  const activeMode: GroupMode = groupMode === "merge" ? "merge" : "reparent";
  const resolvedPrim =
    activeMode === "merge" ? "/Scene" : `/Scene/${sanitizeGroupIdentifier(groupName || "Group")}`;

  const [previousGroupName, setPreviousGroupName] = useState<string | null>(null);
  const defaults = defaultGroupRemapPrefixes({ groupName, groupMode: activeMode }, previousGroupName);
  const [fromPrefix, setFromPrefix] = useState(defaults.fromPrefix);
  const [toPrefix, setToPrefix] = useState(defaults.toPrefix);
  const [remapFeedback, setRemapFeedback] = useState<string | null>(null);

  useEffect(() => {
    setPreviousGroupName(null);
    const next = defaultGroupRemapPrefixes({ groupName, groupMode: activeMode }, null);
    setFromPrefix(next.fromPrefix);
    setToPrefix(next.toPrefix);
    setRemapFeedback(null);
    // Reset when switching selected node
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodeId]);

  useEffect(() => {
    const next = defaultGroupRemapPrefixes({ groupName, groupMode: activeMode }, previousGroupName);
    setFromPrefix(next.fromPrefix);
    setToPrefix(next.toPrefix);
  }, [groupName, activeMode, previousGroupName]);

  function setAxis(field: "translation" | "rotation" | "scale", index: number, axisValue: number) {
    const vector: [number, number, number] = [...current[field]];
    vector[index] = Number.isFinite(axisValue) ? axisValue : field === "scale" ? 1 : 0;
    onTransformChange({ ...current, [field]: vector });
  }

  function handleGroupNameChange(next: string) {
    if (previousGroupName === null && (groupName || "Group") !== next) {
      setPreviousGroupName(groupName || "Group");
    }
    setRemapFeedback(null);
    onGroupNameChange?.(next);
  }

  function handleGroupModeChange(next: GroupMode) {
    setRemapFeedback(null);
    onGroupModeChange?.(next);
  }

  const plan = previewRemap ? previewRemap(fromPrefix, toPrefix) : null;

  return (
    <div className="transform-settings">
      {onGroupModeChange && (
        <label>
          <span className="field-label">
            Hierarchy mode
            <InspectorHint text="Merge combines non-colliding upstream inputs directly under /Scene without changing their paths. Reparent wraps inputs under /Scene/<GroupName> without extra /Input or non-colliding Branch wrappers." />
          </span>
          <select
            aria-label="Hierarchy mode"
            value={activeMode}
            onChange={(e) => handleGroupModeChange(e.target.value === "merge" ? "merge" : "reparent")}
          >
            <option value="reparent">Reparent under /Scene/&lt;Name&gt;</option>
            <option value="merge">Merge under /Scene (preserve paths)</option>
          </select>
        </label>
      )}
      {onGroupNameChange && activeMode === "reparent" && (
        <>
          <label>
            <span className="field-label">
              Group Xform name
              <InspectorHint text="Wraps connected upstream inputs under a single UsdGeom.Xform prim at /Scene/<GroupName> so the group can be positioned or selected as a unit (e.g. in Scatter). Only colliding root prim names get Branch_<hash> containers." />
            </span>
            <input
              type="text"
              placeholder="Group"
              value={groupName ?? ""}
              onChange={(e) => handleGroupNameChange(e.target.value)}
            />
          </label>
          <small className="hint" style={{ fontFamily: "monospace" }}>
            Output prim: {resolvedPrim}
          </small>
        </>
      )}
      {onGroupNameChange && activeMode === "merge" && (
        <small className="hint" style={{ fontFamily: "monospace" }}>
          Output prim: /Scene (non-colliding inputs keep original paths)
        </small>
      )}

      <h3 className="field-label" style={{ marginTop: 6 }}>
        Transform
        <InspectorHint text="Translation is in metres and rotation uses XYZ order in degrees." />
      </h3>
      {(["translation", "rotation", "scale"] as const).map((field) => (
        <div key={field}>
          <span className="vector-label">
            {field === "translation"
              ? "Translation · m"
              : field === "rotation"
                ? "Rotation · °"
                : "Scale"}
          </span>
          <div className="vector-input inspector-vector">
            {["X", "Y", "Z"].map((axis, index) => (
              <label key={axis}>
                {axis}
                <NumberInput
                  aria-label={`${field} ${axis}`}
                  step={field === "rotation" ? 1 : 0.1}
                  value={current[field][index]}
                  onChange={(e) => setAxis(field, index, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
        </div>
      ))}
      <button
        type="button"
        onClick={() => onTransformChange(structuredClone(identityTransform))}
      >
        Reset transform
      </button>

      {onRemapDownstream && plan && (
        <details style={{ marginTop: 10 }}>
          <summary className="field-label" style={{ cursor: "pointer" }}>
            Remap downstream paths ({plan.totalUpdatedPaths})
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}>
            <small className="hint">
              Explicitly rewrites exact USD prim paths on downstream nodes (undoable). Regex selectors and frozen USD layers are skipped and listed below.
            </small>
            <label>
              <span className="field-label">From prefix</span>
              <input
                type="text"
                aria-label="From prefix"
                value={fromPrefix}
                onChange={(e) => {
                  setFromPrefix(e.target.value);
                  setRemapFeedback(null);
                }}
                style={{ fontFamily: "monospace" }}
              />
            </label>
            <label>
              <span className="field-label">To prefix</span>
              <input
                type="text"
                aria-label="To prefix"
                value={toPrefix}
                onChange={(e) => {
                  setToPrefix(e.target.value);
                  setRemapFeedback(null);
                }}
                style={{ fontFamily: "monospace" }}
              />
            </label>
            <small className="hint">
              {plan.reachableNodeCount === 0
                ? "No downstream nodes connected."
                : plan.totalUpdatedPaths > 0
                  ? `${plan.totalUpdatedPaths} exact path${plan.totalUpdatedPaths === 1 ? "" : "s"} across ${plan.updatedNodes.length} downstream node${plan.updatedNodes.length === 1 ? "" : "s"} will update: ${plan.updatedNodes.map((n) => `${n.label} (${n.updatedCount})`).join(", ")}.`
                  : `No exact downstream paths match ${plan.fromPrefix}.`}
            </small>
            {plan.skipped.length > 0 && (
              <div
                style={{
                  fontSize: 11,
                  padding: "6px 8px",
                  borderRadius: 4,
                  background: "rgba(245, 158, 11, 0.12)",
                  border: "1px solid rgba(245, 158, 11, 0.35)",
                }}
              >
                <strong>Skipped ({plan.skipped.length}):</strong>
                <ul style={{ margin: "4px 0 0 14px", padding: 0 }}>
                  {plan.skipped.slice(0, 6).map((item, idx) => (
                    <li key={`${item.nodeId}-${item.field}-${idx}`}>
                      {item.label} ({item.field}): {item.reason}
                    </li>
                  ))}
                  {plan.skipped.length > 6 && (
                    <li>…and {plan.skipped.length - 6} more</li>
                  )}
                </ul>
              </div>
            )}
            <button
              type="button"
              disabled={plan.totalUpdatedPaths === 0}
              onClick={() => {
                const applied = onRemapDownstream(fromPrefix, toPrefix);
                setPreviousGroupName(null);
                setRemapFeedback(
                  applied.totalUpdatedPaths > 0
                    ? `Remapped ${applied.totalUpdatedPaths} path${applied.totalUpdatedPaths === 1 ? "" : "s"} across ${applied.updatedNodes.length} node${applied.updatedNodes.length === 1 ? "" : "s"}.`
                    : "No downstream paths needed remapping.",
                );
              }}
            >
              Remap downstream paths
            </button>
            {remapFeedback && <small className="hint">{remapFeedback}</small>}
          </div>
        </details>
      )}
    </div>
  );
}
