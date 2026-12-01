import { type RestructureRule } from "./fileRegistry";

export function RestructureInspector({
  rules,
  onChange,
}: {
  rules: RestructureRule[];
  onChange: (next: RestructureRule[]) => void;
}) {
  function updateRule(id: string, patch: Partial<RestructureRule>) {
    onChange(rules.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  }

  function addRule() {
    onChange([
      ...rules,
      {
        id: crypto.randomUUID(),
        enabled: true,
        sourceQuery: "",
        targetParent: "/Scene/Organized",
        containerType: "Scope",
        newName: null,
      },
    ]);
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px", marginTop: "6px" }}>
      <p className="hint" style={{ margin: 0 }}>
        Move prims non-destructively into target USD subfolders (Scope or Xform) using anonymous references. Drag prims
        from Scene Overview into Source, or use wildcards (e.g. <code>*Prop*</code>).
      </p>

      {rules.map((rule, idx) => (
        <div
          key={rule.id}
          style={{
            border: "1px solid var(--border)",
            borderRadius: "6px",
            padding: "8px",
            display: "flex",
            flexDirection: "column",
            gap: "6px",
            background: "rgba(255,255,255,0.02)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
            <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={rule.enabled}
                onChange={(e) => updateRule(rule.id, { enabled: e.target.checked })}
              />
              Rule {idx + 1}
            </label>
            <button
              type="button"
              onClick={() => onChange(rules.filter((r) => r.id !== rule.id))}
              title="Remove rule"
              style={{ fontSize: "11px", padding: "2px 6px" }}
            >
              ✕
            </button>
          </div>

          <label style={{ fontSize: "11px" }}>
            Source Prim / Pattern
            <input
              placeholder="/Scene/Cube or *Prop*"
              value={rule.sourceQuery}
              onChange={(e) => updateRule(rule.id, { sourceQuery: e.target.value })}
              onDragOver={(e) => {
                e.preventDefault();
                e.dataTransfer.dropEffect = "copy";
              }}
              onDrop={(e) => {
                e.preventDefault();
                const dropped =
                  e.dataTransfer.getData("application/orchflow-prim-path") ||
                  e.dataTransfer.getData("text/plain") ||
                  e.dataTransfer.getData("text");
                if (dropped && dropped.startsWith("/")) {
                  updateRule(rule.id, { sourceQuery: dropped.trim() });
                }
              }}
            />
          </label>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 84px", gap: "6px" }}>
            <label style={{ fontSize: "11px" }}>
              Target Folder (blank = rename in place)
              <input
                placeholder="/Scene/Props (or leave blank)"
                value={rule.targetParent}
                onChange={(e) => updateRule(rule.id, { targetParent: e.target.value })}
              />
            </label>
            <label style={{ fontSize: "11px" }}>
              Type
              <select
                value={rule.containerType}
                onChange={(e) =>
                  updateRule(rule.id, { containerType: e.target.value as "Scope" | "Xform" })
                }
              >
                <option value="Scope">Scope</option>
                <option value="Xform">Xform</option>
              </select>
            </label>
          </div>

          <label style={{ fontSize: "11px" }}>
            Rename (optional, single match)
            <input
              placeholder="Keep original name"
              value={rule.newName ?? ""}
              onChange={(e) => updateRule(rule.id, { newName: e.target.value || null })}
            />
          </label>
        </div>
      ))}

      <button type="button" onClick={addRule}>
        + Add Restructure Rule
      </button>
    </div>
  );
}
