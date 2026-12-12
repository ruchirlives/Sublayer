import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useMemo, useState } from "react";
import { InspectorHint } from "./InspectorHint";
import { PrimSelectionPicker } from "./PrimSelectionPicker";
import { graphPreview, type SourceReplacementRule, type SourceReplacementSelector, type StoredProject } from "./fileRegistry";

type Side = "source" | "target";
type Choices = { children: { path: string }[]; nextOffset: number | null };
const patternOption = "pattern";

export function SourceReplaceInspector({ project, nodeId, rules, onChange, passThrough, onPassThroughChange }: {
  project: StoredProject;
  nodeId: string;
  rules: SourceReplacementRule[];
  onChange: (rules: SourceReplacementRule[]) => void;
  passThrough: boolean;
  onPassThroughChange: (enabled: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const [picker, setPicker] = useState<{ id: string; side: Side } | null>(null);
  const [choices, setChoices] = useState<Choices | null>(null);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const graph = useMemo(() => {
    if (!open) return "";
    return graphPreview({
      ...project,
      nodes: project.nodes.map(node => node.id === nodeId
        ? { ...node, data: { ...node.data, sourceReplacements: undefined, sourcePassThrough: undefined } } : node),
    }, nodeId);
  }, [open, project, nodeId]);

  useEffect(() => {
    if (!graph || !rules.length || !isTauri()) return;
    let active = true;
    setChoices(null);
    setError("");
    const timer = window.setTimeout(() => {
      invoke<Choices>("usd_request", {
        request: { operation: "scene_children", graph, replacementChoices: true, search },
      }).then(result => { if (active) setChoices(result); })
        .catch(reason => { if (active) setError(String(reason)); });
    }, search ? 200 : 0);
    return () => { active = false; window.clearTimeout(timer); };
  }, [graph, rules.length, search]);

  function changeSelector(id: string, side: Side, selector: SourceReplacementSelector) {
    onChange(rules.map(rule => rule.id === id ? { ...rule, [side]: selector } : rule));
  }

  const picked = picker && rules.find(rule => rule.id === picker.id)?.[picker.side];
  return <details className="node-options source-replace" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Replace{rules.length ? ` · ${rules.length}` : ""}</summary>
    {open && <>
      <label className="checkbox-row">
        <input type="checkbox" checked={passThrough} onChange={event => onPassThroughChange(event.currentTarget.checked)} />
        Pass through connected inputs
        <InspectorHint text="Turn this off to use connected prims for replacements without showing their original geometry in the output." />
      </label>
      <div className="handoff-search source-replace-toolbar">
        {rules.length > 0 && <input type="search" aria-label="Filter replacement dropdowns" placeholder="Filter prims…" value={search}
          onChange={event => setSearch(event.currentTarget.value)} />}
        <button type="button" disabled={rules.length >= 256} onClick={() => onChange([...rules, {
          id: crypto.randomUUID(), enabled: true, source: { mode: "prim", value: "" }, target: { mode: "prim", value: "" },
        }])}>Add replacement</button>
        <InspectorHint text="Patterns match names, or paths when they contain a slash. One source can replace several targets. Multiple matches on both sides pair by unique name." />
      </div>
      {error && rules.length > 0 && <p className="hint" role="alert">{error}</p>}
      {choices?.nextOffset != null && rules.length > 0 && <p className="hint">Filter the dropdowns or use Pick to browse the full scene.</p>}
      <div className="inspector-table-scroll source-replace-table">
        <table className="inspector-table" aria-label="Source prim replacements">
          <thead><tr><th scope="col">On</th><th scope="col">Source prim or pattern</th><th scope="col">Target prim or pattern</th><th scope="col" aria-label="Actions" /></tr></thead>
          {rules.length === 0 ? <tbody><tr><td colSpan={4} className="source-replace-empty">No replacements</td></tr></tbody> :
          <tbody>{rules.map((rule, index) => <tr key={rule.id}>
            <td><input type="checkbox" aria-label={`Enable replacement ${index + 1}`} checked={rule.enabled}
              onChange={event => onChange(rules.map(item => item.id === rule.id ? { ...item, enabled: event.currentTarget.checked } : item))} /></td>
            {(["source", "target"] as const).map(side => {
              const selector = rule[side];
              const field = `${side === "source" ? "Source" : "Target"} ${index + 1}`;
              return <td key={side}><div className="canvas-reference-field source-replace-cell">
                {selector.mode === "pattern"
                  ? <>
                    <input aria-label={`${field} pattern`} title={selector.value} placeholder="*Chair*" maxLength={512} value={selector.value}
                      onChange={event => changeSelector(rule.id, side, { ...selector, value: event.currentTarget.value })} />
                    <button type="button" className="canvas-reference-button" aria-label={`Switch ${field.toLowerCase()} to prim dropdown`}
                      onClick={() => changeSelector(rule.id, side, { mode: "prim", value: "" })}>Prim</button>
                  </>
                  : <select aria-label={`${field} prim or pattern`} title={selector.value} value={selector.value}
                      onChange={event => {
                        const value = event.currentTarget.value;
                        changeSelector(rule.id, side, value === patternOption ? { mode: "pattern", value: "" } : { mode: "prim", value });
                      }}>
                      <option value="">Choose prim…</option>
                      <option value={patternOption}>Type a pattern…</option>
                      {selector.value && !choices?.children.some(prim => prim.path === selector.value) &&
                        <option value={selector.value}>{selector.value}</option>}
                      {choices?.children.map(prim => <option key={prim.path} value={prim.path}>{prim.path}</option>)}
                    </select>}
                <button type="button" className="canvas-reference-button" aria-label={`Pick ${field.toLowerCase()} prim`} disabled={!isTauri()}
                  onClick={() => setPicker({ id: rule.id, side })}>Pick…</button>
              </div></td>;
            })}
            <td><button type="button" className="source-replace-remove" title="Remove row" aria-label={`Remove replacement ${index + 1}`}
              onClick={() => onChange(rules.filter(item => item.id !== rule.id))}>×</button></td>
          </tr>)}</tbody>}
        </table>
      </div>
      {picker && picked && <PrimSelectionPicker
        open graph={graph} single selectType="Prim"
        selection={picked.mode === "prim" && picked.value ? [picked.value] : []}
        onChange={paths => changeSelector(picker.id, picker.side, { mode: "prim", value: paths[0] ?? "" })}
        onClose={() => setPicker(null)}
        title={picker.side === "source" ? "Choose replacement source" : "Choose prim to replace"}
        description={picker.side === "source" ? "Select the prim that supplies the new content." : "Select the prim whose content will be replaced."}
      />}
    </>}
  </details>;
}
