import { CanvasPickButton, ReferenceChoice } from "./CanvasReferencePicker";
import { useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { graphPreview, type StoredProject } from "./fileRegistry";
import { PrimSelectionPicker } from "./PrimSelectionPicker";

function isExactPath(target: string) {
  return target.startsWith("/") && !target.includes("*") && !target.endsWith("$");
}

export function DeleteInspector({ project, nodeId, targets, onChange }: {
  project: StoredProject;
  nodeId: string;
  targets: string[];
  onChange: (targets: string[]) => void;
}) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickedPaths, setPickedPaths] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [canvasPath, setCanvasPath] = useState("");
  const [error, setError] = useState("");
  const hasInput = project.edges.some((edge) => edge.target === nodeId);

  function saveTarget(value: string, index?: number) {
    const target = value.trim();
    const exact = isExactPath(target);
    if (!target || target.length > (exact ? 4096 : 512)) {
      setError("Enter an absolute prim path or a search pattern up to 512 characters.");
      return false;
    }
    if (exact && (target === "/" || /[.\s{}\[\]]|\/\/|\/$/.test(target))) {
      setError("Enter an absolute USD prim path, such as /Scene/Body.");
      return false;
    }
    if (targets.some((other, position) => other === target && position !== index)) {
      setError("This target is already in the table.");
      return false;
    }
    if (index === undefined && targets.length >= 1000) {
      setError("A Delete node can store up to 1,000 targets.");
      return false;
    }
    setError("");
    if (index === undefined) onChange([...targets, target]);
    else if (targets[index] !== target) onChange(targets.map((other, position) => position === index ? target : other));
    return true;
  }

  const exactPaths = targets.filter(isExactPath);
  const inputGraph = pickerOpen && hasInput ? graphPreview({
    ...project,
    nodes: project.nodes.map((node) => node.id === nodeId
      ? { ...node, data: { ...node.data, deletePaths: [] } }
      : node),
  }, nodeId) : "";

  return (
    <section className="node-options delete-inspector" aria-label="Delete targets">
      <div className="handoff-tree-heading">
        <strong>Delete targets</strong>
        <button type="button" disabled={!hasInput || !isTauri()} onClick={() => {
          setPickedPaths(exactPaths);
          setError("");
          setPickerOpen(true);
        }}>
          Pick prims…
        </button>
        {hasInput && <CanvasPickButton onPick={path => {
          if (targets.length) setCanvasPath(path);
          else saveTarget(path);
        }} />}
        {canvasPath && <ReferenceChoice path={canvasPath} current={targets.join(", ")}
          onCancel={() => setCanvasPath("")}
          onReplace={() => { onChange([canvasPath]); setCanvasPath(""); setError(""); }}
          onAdd={() => { saveTarget(canvasPath); setCanvasPath(""); }} />}
      </div>
      {!hasInput && <p className="hint">Connect an input to pick prims.</p>}
      <p className="hint">Use an exact path, a search term, * wildcards, or regex anchored with ^ or $. Matching prims and their children are deactivated on this branch.</p>
      <div className="handoff-search">
        <input
          aria-label="New delete target"
          placeholder="/Scene/Body or *Tassel*"
          value={draft}
          maxLength={4096}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key !== "Enter") return;
            event.preventDefault();
            if (saveTarget(draft)) setDraft("");
          }}
        />
        <button type="button" disabled={!draft.trim()} onClick={() => {
          if (saveTarget(draft)) setDraft("");
        }}>Add target</button>
      </div>
      {targets.length > 0 && (
        <table aria-label="Delete target rules">
          <thead><tr><th scope="col">Path or pattern</th><th scope="col">Type</th><th scope="col">Remove</th></tr></thead>
          <tbody>
            {targets.map((target, index) => (
              <tr key={`${index}:${target}`}>
                <td>
                  <input
                    aria-label={`Edit delete target ${index + 1}`}
                    title={target}
                    defaultValue={target}
                    maxLength={4096}
                    onBlur={(event) => {
                      if (saveTarget(event.currentTarget.value, index)) {
                        event.currentTarget.value = event.currentTarget.value.trim();
                      }
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        event.currentTarget.blur();
                      }
                    }}
                  />
                </td>
                <td>{isExactPath(target) ? "Path" : "Search"}</td>
                <td>
                  <button type="button" aria-label={`Remove ${target}`} onClick={() => {
                    setError("");
                    onChange(targets.filter((_, position) => position !== index));
                  }}>×</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {!targets.length && <p className="hint">No delete targets.</p>}
      {error && <p role="alert">{error}</p>}
      <PrimSelectionPicker
        graph={inputGraph}
        selection={pickedPaths}
        onChange={setPickedPaths}
        onDone={() => {
          const next = [...targets.filter((target) => !isExactPath(target)), ...pickedPaths];
          if (next.length > 1000) {
            setError("A Delete node can store up to 1,000 targets.");
            return;
          }
          setError("");
          onChange(next);
          setPickerOpen(false);
        }}
        open={pickerOpen && hasInput}
        onClose={() => setPickerOpen(false)}
        title="Pick prims to delete"
        description={error || "Tick a prim to delete it and its children. For an instance, choose its root."}
      />
    </section>
  );
}
