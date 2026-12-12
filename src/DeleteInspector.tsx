import { CanvasPickButton, ReferenceChoice } from "./CanvasReferencePicker";
import { useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { graphPreview, type StoredProject } from "./fileRegistry";
import { PrimSelectionPicker } from "./PrimSelectionPicker";
import { PrimSelectionTable } from "./PrimSelectionTable";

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
  const [canvasPath, setCanvasPath] = useState("");
  const [error, setError] = useState("");
  const hasInput = project.edges.some((edge) => edge.target === nodeId);

  function validateTarget(target: string) {
    const exact = isExactPath(target);
    if (target.length > (exact ? 4096 : 512)) return "Enter an absolute prim path or a search pattern up to 512 characters.";
    if (exact && (target === "/" || /[.\s{}\[\]]|\/\/|\/$/.test(target))) {
      return "Enter an absolute USD prim path, such as /Scene/Body.";
    }
  }

  function updateTargets(next: string[]) {
    if (next.length > 1000) {
      setError("A Delete node can store up to 1,000 targets.");
      return false;
    }
    setError("");
    onChange(next);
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
          else updateTargets([path]);
        }} />}
        {canvasPath && <ReferenceChoice path={canvasPath} current={targets.join(", ")}
          onCancel={() => setCanvasPath("")}
          onReplace={() => { onChange([canvasPath]); setCanvasPath(""); setError(""); }}
          onAdd={() => { updateTargets([...new Set([...targets, canvasPath])]); setCanvasPath(""); }} />}
      </div>
      {!hasInput && <p className="hint">Connect an input to pick prims.</p>}
      <p className="hint">Use an exact path, a search term, * wildcards, or regex anchored with ^ or $. Matching prims and their children are deactivated on this branch.</p>
      <PrimSelectionTable values={targets} onChange={updateTargets} validate={validateTarget}
        isPattern={value => !isExactPath(value)} />
      {!targets.length && <p className="hint">No delete targets.</p>}
      {error && <p role="alert">{error}</p>}
      <PrimSelectionPicker
        graph={inputGraph}
        selection={pickedPaths}
        onChange={setPickedPaths}
        onDone={() => {
          const next = [...targets.filter((target) => !isExactPath(target)), ...pickedPaths];
          if (updateTargets(next)) setPickerOpen(false);
        }}
        open={pickerOpen && hasInput}
        onClose={() => setPickerOpen(false)}
        title="Pick prims to delete"
        description={error || "Tick a prim to delete it and its children. For an instance, choose its root."}
      />
    </section>
  );
}
