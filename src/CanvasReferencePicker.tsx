import { createContext, useContext, useEffect, useId, useRef, useState, type ComponentPropsWithoutRef } from "react";
import { createPortal } from "react-dom";
import { isTauri } from "@tauri-apps/api/core";
import { PrimSelectionPicker, type PrimSelectType } from "./PrimSelectionPicker";

type ReferenceKind = "prim" | "material" | "node";
type Pick = { id: string; kind: ReferenceKind; accept: (value: string) => boolean };

export function useCanvasReferencePicker(scope: string) {
  const [pending, setPending] = useState<(Pick & { scope: string }) | null>(null);
  const active = pending?.scope === scope ? pending : null;
  const current = useRef(active);
  current.current = active;

  function cancel(id?: string) {
    if (!id || current.current?.id === id) current.current = null;
    setPending(pick => !id || pick?.id === id ? null : pick);
  }

  function complete(pick: Pick, value: string) {
    if (current.current !== pick || !value || !pick.accept(value)) return;
    cancel(pick.id);
  }

  useEffect(() => {
    setPending(pick => pick?.scope === scope ? pick : null);
  }, [scope]);

  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") cancel();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active]);

  return { active, cancel, complete, start: (pick: Pick) => {
    const next = { ...pick, scope };
    current.current = next;
    setPending(next);
  } };
}

export const CanvasReferenceContext = createContext<ReturnType<typeof useCanvasReferencePicker> | null>(null);
export const PrimBrowserGraphContext = createContext<(() => string) | null>(null);

export function PrimBrowseButton({ value = "", multiple, material, selectType, disabled, accepts, getBrowseGraph, onApply }: {
  value?: string;
  multiple?: boolean;
  material?: boolean;
  selectType?: PrimSelectType;
  disabled?: boolean;
  accepts?: (path: string) => boolean;
  getBrowseGraph?: () => string;
  onApply: (value: string) => void;
}) {
  const contextGraph = useContext(PrimBrowserGraphContext);
  const getGraph = getBrowseGraph ?? contextGraph;
  const [graph, setGraph] = useState("");
  const [draft, setDraft] = useState<string[]>([]);
  const [initial, setInitial] = useState<string[]>([]);
  const resolvedSelectType: PrimSelectType = selectType ?? (material ? "Material" : "Any");
  if (!getGraph || !isTauri()) return null;
  return <>
    <button type="button" className="canvas-reference-button" disabled={disabled} onClick={() => {
      const values = multiple ? value.split(",").map(item => item.trim()).filter(Boolean) : value ? [value] : [];
      setDraft(values);
      setInitial(values);
      setGraph(getGraph());
    }}>Browse</button>
    {graph && <PrimSelectionPicker graph={graph} open selection={draft} onChange={setDraft}
      onClose={() => setGraph("")} onDone={() => {
        if (draft.length !== initial.length || draft.some((item, index) => item !== initial[index])) {
          onApply(draft.join(", "));
        }
        setGraph("");
      }}
      title={material ? "Choose a material" : "Choose prims"} single={!multiple}
      selectType={resolvedSelectType} accepts={accepts}
      description="Browse the stage or search for prims by name, path, or wildcard."
      selectionHint={multiple
        ? (resolvedSelectType === "BasisCurves"
          ? "Tick curve prims or add wildcard patterns (e.g. *, *Eyebrow*)."
          : "Add paths or patterns to this field.")
        : (resolvedSelectType === "Mesh" ? "Choose one mesh prim." : "Choose one prim.")}
      validate={multiple ? value => value.includes(",") ? "Enter one path or pattern per row." : undefined : undefined}
      isPattern={multiple ? value => !value.startsWith("/") || /[*?[\]]/.test(value) || value.startsWith("!") : undefined} />}
  </>;
}

export function CanvasPickButton({ kind = "prim", onPick, accepts }: {
  kind?: ReferenceKind;
  onPick: (value: string) => void;
  accepts?: (value: string) => boolean;
}) {
  const picker = useContext(CanvasReferenceContext);
  const id = useId();
  const cancel = useRef(picker?.cancel);
  cancel.current = picker?.cancel;
  useEffect(() => () => cancel.current?.(id), [id]);
  const callbacks = useRef({ onPick, accepts });
  callbacks.current = { onPick, accepts };
  if (!picker) return null;
  const active = picker.active?.id === id;
  return <button type="button" className="canvas-reference-button" aria-pressed={active}
    title={kind === "node" ? "Pick a node on the graph" : kind === "material" ? "Pick a surface's material in the viewport" : "Pick a prim in the viewport"}
    onClick={() => {
      if (active) picker.cancel(id);
      else picker.start({ id, kind, accept: value => {
        if (callbacks.current.accepts && !callbacks.current.accepts(value)) return false;
        callbacks.current.onPick(value);
        return true;
      } });
    }}>{active ? "Cancel" : "Pick"}</button>;
}

export function ReferenceChoice({ path, current, onCancel, onReplace, onAdd }: {
  path: string;
  current: string;
  onCancel: () => void;
  onReplace: () => void;
  onAdd: () => void;
}) {
  const title = useId();
  return createPortal(
    <div className="override-backdrop reference-choice-backdrop" onClick={onCancel} onKeyDown={event => {
      if (event.key === "Escape") { event.stopPropagation(); onCancel(); }
    }}>
      <section className="override-modal reference-choice" role="dialog" aria-modal="true" aria-labelledby={title} onClick={event => event.stopPropagation()}>
        <h3 id={title}>Update prim references</h3>
        <p>Add <code>{path}</code> to the current selection or replace it?</p>
        <p className="hint">Current selection <code>{current}</code></p>
        <div className="reference-choice-actions">
          <button type="button" autoFocus onClick={onCancel}>Cancel</button>
          <button type="button" onClick={onReplace}>Replace</button>
          <button type="button" className="primary" onClick={onAdd}>Add</button>
        </div>
      </section>
    </div>, document.body);
}

export function appendPrimReference(current: string, path: string) {
  const terms = current.split(",").map(term => term.trim()).filter(Boolean);
  return terms.includes(path) ? current : [...terms, path].join(", ");
}

export function CanvasReferenceInput({ pickMaterial, multiplePrims, selectType, getBrowseGraph, onValueChange, ...input }: Omit<ComponentPropsWithoutRef<"input">, "onChange"> & {
  pickMaterial?: boolean;
  multiplePrims?: boolean;
  selectType?: PrimSelectType;
  getBrowseGraph?: () => string;
  onValueChange: (value: string) => void;
}) {
  const [picked, setPicked] = useState("");
  const current = String(input.value ?? "").trim();
  function choose(value: string) {
    onValueChange(value);
    setPicked("");
  }
  return <span className="canvas-reference-field">
    <input {...input} title={current || input.title} onChange={event => onValueChange(event.target.value)} />
    {!input.disabled && !input.readOnly && <PrimBrowseButton value={current} multiple={multiplePrims}
      material={pickMaterial} selectType={selectType} getBrowseGraph={getBrowseGraph} onApply={choose} />}
    {!input.disabled && !input.readOnly && <CanvasPickButton kind={pickMaterial ? "material" : "prim"} onPick={path => {
      if (multiplePrims && current && current !== "*") setPicked(path);
      else choose(path);
    }} />}
    {picked && <ReferenceChoice path={picked} current={current} onCancel={() => setPicked("")}
      onReplace={() => choose(picked)} onAdd={() => choose(appendPrimReference(current, picked))} />}
  </span>;
}

export function CanvasReferenceSelect({ kind = "prim", onValueChange, ...select }: Omit<ComponentPropsWithoutRef<"select">, "onChange"> & {
  kind?: ReferenceKind;
  onValueChange: (value: string) => void;
}) {
  const ref = useRef<HTMLSelectElement>(null);
  const current = String(select.value ?? "");
  const accepts = (value: string) => Array.from(ref.current?.options ?? []).some(option => option.value === value && !option.disabled);
  return <span className="canvas-reference-field">
    <select {...select} ref={ref} title={current || select.title} onChange={event => onValueChange(event.target.value)} />
    {kind !== "node" && !select.disabled && <PrimBrowseButton value={current} material={kind === "material"}
      accepts={accepts} onApply={value => { if (accepts(value)) onValueChange(value); }} />}
    {!select.disabled && <CanvasPickButton kind={kind} onPick={onValueChange}
      accepts={accepts} />}
  </span>;
}
