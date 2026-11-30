import { useEffect, useState, type KeyboardEvent } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import type { ProjectVariable } from "./fileRegistry";
import { NumberInput } from "./NumberInput";

type LinkedVariables = Record<string, { variables: ProjectVariable[]; error?: string }>;

export function useLinkedProjectVariables(paths: string[], revision: number) {
  const [linked, setLinked] = useState<LinkedVariables>({});
  const key = JSON.stringify([...new Set(paths)].sort());
  useEffect(() => {
    if (!isTauri()) return;
    let active = true;
    const currentPaths = JSON.parse(key) as string[];
    setLinked((previous) => Object.fromEntries(currentPaths
      .filter((path) => previous[path]).map((path) => [path, previous[path]])));
    for (const path of currentPaths) {
      void invoke<ProjectVariable[]>("read_project_variables", { path }).then(
        (variables) => { if (active) setLinked((previous) => ({ ...previous, [path]: { variables } })); },
        (error) => { if (active) setLinked((previous) => ({ ...previous, [path]: { variables: [], error: String(error) } })); },
      );
    }
    return () => { active = false; };
  }, [key, revision]);
  return linked;
}

function finishEdit(event: KeyboardEvent<HTMLInputElement>) {
  if (event.key === "Enter") event.currentTarget.blur();
  if (event.key === "Escape") {
    event.currentTarget.value = event.currentTarget.defaultValue;
    event.currentTarget.blur();
  }
  event.stopPropagation();
}

function NumericVariable({ name, value, driven, onChange, onCommit }: {
  name: string; value: number; driven?: boolean; onChange: (value: number) => void; onCommit?: () => void;
}) {
  return <NumberInput aria-label={name} value={value} driven={driven} step="any"
    onChange={(event) => {
      const next = event.currentTarget.valueAsNumber;
      if (Number.isFinite(next) && next !== value) onChange(next);
    }}
    onBlur={onCommit} onDragEnd={onCommit}
    onKeyDown={(event) => {
      if (event.key === "Enter") event.currentTarget.blur();
      event.stopPropagation();
    }} />;
}

export function ProjectVariablesPanel({ variables, onChange, onCommit }: {
  variables: ProjectVariable[];
  onChange: (variables: ProjectVariable[], editingId?: string) => void;
  onCommit: () => void;
}) {
  const [error, setError] = useState("");
  function add() {
    let index = 1;
    const names = new Set(variables.map(({ name }) => name.toLowerCase()));
    while (names.has(`variable ${index}`)) index += 1;
    onChange([...variables, { id: crypto.randomUUID(), name: `Variable ${index}`, value: 1 }]);
    setError("");
  }
  return <details className="project-variables" open>
    <summary>Project Variables</summary>
    {variables.map((variable) => <div key={variable.id} className="project-variable-row">
      <input key={variable.name} type="text" aria-label={`Name of ${variable.name}`}
        defaultValue={variable.name} onKeyDown={finishEdit}
        onBlur={({ currentTarget: input }) => {
          const name = input.value.trim();
          if (!name || variables.some((other) => other.id !== variable.id && other.name.toLowerCase() === name.toLowerCase())) {
            input.value = variable.name;
            setError("Use a unique variable name.");
            return;
          }
          if (name !== variable.name) onChange(variables.map((other) =>
            other.id === variable.id ? { ...other, name } : other));
          setError("");
        }} />
      <NumericVariable name={`Value of ${variable.name}`} value={variable.value} onCommit={onCommit}
        onChange={(value) => onChange(variables.map((other) =>
          other.id === variable.id ? { ...other, value } : other), variable.id)} />
      <button type="button" aria-label={`Delete ${variable.name}`} title="Delete variable"
        onClick={() => { onChange(variables.filter(({ id }) => id !== variable.id)); setError(""); }}>×</button>
    </div>)}
    {error && <p role="alert">{error}</p>}
    <button type="button" onClick={add}>Add Variable</button>
  </details>;
}

export function SourceVariablesPanel({ loaded, overrides, driven, onChange, onRefresh, onCommit }: {
  loaded?: LinkedVariables[string];
  overrides: Record<string, number>;
  driven: Set<string>;
  onChange: (overrides: Record<string, number>) => void;
  onRefresh: () => void;
  onCommit: () => void;
}) {
  return <section className="project-variables">
    <div className="project-variables-heading">
      <strong>Project Variables</strong>
      <button type="button" onClick={onRefresh}>Refresh</button>
    </div>
    {!loaded && <p className="hint">Reading linked project variables…</p>}
    {loaded?.error && <p role="alert">{loaded.error}</p>}
    {loaded && !loaded.error && !loaded.variables.length && <p className="hint">This project has no variables.</p>}
    {driven.size > 0 && <p className="hint">Driven variables combine their procedural input with the base value shown here.</p>}
    {loaded?.variables.map(({ id, name, value }) => <div key={id} className="project-variable-row">
      <span title={driven.has(id) ? `${name} (driven)` : name}>{name}{driven.has(id) ? " (driven)" : ""}</span>
      <NumericVariable name={name} driven={driven.has(id)} value={Object.prototype.hasOwnProperty.call(overrides, id) ? overrides[id] : value}
        onChange={(next) => onChange({ ...overrides, [id]: next })} onCommit={onCommit} />
      <button type="button" disabled={!Object.prototype.hasOwnProperty.call(overrides, id)} onClick={() => {
        const { [id]: _previous, ...rest } = overrides;
        onChange(rest);
      }}>Reset</button>
    </div>)}
  </section>;
}
