import { useEffect, useState, type ReactNode } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { confirm, open } from "@tauri-apps/plugin-dialog";
import type { AnimationObject, AnimationSettings, AnimationValue } from "./fileRegistry";
import { CanvasPickButton, CanvasReferenceInput, PrimBrowseButton } from "./CanvasReferencePicker";
import { NumberInput } from "./NumberInput";
import { InspectorHint } from "./InspectorHint";
import builtins from "../worker/motion_algorithms.json";
import "./PoseInspector.css";

type Vector = [number, number, number];
type Field = { id: string; label: string; type: string; default: AnimationValue; choices?: string[]; min?: number; max?: number };
type Algorithm = { id: string; version: string; label: string; variation?: boolean; parameters: Field[] };
type Plugin = { manifest: Algorithm; enabled: boolean };

const algorithms = builtins as Algorithm[];
const empty: AnimationSettings = { assignments: [], objects: [] };
const key = (a: Algorithm) => a.id + "@" + a.version;
const defaults = (a: Algorithm) => Object.fromEntries(a.parameters.map(field => [field.id, field.default]));
const listPlugins = () => isTauri() ? invoke<Plugin[]>("list_motion_plugins") : Promise.resolve([] as Plugin[]);

function VectorInput({ value, label, onChange }: { value: Vector; label: string; onChange: (value: Vector) => void }) {
  return <div className="animation-vector inspector-vector">
    {(["X", "Y", "Z"] as const).map((axis, i) => <label className="animation-axis" key={axis}>
      <span>{axis}</span>
      <NumberInput aria-label={label + " " + axis} value={value[i]} step="0.01" onChange={e => {
        const next = [...value] as Vector;
        next[i] = Number(e.target.value);
        onChange(next);
      }} />
    </label>)}
  </div>;
}

function Parameter({ field, value, change, guideStarter }: { field: Field; value: AnimationValue; change: (value: AnimationValue) => void; guideStarter?: Vector[] }) {
  let control: ReactNode;
  switch (field.type) {
    case "number":
      control = <NumberInput value={Number(value)} min={field.min} max={field.max} step="0.01"
        onChange={e => change(Number(e.target.value))} />;
      break;
    case "boolean":
      control = <input type="checkbox" checked={Boolean(value)} onChange={e => change(e.target.checked)} />;
      break;
    case "choice":
      control = <select value={String(value)} onChange={e => change(e.target.value)}>
        {field.choices?.map(choice => <option key={choice}>{choice}</option>)}
      </select>;
      break;
    case "prim":
      control = <CanvasReferenceInput value={String(value)} placeholder="/Scene/…" onValueChange={change} />;
      break;
    case "vector":
      control = <VectorInput label={field.label} value={value as Vector} onChange={change} />;
      break;
    case "points": {
      const rows = value as Vector[];
      return <fieldset><legend>{field.label}</legend>
        {rows.map((point, index) => <div className="animation-guide-point" key={index}>
          <VectorInput label={"Guide point " + (index + 1)} value={point}
            onChange={next => change(rows.map((p, i) => i === index ? next : p))} />
          <button type="button" aria-label={"Remove guide point " + (index + 1)}
            onClick={() => change(rows.filter((_, i) => i !== index))}>Remove</button>
        </div>)}
        {guideStarter && <small>Use at least three distinct points inside the flight volume. They shape the path from each instance’s starting placement.</small>}
        <button type="button" onClick={() => change(!rows.length && guideStarter ? guideStarter :
          [...rows, (guideStarter ? rows[rows.length - 1] : undefined) ?? [0, 0, 0]])}>{!rows.length && guideStarter ? "Create guide" : "Add point"}</button>
      </fieldset>;
    }
    default:
      return null;
  }
  if (field.type === "vector") {
    return <div className="animation-vector-field"><span>{field.label}</span>{control}</div>;
  }
  if (field.type === "prim") {
    return <div className="animation-field"><span>{field.label}</span>{control}</div>;
  }
  return <label className="animation-field"><span>{field.label}</span>{control}</label>;
}

type Diagnostics = { matches: Record<string, number>; messages: string[]; skippedCount: number; regions?: Record<string, {centre: Vector; size: Vector}> };

export function AnimationInspector({ value = empty, graph, range, onChange, onSelection }: {
  value?: AnimationSettings;
  graph: string | null;
  range: [number, number];
  onChange: (value: AnimationSettings) => void;
  onSelection: (id: string | null, region?: {centre: Vector; size: Vector}) => void;
}) {
  const [plugins, setPlugins] = useState<Plugin[]>([]);
  const [selectedId, setSelectedId] = useState(value.objects[0]?.id || "");
  const [diagnostics, setDiagnostics] = useState<{ graph: string; result: Diagnostics }>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const installed = [...algorithms, ...plugins.map(p => p.manifest)];
  const available = [...algorithms, ...plugins.filter(p => p.enabled).map(p => p.manifest)];
  const active = value.objects.find(o => o.id === selectedId) ?? value.objects[0];
  const algorithm = active && installed.find(a => a.id === active.algorithmId && a.version === active.version);
  const missing = active && !available.some(a => a.id === active.algorithmId && a.version === active.version);
  const currentDiagnostics = diagnostics?.graph === graph ? diagnostics?.result : undefined;
  const guideStarter = active?.algorithmId === "sublayer.flock" ? (() => {
    const centre = currentDiagnostics?.regions?.[active.id]?.centre ?? active.parameters.centre as Vector;
    const size = active.parameters.size as Vector;
    if (!centre || !size) return undefined;
    const [x, y, z] = centre;
    return [
      [x - size[0] / 4, y, z - size[2] / 4],
      [x + size[0] / 4, y + size[1] / 8, z - size[2] / 4],
      [x, y, z + size[2] / 4],
    ] as Vector[];
  })() : undefined;

  useEffect(() => {
    let mounted = true;
    listPlugins().then(p => { if (mounted) setPlugins(p); }).catch(e => { if (mounted) setError(String(e)); });
    return () => { mounted = false; };
  }, []);
  useEffect(() => {
    onSelection(active?.id ?? null, active && currentDiagnostics?.regions?.[active.id]);
  }, [active?.id, currentDiagnostics, onSelection]);

  const patch = (update: Partial<AnimationObject>) => onChange({
    ...value, objects: value.objects.map(o => o.id === active?.id ? { ...o, ...update } : o),
  });
  const add = (copy?: AnimationObject) => {
    const id = crypto.randomUUID();
    const first = algorithms[0];
    const object: AnimationObject = copy
      ? { ...copy, id, name: copy.name + " copy" }
      : { id, name: "Animation " + (value.objects.length + 1), algorithmId: first.id, version: first.version,
          parameters: defaults(first), startFrame: range[0], endFrame: Math.max(range[0] + 1, range[1]),
          playback: "once", variation: "sync", seed: 0 };
    onChange({ ...value, objects: [...value.objects, object] });
    setSelectedId(id);
  };
  async function remove() {
    if (!active) return;
    const references = value.assignments.filter(row => row.objectId === active.id).length;
    if (references) {
      const question = "Delete this animation object and its " + references + " assignment(s)?";
      if (!(isTauri() ? await confirm(question, { title: "Delete animation object?" }) : window.confirm(question))) return;
    }
    onChange({ objects: value.objects.filter(o => o.id !== active.id), assignments: value.assignments.filter(r => r.objectId !== active.id) });
    setSelectedId("");
  }
  const patchRow = (id: string, update: Partial<AnimationSettings["assignments"][number]>) => onChange({
    ...value, assignments: value.assignments.map(r => r.id === id ? { ...r, ...update } : r),
  });
  async function inspect() {
    if (!graph) return;
    setBusy(true);
    setError("");
    try {
      const result = await invoke<Diagnostics>("usd_request", { request: { operation: "inspect_animation", graph } });
      setDiagnostics({ graph, result });
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return <section className="animation-inspector">
    <section className="pose-inspector pose-section">
      <header>
        <strong>Assignments</strong><span className="pose-count">{value.assignments.length}</span>
        <button className="pose-text-button" type="button" disabled={!active} onClick={() => active && onChange({
          ...value, assignments: [...value.assignments, { id: crypto.randomUUID(), enabled: true, searchType: "simple", query: "", objectId: active.id }],
        })}>+ Add row</button>
      </header>
      {value.assignments.length ? <div className="inspector-table-scroll">
        <table className="inspector-table animation-assignments">
          <thead><tr>
            <th scope="col">On</th>
            <th scope="col">Selector</th>
            <th scope="col">Prim or pattern</th>
            <th scope="col">Animation</th>
            {currentDiagnostics && <th scope="col">Matches</th>}
            <th scope="col">Actions</th>
          </tr></thead>
          <tbody>{value.assignments.map(row => <tr key={row.id} className={row.enabled ? undefined : "pose-muted-row"}>
            <td><input type="checkbox" aria-label="Enable assignment" title="Turn this assignment on or off without removing it." checked={row.enabled}
              onChange={e => patchRow(row.id, { enabled: e.target.checked })} /></td>
            <td><select aria-label="Selector type" value={row.searchType}
              onChange={e => patchRow(row.id, { searchType: e.target.value as "simple" | "regex" })}>
              <option value="simple">Pattern</option><option value="regex">Regex</option>
            </select></td>
            <td><div className="animation-selector-input">
              <input aria-label="Prim or pattern" title={(row.query ? row.query + "\n\n" : "") + (row.searchType === "regex"
                ? "Search full USD prim paths with a case-insensitive regular expression."
                : "Use a USD prim path or a name pattern such as bats*. Separate multiple patterns with commas.")} placeholder="bats*" value={row.query}
                onChange={e => patchRow(row.id, { query: e.target.value })} />
              <CanvasPickButton onPick={path => patchRow(row.id, { query: path, searchType: "simple" })} />
              <PrimBrowseButton value={row.searchType === "simple" ? row.query : ""} multiple
                onApply={query => patchRow(row.id, { query, searchType: "simple" })} />
            </div></td>
            <td><select aria-label="Animation object" value={row.objectId} onChange={e => patchRow(row.id, { objectId: e.target.value })}>
              {value.objects.map(o => <option key={o.id} value={o.id}>{o.name}</option>)}
            </select></td>
            {currentDiagnostics && <td>{currentDiagnostics.matches[row.id] ?? "—"}</td>}
            <td><button className="pose-icon-button" type="button" aria-label="Remove assignment" title="Remove assignment"
              onClick={() => onChange({ ...value, assignments: value.assignments.filter(r => r.id !== row.id) })}>×</button></td>
          </tr>)}</tbody>
        </table>
      </div> : <p className="pose-empty">{active ? "Add a row to assign an animation." : "Add an Animation Object to create assignments."}</p>}
      <div className="animation-table-actions">
        <button type="button" title="Show the number of matching prims or instances for each assignment, along with any diagnostics."
          disabled={busy || !graph || !isTauri() || !value.assignments.length}
          onClick={() => void inspect()}>{busy ? "Checking…" : "Check matches"}</button>
      </div>
    </section>
    {error && <p role="alert">{error}</p>}
    {currentDiagnostics?.messages.length ? <ul>{currentDiagnostics.messages.map((m, i) => <li key={i}>{m}</li>)}</ul> : null}
    {currentDiagnostics && currentDiagnostics.skippedCount > currentDiagnostics.messages.length &&
      <p>{currentDiagnostics.skippedCount - currentDiagnostics.messages.length} more diagnostics</p>}
    <h3>Animation Objects</h3>
    <div className="animation-inline">
      <button type="button" onClick={() => add()}>Add object</button>
      <button type="button" disabled={!active} onClick={() => add(active)}>Duplicate</button>
      <button type="button" disabled={!active} onClick={() => void remove().catch(e => setError(String(e)))}>Delete</button>
    </div>
    {active && <>
      <label className="animation-field">Object<select value={active.id} onChange={e => setSelectedId(e.target.value)}>
        {value.objects.map(o => <option key={o.id} value={o.id}>{o.name}</option>)}
      </select></label>
      <label className="animation-field">Name<input value={active.name} onChange={e => patch({ name: e.target.value })} /></label>
      <label className="animation-field">Motion type<select value={active.algorithmId + "@" + active.version} onChange={e => {
        const next = available.find(a => key(a) === e.target.value);
        if (next) patch({ algorithmId: next.id, version: next.version, parameters: defaults(next), variation: "sync" });
      }}>
        {missing && <option value={active.algorithmId + "@" + active.version}>{algorithm?.label || active.algorithmId} {active.version} (unavailable)</option>}
        {available.map(a => <option key={key(a)} value={key(a)}>{a.label}{a.id.startsWith("sublayer.") ? "" : " " + a.version}</option>)}
      </select></label>
      {missing && <p role="status">Install and enable this version in Applications to evaluate its assignments.</p>}
      <fieldset><legend>Timing <InspectorHint label="Animation timing help" text="Start and End define one motion cycle in USD frames. Loop restarts the cycle. Ping-pong alternates forward and backward." /></legend>
        <label className="animation-field">Start frame<NumberInput step="1" value={active.startFrame}
          onChange={e => patch({ startFrame: Number(e.target.value) })} /></label>
        <label className="animation-field">End frame<NumberInput step="1" value={active.endFrame}
          onChange={e => patch({ endFrame: Number(e.target.value) })} /></label>
        <label className="animation-field">Playback<select value={active.playback} onChange={e => patch({ playback: e.target.value as AnimationObject["playback"] })}>
          <option value="once">Once</option><option value="loop">Loop</option><option value="pingpong">Ping-pong</option>
        </select></label>
        {active.playback !== "once" && <label className="animation-field"><span>Repeat until <InspectorHint label="Repeat range help" text="The final frame for repeating motion. Leave blank to use the upstream stage end, or End frame if it is later." /></span><input type="number" step="1"
          placeholder="Stage end" value={active.repeatUntil ?? ""} onChange={e => patch({ repeatUntil: e.target.value === "" ? undefined : Number(e.target.value) })} /></label>}
        {algorithm?.variation && <>
          <label className="animation-field"><span>Variation <InspectorHint label="Motion variation help" text="Sync gives targets the same timing. Stagger offsets their phase. Vary per instance lets the motion algorithm generate seeded differences for each target." /></span><select value={active.variation} onChange={e => patch({ variation: e.target.value as AnimationObject["variation"] })}>
            <option value="sync">Sync</option><option value="stagger">Stagger</option><option value="vary">Vary per instance</option>
          </select></label>
          {active.variation !== "sync" && <label className="animation-field">Seed<NumberInput step="1" value={active.seed}
            onChange={e => patch({ seed: Number(e.target.value) })} /></label>}
        </>}
      </fieldset>
      {algorithm?.parameters.map(field => <Parameter key={key(algorithm) + field.id} field={field}
        value={active.parameters[field.id] ?? field.default} guideStarter={field.id === "guide" ? guideStarter : undefined}
        change={next => patch({ parameters: { ...active.parameters, [field.id]: next } })} />)}
    </>}
  </section>;
}

export function MotionPluginSettings({ onChange }: { onChange: () => void }) {
  const [plugins, setPlugins] = useState<Plugin[]>([]);
  const [error, setError] = useState("");
  useEffect(() => { listPlugins().then(setPlugins).catch(e => setError(String(e))); }, []);
  async function run(action: () => Promise<void>) {
    setError("");
    try {
      await action();
      setPlugins(await listPlugins());
      onChange();
    } catch (e) {
      setError(String(e));
    }
  }
  return <section className="motion-plugin-settings">
    <h2>Motion Plugins</h2>
    <p>Enabled Python plugins run with your account permissions. Enable plugins you trust.</p>
    <button type="button" disabled={!isTauri()} onClick={() => void run(async () => {
      const folder = await open({ directory: true, title: "Select a motion plugin folder" });
      if (typeof folder === "string") await invoke("install_motion_plugin", { folder });
    })}>Install plugin</button>
    {error && <p role="alert">{error}</p>}
    <ul>{plugins.map(({ manifest, enabled }) => <li key={key(manifest)}>
      <label><input type="checkbox" checked={enabled} onChange={e => {
        const next = e.target.checked;
        void run(async () => {
          if (next && !await confirm("Enable this Python plugin and let it run with your account permissions?", { title: "Enable motion plugin" })) return;
          await invoke("set_motion_plugin_enabled", { id: manifest.id, version: manifest.version, enabled: next });
        });
      }} /> {manifest.label} {manifest.version}</label>
    </li>)}</ul>
  </section>;
}
