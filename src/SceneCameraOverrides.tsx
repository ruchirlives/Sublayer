import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useRef, useState } from "react";
import { NumberInput } from "./NumberInput";
import { graphPreview, type SceneCameraOverride, type StoredProject } from "./fileRegistry";

type Setting = keyof SceneCameraOverride;
type CameraEntry = { path: string; instanceProxy: boolean; settings: SceneCameraOverride };
type Overrides = Record<string, SceneCameraOverride>;

const settings: { key: Setting; label: string; min?: number }[] = [
  { key: "projection", label: "Projection" },
  { key: "focalLength", label: "Focal length", min: 0.000001 },
  { key: "horizontalAperture", label: "Horizontal aperture", min: 0.000001 },
  { key: "verticalAperture", label: "Vertical aperture", min: 0.000001 },
  { key: "horizontalApertureOffset", label: "Horizontal aperture offset" },
  { key: "verticalApertureOffset", label: "Vertical aperture offset" },
  { key: "focusDistance", label: "Focus distance", min: 0 },
  { key: "fStop", label: "F-stop", min: 0 },
  { key: "clippingRange", label: "Clipping range" },
];

export function SceneCameraOverrides({ project, nodeId, frame, overrides = {}, onChange }: {
  project: StoredProject;
  nodeId: string;
  frame: number;
  overrides?: Overrides;
  onChange: (overrides: Overrides) => void;
}) {
  const [open, setOpen] = useState(false);
  const [scan, setScan] = useState(0);
  const [cameras, setCameras] = useState<CameraEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const currentFrame = useRef(frame);
  const lastScan = useRef(0);
  currentFrame.current = frame;
  const hasInput = project.edges.some((edge) => edge.target === nodeId);
  const inputGraph = open && hasInput ? cameraInputGraph(project, nodeId) : "";

  useEffect(() => {
    if (!inputGraph || !isTauri()) return;
    let active = true;
    setBusy(true);
    setError("");
    setCameras([]);
    const timer = window.setTimeout(() => {
      const reload = scan !== lastScan.current;
      lastScan.current = scan;
      invoke<{ cameras: CameraEntry[] }>("usd_request", {
        request: {
          operation: "inspect_stage_cameras", graph: JSON.parse(inputGraph),
          frame: currentFrame.current, reload,
        },
      }).then((result) => {
        if (active) setCameras(result.cameras);
      }).catch((reason: unknown) => {
        if (active) setError(String(reason));
      }).finally(() => {
        if (active) setBusy(false);
      });
    }, 150);
    return () => { active = false; window.clearTimeout(timer); };
  }, [inputGraph, scan]);

  function changeSetting<K extends Setting>(path: string, key: K, value: SceneCameraOverride[K]) {
    const next = { ...overrides };
    const camera = { ...next[path] };
    if (value === undefined) delete camera[key];
    else camera[key] = value;
    if (Object.keys(camera).length) next[path] = camera;
    else delete next[path];
    onChange(next);
  }

  const missing = Object.keys(overrides).filter((path) => !cameras.some((camera) => camera.path === path));
  return <details className="node-options" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>Scene cameras</summary>
    {open && <>
      {hasInput && <button type="button" onClick={() => setScan(scan + 1)} disabled={!isTauri()}>
        Refresh cameras
      </button>}
      {!hasInput && <p className="hint">Connect a scene containing USD cameras.</p>}
      {hasInput && busy && <p className="hint" role="status">Inspecting scene cameras…</p>}
      {hasInput && error && <p role="alert">{error}</p>}
      {hasInput && isTauri() && !busy && !error && !cameras.length && <p className="hint">No USD cameras found.</p>}
      {hasInput && !busy && cameras.length > 0 && <p className="hint">Right-click a setting to override it or restore its inherited value.</p>}
      {hasInput && cameras.map(({ path, settings: inherited, instanceProxy }) => (
        <details className="node-options" key={path}>
          <summary title={path}>{path.split("/").pop()} · {Object.keys(overrides[path] ?? {}).length} overrides</summary>
          <p className="hint" style={{ overflowWrap: "anywhere" }}>{path}</p>
          {instanceProxy && <p className="hint">An override makes the containing instance editable on this branch.</p>}
          {settings.map(({ key, label, min }) => {
            const local = overrides[path]?.[key];
            const value = local ?? inherited[key];
            const toggle = () => changeSetting(path, key, local === undefined ? inherited[key] : undefined);
            return <div key={key} onContextMenu={(event) => {
              event.preventDefault();
              event.stopPropagation();
              toggle();
            }}>
              <div className="app-section-heading">
                <span>{label}</span>
                <button type="button" className="app-text-action" aria-label={`${local === undefined ? "Override" : "Restore inherited"} ${label}`} disabled={value === undefined} onClick={toggle}>
                  {local === undefined ? "Override" : "Restore"}
                </button>
              </div>
              {local === undefined ? <p className="hint">{Array.isArray(value) ? value.join(" – ") : value ?? "Unavailable"}</p>
                : key === "projection" ? <select aria-label={label} value={String(local)} onChange={(event) =>
                  changeSetting(path, "projection", event.currentTarget.value as SceneCameraOverride["projection"])
                }><option value="perspective">Perspective</option><option value="orthographic">Orthographic</option></select>
                : Array.isArray(local) ? <div className="axis-row">
                  {local.map((number, index) => <NumberInput
                    key={index} aria-label={index === 0 ? "Near clipping distance" : "Far clipping distance"}
                    value={number} step="any" min={0} onChange={(event) => {
                      const next = [...local] as [number, number];
                      next[index] = Number(event.currentTarget.value);
                      if (event.currentTarget.value !== "" && Number.isFinite(next[index]) && next[0] >= 0 && next[0] < next[1])
                        changeSetting(path, "clippingRange", next);
                    }}
                  />)}
                </div>
                : <NumberInput aria-label={label} value={local} min={min} step="any" onChange={(event) => {
                  const value = Number(event.currentTarget.value);
                  if (event.currentTarget.value !== "" && Number.isFinite(value) && (min === undefined || value >= min))
                    changeSetting(path, key, value);
                }} />}
            </div>;
          })}
        </details>
      ))}
      {(!hasInput || (!busy && !error)) && missing.map((path) => (
        <p key={path} className="hint">Camera unavailable: {path}{" "}
          <button type="button" className="app-text-action" onClick={() => {
            const next = { ...overrides };
            delete next[path];
            onChange(next);
          }}>Remove overrides</button>
        </p>
      ))}
    </>}
  </details>;
}

function cameraInputGraph(project: StoredProject, nodeId: string) {
  // Keep the same merge namespace as the output while reading inherited values.
  const graph: { nodes: { id: string; cameraOverrides?: Overrides }[] } =
    JSON.parse(graphPreview(project, nodeId));
  const cameraNode = graph.nodes.find((node) => node.id === nodeId);
  if (cameraNode) delete cameraNode.cameraOverrides;
  return JSON.stringify(graph);
}
