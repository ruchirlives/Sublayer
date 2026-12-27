import { CanvasReferenceInput, CanvasReferenceSelect } from "./CanvasReferencePicker";
import { useEffect, useState, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openFileDialog } from "@tauri-apps/plugin-dialog";
import {
  type CacheEditClothProxyTarget,
  type CacheEditClothSolver,
  type CacheEditFabricPreset,
  type CacheEditFalloff,
  type CacheEditLayer,
  type CacheEditLayerMode,
  type CacheEditSettings,
  type CacheEditSimMode,
  createCacheEditLayer,
  defaultCacheEditSettings,
  graphPreview,
  type StoredProject,
} from "./fileRegistry";
import { NumberInput } from "./NumberInput";
import { useApplicationCatalog } from "./applicationProfiles";

const FABRIC_PRESETS: Record<
  Exclude<CacheEditFabricPreset, "custom">,
  {
    label: string;
    clothStretchStiffness: number;
    clothBendStiffness: number;
    clothDamping: number;
    clothFriction: number;
    simAirDrag: number;
  }
> = {
  silk: {
    label: "Silk / Chiffon",
    clothStretchStiffness: 0.92,
    clothBendStiffness: 0.08,
    clothDamping: 0.04,
    clothFriction: 0.15,
    simAirDrag: 0.18,
  },
  cotton: {
    label: "Cotton / Linen",
    clothStretchStiffness: 0.96,
    clothBendStiffness: 0.3,
    clothDamping: 0.08,
    clothFriction: 0.35,
    simAirDrag: 0.07,
  },
  denim: {
    label: "Denim / Canvas",
    clothStretchStiffness: 0.99,
    clothBendStiffness: 0.65,
    clothDamping: 0.12,
    clothFriction: 0.5,
    simAirDrag: 0.03,
  },
  wool: {
    label: "Wool / Knit",
    clothStretchStiffness: 0.88,
    clothBendStiffness: 0.45,
    clothDamping: 0.14,
    clothFriction: 0.6,
    simAirDrag: 0.06,
  },
  leather: {
    label: "Leather / Thick",
    clothStretchStiffness: 0.99,
    clothBendStiffness: 0.85,
    clothDamping: 0.18,
    clothFriction: 0.55,
    simAirDrag: 0.02,
  },
};

type StageMeshInfo = {
  path: string;
  name: string;
  vertexCount: number;
  timeSampleCount?: number;
  instanceProxy?: boolean;
};

type CacheEditInspectorProps = {
  value?: CacheEditSettings;
  project: StoredProject;
  nodeId: string;
  currentFrame?: number;
  onJumpToFrame?: (frame: number) => void;
  onDrapeToPose: () => void;
  drapeBusy: boolean;
  onChange: (next: CacheEditSettings) => void;
};

export function CacheEditInspector({
  value,
  project,
  nodeId,
  currentFrame = 0,
  onJumpToFrame,
  onDrapeToPose,
  drapeBusy,
  onChange,
}: CacheEditInspectorProps) {
  const settings: CacheEditSettings = {
    ...defaultCacheEditSettings,
    ...(value || {}),
    layers: value?.layers?.length ? value.layers : defaultCacheEditSettings.layers,
  };
  const activeLayerId =
    settings.layers.some((l) => l.id === settings.activeLayerId)
      ? settings.activeLayerId
      : settings.layers[0]?.id || "";

  const [meshes, setMeshes] = useState<StageMeshInfo[]>([]);
  const [stageRange, setStageRange] = useState<[number, number] | null>(null);
  const [scanning, setScanning] = useState(false);

  const scanUpstreamMeshes = () => {
    const graph = graphPreview(project, nodeId, true);
    if (!graph) {
      setMeshes([]);
      return;
    }
    setScanning(true);
    invoke<{
      meshes?: StageMeshInfo[];
      startTimeCode?: number;
      endTimeCode?: number;
    }>("usd_request", {
      request: { operation: "inspect_stage_curves", graph: JSON.parse(graph) },
    })
      .then((res) => {
        setMeshes(res.meshes || []);
        if (
          typeof res.startTimeCode === "number" &&
          typeof res.endTimeCode === "number"
        ) {
          setStageRange([res.startTimeCode, res.endTimeCode]);
        }
      })
      .catch(() => {})
      .finally(() => setScanning(false));
  };

  useEffect(() => {
    scanUpstreamMeshes();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodeId]);

  const patch = (partial: Partial<CacheEditSettings>) => {
    const next = { ...settings, ...partial };
    const fitInputs = ["targetQuery", "ecorchePath", "ecorcheOffset", "ecorcheScale"] as const;
    if (fitInputs.some((key) => JSON.stringify(next[key]) !== JSON.stringify(settings[key]))) {
      delete next.anatomyFits;
    }
    onChange(next);
  };

  const updateLayer = (layerId: string, partial: Partial<CacheEditLayer>) => {
    patch({
      layers: settings.layers.map((l) =>
        l.id === layerId ? { ...l, ...partial } : l,
      ),
    });
  };

  const addLayer = () => {
    const next = createCacheEditLayer(settings.layers.length + 1, Math.round(currentFrame));
    patch({
      activeLayerId: next.id,
      layers: [...settings.layers, next],
    });
  };

  const removeLayer = (layerId: string) => {
    if (settings.layers.length <= 1) {
      const reset = { ...settings.layers[0], deltas: undefined };
      patch({ layers: [reset], activeLayerId: reset.id });
      return;
    }
    const remaining = settings.layers.filter((l) => l.id !== layerId);
    const nextActive =
      activeLayerId === layerId ? remaining[remaining.length - 1].id : activeLayerId;
    patch({ layers: remaining, activeLayerId: nextActive });
  };

  const moveLayer = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= settings.layers.length) return;
    const copy = [...settings.layers];
    const [item] = copy.splice(index, 1);
    copy.splice(target, 0, item);
    patch({ layers: copy });
  };

  const maskCount = Object.keys(settings.maskWeights || {}).length;

  const layer = settings.layers.find((item) => item.id === activeLayerId);
  const animated = (settings.simMode ?? "animated") === "animated";
  const hasTarget = Boolean(settings.targetQuery.trim() && settings.targetQuery.trim() !== "*");
  const hasCollider = Boolean(settings.colliderQuery.trim() && settings.colliderQuery.trim() !== "__none__");
  const frame = Math.round(currentFrame);
  const wind = settings.simWind ?? [0, 0, 0];

  const { catalog } = useApplicationCatalog();
  const globalEcorche = catalog.defaultEcorchePath?.trim() || "";
  const isProceduralOverride = settings.ecorchePath === "__procedural__";
  const effectiveEcorche = isProceduralOverride ? "" : (settings.ecorchePath || globalEcorche);
  const usingGlobalEcorche = !settings.ecorchePath && Boolean(globalEcorche);
  return (
    <div className="cache-edit-inspector inspector-stack">
      <section className="inspector-section inspector-stack" aria-label="Sculpt target">
        <div className="inspector-section-toolbar">
          <strong>Sculpt target</strong>
          <button type="button" onClick={scanUpstreamMeshes} disabled={scanning}>
            {scanning ? "Scanning…" : "Scan meshes"}
          </button>
        </div>
        <p className="hint">
          Use <strong>Sculpt / Cloth</strong> in the viewport or <strong>RTX Cloth</strong> with Omniverse RTX.
          New strokes go into the active sculpt layer.
          {stageRange && ` Stage range ${stageRange[0]}–${stageRange[1]}.`}
        </p>
        <SettingsTable name="Sculpt target">
          <Setting label="Target mesh" description="Choose which upstream mesh (or welded Body + Head character) receives strokes and simulation.">
            {(() => {
              const bodyMesh = meshes.find((m) => m.name.toLowerCase().startsWith("body_lod0"));
              const headMesh = meshes.find((m) => m.name.toLowerCase().startsWith("head_lod0"));
              const wholeQuery = bodyMesh && headMesh ? `${bodyMesh.path}, ${headMesh.path}` : "";
              const knownMatch =
                (wholeQuery && settings.targetQuery === wholeQuery) ||
                meshes.some((mesh) => mesh.path === settings.targetQuery);
              return (
                <select
                  aria-label="Target mesh"
                  value={knownMatch ? settings.targetQuery : settings.targetQuery ? "__custom__" : ""}
                  onChange={(e) => {
                    if (e.target.value !== "__custom__") patch({ targetQuery: e.target.value });
                  }}
                >
                  <option value="">All editable meshes</option>
                  {wholeQuery && bodyMesh && headMesh && (
                    <option value={wholeQuery}>
                      Whole Character (Body + Head, {(bodyMesh.vertexCount + headMesh.vertexCount).toLocaleString()} verts)
                    </option>
                  )}
                  {meshes.map((mesh) => (
                    <option key={mesh.path} value={mesh.path}>
                      {mesh.name} ({mesh.vertexCount.toLocaleString()} verts
                      {mesh.timeSampleCount ? `, ${mesh.timeSampleCount} samples` : ", static"})
                    </option>
                  ))}
                  {settings.targetQuery && !knownMatch && (
                    <option value="__custom__">Custom query</option>
                  )}
                </select>
              );
            })()}
          </Setting>
          <Setting label="Prim path or query" description="Enter USD prim paths or a pattern. Use * for all editable meshes.">
            <CanvasReferenceInput multiplePrims
              aria-label="Prim path or query"
              value={settings.targetQuery}
              placeholder="* or /Scene/Cloth/Dress"
              onValueChange={(path) => patch({ targetQuery: path })}
            />
          </Setting>
        </SettingsTable>
      </section>

      <section className="inspector-section inspector-stack" aria-label="Sculpt layers">
        <div className="inspector-section-toolbar">
          <strong>Sculpt layers</strong>
          <button type="button" onClick={addLayer}>Add layer at F{frame}</button>
        </div>
        <p className="hint">Layers store vertex offsets over the input mesh or simulated cloth. Select Edit to make a layer active and jump to its center frame when it has one.</p>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table cache-layer-table" aria-label="Sculpt layers">
            <thead><tr>
              <th scope="col">On</th><th scope="col">Name</th><th scope="col">Frames / meshes</th>
              <th scope="col">Actions</th>
            </tr></thead>
            <tbody>
              {settings.layers.map((item, index) => {
                const count = Object.keys(item.deltas || {}).length;
                const frames = item.mode === "allFrames" ? "All frames"
                  : item.mode === "singleFrame" ? `F${item.centerFrame}`
                  : `F${item.centerFrame - item.fadeIn}–F${item.centerFrame + item.fadeOut}`;
                return (
                  <tr key={item.id}>
                    <td><input type="checkbox" aria-label={`Enable ${item.name}`} checked={item.enabled}
                      onChange={(e) => updateLayer(item.id, { enabled: e.target.checked })} /></td>
                    <td><input aria-label={`Name of layer ${index + 1}`} value={item.name}
                      onChange={(e) => updateLayer(item.id, { name: e.target.value })} /></td>
                    <td>{frames}<br /><small>{count ? `${count} edited` : "Empty"}</small></td>
                    <td><div className="cache-inspector-actions">
                      <button type="button" aria-pressed={item.id === activeLayerId}
                        onClick={() => {
                          patch({ activeLayerId: item.id });
                          if (item.mode !== "allFrames") onJumpToFrame?.(item.centerFrame);
                        }}>{item.id === activeLayerId ? "Active" : "Edit"}</button>
                      <button type="button" aria-label={`Move ${item.name} up`} disabled={index === 0}
                        onClick={() => moveLayer(index, -1)}>↑</button>
                      <button type="button" aria-label={`Move ${item.name} down`} disabled={index === settings.layers.length - 1}
                        onClick={() => moveLayer(index, 1)}>↓</button>
                      <button type="button" className="inspector-remove-row"
                        aria-label={settings.layers.length === 1 ? "Clear last layer offsets" : `Delete ${item.name}`}
                        title={settings.layers.length === 1 ? "Clear offsets and keep the layer" : "Delete layer"}
                        onClick={() => removeLayer(item.id)}>×</button>
                    </div></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {layer && (
          <SettingsTable name={`Active layer settings for ${layer.name}`}>
            <Setting label="Layer weight" description="1 applies the stored offsets at full strength. 0 mutes them. Negative values reverse them.">
              <input type="range" aria-label="Layer weight" min={-2} max={2} step={0.05} value={layer.weight}
                onChange={(e) => updateLayer(layer.id, { weight: Number(e.target.value) })} />
              <span>{layer.weight.toFixed(2)}</span>
            </Setting>
            <Setting label="Applies to" description="Choose a frame range with fades, one frame only, or the full timeline.">
              <select aria-label="Applies to" value={layer.mode}
                onChange={(e) => updateLayer(layer.id, { mode: e.target.value as CacheEditLayerMode })}>
                <option value="frameRange">Frame range</option>
                <option value="singleFrame">Single frame</option>
                <option value="allFrames">All frames</option>
              </select>
            </Setting>
            {layer.mode !== "allFrames" && (
              <Setting label="Center frame" description="The frame where the layer reaches its full weight.">
                <Numeric label="Center frame" value={layer.centerFrame} step={1}
                  onValue={(v) => { updateLayer(layer.id, { centerFrame: v }); onJumpToFrame?.(v); }} />
                <button type="button" onClick={() => updateLayer(layer.id, { centerFrame: frame })}>Use F{frame}</button>
              </Setting>
            )}
            {layer.mode === "frameRange" && <>
              <Setting label="Fade in (frames)" description="How many frames before the center frame the layer starts to take effect.">
                <Numeric label="Fade in" value={layer.fadeIn} min={0} step={1}
                  onValue={(v) => updateLayer(layer.id, { fadeIn: Math.max(0, v) })} />
              </Setting>
              <Setting label="Fade out (frames)" description="How many frames after the center frame the layer takes to fade away.">
                <Numeric label="Fade out" value={layer.fadeOut} min={0} step={1}
                  onValue={(v) => updateLayer(layer.id, { fadeOut: Math.max(0, v) })} />
              </Setting>
              <Setting label="Fade curve" description="Shapes the blend in and out. Constant holds the same weight throughout the range.">
                <select aria-label="Fade curve" value={layer.falloff}
                  onChange={(e) => updateLayer(layer.id, { falloff: e.target.value as CacheEditFalloff })}>
                  <option value="smoothstep">Smoothstep</option>
                  <option value="gaussian">Gaussian</option>
                  <option value="linear">Linear</option>
                  <option value="constant">Constant</option>
                </select>
              </Setting>
            </>}
            {Object.keys(layer.deltas || {}).length > 0 && (
              <Setting label="Stored offsets" description="Remove this layer’s strokes and keep its timing and weight.">
                <button type="button" onClick={() => updateLayer(layer.id, { deltas: undefined })}>Clear offsets</button>
              </Setting>
            )}
          </SettingsTable>
        )}
      </section>

      <details className="inspector-section" open>
        <summary>Cloth simulation</summary>
        <div className="inspector-section-body">
          <p className="hint">Use timeline <strong>Sim</strong> to calculate frames and <strong>Play</strong> to replay them. In <strong>RTX Cloth</strong>, use <strong>LivePhys</strong> to drape and pull cloth at the current frame.</p>
          {!hasTarget && <p className="hint">Choose a garment as the target to limit cloth simulation to that mesh.</p>}
          <SettingsTable name="Cloth simulation">
            <Setting label="Include in output" description="Include simulation in graph output and USD export. Sculpt layers apply on top.">
              <input type="checkbox" aria-label="Include simulation in output" checked={Boolean(settings.simEnabled)}
                onChange={(e) => patch({ simEnabled: e.target.checked })} />
            </Setting>
            <Setting label="Simulation cache" description="Discard calculated cloth frames so the next simulation starts fresh.">
              <button type="button" onClick={() => patch({ simCacheVersion: (settings.simCacheVersion ?? 0) + 1 })}>Clear cache</button>
            </Setting>
            <Setting label="Simulation mode" description="Animated follows the timeline. Static settles a single drape.">
              <select aria-label="Simulation mode" value={settings.simMode ?? "animated"}
                onChange={(e) => patch({ simMode: e.target.value as CacheEditSimMode })}>
                <option value="animated">Animated timeline</option>
                <option value="static">Static drape</option>
              </select>
            </Setting>
            {animated && <>
              <Setting label="Start frame" description="First frame to simulate.">
                <Numeric label="Start frame" value={settings.simStartFrame ?? 0} step={1}
                  onValue={(v) => patch({ simStartFrame: v, simEndFrame: Math.max(v, settings.simEndFrame ?? 48) })} />
              </Setting>
              <Setting label="End frame" description="Last frame to simulate, inclusive.">
                <Numeric label="End frame" value={settings.simEndFrame ?? 48} step={1}
                  onValue={(v) => patch({ simEndFrame: Math.max(settings.simStartFrame ?? 0, v) })} />
                {stageRange && (
                  <button type="button" onClick={() => patch({ simStartFrame: stageRange[0], simEndFrame: stageRange[1] })}>
                    Use stage range
                  </button>
                )}
              </Setting>
              <Setting label="Simulation FPS" description="Sets the amount of simulated time between consecutive frames.">
                <Numeric label="Simulation FPS" value={settings.simFps ?? 24} min={1} max={240} step={1}
                  onValue={(v) => { if (v > 0) patch({ simFps: clamp(v, 1, 240) }); }} />
              </Setting>
            </>}
            <Setting label="Settle steps" description="Let the cloth settle before recording the first frame, or to form the static drape.">
              <Numeric label="Settle steps" value={settings.simSettleSteps ?? 12} min={0} max={500} step={1}
                onValue={(v) => patch({ simSettleSteps: clamp(Math.round(v), 0, 500) })} />
            </Setting>
          </SettingsTable>
          <SettingsTable name="Drape to pose" showHeading>
            <Setting label="Drape to pose" description="Move a bound garment from its bind pose into the current pose and save the final drape as a sculpt layer. Choose a target garment and a body collider.">
              <button type="button" disabled={drapeBusy || !hasTarget || !hasCollider} onClick={onDrapeToPose}>
                {drapeBusy ? "Draping…" : "Drape to pose"}
              </button>
            </Setting>
            <Setting label="Transition frames" description="How gradually the body moves from the bind pose to the current pose during Drape to Pose.">
              <input type="number" aria-label="Transition frames" min={1} max={300} step={5}
                value={settings.drapeTransitionFrames ?? 30}
                onChange={(e) => {
                  const v = Math.round(Number(e.target.value));
                  if (Number.isFinite(v)) patch({ drapeTransitionFrames: clamp(v, 1, 300) });
                }} />
            </Setting>
          </SettingsTable>
        </div>
      </details>

      <details className="inspector-section" open>
        <summary>Physics, soft body, and collision</summary>
        <div className="inspector-section-body">
          <SettingsTable name="Cloth & soft-body solver" showHeading>
            <Setting label="Solver" description="Style3D uses garment UV panels when compatible. VBD and Warp XPBD solve using the 3D mesh.">
              <select aria-label="Physics solver" value={settings.clothSolver ?? "style3d"}
                onChange={(e) => patch({ clothSolver: e.target.value as CacheEditClothSolver })}>
                <option value="style3d">Newton Style3D</option>
                <option value="newton">Newton VBD</option>
                <option value="xpbd">Warp XPBD (legacy)</option>
              </select>
            </Setting>
            <Setting label="Proxy resolution" description="Vertex target for dense garments. Higher targets retain more detail and take longer to solve.">
              <select aria-label="Proxy resolution" value={settings.clothProxyTarget ?? 4000}
                onChange={(e) => patch({
                  clothProxyTarget: Number(e.target.value) as CacheEditClothProxyTarget,
                  simCacheVersion: (settings.simCacheVersion ?? 0) + 1,
                })}>
                <option value={4000}>Standard · 4,000</option>
                <option value={8000}>High · 8,000</option>
                <option value={16000}>Very high · 16,000</option>
              </select>
            </Setting>
            <Setting label="Simulation scale" description="Adjust the scale used to convert physical distances and forces into scene units.">
              <Numeric label="Simulation scale" value={settings.clothSimScale ?? 1} min={0.001} max={1000} step={0.1}
                onValue={(v) => { if (v > 0) patch({ clothSimScale: clamp(v, 0.001, 1000) }); }} />
            </Setting>
            <Setting label="Cloth patch radius" description="Size of the cloth brush’s simulated patch as a multiple of the brush radius.">
              <Numeric label="Cloth patch radius" value={settings.clothDragPinFalloff} min={1.1} max={5} step={0.1}
                onValue={(v) => patch({ clothDragPinFalloff: clamp(v, 1.1, 5) })} />
            </Setting>
            <Setting label="Anatomy sag gravity" description="Downward gravity pull on soft-body fat and muscle tissue (0 = no sag, 0.65 = natural, up to 2.0 = heavy sag).">
              <Numeric label="Anatomy sag gravity" value={settings.anatomyGravity ?? 0.65} min={0} max={10} step={0.05}
                onValue={(v) => patch({ anatomyGravity: clamp(v, 0, 10) })} />
            </Setting>
            <Setting label="Anatomy intensity" description="Multiplier for anatomy brush volume growth/shrinkage (0.1–100; higher values allow massive fat pads and muscle volume).">
              <Numeric label="Anatomy intensity" value={settings.anatomyIntensity ?? 1.0} min={0.1} max={100} step={0.5}
                onValue={(v) => patch({ anatomyIntensity: clamp(v, 0.1, 100) })} />
            </Setting>
            <Setting label="Anatomy collider" description="External scene meshes (e.g. belts, straps, armor) that compress and constrain soft-body fat during Apply All and AnatomyPhys. Auto detects any overlapping non-character mesh.">
              <CanvasReferenceSelect aria-label="Anatomy collider"
                value={
                  (settings.anatomyColliderQuery ?? "__auto__") === "__auto__" ||
                  (settings.anatomyColliderQuery ?? "__auto__") === "__none__" ||
                  meshes.some((mesh) => mesh.path === settings.anatomyColliderQuery)
                    ? (settings.anatomyColliderQuery ?? "__auto__")
                    : "__custom__"
                }
                title={settings.anatomyColliderQuery ?? "__auto__"}
                onValueChange={(path) => { if (path !== "__custom__") patch({ anatomyColliderQuery: path }); }}>
                <option value="__auto__">Auto (overlapping meshes)</option>
                <option value="__none__">None</option>
                {meshes.map((mesh) => (
                  <option key={mesh.path} value={mesh.path}>{mesh.name} ({mesh.vertexCount.toLocaleString()} verts)</option>
                ))}
                {settings.anatomyColliderQuery &&
                  settings.anatomyColliderQuery !== "__auto__" &&
                  settings.anatomyColliderQuery !== "__none__" &&
                  !meshes.some((mesh) => mesh.path === settings.anatomyColliderQuery) && (
                    <option value="__custom__">Custom: {settings.anatomyColliderQuery}</option>
                  )}
              </CanvasReferenceSelect>
            </Setting>
            <Setting label="Écorché asset (USD / OBJ / Blend)" description="Uses the global Applications → Anatomy / Écorché default when unset. Override per node or switch to Built-in procedural here.">
              <div style={{ display: "flex", gap: 6, alignItems: "center", width: "100%" }}>
                <span
                  style={{ flex: 1, fontSize: 11, opacity: 0.85, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                  title={isProceduralOverride ? "Built-in procedural écorché (node override)" : (effectiveEcorche || "Built-in procedural écorché")}
                >
                  {isProceduralOverride
                    ? "Built-in procedural (override)"
                    : effectiveEcorche
                      ? `${effectiveEcorche.split(/[\\/]/).pop()}${usingGlobalEcorche ? " (Global default)" : ""}`
                      : "Built-in procedural"}
                </span>
                <button
                  type="button"
                  onClick={async () => {
                    const picked = await openFileDialog({
                      multiple: false,
                      filters: [{ name: "Écorché (USD / OBJ / Blend)", extensions: ["usd", "usda", "usdc", "obj", "blend"] }],
                    });
                    if (typeof picked === "string" && picked) {
                      patch({ ecorchePath: picked });
                    }
                  }}
                >
                  Browse
                </button>
                {settings.ecorchePath ? (
                  <button type="button" onClick={() => patch({ ecorchePath: undefined })} title={globalEcorche ? "Revert to global Applications default" : "Revert to built-in procedural"}>
                    {globalEcorche ? "Default" : "Clear"}
                  </button>
                ) : globalEcorche ? (
                  <button type="button" onClick={() => patch({ ecorchePath: "__procedural__" })} title="Override this node to use the built-in procedural écorché instead of the global default">
                    Procedural
                  </button>
                ) : null}
              </div>
            </Setting>
            {Boolean(Object.keys(settings.anatomyFits ?? {}).length) && (
              <Setting label="Saved anatomy fit" description="The fitted anatomy is stored in this project and reused when its target geometry and alignment still match.">
                <span>{Object.keys(settings.anatomyFits ?? {}).length} fitted mesh(es)</span>
              </Setting>
            )}
            <Setting label="Écorché offset (X, Y, Z)" description="Fine-tune écorché position (meters) relative to the character while inspecting with vBone/vMusc.">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                {(["X", "Y", "Z"] as const).map((axis, idx) => {
                  const cur = settings.ecorcheOffset ?? [0, 0, 0];
                  return (
                    <Numeric key={axis} label={`Offset ${axis}`} value={cur[idx] ?? 0} min={-0.5} max={0.5} step={0.002}
                      onValue={(v) => {
                        const next: [number, number, number] = [cur[0] ?? 0, cur[1] ?? 0, cur[2] ?? 0];
                        next[idx] = clamp(v, -0.5, 0.5);
                        patch({ ecorcheOffset: next });
                      }} />
                  );
                })}
              </div>
            </Setting>
            <Setting label="Écorché scale (X, Y, Z)" description="Fine-tune écorché scale multipliers along X, Y, Z.">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                {(["X", "Y", "Z"] as const).map((axis, idx) => {
                  const cur = settings.ecorcheScale ?? [1, 1, 1];
                  return (
                    <Numeric key={axis} label={`Scale ${axis}`} value={cur[idx] ?? 1} min={0.2} max={3.0} step={0.01}
                      onValue={(v) => {
                        const next: [number, number, number] = [cur[0] ?? 1, cur[1] ?? 1, cur[2] ?? 1];
                        next[idx] = clamp(v, 0.2, 3.0);
                        patch({ ecorcheScale: next });
                      }} />
                  );
                })}
              </div>
            </Setting>
            <Setting label="Substeps" description="Divide each step into smaller updates for more stable motion and collisions.">
              <Numeric label="Substeps" value={settings.clothSubsteps} min={1} max={16} step={1}
                onValue={(v) => patch({ clothSubsteps: clamp(Math.round(v), 1, 16) })} />
            </Setting>
            <Setting label="Solver iterations" description="How many passes the solver uses to satisfy constraints within a substep.">
              <Numeric label="Solver iterations" value={settings.clothIterations} min={1} max={32} step={1}
                onValue={(v) => patch({ clothIterations: clamp(Math.round(v), 1, 32) })} />
            </Setting>
          </SettingsTable>
          <SettingsTable name="Collision" showHeading>
            <Setting label="Body collider" description="Mesh the cloth collides with. Choose the animated body for a worn garment.">
              <CanvasReferenceSelect aria-label="Body collider"
                value={settings.colliderQuery === "__none__" || meshes.some((mesh) => mesh.path === settings.colliderQuery)
                  ? settings.colliderQuery : "__custom__"}
                title={settings.colliderQuery}
                onValueChange={(path) => { if (path !== "__custom__") patch({ colliderQuery: path }); }}>
                <option value="__none__">None</option>
                {meshes.map((mesh) => (
                  <option key={mesh.path} value={mesh.path}>{mesh.name} ({mesh.vertexCount.toLocaleString()} verts)</option>
                ))}
                {settings.colliderQuery !== "__none__" && !meshes.some((mesh) => mesh.path === settings.colliderQuery) && (
                  <option value="__custom__">Custom: {settings.colliderQuery}</option>
                )}
              </CanvasReferenceSelect>
            </Setting>
            <Setting label="Collision margin (m)" description="Clearance between the cloth and the body collider.">
              <Numeric label="Collision margin" value={settings.clothCollisionMargin} min={0} max={0.2} step={0.001}
                onValue={(v) => patch({ clothCollisionMargin: Math.max(0, v) })} />
            </Setting>
            <Setting label="Self-collision" description="Keep separate folds of the garment from passing through one another.">
              <input type="checkbox" aria-label="Self-collision" checked={settings.simSelfCollision ?? true}
                onChange={(e) => patch({ simSelfCollision: e.target.checked })} />
            </Setting>
            {(settings.simSelfCollision ?? true) && (
              <Setting label="Self-collision thickness (m)" description="Contact distance between surfaces of the same garment.">
                <Numeric label="Self-collision thickness" value={settings.simSelfThickness ?? 0.004}
                  min={0} max={1} step={0.001}
                  onValue={(v) => patch({ simSelfThickness: clamp(v, 0, 1) })} />
              </Setting>
            )}
            <Setting label="Pins follow body" description="Attach masked cloth vertices to the moving collider so waistbands, collars and straps follow the body.">
              <input type="checkbox" aria-label="Pins follow body" checked={settings.simPinToCollider ?? true}
                onChange={(e) => patch({ simPinToCollider: e.target.checked })} />
            </Setting>
          </SettingsTable>
        </div>
      </details>

      <details className="inspector-section">
        <summary>Fabric and forces</summary>
        <div className="inspector-section-body">
          <SettingsTable name="Fabric and forces">
            <Setting label="Fabric preset" description="Sets stretch, bend, damping, friction and air drag together.">
              <select aria-label="Fabric preset" value={settings.simFabricPreset ?? "custom"}
                onChange={(e) => {
                  const preset = e.target.value as CacheEditFabricPreset;
                  if (preset === "custom") {
                    patch({ simFabricPreset: preset });
                  } else {
                    const { label: _label, ...fabric } = FABRIC_PRESETS[preset];
                    patch({ ...fabric, simFabricPreset: preset });
                  }
                }}>
                <option value="custom">Custom</option>
                {Object.entries(FABRIC_PRESETS).map(([key, preset]) => (
                  <option key={key} value={key}>{preset.label}</option>
                ))}
              </select>
            </Setting>
            <Setting label="Stretch stiffness" description="Resistance to stretching along the garment surface.">
              <Numeric label="Stretch stiffness" value={settings.clothStretchStiffness} min={0} max={1} step={0.05}
                onValue={(v) => patch({ clothStretchStiffness: clamp(v, 0, 1) })} />
            </Setting>
            <Setting label="Bend stiffness" description="Resistance to folding. Higher values make folds broader and stiffer.">
              <Numeric label="Bend stiffness" value={settings.clothBendStiffness} min={0} max={1} step={0.05}
                onValue={(v) => patch({ clothBendStiffness: clamp(v, 0, 1) })} />
            </Setting>
            <Setting label="Friction" description="Resistance to sliding on contact.">
              <Numeric label="Friction" value={settings.clothFriction} min={0} max={1} step={0.05}
                onValue={(v) => patch({ clothFriction: clamp(v, 0, 1) })} />
            </Setting>
            <Setting label="Damping" description="Reduces motion and oscillation as the cloth settles.">
              <Numeric label="Damping" value={settings.clothDamping} min={0} max={0.95} step={0.02}
                onValue={(v) => patch({ clothDamping: clamp(v, 0, 0.95) })} />
            </Setting>
            <Setting label="Air drag" description="Slows cloth motion relative to the surrounding air.">
              <Numeric label="Air drag" value={settings.simAirDrag ?? 0.05} min={0} max={5} step={0.02}
                onValue={(v) => patch({ simAirDrag: clamp(v, 0, 5), simFabricPreset: "custom" })} />
            </Setting>
            <Setting label="Cloth gravity (m/s²)" description="Acceleration along the stage’s down axis during cloth simulation.">
              <Numeric label="Cloth gravity" value={settings.clothGravity} step={0.5}
                onValue={(v) => patch({ clothGravity: v })} />
            </Setting>
            <Setting label="Wind" description="World-axis components of the wind that pushes the cloth.">
              <div className="inspector-vector">
                {(["X", "Y", "Z"] as const).map((axis, index) => (
                  <label key={axis}>
                    {axis}
                    <Numeric label={`Wind ${axis}`} value={wind[index]} step={0.5}
                      onValue={(v) => {
                        const next: [number, number, number] = [...wind];
                        next[index] = v;
                        patch({ simWind: next });
                      }} />
                  </label>
                ))}
              </div>
            </Setting>
          </SettingsTable>
        </div>
      </details>

      <details className="inspector-section">
        <summary>Motion smoothing</summary>
        <div className="inspector-section-body">
          <p className="hint">Blend neighboring mesh samples to reduce jitter over time.</p>
          <SettingsTable name="Motion smoothing">
            <Setting label="Window (± samples)" description="How many nearby samples on each side contribute to the average. 0 turns smoothing off.">
              <Numeric label="Smoothing window" value={settings.temporalSmoothFrames} min={0} max={15} step={1}
                onValue={(v) => patch({ temporalSmoothFrames: clamp(Math.round(v), 0, 15) })} />
            </Setting>
            <Setting label="Blend strength" description="0 keeps the original motion. 1 uses the full weighted average.">
              <Numeric label="Smoothing strength" value={settings.temporalSmoothStrength} min={0} max={1} step={0.05}
                onValue={(v) => patch({ temporalSmoothStrength: clamp(v, 0, 1) })} />
            </Setting>
          </SettingsTable>
        </div>
      </details>

      <details className="inspector-section" open={maskCount > 0}>
        <summary>Masks and pins</summary>
        <div className="inspector-section-body">
          <p className="hint">Paint with Mask and Unmask in the viewport. Masks protect vertices from sculpt strokes and pin them during cloth simulation.</p>
          <SettingsTable name="Masks and pins">
            <Setting label="Masked meshes" description={maskCount ? `Saved mask weights on ${maskCount} ${maskCount === 1 ? "mesh" : "meshes"}.` : "No saved mask weights."}>
              <button type="button" disabled={!maskCount} onClick={() => patch({ maskWeights: undefined })}>Clear masks</button>
            </Setting>
          </SettingsTable>
        </div>
      </details>
    </div>
  );
}

function SettingsTable({ name, showHeading, children }: { name: string; showHeading?: boolean; children: ReactNode }) {
  return (
    <div className="inspector-table-scroll inspector-table-panel">
      <table className="inspector-table cache-settings-table" aria-label={name}>
        {showHeading && <caption>{name}</caption>}
        <thead><tr><th scope="col">Setting</th><th scope="col">Value</th></tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

function Setting({ label, description, children }: { label: string; description: string; children: ReactNode }) {
  return (
    <tr>
      <th scope="row"><span>{label}</span><small>{description}</small></th>
      <td><div className="cache-setting-value">{children}</div></td>
    </tr>
  );
}

function Numeric({ label, onValue, ...input }: {
  label: string;
  value: number;
  step: number;
  min?: number;
  max?: number;
  onValue: (value: number) => void;
}) {
  return <NumberInput {...input} aria-label={label} onChange={(event) => {
    const value = Number(event.target.value);
    if (Number.isFinite(value)) onValue(value);
  }} />;
}

function clamp(value: number, minimum: number, maximum: number) {
  return Math.min(maximum, Math.max(minimum, value));
}
