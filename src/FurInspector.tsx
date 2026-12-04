import { CanvasReferenceInput } from "./CanvasReferencePicker";
import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { NumberInput } from "./NumberInput";
import {
  createDefaultFurGroomEntry,
  createDefaultFurTextureAssignment,
  defaultFurSettings,
  type Dependency,
  type FurGroomEntry,
  type FurMaskChannel,
  type FurParameterName,
  type FurSettings,
  type FurTextureAssignment,
} from "./fileRegistry";

export type FurPaintTool = "paint" | "erase" | "smooth" | "fill";

export type FurPaintState = {
  nodeId: string;
  assignmentId: string;
  parameter: FurParameterName;
  tool: FurPaintTool;
  radius: number;
  strength: number;
  falloff: number;
  value: number;
  hideFurWhilePainting: boolean;
  mirrorX: boolean;
  showMaskOnMesh: boolean;
};

type StageCurveSummary = {
  path: string;
  name: string;
  curveCount: number;
  vertexCount: number;
};

type StageMeshSummary = {
  path: string;
  name: string;
  vertexCount: number;
};

type Props = {
  nodeId: string;
  value?: FurSettings;
  graph?: string;
  dependencies: Dependency[];
  activePaint: FurPaintState | null;
  onSetActivePaint: (next: FurPaintState | null) => void;
  onRegisterTexturePath: (filePath: string) => string;
  onChange: (next: FurSettings) => void;
  onRefreshViewport?: () => void;
};

const PARAM_OPTIONS: { value: FurParameterName; label: string }[] = [
  { value: "density", label: "Density" },
  { value: "length", label: "Length" },
  { value: "width", label: "Width" },
  { value: "clump", label: "Clump" },
  { value: "frizz", label: "Frizz" },
  { value: "bend", label: "Bend / Lay" },
];

const CHANNEL_OPTIONS: { value: FurMaskChannel; label: string }[] = [
  { value: "luma", label: "Luma" },
  { value: "r", label: "R" },
  { value: "g", label: "G" },
  { value: "b", label: "B" },
  { value: "a", label: "A" },
];

function basename(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

export function FurInspector({
  nodeId,
  value,
  graph,
  dependencies,
  activePaint,
  onSetActivePaint,
  onRegisterTexturePath,
  onChange,
  onRefreshViewport,
}: Props) {
  const settings: FurSettings = {
    ...defaultFurSettings,
    ...(value ?? {}),
    grooms: value?.grooms ?? [],
    textureAssignments: value?.textureAssignments ?? [],
  };

  const [meshes, setMeshes] = useState<StageMeshSummary[] | null>(null);
  const [curves, setCurves] = useState<StageCurveSummary[] | null>(null);
  const [selectedGroomId, setSelectedGroomId] = useState<string | null>(
    settings.grooms[0]?.id ?? null,
  );
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [maskPreviewUrl, setMaskPreviewUrl] = useState<string>("");

  const isPaintingThisNode = activePaint?.nodeId === nodeId;

  useEffect(() => {
    const onPreview = (ev: Event) => {
      const detail = (ev as CustomEvent<{ nodeId: string; assignmentId: string; url: string; inlineMaskPng?: string }>).detail;
      if (!detail || detail.nodeId !== nodeId) return;
      if (detail.assignmentId === activePaint?.assignmentId && detail.url) {
        setMaskPreviewUrl(detail.url);
      }
      if (detail.inlineMaskPng) {
        const target = settings.textureAssignments.find((t) => t.id === detail.assignmentId);
        if (target && !target.textureDependencyId) {
          updateAssignment(detail.assignmentId, { inlineMaskPng: detail.inlineMaskPng });
        } else if (target?.textureDependencyId) {
          setStatusMsg("Painted external mask — click Save Mask PNG… to write changes to file");
        }
      }
    };
    window.addEventListener("sublayer:fur-mask-preview", onPreview);
    return () => window.removeEventListener("sublayer:fur-mask-preview", onPreview);
  }, [nodeId, activePaint?.assignmentId, settings]);

  useEffect(() => {
    if (!isPaintingThisNode || !activePaint) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "[" || e.key === "]" || e.key === "{" || e.key === "}") {
        e.preventDefault();
        if (e.shiftKey || e.key === "{" || e.key === "}") {
          const delta = (e.key === "[" || e.key === "{") ? -0.05 : 0.05;
          const next = Number(Math.max(0.05, Math.min(1, activePaint.strength + delta)).toFixed(2));
          onSetActivePaint({ ...activePaint, strength: next });
        } else {
          const factor = e.key === "[" ? 0.85 : 1.18;
          const next = Number(Math.max(0.002, Math.min(1, activePaint.radius * factor)).toFixed(3));
          onSetActivePaint({ ...activePaint, radius: next });
        }
        return;
      }
      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const k = e.key.toLowerCase();
        if (k === "1") {
          onSetActivePaint({ ...activePaint, tool: "paint" });
        } else if (k === "2") {
          onSetActivePaint({ ...activePaint, tool: "erase" });
        } else if (k === "3") {
          onSetActivePaint({ ...activePaint, tool: "smooth" });
        } else if (k === "m" || k === "x") {
          onSetActivePaint({ ...activePaint, mirrorX: !activePaint.mirrorX });
        } else if (e.key === "Escape") {
          stopPaint();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        e.stopPropagation();
        void runMaskAction(activePaint.assignmentId, "undo");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isPaintingThisNode, activePaint, onSetActivePaint, settings]);

  useEffect(() => {
    if (!isPaintingThisNode || !activePaint?.assignmentId) {
      setMaskPreviewUrl("");
      return;
    }
    const curAid = activePaint.assignmentId;
    const curShow = Boolean(activePaint.showMaskOnMesh);
    let cancelled = false;
    void invoke<{ previewDataUrl?: string }>("usd_request", {
      request: {
        operation: "fur_mask_action",
        nodeId,
        assignmentId: curAid,
        action: "preview",
        showMaskOnMesh: curShow,
        fur: settings,
      },
    })
      .then((res) => {
        if (!cancelled && res?.previewDataUrl) {
          setMaskPreviewUrl(res.previewDataUrl);
        }
        if (!cancelled) onRefreshViewport?.();
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      if (curShow) {
        void invoke("usd_request", {
          request: {
            operation: "fur_mask_action",
            nodeId,
            assignmentId: curAid,
            action: "preview",
            showMaskOnMesh: false,
            fur: settings,
          },
        })
          .then(() => onRefreshViewport?.())
          .catch(() => {});
      }
    };
  }, [isPaintingThisNode, activePaint?.assignmentId, activePaint?.showMaskOnMesh, nodeId]);

  async function scanStage() {
    if (!graph) {
      setMeshes([]);
      setCurves([]);
      return;
    }
    setBusy(true);
    try {
      const parsedGraph = JSON.parse(graph);
      const resp = await invoke<{
        curves?: StageCurveSummary[];
        meshes?: StageMeshSummary[];
      }>("usd_request", {
        request: { operation: "inspect_stage_curves", graph: parsedGraph },
      });
      setCurves(resp?.curves ?? []);
      setMeshes(resp?.meshes ?? []);
    } catch {
      setCurves([]);
      setMeshes([]);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    void scanStage();
  }, [graph]);

  function update(patch: Partial<FurSettings>) {
    onChange({ ...settings, ...patch });
  }

  function updateGroom(id: string, patch: Partial<FurGroomEntry>) {
    update({
      grooms: settings.grooms.map((g) => (g.id === id ? { ...g, ...patch } : g)),
    });
  }

  function addGroom(mode: "generate" | "existing") {
    const entry = createDefaultFurGroomEntry(settings.grooms.length + 1);
    entry.mode = mode;
    if (meshes && meshes.length > 0) {
      entry.surfaceMeshPath = meshes[0].path;
    }
    if (mode === "existing" && curves && curves.length > 0) {
      entry.groomQuery = curves[0].path;
    }
    update({ grooms: [...settings.grooms, entry] });
    setSelectedGroomId(entry.id);
  }

  function removeGroom(id: string) {
    const nextGrooms = settings.grooms.filter((g) => g.id !== id);
    update({ grooms: nextGrooms });
    if (selectedGroomId === id) {
      setSelectedGroomId(nextGrooms[0]?.id ?? null);
    }
  }

  function addTextureAssignment() {
    const used = new Set(settings.textureAssignments.map((t) => t.parameter));
    const nextParam =
      PARAM_OPTIONS.find((p) => !used.has(p.value))?.value ?? "density";
    const row = createDefaultFurTextureAssignment(nextParam);
    update({ textureAssignments: [...settings.textureAssignments, row] });
  }

  function updateAssignment(id: string, patch: Partial<FurTextureAssignment>) {
    update({
      textureAssignments: settings.textureAssignments.map((a) =>
        a.id === id ? { ...a, ...patch } : a,
      ),
    });
  }

  function removeAssignment(id: string) {
    if (activePaint?.assignmentId === id) {
      onSetActivePaint(null);
    }
    update({
      textureAssignments: settings.textureAssignments.filter((a) => a.id !== id),
    });
  }

  async function browseTexture(assignmentId: string) {
    const picked = await open({
      multiple: false,
      title: "Select fur mask texture",
      filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "tga", "exr", "tif", "tiff"] }],
    });
    if (typeof picked !== "string" || !picked) return;
    const depId = onRegisterTexturePath(picked);
    updateAssignment(assignmentId, { textureDependencyId: depId, inlineMaskPng: undefined });
  }

  async function saveMaskPng(a: FurTextureAssignment) {
    const existingDep = dependencies.find((d) => d.id === a.textureDependencyId);
    const defaultPath = existingDep?.path || `fur_${a.parameter}_mask.png`;
    const dest = await save({
      title: `Save ${a.parameter} fur mask texture`,
      defaultPath,
      filters: [{ name: "PNG Image", extensions: ["png"] }],
    });
    if (!dest) return;
    setStatusMsg(`Saving ${a.parameter} mask…`);
    try {
      await invoke("usd_request", {
        request: {
          operation: "fur_mask_save",
          nodeId,
          assignmentId: a.id,
          destPath: dest,
          resolution: a.resolution || 1024,
        },
      });
      const depId = onRegisterTexturePath(dest);
      updateAssignment(a.id, { textureDependencyId: depId, inlineMaskPng: undefined });
      setStatusMsg(`Saved mask to ${basename(dest)}`);
      onRefreshViewport?.();
    } catch (err) {
      setStatusMsg(`Save failed: ${String(err)}`);
    }
  }

  async function runMaskAction(assignmentId: string, action: "clear" | "invert" | "fill" | "undo", fillVal = 1.0) {
    try {
      const res = await invoke<{ previewDataUrl?: string; inlineMaskPng?: string }>("usd_request", {
        request: {
          operation: "fur_mask_action",
          nodeId,
          assignmentId,
          action,
          value: fillVal,
          showMaskOnMesh: Boolean(activePaint?.showMaskOnMesh),
          fur: settings,
        },
      });
      if (res?.previewDataUrl) {
        setMaskPreviewUrl(res.previewDataUrl);
      }
      if (res?.inlineMaskPng) {
        const target = settings.textureAssignments.find((t) => t.id === assignmentId);
        if (target && !target.textureDependencyId) {
          updateAssignment(assignmentId, { inlineMaskPng: res.inlineMaskPng });
        }
      }
      setStatusMsg(`Mask ${action} applied`);
      onRefreshViewport?.();
    } catch (err) {
      setStatusMsg(`Mask ${action} failed: ${String(err)}`);
    }
  }

  function stopPaint() {
    if (isPaintingThisNode && activePaint?.assignmentId) {
      void invoke("usd_request", {
        request: {
          operation: "fur_mask_action",
          nodeId,
          assignmentId: activePaint.assignmentId,
          action: "preview",
          showMaskOnMesh: false,
          fur: settings,
        },
      })
        .then(() => onRefreshViewport?.())
        .catch(() => {});
    }
    onSetActivePaint(null);
  }

  function togglePaint(a: FurTextureAssignment) {
    if (isPaintingThisNode && activePaint?.assignmentId === a.id) {
      stopPaint();
      return;
    }
    onSetActivePaint({
      nodeId,
      assignmentId: a.id,
      parameter: a.parameter,
      tool: "paint",
      radius: 0.05,
      strength: 0.7,
      falloff: 0.5,
      value: 1.0,
      hideFurWhilePainting: settings.hideFurWhilePainting,
      mirrorX: true,
      showMaskOnMesh: true,
    });
  }

  const depMap = new Map(dependencies.map((d) => [d.id, d]));
  const selectedGroom =
    settings.grooms.find((g) => g.id === selectedGroomId) ?? settings.grooms[0] ?? null;

  return (
    <div className="inspector-stack">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
        <span className="field-label" style={{ margin: 0, fontWeight: 600 }}>
          Groom & Surface Binding ({settings.grooms.length})
        </span>
        <div style={{ display: "flex", gap: "4px" }}>
          <button type="button" className="btn-compact" onClick={() => void scanStage()} disabled={busy}>
            {busy ? "Scanning…" : "Rescan"}
          </button>
          <button type="button" className="btn-compact" onClick={() => addGroom("generate")}>
            + New Fur
          </button>
          <button type="button" className="btn-compact" onClick={() => addGroom("existing")}>
            + Existing
          </button>
        </div>
      </div>

      {/* Groom & Surface Binding Table */}
      <div style={{ maxHeight: "180px", overflowY: "auto", border: "1px solid var(--border)", borderRadius: "6px" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px" }}>
          <thead>
            <tr style={{ background: "rgba(255,255,255,0.04)", textAlign: "left" }}>
              <th style={{ padding: "4px 6px", width: "26px" }}>On</th>
              <th style={{ padding: "4px 6px", width: "74px" }}>Mode</th>
              <th style={{ padding: "4px 6px" }}>Groom / Output</th>
              <th style={{ padding: "4px 6px" }}>Surface Mesh</th>
              <th style={{ padding: "4px 6px", width: "26px" }} />
            </tr>
          </thead>
          <tbody>
            {settings.grooms.length === 0 ? (
              <tr>
                <td colSpan={5} style={{ padding: "8px", opacity: 0.65, textAlign: "center" }}>
                  No fur grooms yet. Click "+ New Fur" to scatter procedural fur or "+ Existing" to bind an incoming groom.
                </td>
              </tr>
            ) : (
              settings.grooms.map((g) => {
                const isSel = selectedGroom?.id === g.id;
                return (
                  <tr
                    key={g.id}
                    onClick={() => setSelectedGroomId(g.id)}
                    style={{
                      cursor: "pointer",
                      background: isSel ? "rgba(56, 189, 248, 0.16)" : "transparent",
                      borderTop: "1px solid rgba(255,255,255,0.06)",
                    }}
                  >
                    <td style={{ padding: "4px 6px" }}>
                      <input
                        type="checkbox"
                        checked={g.enabled}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => {
                          setSelectedGroomId(g.id);
                          updateGroom(g.id, { enabled: e.target.checked });
                        }}
                      />
                    </td>
                    <td style={{ padding: "4px 6px" }}>
                      <select
                        value={g.mode === "existing" ? "existing" : "generate"}
                        style={{ width: "100%", fontSize: "11px" }}
                        onFocus={() => setSelectedGroomId(g.id)}
                        onChange={(e) => {
                          setSelectedGroomId(g.id);
                          updateGroom(g.id, { mode: e.target.value as "generate" | "existing" });
                        }}
                      >
                        <option value="generate">Curves</option>
                        <option value="existing">Existing</option>
                      </select>
                    </td>
                    <td style={{ padding: "4px 6px" }}>
                      {g.mode !== "existing" ? (
                        <input
                          type="text"
                          value={g.outputPrimPath}
                          placeholder="/Scene/Fur_1"
                          style={{ width: "100%", fontSize: "11px" }}
                          onFocus={() => setSelectedGroomId(g.id)}
                          onChange={(e) => updateGroom(g.id, { outputPrimPath: e.target.value })}
                        />
                      ) : (
                        <CanvasReferenceInput multiplePrims
                          type="text"
                          value={g.groomQuery}
                          placeholder="*Fur* or exact path"
                          style={{ width: "100%", fontSize: "11px" }}
                          onFocus={() => setSelectedGroomId(g.id)}
                          onValueChange={path => updateGroom(g.id, { groomQuery: path })}
                        />
                      )}
                    </td>
                    <td style={{ padding: "4px 6px" }}>
                      <select
                        value={
                          !g.surfaceMeshPath
                            ? ""
                            : meshes?.some((m) => m.path === g.surfaceMeshPath)
                              ? g.surfaceMeshPath
                              : "__custom__"
                        }
                        style={{ width: "100%", fontSize: "11px" }}
                        onFocus={() => setSelectedGroomId(g.id)}
                        onChange={(e) => {
                          setSelectedGroomId(g.id);
                          if (e.target.value !== "__custom__") {
                            updateGroom(g.id, { surfaceMeshPath: e.target.value });
                          }
                        }}
                      >
                        <option value="">Select surface…</option>
                        {(meshes ?? []).map((m) => (
                          <option key={m.path} value={m.path}>
                            {m.name}
                          </option>
                        ))}
                        {g.surfaceMeshPath &&
                          !(meshes ?? []).some((m) => m.path === g.surfaceMeshPath) && (
                            <option value="__custom__">{basename(g.surfaceMeshPath)}</option>
                          )}
                      </select>
                    </td>
                    <td style={{ padding: "4px 6px" }} onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="btn-compact"
                        title="Remove fur groom row"
                        onClick={() => removeGroom(g.id)}
                      >
                        ×
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Selected Groom Settings */}
      {selectedGroom && (
        <details className="inspector-section" open>
          <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: "11px" }}>
            Selected Row: {selectedGroom.name || selectedGroom.outputPrimPath} ({selectedGroom.mode})
          </summary>
          <div className="inspector-section-body">
            <label>
              <span className="field-label">Surface mesh path (or drop prim)</span>
              <CanvasReferenceInput
                type="text"
                value={selectedGroom.surfaceMeshPath}
                placeholder="/Scene/Coat"
                onValueChange={path => updateGroom(selectedGroom.id, { surfaceMeshPath: path })}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes("application/orchflow-prim-path")) {
                    e.preventDefault();
                  }
                }}
                onDrop={(e) => {
                  const primPath = e.dataTransfer.getData("application/orchflow-prim-path");
                  if (primPath) {
                    e.preventDefault();
                    updateGroom(selectedGroom.id, { surfaceMeshPath: primPath });
                  }
                }}
              />
            </label>

            {selectedGroom.mode === "existing" ? (
              <label>
                <span className="field-label">Existing groom query (exact path or wildcard)</span>
                <CanvasReferenceInput multiplePrims
                  type="text"
                  value={selectedGroom.groomQuery}
                  placeholder="*, *CollarFur*, !*Eyelash*"
                  onValueChange={path => updateGroom(selectedGroom.id, { groomQuery: path })}
                />
                {curves && curves.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "4px", marginTop: "4px" }}>
                    {curves.slice(0, 8).map((c) => (
                      <button
                        key={c.path}
                        type="button"
                        className="btn-compact"
                        onClick={() => updateGroom(selectedGroom.id, { groomQuery: c.path })}
                      >
                        {c.name} ({c.curveCount})
                      </button>
                    ))}
                  </div>
                )}
              </label>
            ) : (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                <label style={{ gridColumn: "1 / -1" }}>
                  <span className="field-label">Guide curves (optional — smoothly interpolates shape, flow, length, width & material)</span>
                  <CanvasReferenceInput multiplePrims
                    type="text"
                    placeholder="Optional: *GuideFur* or curve prim path"
                    value={selectedGroom.guideQuery ?? ""}
                    onValueChange={path => updateGroom(selectedGroom.id, { guideQuery: path })}
                  />
                  {curves && curves.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "4px", marginTop: "4px" }}>
                      {curves
                        .filter((c) => c.path !== selectedGroom.outputPrimPath)
                        .slice(0, 8)
                        .map((c) => (
                          <button
                            key={c.path}
                            type="button"
                            className="btn-compact"
                            onClick={() => updateGroom(selectedGroom.id, { guideQuery: c.path })}
                          >
                            {c.name} ({c.curveCount})
                          </button>
                        ))}
                    </div>
                  )}
                </label>
                {selectedGroom.guideQuery && (
                  <label style={{ gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: "8px", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={Boolean(selectedGroom.hideGuides)}
                      onChange={(e) => updateGroom(selectedGroom.id, { hideGuides: e.target.checked })}
                    />
                    <span className="field-label" style={{ margin: 0 }}>
                      Hide guide curves in render
                    </span>
                  </label>
                )}
                <label>
                  <span className="field-label">Density (strands)</span>
                  <NumberInput
                    min={10}
                    max={2000000}
                    step={5000}
                    value={selectedGroom.density}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v >= 1) updateGroom(selectedGroom.id, { density: Math.round(v) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Length (m)</span>
                  <NumberInput
                    min={0.001}
                    max={2}
                    step={0.005}
                    value={selectedGroom.length}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v > 0) updateGroom(selectedGroom.id, { length: v });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Length jitter</span>
                  <NumberInput
                    min={0}
                    max={0.95}
                    step={0.05}
                    value={selectedGroom.lengthJitter}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { lengthJitter: Math.max(0, Math.min(0.95, v)) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Segments</span>
                  <NumberInput
                    min={2}
                    max={24}
                    step={1}
                    value={selectedGroom.segments}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { segments: Math.max(2, Math.min(24, Math.round(v))) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Width (m)</span>
                  <NumberInput
                    min={0.00005}
                    max={0.05}
                    step={0.0001}
                    value={selectedGroom.width}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v > 0) updateGroom(selectedGroom.id, { width: v });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Tip taper</span>
                  <NumberInput
                    min={0}
                    max={1}
                    step={0.05}
                    value={selectedGroom.taper}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { taper: Math.max(0, Math.min(1, v)) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Clump strength</span>
                  <NumberInput
                    min={0}
                    max={1}
                    step={0.05}
                    value={selectedGroom.clumpStrength}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { clumpStrength: Math.max(0, Math.min(1, v)) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Clump count</span>
                  <NumberInput
                    min={1}
                    max={50000}
                    step={64}
                    value={selectedGroom.clumpCount}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { clumpCount: Math.max(1, Math.round(v)) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Frizz</span>
                  <NumberInput
                    min={0}
                    max={2}
                    step={0.05}
                    value={selectedGroom.frizz}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { frizz: Math.max(0, v) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Bend / lay</span>
                  <NumberInput
                    min={0}
                    max={2}
                    step={0.05}
                    value={selectedGroom.bend}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { bend: Math.max(0, v) });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Seed</span>
                  <NumberInput
                    min={0}
                    max={99999}
                    step={1}
                    value={selectedGroom.seed}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateGroom(selectedGroom.id, { seed: Math.max(0, Math.round(v)) });
                    }}
                  />
                </label>
              </div>
            )}
          </div>
        </details>
      )}

      {/* Parameter Texture & Mask Assignment Table */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px", marginTop: "4px" }}>
        <span className="field-label" style={{ margin: 0, fontWeight: 600 }}>
          Parameter Masks & Textures ({settings.textureAssignments.length})
        </span>
        <button type="button" className="btn-compact" onClick={addTextureAssignment}>
          + Add Mask
        </button>
      </div>

      <div style={{ maxHeight: "200px", overflowY: "auto", border: "1px solid var(--border)", borderRadius: "6px" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px" }}>
          <thead>
            <tr style={{ background: "rgba(255,255,255,0.04)", textAlign: "left" }}>
              <th style={{ padding: "4px 4px", width: "22px" }}>On</th>
              <th style={{ padding: "4px 4px", width: "76px" }}>Param</th>
              <th style={{ padding: "4px 4px" }}>Texture</th>
              <th style={{ padding: "4px 4px", width: "48px" }}>Ch</th>
              <th style={{ padding: "4px 4px", width: "24px" }} title="Invert">Inv</th>
              <th style={{ padding: "4px 4px", width: "102px" }}>Mask</th>
            </tr>
          </thead>
          <tbody>
            {settings.textureAssignments.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ padding: "8px", opacity: 0.65, textAlign: "center" }}>
                  No parameter masks assigned. Click "+ Add Mask" to drive density, length, width, clump, frizz, or bend with a texture or viewport paint.
                </td>
              </tr>
            ) : (
              settings.textureAssignments.map((a) => {
                const dep = depMap.get(a.textureDependencyId);
                const paintingRow = isPaintingThisNode && activePaint?.assignmentId === a.id;
                return (
                  <tr
                    key={a.id}
                    style={{
                      background: paintingRow ? "rgba(16, 185, 129, 0.16)" : "transparent",
                      borderTop: "1px solid rgba(255,255,255,0.06)",
                    }}
                  >
                    <td style={{ padding: "4px 4px" }}>
                      <input
                        type="checkbox"
                        checked={a.enabled}
                        onChange={(e) => updateAssignment(a.id, { enabled: e.target.checked })}
                      />
                    </td>
                    <td style={{ padding: "4px 4px" }}>
                      <select
                        value={a.parameter}
                        style={{ width: "100%", fontSize: "11px" }}
                        onChange={(e) =>
                          updateAssignment(a.id, { parameter: e.target.value as FurParameterName })
                        }
                      >
                        {PARAM_OPTIONS.map((p) => (
                          <option key={p.value} value={p.value}>
                            {p.label}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td style={{ padding: "4px 4px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "3px" }}>
                        <span
                          title={dep?.path || "Unlinked (paint in memory, then Save…)"}
                          style={{
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                            maxWidth: "82px",
                            opacity: dep ? 0.95 : 0.55,
                          }}
                        >
                          {dep ? basename(dep.path) : "None"}
                        </span>
                        <button
                          type="button"
                          className="btn-compact"
                          title="Browse external texture"
                          onClick={() => void browseTexture(a.id)}
                        >
                          …
                        </button>
                      </div>
                    </td>
                    <td style={{ padding: "4px 4px" }}>
                      <select
                        value={a.channel}
                        style={{ width: "100%", fontSize: "11px" }}
                        onChange={(e) =>
                          updateAssignment(a.id, { channel: e.target.value as FurMaskChannel })
                        }
                      >
                        {CHANNEL_OPTIONS.map((ch) => (
                          <option key={ch.value} value={ch.value}>
                            {ch.label}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td style={{ padding: "4px 4px", textAlign: "center" }}>
                      <input
                        type="checkbox"
                        checked={a.invert}
                        onChange={(e) => updateAssignment(a.id, { invert: e.target.checked })}
                      />
                    </td>
                    <td style={{ padding: "4px 4px" }}>
                      <div style={{ display: "flex", gap: "3px" }}>
                        <button
                          type="button"
                          className="btn-compact"
                          style={
                            paintingRow
                              ? { background: "#10b981", color: "#052e16", fontWeight: 700 }
                              : undefined
                          }
                          onClick={() => togglePaint(a)}
                        >
                          {paintingRow ? "Active" : "Paint"}
                        </button>
                        <button
                          type="button"
                          className="btn-compact"
                          title="Save painted mask as external PNG"
                          onClick={() => void saveMaskPng(a)}
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          className="btn-compact"
                          title="Remove assignment"
                          onClick={() => removeAssignment(a.id)}
                        >
                          ×
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Active Mask Painting Controls */}
      {isPaintingThisNode && activePaint && (
        <div
          style={{
            border: "1px solid #10b981",
            borderRadius: "6px",
            padding: "8px",
            background: "rgba(16, 185, 129, 0.08)",
            display: "flex",
            flexDirection: "column",
            gap: "8px",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <strong style={{ fontSize: "12px" }}>
              Painting Mask: {activePaint.parameter}
            </strong>
            <button type="button" className="btn-compact" onClick={() => stopPaint()}>
              Done
            </button>
          </div>

          <div style={{ display: "flex", gap: "4px", flexWrap: "wrap" }}>
            {(["paint", "erase", "smooth", "fill"] as FurPaintTool[]).map((t) => (
              <button
                key={t}
                type="button"
                className="btn-compact"
                style={
                  activePaint.tool === t
                    ? { background: "#10b981", color: "#052e16", fontWeight: 700 }
                    : undefined
                }
                onClick={() => {
                  if (t === "fill") {
                    void runMaskAction(activePaint.assignmentId, "fill", activePaint.value);
                  } else {
                    onSetActivePaint({ ...activePaint, tool: t });
                  }
                }}
              >
                {t[0].toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
            <label>
              <span className="field-label">Radius (m)</span>
              <NumberInput
                min={0.002}
                max={1}
                step={0.01}
                value={activePaint.radius}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v > 0) onSetActivePaint({ ...activePaint, radius: v });
                }}
              />
            </label>
            <label>
              <span className="field-label">Strength</span>
              <NumberInput
                min={0.05}
                max={1}
                step={0.05}
                value={activePaint.strength}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) onSetActivePaint({ ...activePaint, strength: Math.max(0.05, Math.min(1, v)) });
                }}
              />
            </label>
            <label>
              <span className="field-label">Falloff</span>
              <NumberInput
                min={0}
                max={1}
                step={0.05}
                value={activePaint.falloff}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) onSetActivePaint({ ...activePaint, falloff: Math.max(0, Math.min(1, v)) });
                }}
              />
            </label>
            <label>
              <span className="field-label">Target value</span>
              <NumberInput
                min={0}
                max={1}
                step={0.05}
                value={activePaint.value}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) onSetActivePaint({ ...activePaint, value: Math.max(0, Math.min(1, v)) });
                }}
              />
            </label>
          </div>

          <div style={{ display: "flex", gap: "14px", flexWrap: "wrap", alignItems: "center" }}>
            <label style={{ display: "flex", alignItems: "center", gap: "6px", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={activePaint.mirrorX}
                onChange={(e) => onSetActivePaint({ ...activePaint, mirrorX: e.target.checked })}
              />
              <span className="field-label" style={{ margin: 0 }}>
                Mirror X
              </span>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: "6px", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={activePaint.showMaskOnMesh}
                onChange={(e) => onSetActivePaint({ ...activePaint, showMaskOnMesh: e.target.checked })}
              />
              <span className="field-label" style={{ margin: 0 }}>
                Show mask on mesh
              </span>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: "6px", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={settings.hideFurWhilePainting}
                onChange={(e) => {
                  const checked = e.target.checked;
                  update({ hideFurWhilePainting: checked });
                  onSetActivePaint({ ...activePaint, hideFurWhilePainting: checked });
                }}
              />
              <span className="field-label" style={{ margin: 0 }}>
                Hide fur while painting
              </span>
            </label>
          </div>

          {maskPreviewUrl && (
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <img
                src={maskPreviewUrl}
                alt="UV mask preview"
                style={{
                  width: 96,
                  height: 96,
                  borderRadius: 4,
                  border: "1px solid rgba(148,163,184,0.35)",
                  background: "#0b0f17",
                  imageRendering: "pixelated",
                  flexShrink: 0,
                }}
              />
              <div style={{ fontSize: "11px", color: "var(--muted)", lineHeight: 1.4 }}>
                <strong style={{ color: "var(--text)" }}>Live UV Mask</strong>
                <div>White = 1.0 · Black = 0.0</div>
                <div>Drag on mesh · [ ] radius · Shift+[ ] strength · 1/2/3 tool · M mirror</div>
              </div>
            </div>
          )}

          <div style={{ display: "flex", gap: "4px", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn-compact"
              onClick={() => void runMaskAction(activePaint.assignmentId, "clear")}
            >
              Clear Mask
            </button>
            <button
              type="button"
              className="btn-compact"
              onClick={() => void runMaskAction(activePaint.assignmentId, "invert")}
            >
              Invert
            </button>
            <button
              type="button"
              className="btn-compact"
              onClick={() => void runMaskAction(activePaint.assignmentId, "undo")}
            >
              Undo
            </button>
            {(() => {
              const row = settings.textureAssignments.find((x) => x.id === activePaint.assignmentId);
              return row ? (
                <button
                  type="button"
                  className="btn-compact"
                  onClick={() => void saveMaskPng(row)}
                >
                  Save Mask PNG…
                </button>
              ) : null;
            })()}
          </div>
        </div>
      )}

      {statusMsg && (
        <p className="muted" style={{ margin: 0, fontSize: "11px" }}>
          {statusMsg}
        </p>
      )}
    </div>
  );
}
