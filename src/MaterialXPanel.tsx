import { ColorPicker } from "./ColorPicker";
import { CanvasPickButton, PrimBrowseButton, ReferenceChoice, appendPrimReference } from "./CanvasReferencePicker";
import { OperationProgress } from "./OperationProgress";
import { NumberInput } from "./NumberInput";
import { ProceduralEditor } from "./ProceduralEditor";
import { useEffect, useRef, useState } from "react";
import { useFloatingWindow } from "./useFloatingWindow";
import { invoke, isTauri } from "@tauri-apps/api/core";
import {
  defaultMaterialX,
  graphPreview,
  registerFiles,
  type MaterialXRule,
  type MaterialXSettings,
  type ProceduralConfig,
  type ProceduralGraph,
  type SourceVariables,
  type ProceduralGraphNode,
  type StoredProject,
} from "./fileRegistry";

type Matches = {
  id: string;
  matched: number;
  effective: number;
  instanceProxyMatches: number;
  paths: string[];
  proxyPaths?: string[];
};

const textureSlots = [
  { key: "baseColorTextureDependencyId", label: "Base Color Map", hint: "Diffuse / albedo color (sRGB)" },
  { key: "roughnessTextureDependencyId", label: "Roughness Map", hint: "Specular roughness (linear float)" },
  { key: "metallicTextureDependencyId", label: "Metallic Map", hint: "Metalness mask (linear float)" },
  { key: "normalTextureDependencyId", label: "Normal Map", hint: "Tangent-space normal map via ND_normalmap_float + st" },
  { key: "emissionTextureDependencyId", label: "Emission Map", hint: "Emissive radiance pattern (sRGB / linear)" },
  { key: "opacityTextureDependencyId", label: "Opacity Map", hint: "Cutout or transmission opacity mask" },
  { key: "transmissionTextureDependencyId", label: "Transmission Map", hint: "Dielectric transmission mask" },
] as const;

type TextureKey = typeof textureSlots[number]["key"];

const _defaultProceduralColor: ProceduralConfig = {
  type: "noise2d",
  space: "uv",
  scale: [1, 1],
  amplitude: 1,
  octaves: 3,
  color1: [0, 0, 0],
  color2: [1, 1, 1],
};

const _defaultProceduralFloat: ProceduralConfig = {
  type: "noise2d",
  space: "uv",
  scale: [1, 1],
  amplitude: 1,
  octaves: 3,
};

function rgbToHex([r, g, b]: [number, number, number]): string {
  const toHex = (c: number) =>
    Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, c)) * 255)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return [1, 1, 1];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [Number(r.toFixed(3)), Number(g.toFixed(3)), Number(b.toFixed(3))];
}

export function MaterialXPanel({
  project,
  nodeId,
  frame,
  pendingPrimDrop,
  sourceVariables,
  proceduralTabRequest,
  onProjectChange,
  onClose,
}: {
  project: StoredProject;
  nodeId: string;
  frame: number;
  pendingPrimDrop?: { primPath: string; seq: number } | null;
  proceduralTabRequest: number;
  sourceVariables?: SourceVariables;
  onProjectChange: (project: StoredProject) => void;
  onClose: () => void;
}) {
  const node = project.nodes.find((n) => n.id === nodeId)!;
  const [rows, setRows] = useState<MaterialXRule[]>(() =>
    structuredClone(
      node.data.materialXRules?.map((r) => ({ ...r, material: { ...defaultMaterialX, ...r.material } })) ??
        (node.data.materialX?.bindingTargets || ["*"]).map((query) => ({
          id: crypto.randomUUID(),
          enabled: true,
          searchType: "simple" as const,
          query,
          material: { ...defaultMaterialX, ...(node.data.materialX || {}) },
        })),
    ),
  );
  const [selectedId, setSelectedId] = useState<string>(() => rows[0]?.id || "");
  const [panelView, setPanelView] = useState<"material" | "procedural">("material");
  const lastProceduralTabRequest = useRef(proceduralTabRequest);
  useEffect(() => {
    if (lastProceduralTabRequest.current !== proceduralTabRequest) {
      lastProceduralTabRequest.current = proceduralTabRequest;
      setPanelView("procedural");
    }
  }, [proceduralTabRequest]);
  const [procGraph, setProcGraph] = useState<ProceduralGraph>(() =>
    structuredClone(project.proceduralGraph ?? { nodes: [], edges: [] }),
  );
  const procDraft = useRef<ProceduralGraph>(procGraph);
  procDraft.current = procGraph;
  const [_activeTab, _setActiveTab] = useState<"surface" | "transmission" | "coat" | "textures" | "procedural">("surface");
  const [tableView, setTableView] = useState<"levels" | "pbr" | "coat" | "trans" | "sss" | "textures">("levels");
  const [focusOutputNodeId, setFocusOutputNodeId] = useState<string | null>(null);
  const [highlightedCell, setHighlightedCell] = useState<{ ruleId: string; parameter: string } | null>(null);
  const floatingWindow = useFloatingWindow(() => ({
    x: Math.max(16, Math.min(60, Math.floor((window.innerWidth - 1000) / 2))),
    y: Math.max(20, Math.min(50, Math.floor((window.innerHeight - 660) / 2))),
  }));
  const [busy, setBusy] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [message, setMessage] = useState("");
  const [matches, setMatches] = useState<Matches[]>([]);

  const latest = useRef(project);
  latest.current = project;
  const draft = useRef(rows);
  draft.current = rows;

  useEffect(() => {
    if (!dirty && node.data.materialXRules) {
      setRows(
        structuredClone(
          node.data.materialXRules.map((r) => ({
            ...r,
            material: { ...defaultMaterialX, ...r.material },
          })),
        ),
      );
    }
  }, [node.data.materialXRules, dirty]);

  useEffect(() => {
    if (!dirty) {
      setProcGraph(structuredClone(project.proceduralGraph ?? { nodes: [], edges: [] }));
    }
  }, [project.proceduralGraph, dirty]);

  useEffect(() => {
    if (!rows.some((r) => r.id === selectedId) && rows.length > 0) {
      setSelectedId(rows[0].id);
    }
  }, [rows, selectedId]);

  const [dropPrompt, setDropPrompt] = useState<{
    rowId: string;
    primPath: string;
    currentQuery: string;
  } | null>(null);
  const lastHandledDropSeq = useRef(pendingPrimDrop?.seq ?? 0);

  function exactPrimRegex(path: string) {
    const escaped = [...path].map(char => "\\^$.*+?()[]{}|".includes(char) ? "\\" + char : char).join("");
    return "^" + escaped + "$";
  }

  function applyPickedQuery(add: boolean) {
    if (!dropPrompt) return;
    const row = draft.current.find(item => item.id === dropPrompt.rowId);
    if (row) {
      const path = row.searchType === "regex" ? exactPrimRegex(dropPrompt.primPath) : dropPrompt.primPath;
      const current = row.query.trim();
      let query = path;
      if (add && current) {
        if (row.searchType === "regex") {
          const flags = current.match(/^\(\?[aiLmsux]+\)/)?.[0] ?? "";
          query = flags + "(?:" + current.slice(flags.length) + ")|(?:" + path + ")";
        } else {
          query = appendPrimReference(current, path);
        }
      }
      patch(row.id, { query });
    }
    setDropPrompt(null);
  }

  function handlePrimDrop(rowId: string, droppedPath: string) {
    const row = draft.current.find((r) => r.id === rowId);
    if (!row) return;
    const current = (row.query || "").trim();
    if (!current || current === "*") {
      patch(rowId, { query: row.searchType === "regex" ? exactPrimRegex(droppedPath) : droppedPath });
    } else {
      setDropPrompt({
        rowId,
        primPath: droppedPath,
        currentQuery: current,
      });
    }
  }

  useEffect(() => {
    if (!pendingPrimDrop || pendingPrimDrop.seq <= lastHandledDropSeq.current) return;
    lastHandledDropSeq.current = pendingPrimDrop.seq;
    const targetRowId = selectedId || draft.current[0]?.id;
    if (targetRowId) handlePrimDrop(targetRowId, pendingPrimDrop.primPath);
  }, [pendingPrimDrop, selectedId]);

  function change(next: MaterialXRule[]) {
    setRows(next);
    setDirty(true);
    setMatches([]);
  }

  function patch(id: string, value: Partial<MaterialXRule>) {
    change(draft.current.map((r) => (r.id === id ? { ...r, ...value } : r)));
  }

  function material(id: string, value: Partial<MaterialXSettings>) {
    const row = draft.current.find((r) => r.id === id);
    if (row) patch(id, { material: { ...row.material, ...value } });
  }

  function candidate(current: StoredProject) {
    const pg = procDraft.current;
    return {
      ...current,
      nodes: current.nodes.map((n) =>
        n.id === nodeId ? { ...n, data: { ...n.data, materialXRules: draft.current } } : n,
      ),
      proceduralGraph: pg.nodes.length > 0 || pg.edges.length > 0 ? pg : undefined,
    };
  }

  async function evaluate(apply: boolean) {
    const snapshot = candidate(latest.current);
    const signature = graphPreview(snapshot, nodeId);
    if (apply) {
      onProjectChange(snapshot);
      setDirty(false);
    }
    setBusy(true);
    setMessage(apply ? "Applied to viewport; updating rule match counts..." : "Evaluating selectors...");
    try {
      const result = await invoke<{ rows: Matches[]; note: string }>("materialx_rule_matches", {
        project: snapshot,
        nodeId,
        frame,
      });
      if (graphPreview(candidate(latest.current), nodeId) !== signature) {
        if (!apply) throw new Error("Inputs changed. Preview or apply again.");
        return;
      }
      setMatches(result.rows);
      setMessage(result.note);
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function _browse(id: string, key: TextureKey) {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const path = await open({
        multiple: false,
        filters: [{ name: "Texture", extensions: ["png", "jpg", "jpeg", "exr", "tif", "tiff", "tx", "tga", "bmp"] }],
      });
      if (!path) return;
      const current = latest.current;
      if (!current.nodes.some((n) => n.id === nodeId) || !draft.current.some((r) => r.id === id)) return;
      const files = registerFiles(current.dependencies, [path], "asset");
      if (files.dependencies.find((d) => d.id === files.ids[0])?.kind !== "asset") {
        throw new Error("Link is not a texture asset");
      }
      onProjectChange({ ...current, dependencies: files.dependencies });
      material(id, { [key]: files.ids[0] });
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function exportRow(row: MaterialXRule) {
    setBusy(true);
    try {
      const { save } = await import("@tauri-apps/plugin-dialog");
      const destination = await save({
        defaultPath: row.material.name + ".mtlx",
        filters: [{ name: "MaterialX", extensions: ["mtlx"] }],
      });
      if (!destination) return;
      const current = latest.current;
      const pg = procDraft.current;
      const exportProject = {
        ...current,
        nodes: current.nodes.map((n) =>
          n.id === nodeId ? { ...n, data: { ...n.data, materialXRules: [row], materialX: row.material } } : n,
        ),
        proceduralGraph: pg.nodes.length > 0 || pg.edges.length > 0 ? pg : undefined,
      };
      await invoke("export_materialx", { project: exportProject, nodeId, destination, frame });
      setMessage("Exported material document; textures remain linked.");
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }

  function move(index: number, offset: number) {
    const next = [...draft.current];
    [next[index], next[index + offset]] = [next[index + offset], next[index]];
    change(next);
  }

  const activeRow = rows.find((r) => r.id === selectedId) || rows[0];
  const showBaseColorCorrection = rows.some(row => row.mode === "override");
  void _defaultProceduralColor;
  void _defaultProceduralFloat;
  void _browse;

  function findProceduralDriver(ruleId: string, parameter: string): ProceduralGraphNode | undefined {
    return procGraph.nodes.find((n) => {
      const d = n.data;
      if (d.kind !== "output" || d.enabled === false) return false;
      if (d.materialXNodeId !== nodeId) return false;
      if (d.ruleId && d.ruleId !== "*" && d.ruleId !== ruleId) return false;
      if ((d.parameter || "base_color") !== parameter) return false;
      return procGraph.edges.some((e) => e.target === n.id);
    });
  }

  const PARAM_TO_OVERRIDE_KEY: Record<string, string> = {
    base_color: "baseColor",
    baseColorTextureDependencyId: "baseColorTextureDependencyId",
    metallicTextureDependencyId: "metallicTextureDependencyId",
    roughnessTextureDependencyId: "roughnessTextureDependencyId",
    normalTextureDependencyId: "normalTextureDependencyId",
    specular_roughness: "roughness",
    metalness: "metalness",
    specular: "specular",
    specular_color: "specularColor",
    specular_IOR: "specularIor",
    opacity: "opacity",
    coat: "coat",
    coat_color: "coatColor",
    coat_roughness: "coatRoughness",
    sheen: "sheen",
    sheen_color: "sheenColor",
    sheen_roughness: "sheenRoughness",
    transmission: "transmission",
    transmission_color: "transmissionColor",
    subsurface: "subsurface",
    subsurface_color: "subsurfaceColor",
    subsurface_scale: "subsurfaceScale",
    subsurface_radius: "subsurfaceRadius",
    emission: "emission",
    emission_color: "emissionColor",
  };

  function cellProcProps(ruleId: string, parameter: string, baseClass?: string) {
    const driver = findProceduralDriver(ruleId, parameter);
    const isHighlighted = highlightedCell?.ruleId === ruleId && highlightedCell?.parameter === parameter;
    const row = rows.find((r) => r.id === ruleId);
    const overrideKey = PARAM_TO_OVERRIDE_KEY[parameter];
    const isOverride = row?.mode === "override" && Boolean(overrideKey);
    const isOverrideActive = isOverride && (row!.overrideParams ?? []).includes(overrideKey);
    const isDimmed = row?.mode === "override" && !isOverrideActive;
    const cls = [baseClass, driver ? "materialx-proc-driven" : "", isHighlighted ? "materialx-proc-flash" : ""]
      .filter(Boolean)
      .join(" ");
    return {
      className: cls || undefined,
      style: isDimmed ? { opacity: 0.28, cursor: "context-menu" } : isOverride ? { cursor: "context-menu" } : undefined,
      title: driver
        ? `Driven by procedural (${driver.data.mappingType || "replace"}). Double-click to open Output node.`
        : isDimmed
          ? "Untouched in Override mode (right-click to enable override)"
          : isOverrideActive
            ? "Overridden (right-click to disable)"
            : undefined,
      onContextMenu: isOverride
        ? (e: React.MouseEvent) => {
            e.preventDefault();
            e.stopPropagation();
            const prev = row!.overrideParams ?? [];
            const next = isOverrideActive ? prev.filter((k) => k !== overrideKey) : [...prev, overrideKey];
            patch(ruleId, { overrideParams: next });
          }
        : undefined,
      onDoubleClick: driver
        ? () => {
            setFocusOutputNodeId(driver.id);
            setPanelView("procedural");
          }
        : undefined,
    };
  }

  function viewForParameter(parameter: string): typeof tableView {
    if (["specular_color", "specular_IOR"].includes(parameter)) return "pbr";
    if (["coat_color", "sheen_color", "sheen_roughness"].includes(parameter)) return "coat";
    if (["transmission_color", "emission_color"].includes(parameter)) return "trans";
    if (["subsurface_scale", "subsurface_radius", "subsurface_color"].includes(parameter)) return "sss";
    return "levels";
  }

  function handleInspectOutputNode(outNode: ProceduralGraphNode) {
    const targetRuleId =
      outNode.data.ruleId && outNode.data.ruleId !== "*" && rows.some((r) => r.id === outNode.data.ruleId)
        ? outNode.data.ruleId
        : rows[0]?.id || "";
    const param = outNode.data.parameter || "base_color";
    if (targetRuleId) setSelectedId(targetRuleId);
    setTableView(viewForParameter(param));
    setPanelView("material");
    setHighlightedCell({ ruleId: targetRuleId, parameter: param });
    window.setTimeout(() => {
      setHighlightedCell((prev) =>
        prev?.ruleId === targetRuleId && prev?.parameter === param ? null : prev,
      );
    }, 1800);
  }

  return (
    <section
      ref={floatingWindow.windowRef}
      className="materialx-window"
      style={floatingWindow.style}
      role="dialog"
      aria-label={`${node.data.label} shading rules`}
    >
      <header {...floatingWindow.headerDrag}>
        <strong>
          {node.data.label} - MaterialX Authoring & Rules{dirty ? " (unapplied edits)" : ""}
        </strong>
        <div className="materialx-mode-switch">
          <button
            type="button"
            className={panelView === "material" ? "primary" : ""}
            onClick={() => setPanelView("material")}
          >
            Material
          </button>
          <button
            type="button"
            className={panelView === "procedural" ? "primary" : ""}
            onClick={() => setPanelView("procedural")}
          >
            Procedural ({procGraph.nodes.length})
          </button>
          <button onClick={onClose}>Close</button>
        </div>
      </header>

      {panelView === "procedural" ? (
        <ProceduralEditor
          project={candidate(latest.current)}
          sourceVariables={sourceVariables}
          activeMaterialXNodeId={nodeId}
          activeRuleId={activeRow?.id}
          graph={procGraph}
          onGraphChange={(next, dependencies) => {
            if (dependencies) onProjectChange({ ...latest.current, dependencies });
            setProcGraph(next);
            setDirty(true);
          }}
          focusNodeId={focusOutputNodeId}
          onFocusHandled={() => setFocusOutputNodeId(null)}
          onInspectOutput={handleInspectOutputNode}
        />
      ) : (
        <>
          <p className="hint">
            Simple search: case-insensitive substring of prim path; * matches all. Regex is case-sensitive. Last matching
            row wins. Select a row to author full surface, transmission, emission, coat, sheen, subsurface, textures, and
            procedurals.
          </p>

          {/* View Switcher */}
          <div style={{ display: "flex", gap: "4px", marginBottom: "6px", flexWrap: "wrap" }}>
            {(
              [
                ["levels", "Levels"],
                ["pbr", "PBR"],
                ["coat", "Coat & Sheen"],
                ["trans", "Trans & Emis"],
                ["sss", "SSS"],
                ["textures", "Textures"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={tableView === key ? "primary" : ""}
                onClick={() => setTableView(key)}
                style={{ fontSize: "11px", padding: "3px 8px" }}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Rules Table */}
          <div className="materialx-grid">
        <table>
          <thead>
            <tr>
              {[
                "On",
                "Search",
                "Prim query",
                "Material name",
                ...(showBaseColorCorrection ? ["Base colour correction"] : []),
                ...(tableView === "levels"
                  ? ["Base color", "Metal", "Rough", "Spec", "Opacity", "Coat", "Coat Rough", "Sheen", "Trans", "Emis", "SSS"]
                  : tableView === "pbr"
                    ? ["Base color", "Metal", "Spec", "Spec Color", "Rough", "IOR", "Opacity"]
                    : tableView === "coat"
                      ? ["Coat", "Coat Color", "Coat Rough", "Sheen", "Sheen Color", "Sheen Rough"]
                      : tableView === "trans"
                        ? ["Trans", "Trans Color", "Emis", "Emis Color"]
                        : tableView === "sss"
                          ? ["SSS", "SSS Color", "SSS Scale", "SSS Radius (RGB)"]
                          : ["UV Source", "Base Color Tex", "Metal Tex", "Rough Tex", "Normal Tex"]),
                "Matches",
                "Actions",
              ].map((v) => (
                <th key={v}>{v}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => {
              const rowMat = row.material;
              const stats = matches.find((r) => r.id === row.id);
              const isSelected = row.id === (activeRow?.id || selectedId);

              const badges: string[] = [];
              if ((rowMat.coat ?? 0) > 0) badges.push("Coat");
              if ((rowMat.sheen ?? 0) > 0) badges.push("Sheen");
              if ((rowMat.transmission ?? 0) > 0) badges.push("Trans");
              if ((rowMat.emission ?? 0) > 0) badges.push("Emit");
              if ((rowMat.subsurface ?? 0) > 0) badges.push("SSS");
              if (rowMat.normalTextureDependencyId) badges.push("Norm");
              if (rowMat.proceduralBaseColor?.type && rowMat.proceduralBaseColor.type !== "none") badges.push("ProcCol");
              if (rowMat.proceduralRoughness?.type && rowMat.proceduralRoughness.type !== "none") badges.push("ProcRgh");
              const texCount = textureSlots.filter((slot) => Boolean(rowMat[slot.key])).length;
              if (texCount > 0) badges.push(`${texCount} tex`);

              return (
                <tr
                  key={row.id}
                  className={isSelected ? "materialx-row-selected" : ""}
                  onClick={() => setSelectedId(row.id)}
                >
                  <td>
                    <input
                      aria-label={`Enable row ${index + 1}`}
                      disabled={busy}
                      type="checkbox"
                      checked={row.enabled}
                      onChange={(e) => patch(row.id, { enabled: e.target.checked })}
                    />
                  </td>
                  <td>
                    <select
                      disabled={busy}
                      value={row.searchType}
                      onChange={(e) => patch(row.id, { searchType: e.target.value as "simple" | "regex" })}
                    >
                      <option value="simple">Simple</option>
                      <option value="regex">Regex</option>
                    </select>
                    <select
                      aria-label={`Rule mode row ${index + 1}`}
                      disabled={busy}
                      value={row.mode ?? "replace"}
                      onChange={(e) => {
                        const mode = e.target.value as "replace" | "override";
                        patch(row.id, {
                          mode,
                          overrideParams:
                            mode === "override" && !(row.overrideParams?.length)
                              ? ["subsurface", "subsurfaceScale"]
                              : row.overrideParams,
                        });
                      }}
                      style={{ marginLeft: 4 }}
                      title="Replace: author a new MaterialX shader. Override: sparsely tweak parameters on the existing bound shader."
                    >
                      <option value="replace">Replace</option>
                      <option value="override">Override</option>
                    </select>
                  </td>
                  <td
                    onDragEnter={(e) => {
                      e.preventDefault();
                    }}
                    onDragOver={(e) => {
                      e.preventDefault();
                      e.dataTransfer.dropEffect = "copy";
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      const dropped = e.dataTransfer.getData("application/orchflow-prim-path") || e.dataTransfer.getData("text/plain") || e.dataTransfer.getData("text");
                      if (dropped && dropped.startsWith("/")) {
                        handlePrimDrop(row.id, dropped.trim());
                      }
                    }}
                  >
                    <div className="canvas-reference-field">
                    <input
                      aria-label={`Prim search row ${index + 1}`}
                      disabled={busy}
                      value={row.query}
                      placeholder="e.g. * or /Mesh, /Body"
                      title={row.query || "Drag a prim from Scene Overview or type a query"}
                      onChange={(e) => patch(row.id, { query: e.target.value })}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = "copy";
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        const dropped = e.dataTransfer.getData("application/orchflow-prim-path") || e.dataTransfer.getData("text/plain") || e.dataTransfer.getData("text");
                        if (dropped && dropped.startsWith("/")) {
                          handlePrimDrop(row.id, dropped.trim());
                        }
                      }}
                    />
                    {!busy && <CanvasPickButton onPick={path => handlePrimDrop(row.id, path)} />}
                    {!busy && <PrimBrowseButton getBrowseGraph={() => graphPreview(latest.current, nodeId)}
                      onApply={path => { if (path) handlePrimDrop(row.id, path); }} />}
                    </div>
                  </td>
                  <td>
                    <input
                      aria-label={`Material row ${index + 1}`}
                      disabled={busy}
                      value={rowMat.name}
                      onChange={(e) => material(row.id, { name: e.target.value })}
                    />
                  </td>
                  {showBaseColorCorrection && <td>
                    {row.mode === "override" && <div className="materialx-base-correction">
                      <label><input type="checkbox" checked={!!row.baseColorCorrection} disabled={busy}
                        onChange={e => patch(row.id, { baseColorCorrection: e.target.checked ? { tint: [1, 1, 1], exposure: 0 } : undefined })} />Enable</label>
                      {row.baseColorCorrection && <>
                        <ColorPicker label="Base colour tint" title="Multiply the existing base colour texture by this tint"
                          value={rgbToHex(row.baseColorCorrection.tint)} disabled={busy}
                          onChange={hex => patch(row.id, { baseColorCorrection: { ...row.baseColorCorrection!, tint: hexToRgb(hex) } })} />
                        <NumberInput aria-label="Base colour exposure (EV)" title="Base colour exposure in stops" step={0.1}
                          min={-10} max={10} value={row.baseColorCorrection.exposure} disabled={busy}
                          onChange={e => {
                            const exposure = e.target.valueAsNumber;
                            if (Number.isFinite(exposure) && exposure >= -10 && exposure <= 10) {
                              patch(row.id, { baseColorCorrection: { ...row.baseColorCorrection!, exposure } });
                            }
                          }} />
                      </>}
                    </div>}
                  </td>}
                  {tableView === "levels" && (
                    <>
                  <td {...cellProcProps(row.id, "base_color", "materialx-color-cell")}>
                    <ColorPicker label="Base colour"
                      disabled={busy || (row.mode === "override" && !!row.baseColorCorrection)}
                      title={`RGB: ${rowMat.baseColor.map((v) => v.toFixed(2)).join(", ")}`}
                      value={rgbToHex(rowMat.baseColor)}
                      onChange={hex => material(row.id, { baseColor: hexToRgb(hex) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "metalness")}>
                    <NumberInput
                      aria-label={`Metalness row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.metalness}
                      onChange={(e) => material(row.id, { metalness: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "specular_roughness")}>
                    <NumberInput
                      aria-label={`Roughness row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.roughness}
                      onChange={(e) => material(row.id, { roughness: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "specular")}>
                    <NumberInput
                      aria-label={`Specular row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.specular}
                      onChange={(e) => material(row.id, { specular: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "opacity")}>
                    <NumberInput
                      aria-label={`Opacity row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.opacity}
                      onChange={(e) => material(row.id, { opacity: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "coat")}>
                    <NumberInput
                      aria-label={`Coat row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.coat ?? 0}
                      onChange={(e) => material(row.id, { coat: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "coat_roughness")}>
                    <NumberInput
                      aria-label={`Coat Roughness row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.coatRoughness ?? 0.1}
                      onChange={(e) => material(row.id, { coatRoughness: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "sheen")}>
                    <NumberInput
                      aria-label={`Sheen row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.sheen ?? 0}
                      onChange={(e) => material(row.id, { sheen: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "transmission")}>
                    <NumberInput
                      aria-label={`Transmission row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.transmission ?? 0}
                      onChange={(e) => material(row.id, { transmission: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "emission")}>
                    <NumberInput
                      aria-label={`Emission row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="100"
                      step="0.1"
                      value={rowMat.emission ?? 0}
                      onChange={(e) => material(row.id, { emission: Number(e.target.value) })}
                    />
                  </td>
                  <td {...cellProcProps(row.id, "subsurface")}>
                    <NumberInput
                      aria-label={`Subsurface row ${index + 1}`}
                      disabled={busy}
                      min="0"
                      max="1"
                      step="0.05"
                      value={rowMat.subsurface ?? 0}
                      onChange={(e) => material(row.id, { subsurface: Number(e.target.value) })}
                    />
                  </td>
                    </>
                  )}
                  {tableView === "pbr" && (
                    <>
                      <td {...cellProcProps(row.id, "base_color", "materialx-color-cell")}>
                        <ColorPicker label="Base colour" disabled={busy || (row.mode === "override" && !!row.baseColorCorrection)} value={rgbToHex(rowMat.baseColor)} onChange={hex => material(row.id, { baseColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "metalness")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.metalness} onChange={(e) => material(row.id, { metalness: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "specular")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.specular} onChange={(e) => material(row.id, { specular: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "specular_color", "materialx-color-cell")}>
                        <ColorPicker label="Specular colour" disabled={busy} value={rgbToHex(rowMat.specularColor ?? [1, 1, 1])} onChange={hex => material(row.id, { specularColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "specular_roughness")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.roughness} onChange={(e) => material(row.id, { roughness: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "specular_IOR")}><NumberInput disabled={busy} min="1" max="5" step="0.05" value={rowMat.specularIor ?? 1.5} onChange={(e) => material(row.id, { specularIor: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "opacity")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.opacity} onChange={(e) => material(row.id, { opacity: Number(e.target.value) })} /></td>
                    </>
                  )}
                  {tableView === "coat" && (
                    <>
                      <td {...cellProcProps(row.id, "coat")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.coat ?? 0} onChange={(e) => material(row.id, { coat: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "coat_color", "materialx-color-cell")}>
                        <ColorPicker label="Coat colour" disabled={busy} value={rgbToHex(rowMat.coatColor ?? [1, 1, 1])} onChange={hex => material(row.id, { coatColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "coat_roughness")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.coatRoughness ?? 0.1} onChange={(e) => material(row.id, { coatRoughness: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "sheen")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.sheen ?? 0} onChange={(e) => material(row.id, { sheen: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "sheen_color", "materialx-color-cell")}>
                        <ColorPicker label="Sheen colour" disabled={busy} value={rgbToHex(rowMat.sheenColor ?? [1, 1, 1])} onChange={hex => material(row.id, { sheenColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "sheen_roughness")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.sheenRoughness ?? 0.3} onChange={(e) => material(row.id, { sheenRoughness: Number(e.target.value) })} /></td>
                    </>
                  )}
                  {tableView === "trans" && (
                    <>
                      <td {...cellProcProps(row.id, "transmission")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.transmission ?? 0} onChange={(e) => material(row.id, { transmission: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "transmission_color", "materialx-color-cell")}>
                        <ColorPicker label="Transmission colour" disabled={busy} value={rgbToHex(rowMat.transmissionColor ?? [1, 1, 1])} onChange={hex => material(row.id, { transmissionColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "emission")}><NumberInput disabled={busy} min="0" max="1000" step="0.1" value={rowMat.emission ?? 0} onChange={(e) => material(row.id, { emission: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "emission_color", "materialx-color-cell")}>
                        <ColorPicker label="Emission colour" disabled={busy} value={rgbToHex(rowMat.emissionColor ?? [1, 1, 1])} onChange={hex => material(row.id, { emissionColor: hexToRgb(hex) })} />
                      </td>
                    </>
                  )}
                  {tableView === "sss" && (
                    <>
                      <td {...cellProcProps(row.id, "subsurface")}><NumberInput disabled={busy} min="0" max="1" step="0.05" value={rowMat.subsurface ?? 0} onChange={(e) => material(row.id, { subsurface: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "subsurface_color", "materialx-color-cell")}>
                        <ColorPicker label="Subsurface colour" disabled={busy} value={rgbToHex(rowMat.subsurfaceColor ?? rowMat.baseColor)} onChange={hex => material(row.id, { subsurfaceColor: hexToRgb(hex) })} />
                      </td>
                      <td {...cellProcProps(row.id, "subsurface_scale")}><NumberInput disabled={busy} min="0" max="100" step="0.05" value={rowMat.subsurfaceScale ?? 1.0} onChange={(e) => material(row.id, { subsurfaceScale: Number(e.target.value) })} /></td>
                      <td {...cellProcProps(row.id, "subsurface_radius")}>
                        <div className="materialx-rgb">
                          {(rowMat.subsurfaceRadius ?? [1, 1, 1]).map((v, ci) => (
                            <NumberInput
                              key={ci}
                              disabled={busy}
                              min="0"
                              max="10"
                              step="0.05"
                              value={v}
                              onChange={(e) => {
                                const next: [number, number, number] = [...(rowMat.subsurfaceRadius ?? [1, 1, 1])];
                                next[ci] = Number(e.target.value);
                                material(row.id, { subsurfaceRadius: next });
                              }}
                            />
                          ))}
                        </div>
                      </td>
                    </>
                  )}
                  {tableView === "textures" && (
                    <>
                      <td>
                        <select
                          aria-label={`UV Source row ${index + 1}`}
                          disabled={busy}
                          value={rowMat.uvMode ?? "auto"}
                          onChange={(e) => {
                            const v = e.target.value as "auto" | "root" | "strand";
                            material(row.id, { uvMode: v === "auto" ? null : v });
                          }}
                          style={{ fontSize: "10px", padding: "2px 4px" }}
                        >
                          <option value="auto">Auto (st → root)</option>
                          <option value="root">Root UV</option>
                          <option value="strand">Along Strand (0→1)</option>
                        </select>
                      </td>
                      {(["baseColorTextureDependencyId", "metallicTextureDependencyId", "roughnessTextureDependencyId", "normalTextureDependencyId"] as const).map((slotKey) => {
                        const depId = rowMat[slotKey];
                        const texPath = depId ? (project.dependencies.find((d) => d.id === depId)?.path || "") : "";
                        const ovProps = cellProcProps(row.id, slotKey);
                        const enableOverrideIfNeeded = () => {
                          if (row.mode === "override" && !(row.overrideParams ?? []).includes(slotKey)) {
                            patch(row.id, { overrideParams: [...(row.overrideParams ?? []), slotKey] });
                          }
                        };
                        return (
                          <td key={slotKey} {...ovProps}>
                            <div style={{ display: "flex", gap: "4px", alignItems: "center" }}>
                              <button
                                type="button"
                                disabled={busy || !isTauri()}
                                onClick={() => {
                                  enableOverrideIfNeeded();
                                  void _browse(row.id, slotKey);
                                }}
                                style={{ fontSize: "10px", padding: "2px 6px" }}
                                title={ovProps.title || texPath || "Browse texture"}
                              >
                                {texPath ? texPath.split(/[\\/]/).pop() : "Browse"}
                              </button>
                              {depId && (
                                <button type="button" disabled={busy} onClick={() => material(row.id, { [slotKey]: undefined })} style={{ fontSize: "10px", padding: "2px 4px" }} title="Clear">
                                  ✕
                                </button>
                              )}
                            </div>
                          </td>
                        );
                      })}
                    </>
                  )}
                  <td
                    title={
                      stats
                        ? `${stats.paths.join("\n")}\n${stats.instanceProxyMatches} instance-proxy matches skipped`
                        : "Preview matches"
                    }
                  >
                    {stats ? `${stats.matched} / ${stats.effective}` : "-"}
                  </td>
                  <td className="materialx-actions">
                    <button
                      disabled={busy}
                      onClick={() => change([...rows, { ...structuredClone(row), id: crypto.randomUUID() }])}
                      title="Duplicate rule"
                    >
                      Dup
                    </button>
                    <button disabled={busy || !index} onClick={() => move(index, -1)} title="Move up">
                      ▲
                    </button>
                    <button
                      disabled={busy || index === rows.length - 1}
                      onClick={() => move(index, 1)}
                      title="Move down"
                    >
                      ▼
                    </button>
                    <button disabled={busy || !isTauri()} onClick={() => exportRow(row)} title="Export to .mtlx file">
                      Export
                    </button>
                    <button
                      disabled={busy || rows.length <= 1}
                      onClick={() => change(rows.filter((r) => r.id !== row.id))}
                      title="Delete rule"
                    >
                      Del
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
        </>
      )}

      {/* Footer Toolbar & Status */}
      <div className="materialx-toolbar">
        {panelView === "material" && (
          <>
            <button
              disabled={busy || rows.length >= 256}
              onClick={() => {
                const newId = crypto.randomUUID();
                const newRow: MaterialXRule = {
                  id: newId,
                  enabled: true,
                  searchType: "simple",
                  query: "",
                  material: { ...structuredClone(defaultMaterialX), name: `Material_${rows.length + 1}` },
                };
                change([...rows, newRow]);
                setSelectedId(newId);
              }}
            >
              Add rule row
            </button>
            <button disabled={busy || !isTauri()} onClick={() => evaluate(false)}>
              Preview matches
            </button>
          </>
        )}
        <button disabled={busy || !isTauri()} className="primary" onClick={() => evaluate(true)}>
          {busy ? "Working..." : "Apply"}
        </button>
      </div>

      {matches.length > 0 && (
        <details
          className="materialx-matched-preview"
          style={{
            marginTop: "8px",
            padding: "8px 12px",
            background: "rgba(10, 20, 28, 0.7)",
            borderRadius: "6px",
            border: "1px solid rgba(100, 180, 240, 0.2)",
            maxHeight: "260px",
            overflowY: "auto",
            flexShrink: 0,
          }}
        >
          <summary
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              cursor: "pointer",
              userSelect: "none",
              listStyle: "none",
            }}
          >
            <strong style={{ color: "#90caf9", fontSize: "12px" }}>▸ Target Geometry Preview</strong>
            <small style={{ opacity: 0.8 }}>
              {matches.reduce((acc, m) => acc + m.matched, 0)} total match(es) across {matches.length} rule(s)
            </small>
          </summary>
          <div style={{ marginTop: "8px", borderTop: "1px solid rgba(255, 255, 255, 0.1)", paddingTop: "8px" }}>
            {matches.map((m, idx) => {
            const rule = rows.find((r) => r.id === m.id);
            return (
              <div key={m.id || idx} style={{ marginBottom: "10px" }}>
                <div style={{ fontSize: "0.85em", color: "#64b5f6", fontWeight: "bold" }}>
                  Rule {idx + 1}: {rule?.material?.name || "Material"} (Query: &ldquo;{rule?.query || "*"}&rdquo;) &mdash; {m.effective} effective / {m.matched} matched
                </div>
                {m.paths.length > 0 ? (
                  <ul style={{ margin: "4px 0 0 16px", padding: 0, fontSize: "0.82em", fontFamily: "monospace", color: "#e0e0e0" }}>
                    {m.paths.map((p) => (
                      <li key={p} style={{ margin: "2px 0" }}>{p}</li>
                    ))}
                  </ul>
                ) : (
                  <p style={{ margin: "2px 0 0 16px", fontSize: "0.8em", color: "#ef9a9a", fontStyle: "italic" }}>
                    No targetable prims. (Searches geometry: Meshes, Subsets, Curves).
                  </p>
                )}
                {m.proxyPaths && m.proxyPaths.length > 0 && (
                  <div style={{ margin: "4px 0 0 16px", fontSize: "0.78em", color: "#ffb74d", background: "rgba(255, 183, 77, 0.08)", padding: "4px 8px", borderRadius: "4px" }}>
                    <strong>⚠ Skipped {m.proxyPaths.length} instance-proxy prim(s) (USD prohibits authoring on instance children):</strong>
                    <ul style={{ margin: "2px 0 0 14px", padding: 0, fontFamily: "monospace" }}>
                      {m.proxyPaths.map((pp) => (
                        <li key={pp}>{pp}</li>
                      ))}
                    </ul>
                    <small style={{ display: "block", marginTop: "2px", opacity: 0.85 }}>
                      To style an instanced asset, target its instance root (e.g. <code>root</code> or <code>/Scene/root</code>).
                    </small>
                  </div>
                )}
              </div>
            );
            })}
          </div>
        </details>
      )}

      {dropPrompt && <ReferenceChoice path={dropPrompt.primPath} current={dropPrompt.currentQuery}
        onCancel={() => setDropPrompt(null)} onReplace={() => applyPickedQuery(false)} onAdd={() => applyPickedQuery(true)} />}

      {busy && <OperationProgress label="Evaluating or exporting MaterialX rules..." />}
      <p role="status">{message}</p>
      <p className="hint">
        Linear RGB colors. Instance-proxy children are skipped; select their instance root. Closing discards unapplied
        row edits. Full Standard Surface (Base, Coat, Sheen, SSS, Transmission, Emission, Normal map, Procedurals) with
        automatic PreviewSurface fallback.
      </p>
    </section>
  );
}
