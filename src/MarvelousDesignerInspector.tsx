import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { HandoffSelection } from "./HandoffSelection";
import { InspectorHint } from "./InspectorHint";
import { NumberInput } from "./NumberInput";
import { OperationProgress } from "./OperationProgress";
import { PrimSelectionPicker } from "./PrimSelectionPicker";
import { editNodeData, fileLink, garmentCacheTargetGraph, graphPreview, type Data, type GarmentSolidifySettings, type StoredProject } from "./fileRegistry";

const defaultSolidify: GarmentSolidifySettings = { thicknessMm: 0, offset: -1, edgeMode: "closed", rimSegments: 1 };

interface MdBridgeStatus {
  available: boolean;
  bridgeDir: string;
  scriptPath?: string;
  alembicScriptPath?: string;
  alembicExportPath?: string;
  alembicProjectPath?: string;
  pullScriptPath?: string;
  projectPath?: string;
  projectName?: string;
  exportPath?: string;
  exportedAt?: number;
  handoffAvailable?: boolean;
  handoffPath?: string;
  handoffExportedAt?: number;
  handoffAbcAvailable?: boolean;
  handoffAbcPath?: string;
  handoffAbcExportedAt?: number;
}

export function MarvelousDesignerInspector({
  project,
  projectName,
  projectDir,
  nodeId,
  data,
  onChange,
  onGarmentPreview,
  onConfigure,
  onStatus,
}: {
  project: StoredProject;
  projectName: string;
  projectDir?: string;
  nodeId: string;
  data: Data;
  onChange: (patch: Partial<Data>) => void;
  onGarmentPreview?: (reload: boolean) => void;
  onConfigure: () => void;
  onStatus: (text: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState("");
  const [exportProgress, setExportProgress] = useState<{
    detail?: string;
    progress?: number;
  }>({});
  const [mdBridge, setMdBridge] = useState<MdBridgeStatus | null>(null);
  const [bridgeFeedback, setBridgeFeedback] = useState("");
  const [cacheError, setCacheError] = useState("");
  const [copiedScript, setCopiedScript] = useState<"send" | "send-abc" | "pull" | "abc" | null>(
    null,
  );
  const bridgeGarmentPath = mdBridge?.available ? mdBridge.exportPath : undefined;
  const legacyAlembic = /\.abc$/i.test(data.mdBridgePath || "") ? data.mdBridgePath : undefined;
  const detectedCache = mdBridge?.alembicExportPath;
  const staticGarment = legacyAlembic ? undefined : data.mdBridgePath;
  const garmentPath = staticGarment || bridgeGarmentPath;
  const [chosenCache, setChosenCache] = useState("");
  const savedCache = data.mdGarmentCache;
  const [cacheTargets, setCacheTargets] = useState<string[]>([]);
  const [cacheMaterial, setCacheMaterial] = useState("");
  const [cacheStart, setCacheStart] = useState(data.mdGarmentCache?.startFrame ?? 0);
  const [cacheTransferMode, setCacheTransferMode] = useState<"replace" | "wrap">(
    data.mdGarmentCache && "transferMode" in data.mdGarmentCache && data.mdGarmentCache.transferMode === "wrap" ? "wrap" : "replace",
  );
  const [cacheSubdivide, setCacheSubdivide] = useState<boolean>(
    Boolean(data.mdGarmentCache && "subdivide" in data.mdGarmentCache && data.mdGarmentCache.subdivide),
  );
  const [cacheSmoothNormals, setCacheSmoothNormals] = useState<boolean>(
    Boolean(data.mdGarmentCache && "smoothNormals" in data.mdGarmentCache && data.mdGarmentCache.smoothNormals),
  );
  const [cachePicker, setCachePicker] = useState<"Mesh" | "Material" | null>(null);
  const cachePath = chosenCache || data.mdGarmentCachePath || detectedCache || legacyAlembic;
  const hasCacheTargetScene = Boolean(staticGarment || data.liveAdjustment || project.edges.some(edge => edge.target === nodeId));
  const canUnifyGarmentMaterial = !garmentPath || /\.obj$/i.test(garmentPath);
  const solidify = data.mdSolidify ?? defaultSolidify;
  const canSendAvatar =
    !busy && isTauri() && (data.handoffSelection == null || data.handoffSelection.length > 0);
  const materialMismatch = cacheError.includes("Material matching");

  useEffect(() => {
    setCacheTargets(savedCache?.targetMeshPaths ?? (savedCache?.targetMeshPath ? [savedCache.targetMeshPath] : []));
    setCacheMaterial(savedCache?.materialPath ?? "");
    setCacheStart(savedCache?.startFrame ?? 0);
    setCacheTransferMode(savedCache && "transferMode" in savedCache && savedCache.transferMode === "wrap" ? "wrap" : "replace");
    setCacheSubdivide(Boolean(savedCache && "subdivide" in savedCache && savedCache.subdivide));
    setCacheSmoothNormals(Boolean(savedCache && "smoothNormals" in savedCache && savedCache.smoothNormals));
  }, [savedCache]);

  useEffect(() => setCacheError(""), [cachePath, cacheTargets, cacheMaterial, cacheStart, cacheTransferMode, cacheSubdivide, cacheSmoothNormals, staticGarment]);

  // Auto-select upstream /Scene/MD_Garment mesh(es) when an Alembic cache is chosen and no target is set yet
  useEffect(() => {
    if (!cachePath || cacheTargets.length > 0 || !hasCacheTargetScene || !isTauri()) return;
    let cancelled = false;
    const graphObj = JSON.parse(garmentCacheTargetGraph(project, nodeId));
    async function findMdGarmentMeshes(parent: string, depth: number): Promise<string[]> {
      if (depth > 4) return [];
      try {
        const res = await invoke<{ children?: Array<{ path: string; type?: string; hasChildren?: boolean }> }>("usd_request", {
          request: { operation: "scene_children", graph: graphObj, parent },
        });
        const meshes: string[] = [];
        for (const child of res.children ?? []) {
          if (child.type === "Mesh") {
            meshes.push(child.path);
          } else if (child.hasChildren) {
            meshes.push(...(await findMdGarmentMeshes(child.path, depth + 1)));
          }
        }
        return meshes;
      } catch {
        return [];
      }
    }
    void findMdGarmentMeshes("/Scene/MD_Garment", 0).then((found) => {
      if (!cancelled && found.length > 0) {
        setCacheTargets((prev) => (prev.length === 0 ? found : prev));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [cachePath, cacheTargets.length, hasCacheTargetScene, nodeId]);

  function changeCacheShading(patch: { subdivide?: boolean; smoothNormals?: boolean }) {
    const nextSubdivide = patch.subdivide ?? cacheSubdivide;
    const nextSmooth = patch.smoothNormals ?? cacheSmoothNormals;
    setCacheSubdivide(nextSubdivide);
    setCacheSmoothNormals(nextSmooth);
    if (data.mdGarmentCachePath && data.mdGarmentCache && !chosenCache && "targetMeshPaths" in data.mdGarmentCache && data.mdGarmentCache.targetMeshPaths) {
      const updated = { ...data.mdGarmentCache };
      if (nextSubdivide) updated.subdivide = true;
      else delete updated.subdivide;
      if (nextSmooth) updated.smoothNormals = true;
      else delete updated.smoothNormals;
      onChange({ mdGarmentCache: updated });
      onGarmentPreview?.(false);
    }
  }

  function changeSolidify(patch: Partial<GarmentSolidifySettings>) {
    onChange({ mdSolidify: { ...solidify, ...patch } });
    if (data.mdBridgePath || data.mdGarmentCachePath) onGarmentPreview?.(false);
  }

  useEffect(() => {
    if (!isTauri() || !busy) return;
    let disposed = false;
    let unlisten: (() => void) | null = null;
    void listen<{
      phase?: string;
      details?: { kind?: string; frame?: number; totalFrames?: number };
    }>("renderer-status", (ev) => {
      if (disposed) return;
      const details = ev.payload?.details;
      if (details?.kind !== "md-export") return;
      const pct =
        typeof details.frame === "number" &&
        typeof details.totalFrames === "number" &&
        details.totalFrames > 0
          ? details.frame / details.totalFrames
          : undefined;
      setExportProgress({
        detail: ev.payload?.phase || undefined,
        progress: pct,
      });
    }).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [busy]);

  async function refreshMdBridge() {
    if (!isTauri()) return;
    try {
      const info = await invoke<MdBridgeStatus>("md_bridge_status");
      setMdBridge(info);
    } catch {
      /* ignore bridge status errors */
    }
  }

  useEffect(() => {
    void refreshMdBridge();
  }, [nodeId]);

  async function copyBridgeScript(kind: "send" | "send-abc" | "pull" | "abc", path: string) {
    const normalized = fileLink(path);
    const text = normalized === path ? path : normalized.split("/").join("\\");
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch {
        copied = false;
      }
    }
    setCopiedScript(kind);
    window.setTimeout(() => setCopiedScript((cur) => (cur === kind ? null : cur)), 2000);
    const msg = copied ? `Copied path: ${text}` : `Script path: ${text}`;
    setBridgeFeedback(msg);
    onStatus(msg);
  }

  async function run(action: () => Promise<void>, label = "", onError = setBridgeFeedback) {
    setBusy(true);
    setBusyLabel(label);
    setExportProgress({});
    try {
      await action();
    } catch (error) {
      const msg = String(error);
      onError(msg);
      onStatus(msg);
    } finally {
      setBusy(false);
      setBusyLabel("");
      setExportProgress({});
    }
  }

  async function browseProject() {
    const selected = await open({
      title: "Link Marvelous Designer project",
      filters: [{ name: "Marvelous Designer project", extensions: ["zprj", "zpac"] }],
    });
    if (typeof selected === "string" && selected) {
      onChange({ nativeProject: selected });
      onStatus(`Linked ${selected.split(/[\\/]/).pop()}.`);
    }
  }

  function linkGarment(path: string, nativeProject?: string) {
    const patch: Partial<Data> = {
      mdBridgePath: path,
      mdGarmentCachePath: "",
      mdGarmentCache: undefined,
    };
    if (!data.nativeProject && nativeProject && /\.(zprj|zpac)$/i.test(nativeProject)) {
      patch.nativeProject = nativeProject;
    }
    setChosenCache("");
    onChange(patch);
    onGarmentPreview?.(path === data.mdBridgePath);
    const msg = `Linked ${path.split(/[\\/]/).pop()} as this node's garment.`;
    setBridgeFeedback(msg);
    onStatus(msg);
  }

  async function browseGarment() {
    const selected = await open({
      title: "Choose Marvelous Designer garment",
      defaultPath: data.mdBridgePath || mdBridge?.bridgeDir,
      multiple: false,
      filters: [{ name: "Garment files", extensions: ["obj", "abc", "usd", "usda", "usdc"] }],
    });
    if (typeof selected === "string" && selected) {
      if (/\.abc$/i.test(selected)) {
        setChosenCache(selected);
        if (staticGarment) {
          setCacheMaterial("");
        }
      } else {
        linkGarment(selected);
      }
    }
  }

  function pullGarment() {
    if (staticGarment) {
      onGarmentPreview?.(true);
      const msg = `Reloading ${staticGarment.split(/[\\/]/).pop()}.`;
      setBridgeFeedback(msg);
      onStatus(msg);
    } else if (bridgeGarmentPath) {
      linkGarment(bridgeGarmentPath, mdBridge?.projectPath);
    }
  }

  function pullGarmentCache() {
    if (!cachePath || !cacheTargets.length) return;
    setCacheError("");
    setBridgeFeedback("");
    void run(async () => {
      const patch: Partial<Data> = {
        mdGarmentCachePath: cachePath,
        mdGarmentCache: {
          targetMeshPaths: cacheTargets,
          startFrame: cacheStart,
          ...(cacheTransferMode === "wrap"
            ? { transferMode: "wrap" }
            : cacheMaterial ? { materialPath: cacheMaterial } : {}),
          ...(cacheSubdivide ? { subdivide: true } : {}),
          ...(cacheSmoothNormals ? { smoothNormals: true } : {}),
        },
        ...(staticGarment || legacyAlembic ? { mdBridgePath: "" } : {}),
      };
      const nativeProject = mdBridge?.alembicProjectPath;
      if (!data.nativeProject && cachePath === detectedCache && nativeProject && /\.(zprj|zpac)$/i.test(nativeProject))
        patch.nativeProject = nativeProject;
      const candidate = editNodeData(project, nodeId, patch);
      const reload = cachePath === data.mdGarmentCachePath;
      await invoke("usd_request", {
        request: { operation: "validate_md_garment_cache", graph: JSON.parse(graphPreview(candidate, nodeId)), reload },
      });
      onChange(patch);
      setChosenCache("");
      onGarmentPreview?.(reload);
      const message = cacheTransferMode === "wrap"
        ? `Transferred ${cachePath.split(/[\\/]/).pop()} animation onto ${cacheTargets.length} target mesh(es) at frame ${cacheStart}.`
        : `Replaced ${cacheTargets.length} mesh(es) with ${cachePath.split(/[\\/]/).pop()} at frame ${cacheStart}.`;
      setBridgeFeedback(message);
      onStatus(message);
    }, "Validating Alembic garment cache...", setCacheError);
  }

  return (
    <div className="compact-native">
      <div className="app-section-heading" style={{ marginBottom: 6 }}>
        <span className="field-label">Marvelous Designer Bridge</span>
        <button type="button" className="app-text-action" onClick={onConfigure}>
          App settings
        </button>
      </div>

      {/* 01 Send to MD */}
      <section className="coordinate-panel app-workflow-step">
        {busy && busyLabel && (
          <OperationProgress
            label={busyLabel}
            detail={exportProgress.detail}
            progress={exportProgress.progress}
          />
        )}
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">01</span> Send to MD
            <InspectorHint text="Export your character/avatar in millimetres for Marvelous Designer. Use Pose Ramp (.abc, 30f) to animate from rest pose at frame 0 into the current pose at frame 30, or Static Avatar (.obj) with sublayer_pull_avatar.py." />
          </h3>
          <span
            className={
              "app-state " +
              (data.mdHandoffAbcPath || data.mdHandoffObjPath ? "ready" : "")
            }
          >
            {data.mdHandoffAbcPath || data.mdHandoffObjPath
              ? "Prepared"
              : "Not sent"}
          </span>
        </div>

        {data.mdHandoffAbcPath && (
          <div className="app-file" title={data.mdHandoffAbcPath}>
            <span className="app-file-kind">Pose ramp (0→30f)</span>
            <strong>{data.mdHandoffAbcPath.split(/[\\/]/).pop()}</strong>
            <button
              type="button"
              className="app-text-action"
              onClick={() => void copyBridgeScript("abc", data.mdHandoffAbcPath!)}
            >
              {copiedScript === "abc" ? "Copied ✓" : "Copy path"}
            </button>
          </div>
        )}
        {data.mdHandoffObjPath && (
          <div className="app-file" title={data.mdHandoffObjPath}>
            <span className="app-file-kind">Static avatar (.obj)</span>
            <strong>{data.mdHandoffObjPath.split(/[\\/]/).pop()}</strong>
          </div>
        )}

        <HandoffSelection
          graph={graphPreview(project, nodeId, true)}
          selection={data.handoffSelection}
          onChange={(handoffSelection) => onChange({ handoffSelection })}
          disabled={busy}
          pickerTitle="Choose avatar objects"
          selectionHint="Choose a character group or individual meshes. Both avatar export formats include meshes under the selected objects."
        />

        <button
          className="primary"
          type="button"
          disabled={!canSendAvatar}
          title="Export an Alembic (.abc) that starts in the default rest pose at frame 0 and animates over 30 frames into the current pose"
          onClick={() =>
            run(async () => {
              const res = await invoke<{
                handoffAbcPath: string;
                meshCount: number;
                rampFrames: number;
              }>("send_to_md_bridge", {
                project,
                nodeId,
                baseName: `${projectName}_${data.label}`,
                format: "abc",
                rampFrames: 30,
                projectDir: projectDir || null,
              });
              onChange({ mdHandoffAbcPath: res.handoffAbcPath });
              await refreshMdBridge();
              const msg = `Exported ${res.handoffAbcPath.split(/[\\/]/).pop()} (${res.meshCount} mesh(es), 0→${res.rampFrames}f pose ramp). Import via File → Import → Alembic in MD.`;
              setBridgeFeedback(msg);
              onStatus(msg);
            }, "Exporting 30-frame pose ramp (.abc)...")
          }
        >
          Export Pose Ramp (.abc, 30f)
        </button>

        <button
          className="app-secondary"
          type="button"
          disabled={!canSendAvatar}
          onClick={() =>
            run(async () => {
              const res = await invoke<{
                handoffPath: string;
                meshCount: number;
              }>("send_to_md_bridge", {
                project,
                nodeId,
                baseName: `${projectName}_${data.label}`,
                format: "obj",
                projectDir: projectDir || null,
              });
              onChange({ mdHandoffObjPath: res.handoffPath });
              await refreshMdBridge();
              const msg = `Sent ${res.handoffPath.split(/[\\/]/).pop()} (${res.meshCount} mesh(es)) to MD Bridge. Run sublayer_pull_avatar.py in MD to import it.`;
              setBridgeFeedback(msg);
              onStatus(msg);
            }, "Exporting static avatar (.obj)...")
          }
        >
          Send Static Avatar (.obj)
        </button>

        {mdBridge?.pullScriptPath && (
          <button
            className="app-secondary"
            type="button"
            onClick={() => void copyBridgeScript("pull", mdBridge.pullScriptPath!)}
          >
            {copiedScript === "pull"
              ? "Copied Pull Avatar script ✓"
              : "Copy Pull Avatar script"}
          </button>
        )}

        <button
          className="app-secondary"
          type="button"
          disabled={!isTauri()}
          onClick={() => void invoke("open_md_bridge_folder")}
        >
          Open Bridge Folder
        </button>
      </section>

      {/* 02 MD Project */}
      <section className="coordinate-panel app-workflow-step">
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">02</span> MD Project (.zprj)
          </h3>
          <span className={"app-state " + (data.nativeProject ? "ready" : "")}>
            {data.nativeProject ? "Linked" : "Optional"}
          </span>
        </div>

        {data.nativeProject ? (
          <>
            <div className="app-file" title={data.nativeProject}>
              <span className="app-file-kind">Project</span>
              <strong>{data.nativeProject.split(/[\\/]/).pop()}</strong>
            </div>
            <button
              className="primary"
              type="button"
              disabled={busy || !isTauri()}
              onClick={() =>
                run(async () => {
                  await invoke("open_native_project", { project, nodeId });
                  onStatus(`Requested Marvelous Designer open for ${data.nativeProject}.`);
                }, "Opening Marvelous Designer...")
              }
            >
              Open in Marvelous Designer
            </button>
          </>
        ) : (
          <p className="hint">Link an existing .zprj or .zpac garment project to reopen it from Sublayer.</p>
        )}

        <button
          className="app-secondary"
          type="button"
          disabled={busy || !isTauri()}
          onClick={() => run(browseProject)}
        >
          {data.nativeProject ? "Relink .zprj…" : "Link existing .zprj…"}
        </button>
      </section>

      {/* 03 Pull Garment */}
      <section className="coordinate-panel app-workflow-step">
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">03</span> Pull Garment
            <InspectorHint text="Pulling reloads the active garment. Choose a file to change the link, or clear it to pull the detected bridge export." />
          </h3>
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <button
              className="app-text-action"
              type="button"
              onClick={() => void refreshMdBridge()}
            >
              Refresh
            </button>
            <span className={"app-state " + (staticGarment || data.mdGarmentCachePath ? "ready" : "")}>
              {staticGarment || data.mdGarmentCachePath ? "Active" : mdBridge?.available || cachePath ? "Ready" : "Waiting"}
            </span>
          </div>
        </div>

        {staticGarment && (
          <div className="app-file" title={staticGarment}>
            <span className="app-file-kind">Active MD garment</span>
            <strong>{staticGarment.split(/[\\/]/).pop()}</strong>
            <button
              type="button"
              className="app-text-action"
              onClick={() => {
                onChange({ mdBridgePath: "" });
                setBridgeFeedback("Cleared pulled MD garment.");
              }}
            >
              Clear
            </button>
          </div>
        )}

        <button
          className={staticGarment || cachePath ? "app-secondary" : "primary"}
          type="button"
          disabled={busy || !isTauri()}
          onClick={() => void run(browseGarment)}
        >
          {staticGarment || cachePath ? "Choose Another Garment File…" : "Choose Garment…"}
        </button>

        {!staticGarment && (
          garmentPath ? (
            <div className="app-file" title={garmentPath}>
              <span className="app-file-kind">
                Bridge export · {mdBridge?.projectName || "MD"}
              </span>
              <strong>{garmentPath.split(/[\\/]/).pop()}</strong>
            </div>
          ) : !cachePath && <p className="hint">No MD bridge export detected.</p>
        )}

        {cachePath && <div className="node-options">
          <div className="app-file" title={cachePath}>
            <span className="app-file-kind">{cachePath === data.mdGarmentCachePath ? "Active Alembic cache" : "Alembic cache"}</span>
            <strong>{cachePath.split(/[\\/]/).pop()}</strong>
            {(chosenCache || cachePath === data.mdGarmentCachePath || cachePath === legacyAlembic) && <button
              type="button" className="app-text-action" disabled={busy}
              onClick={() => {
                if (chosenCache) setChosenCache("");
                else if (cachePath === data.mdGarmentCachePath) onChange({ mdGarmentCachePath: "", mdGarmentCache: undefined });
                else if (cachePath === legacyAlembic) onChange({ mdBridgePath: "" });
              }}
            >{chosenCache ? "Cancel" : "Clear"}</button>}
          </div>
          {detectedCache && detectedCache !== cachePath && <button type="button" disabled={busy} onClick={() => setChosenCache(detectedCache)}>
            Use detected Alembic…
          </button>}
          <label>
            Apply mode
            <InspectorHint text="Replace swaps the target meshes with the Alembic meshes. Transfer animation (MD Retopo wrap) keeps your MD-retopologized quad mesh, UVs, and materials and deforms them using the animated triangle Alembic cache." />
            <select
              value={cacheTransferMode}
              disabled={busy}
              onChange={(event) => setCacheTransferMode(event.target.value as "replace" | "wrap")}
            >
              <option value="replace">Replace meshes with Alembic</option>
              <option value="wrap">Transfer animation to target (MD Retopo wrap)</option>
            </select>
          </label>
          <div className="app-file" title={cacheTargets.join("\n")}>
            <span className="app-file-kind">{cacheTransferMode === "wrap" ? "Target meshes (MD retopo)" : "Meshes to replace"}</span>
            <strong>{cacheTargets.length === 1 ? cacheTargets[0].split("/").pop() : `${cacheTargets.length} selected`}</strong>
          </div>
          <button type="button" disabled={busy || !isTauri() || !hasCacheTargetScene} onClick={() => setCachePicker("Mesh")}>
            {cacheTransferMode === "wrap" ? "Choose Target Meshes to Deform…" : "Choose Meshes to Replace…"}
          </button>
          {!hasCacheTargetScene && <p className="hint">Connect a garment mesh or pull its rest garment first.</p>}
          {cacheTransferMode === "replace" && (
            <>
              <div className="app-file" title={cacheMaterial}>
                <span className="app-file-kind">Replacement materials</span>
                <strong>{cacheMaterial ? cacheMaterial.split("/").pop() : "Match mesh and face-set names"}</strong>
                {cacheMaterial && <button type="button" className="app-text-action" disabled={busy} onClick={() => setCacheMaterial("")}>Use matching</button>}
              </div>
              <button type="button" disabled={busy || !isTauri() || !hasCacheTargetScene} onClick={() => setCachePicker("Material")}>Choose One Material for All…</button>
            </>
          )}
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={cacheSmoothNormals}
              disabled={busy || cacheSubdivide}
              onChange={(event) => changeCacheShading({ smoothNormals: event.currentTarget.checked })}
            />
            Set smooth normals
            <InspectorHint text="Computes smooth area-weighted vertex normals across all frames (welding coincident positions) to remove faceted shading from Marvelous Designer Alembic exports. Superseded when Catmull-Clark smooth is enabled." />
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={cacheSubdivide}
              disabled={busy}
              onChange={(event) => changeCacheShading({ subdivide: event.currentTarget.checked })}
            />
            Catmull-Clark smooth
            <InspectorHint text="Enables OpenSubdiv Catmull-Clark subdivision on the garment mesh while pinning pattern seams for smooth silhouettes and limit normals." />
          </label>
          <label>
            Start frame <InspectorHint text="The first Alembic sample plays at this Sublayer frame. Garment positions are read in Marvelous Designer millimetres." />
            <NumberInput value={cacheStart} min={-1e9} max={1e9} step={1} disabled={busy} onChange={(event) => {
              const value = Number(event.currentTarget.value);
              if (event.currentTarget.value !== "" && Number.isFinite(value) && Math.abs(value) <= 1e9) setCacheStart(value);
            }} />
          </label>
          <button type="button" className="primary" disabled={busy || !isTauri() || !hasCacheTargetScene || !cacheTargets.length} onClick={pullGarmentCache}>
            {cacheTransferMode === "wrap" ? "Transfer Alembic Animation" : "Replace with Alembic"}
          </button>
          {cacheError && <div className="app-notice md-cache-error" role="alert">
            <strong>{materialMismatch ? "Garment materials could not be matched" : "Alembic garment cache could not be applied"}</strong>
            <div>{cacheError}</div>
            {materialMismatch && <div>Use matching mesh and face-set names in the Alembic, or choose one material for the replacement.</div>}
          </div>}
        </div>}

        {cachePicker && <PrimSelectionPicker
          key={cachePicker}
          open
          graph={garmentCacheTargetGraph(project, nodeId)}
          selection={cachePicker === "Mesh" ? cacheTargets : cacheMaterial ? [cacheMaterial] : []}
          onChange={(paths) => cachePicker === "Mesh" ? setCacheTargets(paths) : setCacheMaterial(paths[0] ?? "")}
          onClose={() => setCachePicker(null)}
          title={cachePicker === "Mesh" ? "Choose garment meshes to replace" : "Choose a replacement material"}
          description={cachePicker === "Mesh" ? "Select the existing meshes to remove from this branch when the Alembic is applied." : "Select one material to apply to every Alembic mesh."}
          selectType={cachePicker}
          single={cachePicker === "Material"}
        />}

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={canUnifyGarmentMaterial && data.mdUnifyMaterial === true}
            disabled={busy || !canUnifyGarmentMaterial}
            onChange={event => {
              onChange({ mdUnifyMaterial: event.currentTarget.checked });
              if (data.mdBridgePath) onGarmentPreview?.(false);
            }}
          />
          Unify garment materials
          <InspectorHint text="For an OBJ already UV-packed onto one shared atlas. Assigns one material to the whole garment using the most-used diffuse-textured fabric, or the most-used fabric when there is no diffuse texture." />
        </label>

        {garmentPath && (
          <button
            className="primary"
            type="button"
            disabled={busy || !isTauri()}
            onClick={pullGarment}
          >
            Pull Garment into Scene
          </button>
        )}

        <details className="node-options">
          <summary>Solidify garment</summary>
          <div className="axis-row">
            <label>
              <span>Thickness (mm) <InspectorHint text="Zero keeps the imported garment surface. Thickness is measured after converting the garment to scene units." /></span>
              <NumberInput
                value={solidify.thicknessMm} min={0} max={1000} step={0.1} disabled={busy}
                onChange={event => changeSolidify({ thicknessMm: Math.min(1000, Math.max(0, Number(event.target.value) || 0)) })}
              />
            </label>
            <label>
              <span>Offset <InspectorHint text="−1 grows inward from the original surface, 0 centers the shell, and +1 grows outward." /></span>
              <NumberInput
                value={solidify.offset} min={-1} max={1} step={0.1} disabled={busy}
                onChange={event => changeSolidify({ offset: Math.min(1, Math.max(-1, Number(event.target.value) || 0)) })}
              />
            </label>
          </div>
          <div className="axis-row">
            <label>
              <span>Edge mode <InspectorHint text="Rim only keeps the outer surface and adds sidewalls along the garment boundary." /></span>
              <select value={solidify.edgeMode} disabled={busy} onChange={event => changeSolidify({ edgeMode: event.target.value as GarmentSolidifySettings["edgeMode"] })}>
                <option value="closed">Fill rim</option>
                <option value="open">Leave open</option>
                <option value="rimOnly">Rim only</option>
              </select>
            </label>
            {solidify.edgeMode !== "open" && (
              <label>
                <span>Rim segments <InspectorHint text="One segment gives a flat rim. Two or more round the edge while keeping the front and back surfaces in place." /></span>
                <NumberInput
                  value={solidify.rimSegments} min={1} max={8} step={1} disabled={busy}
                  onChange={event => changeSolidify({ rimSegments: Math.min(8, Math.max(1, Math.round(Number(event.target.value) || 1))) })}
                />
              </label>
            )}
          </div>
        </details>

        {mdBridge?.scriptPath && (
          <button
            className="app-secondary"
            type="button"
            onClick={() => void copyBridgeScript("send", mdBridge.scriptPath!)}
          >
            {copiedScript === "send"
              ? "Copied Send Garment script ✓"
              : "Copy Send Garment OBJ script"}
          </button>
        )}
        {mdBridge?.alembicScriptPath && <button
          className="app-secondary"
          type="button"
          onClick={() => void copyBridgeScript("send-abc", mdBridge.alembicScriptPath!)}
        >
          {copiedScript === "send-abc" ? "Copied Send Garment Alembic script ✓" : "Copy Send Garment Alembic script"}
        </button>}

        {bridgeFeedback && (
          <p className="app-notice" role="status">
            {bridgeFeedback}
          </p>
        )}
      </section>
    </div>
  );
}
