import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { InspectorHint } from "./InspectorHint";
import { NumberInput } from "./NumberInput";
import { OperationProgress } from "./OperationProgress";
import type { Data, GarmentSolidifySettings, StoredProject } from "./fileRegistry";

const defaultSolidify: GarmentSolidifySettings = { thicknessMm: 0, offset: -1, edgeMode: "closed", rimSegments: 1 };

interface MdBridgeStatus {
  available: boolean;
  bridgeDir: string;
  scriptPath: string;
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
  nodeId,
  data,
  onChange,
  onGarmentPreview,
  onConfigure,
  onStatus,
}: {
  project: StoredProject;
  projectName: string;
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
  const [copiedScript, setCopiedScript] = useState<"send" | "pull" | "abc" | null>(
    null,
  );
  const bridgeGarmentPath = mdBridge?.available ? mdBridge.exportPath : undefined;
  const garmentPath = data.mdBridgePath || bridgeGarmentPath;
  const canUnifyGarmentMaterial = !garmentPath || /\.obj$/i.test(garmentPath);
  const solidify = data.mdSolidify ?? defaultSolidify;

  function changeSolidify(patch: Partial<GarmentSolidifySettings>) {
    onChange({ mdSolidify: { ...solidify, ...patch } });
    if (data.mdBridgePath) onGarmentPreview?.(false);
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

  async function copyBridgeScript(kind: "send" | "pull" | "abc", text: string) {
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

  async function run(action: () => Promise<void>, label = "") {
    setBusy(true);
    setBusyLabel(label);
    setExportProgress({});
    try {
      await action();
    } catch (error) {
      const msg = String(error);
      setBridgeFeedback(msg);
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
    const patch: Partial<Data> = { mdBridgePath: path };
    if (!data.nativeProject && nativeProject && /\.(zprj|zpac)$/i.test(nativeProject)) {
      patch.nativeProject = nativeProject;
    }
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
    if (typeof selected === "string" && selected) linkGarment(selected);
  }

  function pullGarment() {
    if (data.mdBridgePath) {
      onGarmentPreview?.(true);
      const msg = `Reloading ${data.mdBridgePath.split(/[\\/]/).pop()}.`;
      setBridgeFeedback(msg);
      onStatus(msg);
    } else if (bridgeGarmentPath) {
      linkGarment(bridgeGarmentPath, mdBridge?.projectPath);
    }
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
              (mdBridge?.handoffAbcAvailable || mdBridge?.handoffAvailable ? "ready" : "")
            }
          >
            {mdBridge?.handoffAbcAvailable || mdBridge?.handoffAvailable
              ? "Prepared"
              : "Not sent"}
          </span>
        </div>

        {mdBridge?.handoffAbcAvailable && mdBridge.handoffAbcPath && (
          <div className="app-file" title={mdBridge.handoffAbcPath}>
            <span className="app-file-kind">Pose ramp (0→30f)</span>
            <strong>{mdBridge.handoffAbcPath.split(/[\\/]/).pop()}</strong>
            <button
              type="button"
              className="app-text-action"
              onClick={() => void copyBridgeScript("abc", mdBridge.handoffAbcPath!)}
            >
              {copiedScript === "abc" ? "Copied ✓" : "Copy path"}
            </button>
          </div>
        )}
        {mdBridge?.handoffAvailable && mdBridge.handoffPath && (
          <div className="app-file" title={mdBridge.handoffPath}>
            <span className="app-file-kind">Static avatar (.obj)</span>
            <strong>{mdBridge.handoffPath.split(/[\\/]/).pop()}</strong>
          </div>
        )}

        <button
          className="primary"
          type="button"
          disabled={busy || !isTauri()}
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
              });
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
          disabled={busy || !isTauri()}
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
              });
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
            <span className={"app-state " + (data.mdBridgePath ? "ready" : "")}>
              {data.mdBridgePath ? "Active" : mdBridge?.available ? "Ready" : "Waiting"}
            </span>
          </div>
        </div>

        {data.mdBridgePath && (
          <div className="app-file" title={data.mdBridgePath}>
            <span className="app-file-kind">Active MD garment</span>
            <strong>{data.mdBridgePath.split(/[\\/]/).pop()}</strong>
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
          className={data.mdBridgePath ? "app-secondary" : "primary"}
          type="button"
          disabled={busy || !isTauri()}
          onClick={() => void run(browseGarment)}
        >
          {data.mdBridgePath ? "Change Garment…" : "Choose Garment…"}
        </button>

        {!data.mdBridgePath && (
          bridgeGarmentPath ? (
            <div className="app-file" title={bridgeGarmentPath}>
              <span className="app-file-kind">
                Bridge export · {mdBridge?.projectName || "MD"}
              </span>
              <strong>{bridgeGarmentPath.split(/[\\/]/).pop()}</strong>
            </div>
          ) : <p className="hint">No MD bridge export detected.</p>
        )}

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
            onClick={() => void copyBridgeScript("send", mdBridge.scriptPath)}
          >
            {copiedScript === "send"
              ? "Copied Send Garment script ✓"
              : "Copy Send Garment script"}
          </button>
        )}

        {bridgeFeedback && (
          <p className="app-notice" role="status">
            {bridgeFeedback}
          </p>
        )}
      </section>
    </div>
  );
}
