import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { InspectorHint } from "./InspectorHint";
import { OperationProgress } from "./OperationProgress";
import type { Data, StoredProject } from "./fileRegistry";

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
  onMdBridgePulled,
  onConfigure,
  onStatus,
}: {
  project: StoredProject;
  projectName: string;
  nodeId: string;
  data: Data;
  onChange: (patch: Partial<Data>) => void;
  onMdBridgePulled?: () => void;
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
            <InspectorHint text="Export your simulated garment as garment.abc or garment.obj into the MD Bridge folder (or run sublayer_send_garment.py), then click Pull Garment into Scene." />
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

        {mdBridge?.available && mdBridge.exportPath ? (
          <>
            <div className="app-file" title={mdBridge.exportPath}>
              <span className="app-file-kind">
                Bridge export · {mdBridge.projectName || "MD"}
              </span>
              <strong>{mdBridge.exportPath.split(/[\\/]/).pop()}</strong>
            </div>
            <button
              className="primary"
              type="button"
              disabled={busy || !isTauri()}
              onClick={() => {
                const patch: Partial<Data> = {
                  mdBridgePath: mdBridge.exportPath!,
                };
                if (
                  !data.nativeProject &&
                  mdBridge.projectPath &&
                  /\.(zprj|zpac)$/i.test(mdBridge.projectPath)
                ) {
                  patch.nativeProject = mdBridge.projectPath;
                }
                onChange(patch);
                onMdBridgePulled?.();
                const fileName =
                  mdBridge.exportPath!.split(/[\\/]/).pop() || "garment";
                const msg = `Pulled ${fileName} into scene output (combined with upstream avatar, mm → m).`;
                setBridgeFeedback(msg);
                onStatus(msg);
              }}
            >
              Pull Garment into Scene
            </button>
          </>
        ) : (
          <p className="hint">
            No MD bridge export yet. Export <code>garment.abc</code> /{" "}
            <code>garment.obj</code> to the bridge folder, or run{" "}
            <code>sublayer_send_garment.py</code> in MD.
          </p>
        )}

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
