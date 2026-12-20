import { useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { InspectorHint } from "./InspectorHint";
import { OperationProgress } from "./OperationProgress";
import { HandoffSelection } from "./HandoffSelection";
import { graphPreview, type Data, type StoredProject } from "./fileRegistry";

export function ZBrushInspector({
  project,
  projectName,
  projectDir,
  nodeId,
  data,
  onChange,
  onSculptPreview,
  onStatus,
}: {
  project: StoredProject;
  projectName: string;
  projectDir?: string;
  nodeId: string;
  data: Data;
  onChange: (patch: Partial<Data>) => void;
  onSculptPreview?: (reload: boolean) => void;
  onStatus: (message: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState("");
  const [lastExportedPath, setLastExportedPath] = useState("");
  const [feedback, setFeedback] = useState("");
  const [copied, setCopied] = useState(false);

  const activeGozPath = data.zbrushGozPath || "";
  const exportPath = lastExportedPath || activeGozPath;

  async function run(task: () => Promise<void>, label: string) {
    setBusy(true);
    setBusyLabel(label);
    try {
      await task();
    } catch (error) {
      const msg = String(error);
      setFeedback(msg);
      onStatus(msg);
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function copyPath(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      onStatus(text);
    }
  }

  async function sendToZBrush(customDestination?: string) {
    await run(async () => {
      const safeBase = (projectName + "_" + data.label)
        .replace(/[<>:"/\\|?*\x00-\x1f]/g, "_")
        .replace(/[. ]+$/g, "");
      const defaultDest = projectDir ? `${projectDir}/${safeBase}.goz` : null;
      const res = await invoke<{
        gozPath: string;
        bridgeDir: string;
        meshCount: number;
        primMap: Record<string, string>;
      }>("send_to_zbrush_goz", {
        project,
        nodeId,
        baseName: `${projectName}_${data.label}`,
        destination: customDestination ?? defaultDest,
      });
      setLastExportedPath(res.gozPath);
      onChange({ zbrushPrimMap: res.primMap });
      const file = res.gozPath.split(/[\\/]/).pop();
      const msg =
        res.meshCount > 1
          ? `Exported ${res.meshCount} SubTools to ZBrush (${file}). Use GoZ All in ZBrush to send them back, then click Pull sculpted .goz.`
          : `Exported ${file} (1 mesh). Sculpt in ZBrush, then click Pull sculpted .goz.`;
      setFeedback(msg);
      onStatus(msg);
    }, "Exporting GoZ for ZBrush...");
  }

  async function browseAndPullGoz() {
    if (!isTauri()) return;
    const { open } = await import("@tauri-apps/plugin-dialog");
    const picked = await open({
      multiple: false,
      title: "Choose sculpted ZBrush GoZ (.goz)",
      filters: [{ name: "ZBrush GoZ", extensions: ["goz"] }],
    });
    if (typeof picked === "string" && picked) {
      onChange({ zbrushGozPath: picked });
      onSculptPreview?.(true);
      const file = picked.split(/[\\/]/).pop();
      const msg = `Pulled sculpted mesh overlay from ${file}.`;
      setFeedback(msg);
      onStatus(msg);
    }
  }

  async function pullExportedGoz() {
    if (!exportPath) return;
    await run(async () => {
      const res = await invoke<{
        synced: boolean;
        syncedPath: string;
        matchedSubtools: string[];
        missingSubtools: string[];
        warning: string | null;
      }>("sync_zbrush_goz_from_default", {
        destPath: exportPath,
        subtoolNames: Object.keys(data.zbrushPrimMap || {}),
      });
      const finalPath = res.syncedPath || exportPath;
      setLastExportedPath(finalPath);
      onChange({ zbrushGozPath: finalPath });
      onSculptPreview?.(true);
      const file = finalPath.split(/[\\/]/).pop();
      const namesPreview =
        res.matchedSubtools.length > 0
          ? ` [${res.matchedSubtools.join(", ")}]`
          : "";
      const msg = res.synced
        ? res.warning
          ? `Synced ${res.matchedSubtools.length} SubTool(s)${namesPreview} into ${file}. Warning: ${res.warning}`
          : `Synced ${res.matchedSubtools.length} SubTool(s)${namesPreview} from ZBrush into ${file} and reloaded overlay.`
        : res.warning
          ? `Warning: ${res.warning}`
          : `Reloaded sculpted mesh overlay from ${file}.`;
      setFeedback(msg);
      onStatus(msg);
    }, "Pulling sculpted GoZ from ZBrush...");
  }

  return (
    <div className="native-project-panel compact-native">
      <section className="coordinate-panel app-workflow-step">
        {busy && <OperationProgress label={busyLabel || "Working..."} />}
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">01</span> Send to ZBrush (GoZ)
            <InspectorHint text="Export selected upstream meshes as a binary .goz file. Sculpt in ZBrush (even overwriting the same .goz file via GoZ), then pull it back as a non-destructive overlay." />
          </h3>
          <span className={"app-state " + (exportPath ? "ready" : "")}>
            {exportPath ? "Exported" : "Not sent"}
          </span>
        </div>

        <HandoffSelection
          graph={graphPreview(project, nodeId, true)}
          selection={data.handoffSelection}
          onChange={(handoffSelection) => onChange({ handoffSelection })}
          disabled={busy}
        />

        {exportPath && (
          <div className="app-file" title={exportPath}>
            <span className="app-file-kind">GoZ exchange file</span>
            <strong>{exportPath.split(/[\\/]/).pop()}</strong>
            <button
              type="button"
              className="app-text-action"
              onClick={() => void copyPath(exportPath)}
            >
              {copied ? "Copied ✓" : "Copy path"}
            </button>
          </div>
        )}

        <button
          className="primary"
          type="button"
          disabled={busy || !isTauri()}
          onClick={() => void sendToZBrush()}
        >
          Send to ZBrush (.goz)
        </button>
        <button
          className="app-secondary"
          type="button"
          disabled={busy || !isTauri()}
          onClick={async () => {
            const { save } = await import("@tauri-apps/plugin-dialog");
            const safeBase = (projectName + "_" + data.label)
              .replace(/[<>:"/\\|?*\x00-\x1f]/g, "_")
              .replace(/[. ]+$/g, "");
            const dest = await save({
              title: "Export ZBrush GoZ to folder",
              defaultPath: `${safeBase}.goz`,
              filters: [{ name: "ZBrush GoZ", extensions: ["goz"] }],
            });
            if (dest) await sendToZBrush(dest);
          }}
        >
          Export .goz to custom path…
        </button>
        <button
          className="app-secondary"
          type="button"
          disabled={!isTauri()}
          onClick={() => void invoke("open_zbrush_bridge_folder", { dir: projectDir || null })}
        >
          {projectDir ? "Open Project Folder" : "Open ZBrush Bridge Folder"}
        </button>
      </section>

      <section className="coordinate-panel app-workflow-step">
        <div className="app-section-heading">
          <h3>
            <span className="app-step-number">02</span> Pull Sculpted Overlay
            <InspectorHint text="Applies the sculpted .goz meshes non-destructively over the live upstream USD stage in an anonymous layer, preserving materials, UVs, and unselected prims." />
          </h3>
          <span className={"app-state " + (activeGozPath ? "ready" : "")}>
            {activeGozPath ? "Active" : "None"}
          </span>
        </div>

        {activeGozPath && (
          <div className="app-file" title={activeGozPath}>
            <span className="app-file-kind">Active sculpted overlay</span>
            <strong>{activeGozPath.split(/[\\/]/).pop()}</strong>
          </div>
        )}

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={Boolean(data.zbrushImportUvs)}
            disabled={busy}
            onChange={(e) => onChange({ zbrushImportUvs: e.target.checked })}
          />
          <span>Import UVs from GoZ</span>
        </label>
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={Boolean(data.zbrushImportMask)}
            disabled={busy}
            onChange={(e) => onChange({ zbrushImportMask: e.target.checked })}
          />
          <span>Import ZBrush mask (for Cache Sculptor)</span>
        </label>

        {exportPath && (
          <button
            className="primary"
            type="button"
            disabled={busy || !isTauri()}
            onClick={() => void pullExportedGoz()}
          >
            {activeGozPath ? "Reload sculpted .goz" : "Pull sculpted .goz"}
          </button>
        )}
        <button
          className="app-secondary"
          type="button"
          disabled={busy || !isTauri()}
          onClick={() => void browseAndPullGoz()}
        >
          Browse sculpted .goz…
        </button>
        {activeGozPath && (
          <button
            className="app-secondary"
            type="button"
            disabled={busy}
            onClick={() => {
              onChange({ zbrushGozPath: "" });
              setFeedback("Cleared ZBrush sculpted overlay; showing upstream scene.");
              onStatus("Cleared ZBrush sculpted overlay.");
            }}
          >
            Clear sculpted overlay
          </button>
        )}
        {feedback && <p className="hint" role="status">{feedback}</p>}
      </section>
    </div>
  );
}
