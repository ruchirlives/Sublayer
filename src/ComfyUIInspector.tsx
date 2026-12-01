import { invoke, isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { MediaFramePicker } from "./MediaFramePicker";
import type { ComfyInputTarget } from "./fileRegistry";

export const DEFAULT_COMFY_API_URL = "http://127.0.0.1:8188";

export type ComfyJob = {
  id: string;
  name: string;
  apiUrl: string;
  statusUrl: string;
  status: string;
  outputs: ComfyOutput[];
  error: string | null;
};

type ComfyOutput = { name: string; mime: string | null; url: string | null; temporary: boolean };
type WorkflowInputOption = ComfyInputTarget & { label: string };
type WorkflowInputs = { first: WorkflowInputOption[]; last: WorkflowInputOption[]; prompts: WorkflowInputOption[] };

function inputTargetKey(target: ComfyInputTarget) {
  return JSON.stringify([target.nodeId, target.input]);
}

function WorkflowInputPicker({ label, options, target, disabled, onChange, automaticLabel = "Automatic" }: {
  label: string;
  options: WorkflowInputOption[];
  target?: ComfyInputTarget | null;
  disabled: boolean;
  automaticLabel?: string;
  onChange: (target: ComfyInputTarget | null) => void;
}) {
  if (!options.length && !target) return null;
  const chosen = target ? inputTargetKey(target) : "";
  const missing = target && !options.some(option => inputTargetKey(option) === chosen);
  return <label>{label}
    <select disabled={disabled} value={chosen} onChange={(event) => {
      const option = options.find(item => inputTargetKey(item) === event.target.value);
      onChange(option ? { nodeId: option.nodeId, input: option.input } : null);
    }}>
      <option value="">{automaticLabel}</option>
      {missing && <option value={chosen} disabled>Previously selected input is unavailable</option>}
      {options.map(option => <option key={inputTargetKey(option)} value={inputTargetKey(option)}>{option.label}</option>)}
    </select>
  </label>;
}

export type ComfyRun = { busy?: boolean; job?: ComfyJob; error?: string; checkFailures?: number };

export function isComfyJobActive(job?: ComfyJob) {
  return job && ["Queued", "Running", "Queued or running", "Canceling"].includes(job.status);
}

export function ComfyOutputPreview({ apiUrl, output }: { apiUrl: string; output: ComfyOutput }) {
  const { name, mime, url } = output;
  const [src, setSrc] = useState("");
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);

  useEffect(() => {
    if (!mime || !url) return;
    let active = true;
    let objectUrl = "";
    invoke<ArrayBuffer>("preview_comfy_output", { apiUrl, url }).then((data) => {
      if (!active) return;
      const bytes = new Uint8Array(data);
      if (bytes[0] === 0) {
        setSrc(new TextDecoder().decode(bytes.subarray(1)));
      } else if (bytes[0] === 1) {
        objectUrl = URL.createObjectURL(new Blob([bytes.subarray(1)], { type: mime }));
        setSrc(objectUrl);
      } else {
        setError("ComfyUI returned an unreadable preview.");
      }
    }).catch((failure: unknown) => { if (active) setError(String(failure)); });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [apiUrl, mime, url, reload]);

  const playbackError = () => setError("Could not display this output.");
  return <figure className="comfy-output inspector-stack">
    <figcaption>{name}</figcaption>
    {error ? <>
      <span role="alert">{error}</span>
      <button type="button" onClick={() => { setError(""); setSrc(""); setReload(value => value + 1); }}>
        Reload preview
      </button>
    </> : url && (src
      ? mime?.startsWith("image/") ? <img className="magi-media-preview" src={src} alt={name} onError={playbackError} />
        : mime?.startsWith("video/") ? <video className="magi-media-preview" src={src} controls playsInline
          preload="metadata" aria-label={name} onError={playbackError} />
          : <audio src={src} controls preload="metadata" aria-label={name} onError={playbackError} />
      : <small role="status">Loading preview…</small>)}
  </figure>;
}

type Props = {
  apiUrl: string;
  workflowPath: string;
  prompt: string;
  promptTarget?: ComfyInputTarget | null;
  firstFrame: string;
  lastFrame: string;
  frameRevision: (path: string) => number;
  firstTarget?: ComfyInputTarget | null;
  lastTarget?: ComfyInputTarget | null;
  run: ComfyRun;
  onUrlChange: (url: string) => void;
  onWorkflowChange: (path: string) => void;
  onPromptChange: (prompt: string) => void;
  onPromptTargetChange: (target: ComfyInputTarget | null) => void;
  onFrameChange: (frame: "first" | "last", path: string) => void;
  onTargetChange: (frame: "first" | "last", target: ComfyInputTarget | null) => void;
  onCapture: (frame: "first" | "last") => Promise<void>;
  onQueue: () => void;
  onCheck: () => void;
  onViewCanvas?: () => void;
};

export function ComfyUIInspector({
  apiUrl, workflowPath, prompt, promptTarget, firstFrame, lastFrame, frameRevision, firstTarget, lastTarget, run,
  onUrlChange, onWorkflowChange, onPromptChange, onPromptTargetChange,
  onFrameChange, onTargetChange, onCapture, onQueue, onCheck, onViewCanvas,
}: Props) {
  const [browseError, setBrowseError] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const [inspection, setInspection] = useState<{ path: string; inputs?: WorkflowInputs; error?: string }>();
  const current = inspection?.path === workflowPath ? inspection : undefined;
  const prompts = current?.inputs?.prompts;
  const promptIssue = prompt.trim() && prompts && (
    prompts.length === 0 ? "No editable prompt input was found in this workflow."
      : !promptTarget && prompts.length > 1 ? "Choose which workflow input receives this prompt."
      : promptTarget && !prompts.some(input => inputTargetKey(input) === inputTargetKey(promptTarget))
        ? "Choose an available prompt input."
        : ""
  );
  useEffect(() => {
    if (!isTauri() || !workflowPath) return;
    let active = true;
    invoke<WorkflowInputs>("inspect_comfy_workflow", { path: workflowPath }).then((inputs) => {
      if (active) setInspection({ path: workflowPath, inputs });
    }).catch((error: unknown) => {
      if (active) setInspection({ path: workflowPath, error: String(error) });
    });
    return () => { active = false; };
  }, [workflowPath]);

  async function browse() {
    setBrowseError("");
    setBrowsing(true);
    try {
      const path = await open({
        title: "Select a ComfyUI API workflow",
        filters: [{ name: "Workflow JSON", extensions: ["json"] }],
        defaultPath: workflowPath || undefined,
      });
      if (typeof path !== "string") return;
      const inputs = await invoke<WorkflowInputs>("inspect_comfy_workflow", { path });
      setInspection({ path, inputs });
      onWorkflowChange(path);
    } catch (error) {
      setBrowseError(String(error));
    } finally {
      setBrowsing(false);
    }
  }

  return (
    <div className="inspector-stack">
      <label>
        ComfyUI API URL
        <input type="url" value={apiUrl} placeholder={DEFAULT_COMFY_API_URL}
          onChange={(event) => onUrlChange(event.target.value)} />
      </label>
      <label>
        Workflow JSON
        <input readOnly value={workflowPath} placeholder="Select an Export (API) JSON file" />
      </label>
      <div className="inspector-pair">
        <button type="button" disabled={!isTauri() || browsing || run.busy} onClick={() => void browse()}>Browse…</button>
        {workflowPath && <button type="button" disabled={browsing || run.busy} onClick={() => {
          setBrowseError("");
          onWorkflowChange("");
        }}>Unlink</button>}
      </div>
      {workflowPath && <label>Prompt
        <textarea rows={4} value={prompt} placeholder="Leave blank to use the workflow prompt"
          onChange={(event) => onPromptChange(event.target.value)} />
      </label>}
      {prompts && (prompts.length > 1 || promptTarget) && (
        <WorkflowInputPicker label="Prompt workflow input" options={prompts} target={promptTarget}
          disabled={Boolean(run.busy)} onChange={onPromptTargetChange}
          automaticLabel={prompts.length > 1 ? "Select an input" : "Automatic"} />
      )}
      {promptIssue && <small role="status">{promptIssue}</small>}
      <MediaFramePicker label="First frame" path={firstFrame} revision={frameRevision(firstFrame)} disabled={!isTauri() || Boolean(run.busy)}
        onChange={(path) => onFrameChange("first", path)} onCapture={() => onCapture("first")} />
      {current?.inputs && <WorkflowInputPicker label="First-frame workflow input" options={current.inputs.first}
        target={firstTarget} disabled={Boolean(run.busy)} onChange={(target) => onTargetChange("first", target)} />}
      <MediaFramePicker label="Last frame" path={lastFrame} revision={frameRevision(lastFrame)} disabled={!isTauri() || Boolean(run.busy)}
        onChange={(path) => onFrameChange("last", path)} onCapture={() => onCapture("last")} />
      {current?.inputs && <WorkflowInputPicker label="Last-frame workflow input" options={current.inputs.last}
        target={lastTarget} disabled={Boolean(run.busy)} onChange={(target) => onTargetChange("last", target)} />}
      <p className="hint">Partner workflows such as MAGI‑2 can use Comfy credits when queued.</p>
      <div className="inspector-pair">
        <button type="button" disabled={!isTauri() || browsing || run.busy || !apiUrl.trim() || !workflowPath || Boolean(promptIssue)} onClick={onQueue}>
          Queue workflow
        </button>
        {run.job && <button type="button" disabled={run.busy} onClick={onCheck}>Check status</button>}
      </div>
      <div role="status">
        {run.busy && <p>Contacting ComfyUI…</p>}
        {run.job && <>
          <p>{run.job.status} · {run.job.name}</p>
          <small>Job <code>{run.job.id}</code></small>
          {run.job.status === "Completed" && !run.job.outputs.length && <p>No media files were reported by this workflow.</p>}
        </>}
      </div>
      {onViewCanvas && <button type="button" onClick={onViewCanvas}>View image in canvas</button>}
      {run.job?.outputs.map((output, i) => <ComfyOutputPreview key={`${run.job!.id}:${output.url ?? output.name}:${i}`}
        apiUrl={run.job!.apiUrl} output={output} />)}
      {(browseError || current?.error || run.error || run.job?.error) &&
        <p role="alert">{browseError || current?.error || run.error || run.job?.error}</p>}
    </div>
  );
}
