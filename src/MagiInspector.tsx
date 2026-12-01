import { isTauri } from "@tauri-apps/api/core";
import { save } from "@tauri-apps/plugin-dialog";
import { useState } from "react";
import { MediaFramePicker } from "./MediaFramePicker";
import type { MagiSettings } from "./fileRegistry";

export const DEFAULT_MAGI_SETTINGS: MagiSettings = {
  prompt: "", duration: 5, ratio: "16:9", generateAudio: true,
};

export type MagiJob = {
  id: string;
  status: string;
  videoUrl: string | null;
  error: string | null;
};

export type MagiRun = { job?: MagiJob; busy?: "Generating" | "Checking" | "Saving"; error?: string };

type Props = {
  settings: MagiSettings;
  firstFrame: string;
  lastFrame: string;
  frameRevision: (path: string) => number;
  savedVideo: string;
  run: MagiRun;
  onChange: (settings: MagiSettings) => void;
  onFrameChange: (frame: "first" | "last", path: string) => void;
  onCapture: (frame: "first" | "last") => Promise<void>;
  onGenerate: () => void;
  onCheck: (id: string) => void;
  onSave: (id: string, path: string) => void;
};

export function MagiInspector({
  settings, firstFrame, lastFrame, frameRevision, savedVideo, run, onChange, onFrameChange, onCapture, onGenerate, onCheck, onSave,
}: Props) {
  const [resumeId, setResumeId] = useState<string | null>(null);
  const [dialogError, setDialogError] = useState("");
  const [failedVideoUrl, setFailedVideoUrl] = useState("");
  const jobId = resumeId ?? run.job?.id ?? "";
  const disabled = !isTauri() || Boolean(run.busy);
  async function saveVideo(id: string) {
    setDialogError("");
    try {
      const path = await save({ defaultPath: `magi-2-${id}.mp4`, filters: [{ name: "MP4 video", extensions: ["mp4"] }] });
      if (typeof path === "string") onSave(id, path);
    } catch (failure) {
      setDialogError(String(failure));
    }
  }
  return <div className="inspector-stack">
    <label>Prompt<textarea rows={4} maxLength={15000} value={settings.prompt}
      onChange={(event) => onChange({ ...settings, prompt: event.target.value })} /></label>
    <div className="inspector-pair">
      <label>Duration
        <select value={settings.duration} onChange={(event) => onChange({ ...settings, duration: Number(event.target.value) })}>
          {Array.from({ length: 27 }, (_, i) => i + 4).map((seconds) => <option key={seconds} value={seconds}>{seconds} s</option>)}
        </select>
      </label>
      <label>Aspect ratio
        <select value={settings.ratio} onChange={(event) => onChange({ ...settings, ratio: event.target.value })}>
          {["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"].map((ratio) => <option key={ratio}>{ratio}</option>)}
        </select>
      </label>
    </div>
    <label><input type="checkbox" checked={settings.generateAudio}
      onChange={(event) => onChange({ ...settings, generateAudio: event.target.checked })} /> Generate audio</label>
    <MediaFramePicker label="First frame" onCapture={() => onCapture("first")} path={firstFrame} revision={frameRevision(firstFrame)} disabled={disabled} onChange={(path) => onFrameChange("first", path)} />
    <MediaFramePicker label="Last frame" onCapture={() => onCapture("last")} path={lastFrame} revision={frameRevision(lastFrame)} disabled={disabled} onChange={(path) => onFrameChange("last", path)} />
    {lastFrame && !firstFrame && <p role="alert">Choose a first frame to use a last frame.</p>}
    <button type="button" disabled={disabled || (!settings.prompt.trim() && !firstFrame) || Boolean(lastFrame && !firstFrame)}
      onClick={() => { setResumeId(null); onGenerate(); }}>Generate 1080p video · est. US${(settings.duration * 0.08).toFixed(2)}</button>
    <label>Sand.ai task ID<input value={jobId} placeholder="Paste a task ID to resume"
      onChange={(event) => setResumeId(event.target.value)} /></label>
    <button type="button" disabled={disabled || !jobId.trim()} onClick={() => {
      setFailedVideoUrl("");
      onCheck(jobId.trim());
    }}>Check status</button>
    {run.busy && <small role="status">{run.busy}…</small>}
    {run.job && <p role="status">Task {run.job.id} · {run.job.status}</p>}
    {run.job?.videoUrl && <div className="inspector-stack">
      <video key={run.job.videoUrl} className="magi-media-preview" src={run.job.videoUrl}
        controls playsInline preload="metadata" aria-label="Generated MAGI-2 video"
        onError={() => setFailedVideoUrl(run.job!.videoUrl!)} />
      {failedVideoUrl === run.job.videoUrl && <p role="alert">Playback could not load. Check status to refresh the video link.</p>}
      <button type="button" disabled={disabled} onClick={() => void saveVideo(run.job!.id)}>Save MP4…</button>
    </div>}
    {savedVideo && <label>Saved video<input readOnly value={savedVideo} /></label>}
    {(dialogError || run.error || run.job?.error) && <p role="alert">{dialogError || run.error || run.job?.error}</p>}
  </div>;
}
