import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";

function FramePreview({ path, label }: { path: string; label: string }) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    let objectUrl = "";
    invoke<ArrayBuffer>("preview_magi_frame", { path }).then((bytes) => {
      if (!active) return;
      const mime = new Uint8Array(bytes)[0] === 0x89 ? "image/png" : "image/jpeg";
      objectUrl = URL.createObjectURL(new Blob([bytes], { type: mime }));
      setUrl(objectUrl);
    }).catch((failure: unknown) => { if (active) setError(String(failure)); });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);
  if (error) return <p role="alert">{error}</p>;
  return url
    ? <img className="magi-media-preview" src={url} alt={label} onError={() => setError("Could not display this reference frame.")} />
    : <small role="status">Loading preview…</small>;
}

export function MediaFramePicker({ label, path, revision, disabled, onChange, onCapture }: {
  label: string;
  path: string;
  revision: number;
  disabled: boolean;
  onChange: (path: string) => void;
  onCapture: () => Promise<void>;
}) {
  const [error, setError] = useState("");
  const [capturing, setCapturing] = useState(false);
  async function capture() {
    setCapturing(true);
    setError("");
    try {
      await onCapture();
    } catch (failure) {
      setError(String(failure));
    } finally {
      setCapturing(false);
    }
  }
  async function browse() {
    setError("");
    try {
      const file = await open({
        title: `Choose the ${label.toLowerCase()}`,
        defaultPath: path || undefined,
        filters: [{ name: "Reference images", extensions: ["png", "jpg", "jpeg"] }],
      });
      if (typeof file === "string") onChange(file);
    } catch (failure) {
      setError(String(failure));
    }
  }
  return <div className="inspector-stack">
    <label>{label}<input readOnly value={path} placeholder="Optional PNG or JPEG" /></label>
    {path && <FramePreview key={JSON.stringify([path, revision])} path={path} label={label} />}
    <div className="inspector-pair">
      <button type="button" disabled={disabled || capturing} aria-label={`Capture ${label.toLowerCase()}`} onClick={() => void capture()}>
        {capturing ? "Capturing…" : "Capture"}
      </button>
      <button type="button" disabled={disabled || capturing} onClick={() => void browse()}>Browse…</button>
      {path && <button type="button" disabled={disabled || capturing} onClick={() => onChange("")}>Unlink</button>}
    </div>
    {error && <p role="alert">{error}</p>}
  </div>;
}

