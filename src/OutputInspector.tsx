import { CanvasReferenceSelect } from "./CanvasReferencePicker";
import { useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";

export interface OutputSettings {
  name: string;
  directory: string;
  format: "png" | "jpg" | "exr";
  mode: "single" | "sequence";
  frameStart: number;
  frameEnd: number;
  frameStep: number;
  framePadding: number;
  width: number;
  height: number;
  jpgQuality: number;
  exrPasses: string[];
  upsertSequence: boolean;
  renderer: string;
  rtxMode: "pathTracing" | "realtime";
  samples: number;
  cameraNodeId: string;
  hybridEnabled?: boolean;
}

export const DEFAULT_OUTPUT_SETTINGS: OutputSettings = {
  name: "render",
  directory: "",
  format: "png",
  mode: "single",
  frameStart: 1,
  frameEnd: 100,
  frameStep: 1,
  framePadding: 4,
  width: 1920,
  height: 1080,
  jpgQuality: 92,
  exrPasses: ["color"],
  upsertSequence: true,
  renderer: "active",
  rtxMode: "pathTracing",
  samples: 64,
  cameraNodeId: "",
  hybridEnabled: false,
};

export interface RenderOutputResult {
  filesWritten: string[];
  framesCreated: number[];
  framesUpdated: number[];
  framesPreserved: number[];
  format: string;
  passes: string[];
}

interface OutputInspectorProps {
  settings: OutputSettings;
  activeRenderer?: string;
  cameraNodes?: { id: string; label: string }[];
  onChange: (next: OutputSettings) => void;
  onRender: (overrideSettings?: OutputSettings) => Promise<RenderOutputResult | null>;
}

const EXR_PASS_OPTIONS = [
  { id: "color", label: "Color (RGBA)" },
  { id: "depth", label: "Depth (Z)" },
  { id: "normal", label: "Normal (XYZ)" },
];

export function OutputInspector({ settings, activeRenderer, cameraNodes = [], onChange, onRender }: OutputInspectorProps) {
  const [rendering, setRendering] = useState(false);
  const [progress, setProgress] = useState<{ current: number; total: number; frame?: number } | null>(null);
  const [lastResult, setLastResult] = useState<RenderOutputResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef(false);

  const s = { ...DEFAULT_OUTPUT_SETTINGS, ...settings };
  const outputRenderer = s.renderer === "active" ? activeRenderer : s.renderer;
  const usesSampleBudget = outputRenderer === "OmniverseRTX" && s.rtxMode === "pathTracing";
  const update = (patch: Partial<OutputSettings>) => onChange({ ...s, ...patch });

  const browseDirectory = async () => {
    const selected = await open({
      directory: true,
      multiple: false,
      title: "Select output folder",
      defaultPath: s.directory || undefined,
    });
    if (typeof selected === "string" && selected) {
      update({ directory: selected });
    }
  };

  const togglePass = (passId: string) => {
    const current = s.exrPasses.length ? s.exrPasses : ["color"];
    const exists = current.includes(passId);
    const next = exists ? current.filter((p) => p !== passId) : [...current, passId];
    if (next.length > 0) {
      update({ exrPasses: next });
    }
  };

  const handleRender = async () => {
    setRendering(true);
    setError(null);
    cancelRef.current = false;
    try {
      if (s.mode === "sequence") {
        const step = Math.max(1, s.frameStep);
        const frames: number[] = [];
        for (let f = s.frameStart; f <= s.frameEnd; f += step) {
          frames.push(f);
        }
        const agg: RenderOutputResult = {
          filesWritten: [],
          framesCreated: [],
          framesUpdated: [],
          framesPreserved: [],
          format: s.format,
          passes: s.format === "exr" ? s.exrPasses : ["color"],
        };
        for (let i = 0; i < frames.length; i++) {
          if (cancelRef.current) {
            setError(`Cancelled after ${i} of ${frames.length} frame(s).`);
            break;
          }
          const f = frames[i];
          setProgress({ current: i + 1, total: frames.length, frame: f });
          const res = await onRender({
            ...s,
            frameStart: f,
            frameEnd: f,
            frameStep: 1,
          });
          if (res) {
            agg.filesWritten.push(...res.filesWritten);
            agg.framesCreated.push(...res.framesCreated);
            agg.framesUpdated.push(...res.framesUpdated);
            agg.framesPreserved = res.framesPreserved;
          }
        }
        setLastResult(agg);
      } else {
        setProgress({ current: 0, total: 1 });
        const res = await onRender(s);
        if (res) {
          setLastResult(res);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRendering(false);
      setProgress(null);
    }
  };

  const previewPattern =
    s.mode === "sequence"
      ? `${s.name || "render"}.${String(s.frameStart).padStart(s.framePadding, "0")}.${s.format}`
      : `${s.name || "render"}.${s.format}`;

  return (
    <div className="output-inspector inspector-stack">
      <label>
        Name
        <input
          type="text"
          placeholder="render"
          value={s.name}
          onChange={(e) => update({ name: e.target.value })}
        />
      </label>

      <label>
        Output folder
        <div style={{ display: "flex", gap: "6px" }}>
          <input
            type="text"
            placeholder="C:\Renders\shot01"
            value={s.directory}
            onChange={(e) => update({ directory: e.target.value })}
            style={{ flex: 1 }}
          />
          <button type="button" onClick={() => void browseDirectory()}>
            Browse...
          </button>
        </div>
      </label>

      <div className="inspector-pair">
        <label>
          Renderer
          <select
            value={s.renderer}
            onChange={(e) => update({ renderer: e.target.value })}
          >
            <option value="active">Active ({activeRenderer || "Viewport"})</option>
            <option value="OmniverseRTX">Omniverse RTX</option>
            <option value="HdAuroraRendererPlugin">Autodesk Aurora</option>
            <option value="HdStormRendererPlugin">Hydra Storm</option>
          </select>
        </label>
        <label title={usesSampleBudget ? "Total path-traced samples per pixel before saving each frame" : "Custom sample counts are available with RTX Path Tracing"}>
          Samples
          <input
            type="number"
            min={1}
            max={4096}
            disabled={!usesSampleBudget}
            value={s.samples}
            onChange={(e) => update({ samples: Math.max(1, Number(e.target.value) || 64) })}
          />
        </label>
      </div>

      {(s.renderer === "OmniverseRTX" || (s.renderer === "active" && activeRenderer === "OmniverseRTX")) && (
        <label>
          RTX Mode
          <select
            value={s.rtxMode}
            onChange={(e) => update({ rtxMode: e.target.value as OutputSettings["rtxMode"] })}
          >
            <option value="pathTracing">Path Tracing</option>
            <option value="realtime">Real-Time</option>
          </select>
        </label>
      )}

      <label>
        Camera
        <CanvasReferenceSelect kind="node"
          title={s.cameraNodeId}
          value={s.cameraNodeId}
          onValueChange={path => update({ cameraNodeId: path })}
        >
          <option value="">Viewport Camera</option>
          {cameraNodes.map((c) => (
            <option key={c.id} value={c.id}>
              {c.label}
            </option>
          ))}
        </CanvasReferenceSelect>
      </label>

      <div className="inspector-pair">
        <label>
          Format
          <select
            value={s.format}
            onChange={(e) => update({ format: e.target.value as OutputSettings["format"] })}
          >
            <option value="png">PNG</option>
            <option value="jpg">JPG</option>
            <option value="exr">EXR (Multi-Pass)</option>
          </select>
        </label>
        <label>
          Mode
          <select
            value={s.mode}
            onChange={(e) => update({ mode: e.target.value as OutputSettings["mode"] })}
          >
            <option value="single">Single Image</option>
            <option value="sequence">Image Sequence</option>
          </select>
        </label>
      </div>

      {s.format === "jpg" && (
        <label>
          JPG Quality ({s.jpgQuality}%)
          <input
            type="range"
            min={1}
            max={100}
            value={s.jpgQuality}
            onChange={(e) => update({ jpgQuality: Number(e.target.value) })}
          />
        </label>
      )}

      {s.format === "exr" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
          <span className="field-label">EXR Passes</span>
          <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
            {EXR_PASS_OPTIONS.map((p) => (
              <label key={p.id} style={{ display: "flex", alignItems: "center", gap: "4px", fontSize: "12px" }}>
                <input
                  type="checkbox"
                  checked={s.exrPasses.includes(p.id)}
                  onChange={() => togglePass(p.id)}
                />
                {p.label}
              </label>
            ))}
          </div>
        </div>
      )}

      <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px" }}>
        <input
          type="checkbox"
          checked={Boolean(s.hybridEnabled)}
          onChange={(e) => update({ hybridEnabled: e.target.checked })}
        />
        <span>Hybrid View (Beauty + Clay + Wireframe)</span>
      </label>
      {s.hybridEnabled && (
        <p className="hint" style={{ margin: 0 }}>
          Renders using the viewport&apos;s current Hybrid blend settings &amp; surface dots (RTX Clay in RTX mode, Storm Clay in Storm mode).
        </p>
      )}

      <div className="inspector-pair">
        <label>
          Width
          <input
            type="number"
            min={1}
            max={8192}
            value={s.width}
            onChange={(e) => update({ width: Math.max(1, Number(e.target.value) || 1920) })}
          />
        </label>
        <label>
          Height
          <input
            type="number"
            min={1}
            max={8192}
            value={s.height}
            onChange={(e) => update({ height: Math.max(1, Number(e.target.value) || 1080) })}
          />
        </label>
      </div>

      {s.mode === "sequence" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
          <div className="inspector-vector">
            <label>
              Start
              <input
                type="number"
                value={s.frameStart}
                onChange={(e) => update({ frameStart: Number(e.target.value) || 0 })}
              />
            </label>
            <label>
              End
              <input
                type="number"
                value={s.frameEnd}
                onChange={(e) => update({ frameEnd: Number(e.target.value) || 0 })}
              />
            </label>
            <label>
              Step
              <input
                type="number"
                min={1}
                value={s.frameStep}
                onChange={(e) => update({ frameStep: Math.max(1, Number(e.target.value) || 1) })}
              />
            </label>
            <label>
              Pad
              <input
                type="number"
                min={1}
                max={8}
                value={s.framePadding}
                onChange={(e) => update({ framePadding: Math.max(1, Math.min(8, Number(e.target.value) || 4)) })}
              />
            </label>
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px" }}>
            <input
              type="checkbox"
              checked={s.upsertSequence}
              onChange={(e) => update({ upsertSequence: e.target.checked })}
            />
            Upsert into existing sequence (update range, preserve other frames)
          </label>
        </div>
      )}

      <p className="hint" style={{ margin: 0 }}>
        Output: <code>{previewPattern}</code>
      </p>

      <div style={{ display: "flex", gap: "6px" }}>
        <button
          type="button"
          style={{ flex: 1 }}
          disabled={rendering || !s.directory.trim() || !s.name.trim()}
          onClick={() => void handleRender()}
        >
          {rendering ? "Rendering..." : s.mode === "sequence" ? "Render Sequence" : "Render Image"}
        </button>
        {rendering && (
          <button
            type="button"
            onClick={() => {
              cancelRef.current = true;
            }}
          >
            Cancel
          </button>
        )}
      </div>

      {rendering && progress && (
        <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
          <progress
            value={progress.total > 1 ? progress.current : undefined}
            max={progress.total > 1 ? progress.total : undefined}
            style={{ width: "100%" }}
          />
          <span className="hint" style={{ margin: 0 }}>
            {progress.total > 1
              ? `Rendering frame ${progress.frame} (${progress.current}/${progress.total})...`
              : "Rendering image..."}
          </span>
        </div>
      )}

      {error && (
        <p role="alert" style={{ margin: 0, fontSize: "12px" }}>
          {error}
        </p>
      )}

      {lastResult && (
        <p className="hint" style={{ margin: 0 }}>
          Wrote {lastResult.filesWritten.length} {lastResult.format.toUpperCase()} file(s) (
          {lastResult.framesCreated.length} created, {lastResult.framesUpdated.length} updated
          {lastResult.framesPreserved.length > 0 ? `, ${lastResult.framesPreserved.length} preserved` : ""}).
        </p>
      )}
    </div>
  );
}
