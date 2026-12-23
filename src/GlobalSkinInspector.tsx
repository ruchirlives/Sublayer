import { useEffect, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { CanvasReferenceInput } from "./CanvasReferencePicker";
import {
  defaultGlobalSkinSettings,
  graphPreview,
  type StoredProject,
  type Data,
  type GlobalSkinSettings,
} from "./fileRegistry";

function rgbToHex(rgb: [number, number, number]): string {
  const c = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v * 255)))
      .toString(16)
      .padStart(2, "0");
  return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`;
}

function hexToRgb(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return [1, 1, 1];
  const n = parseInt(m[1], 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export function GlobalSkinInspector({
  value,
  project,
  nodeId,
  frame,
  onChange,
  onStatus,
}: {
  value: GlobalSkinSettings | undefined;
  project: StoredProject;
  nodeId: string;
  frame: number;
  onChange: (patch: Partial<Data>) => void;
  onStatus: (message: string) => void;
}) {
  const gsProp: GlobalSkinSettings = { ...defaultGlobalSkinSettings, ...(value || {}) };
  const [gs, setGs] = useState<GlobalSkinSettings>(gsProp);
  type MatchResult = { connected: boolean; texturesReady: boolean; matches: { path: string; slot: string; bound: boolean; instanceProxy: boolean }[] };
  // Material sliders cannot change which meshes are targeted. Avoid enqueueing
  // a second graph evaluation for every shader parameter edit.
  const matchGraph = JSON.parse(graphPreview(project, nodeId));
  const matchNode = matchGraph.nodes.find((node: { id: string }) => node.id === nodeId);
  if (matchNode?.globalSkin) {
    const { pluginFolder, slot, targetQuery, headTargetQuery, bodyTargetQuery } = matchNode.globalSkin;
    matchNode.globalSkin = { pluginFolder, slot, targetQuery, headTargetQuery, bodyTargetQuery };
  }
  const signature = JSON.stringify(matchGraph);
  const latestProject = useRef(project);
  latestProject.current = project;
  const [result, setResult] = useState<MatchResult | null>(null);
  const [matchError, setMatchError] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    let active = true;
    setResult(null);
    setMatchError("");
    if (!isTauri()) return;
    const timer = window.setTimeout(async () => {
      try {
        const currentProject = latestProject.current;
        const next = await invoke<MatchResult>("globalskin_matches", { project: currentProject, nodeId, frame, previewGraph: graphPreview(currentProject, nodeId) });
        if (active) setResult(next);
      } catch (error) {
        if (active) setMatchError(String(error));
      }
    }, 350);
    return () => { active = false; window.clearTimeout(timer); };
  }, [signature, nodeId, frame, refresh]);
  const debounceRef = useRef<number | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  useEffect(() => {
    setGs({ ...defaultGlobalSkinSettings, ...(value || {}) });
  }, [value]);

  useEffect(() => () => {
    if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
  }, []);

  const update = (patch: Partial<GlobalSkinSettings>, immediate = true) => {
    const next = { ...gs, ...patch };
    setGs(next);
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    if (immediate) {
      onChangeRef.current({ globalSkin: next });
    } else {
      debounceRef.current = window.setTimeout(() => {
        debounceRef.current = null;
        onChangeRef.current({ globalSkin: next });
      }, 150);
    }
  };

  async function browsePluginFolder() {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const dir = await open({
        directory: true,
        multiple: false,
        title: "Locate Blender GlobalSkin plugin folder (containing textures/)",
      });
      if (typeof dir === "string" && dir.trim()) {
        update({ pluginFolder: dir });
        onStatus(`Linked GlobalSkin plugin folder: ${dir}`);
      }
    } catch (err) {
      onStatus(`GlobalSkin folder browse failed: ${String(err)}`);
    }
  }

  const slider = (
    label: string,
    key: keyof GlobalSkinSettings,
    min: number,
    max: number,
    step: number,
    fmt?: (v: number) => string,
  ) => {
    const val = Number(gs[key] ?? 0);
    return (
      <label
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(0, 1fr) 96px 42px",
          gap: 6,
          alignItems: "center",
          fontSize: 11,
        }}
      >
        <span>{label}</span>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={val}
          onChange={(e) => update({ [key]: Number(e.target.value) } as Partial<GlobalSkinSettings>, false)}
          onPointerUp={() => {
            if (debounceRef.current !== null) {
              window.clearTimeout(debounceRef.current);
              debounceRef.current = null;
              onChangeRef.current({ globalSkin: gs });
            }
          }}
        />
        <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
          {fmt ? fmt(val) : `${Math.round(val * 100)}%`}
        </span>
      </label>
    );
  };

  const colorRow = (
    label: string,
    rgb: [number, number, number],
    onRgb: (next: [number, number, number]) => void,
  ) => {
    const hex = rgbToHex(rgb);
    return (
      <label
        style={{
          display: "flex",
          flexDirection: "row",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 8,
          fontSize: 11,
        }}
      >
        <span>{label}</span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span style={{ opacity: 0.7, fontFamily: "monospace", fontSize: 10 }}>{hex.toUpperCase()}</span>
          <input
            type="color"
            value={hex}
            style={{
              width: 44,
              height: 24,
              padding: 2,
              borderRadius: 4,
              cursor: "pointer",
              background: hex,
            }}
            onChange={(e) => onRgb(hexToRgb(e.target.value))}
          />
        </span>
      </label>
    );
  };

  return (
    <div className="inspector-stack">
      <label>
        GlobalSkin Plugin Folder
        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
          <input
            style={{ flex: 1, minWidth: 0 }}
            value={gs.pluginFolder}
            placeholder="…\extensions\user_default\global_skin"
            onChange={(e) => update({ pluginFolder: e.target.value })}
          />
          <button
            type="button"
            disabled={!isTauri()}
            onClick={() => void browsePluginFolder()}
            title="Browse to your local Blender GlobalSkin plugin folder"
          >
            Browse…
          </button>
          {gs.pluginFolder && (
            <button
              type="button"
              className="danger"
              style={{ padding: "2px 6px" }}
              title="Clear GlobalSkin plugin folder"
              aria-label="Clear GlobalSkin plugin folder"
              onClick={() => update({ pluginFolder: "" })}
            >
              ×
            </button>
          )}
        </div>
      </label>
      <p className="hint" style={{ margin: 0 }}>
        Textures are linked directly from your local GlobalSkin folder and never copied into the project.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
        <label>
          Target Slot
          <select
            value={gs.slot}
            onChange={(e) => update({ slot: e.target.value as "auto" | "head" | "body" })}
          >
            <option value="auto">Auto (Head &amp; Body)</option>
            <option value="head">Head</option>
            <option value="body">Body</option>
          </select>
        </label>
        <label>
          Prim Filter (optional)
          <input
            value={gs.targetQuery}
            placeholder="head, *body*"
            onChange={(e) => update({ targetQuery: e.target.value })}
          />
        </label>
      </div>

      {(["head", "body"] as const).filter(slot => gs.slot === "auto" || gs.slot === slot).map(slot => {
        const key = slot === "head" ? "headTargetQuery" : "bodyTargetQuery";
        return <label key={slot}>
          {slot === "head" ? "Head meshes" : "Body meshes"}
          <CanvasReferenceInput
            multiplePrims
            selectType="Mesh"
            aria-label={slot === "head" ? "Head mesh selection" : "Body mesh selection"}
            value={gs[key]}
            placeholder="Auto-detect or choose meshes"
            getBrowseGraph={() => graphPreview(project, nodeId, true)}
            disabled={!project.edges.some(edge => edge.target === nodeId)}
            onValueChange={value => update({ [key]: value })}
          />
        </label>;
      })}
      <p className="hint" style={{ margin: 0 }}>Picked meshes override automatic detection for their slot. Leave a slot empty to detect it automatically using the optional Prim Filter.</p>

      <div className="inspector-stack" aria-live="polite" style={{ gap: 5 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <strong>Matched skin meshes</strong>
          <button type="button" onClick={() => setRefresh(n => n + 1)} disabled={!isTauri()}>Refresh</button>
        </div>
        {matchError ? <p className="hint">Match inspection failed: {matchError}</p> : !result ? (
          <p className="hint">{isTauri() ? "Checking connected USD…" : "Match inspection requires the desktop app."}</p>
        ) : !result.connected ? <p className="hint">Connect an upstream USD node.</p> : (
          <>
            <p className="hint" style={{ margin: 0 }}>
              {result.matches.length} matched · {result.matches.filter(m => m.bound).length} bound to GlobalSkin
              {!result.texturesReady && " · Plugin textures folder missing"}
            </p>
            {result.matches.length === 0 ? <p className="hint">No meshes match the current slot and filter.</p> : (
              <ul style={{ margin: 0, paddingLeft: 16, maxHeight: 170, overflow: "auto", overflowWrap: "anywhere" }}>
                {result.matches.map(m => <li key={m.path} title={m.path}>
                  {m.path} <span className="hint">({m.slot} · {m.bound ? "bound" : m.instanceProxy ? "instance proxy skipped" : "unbound"})</span>
                </li>)}
              </ul>
            )}
          </>
        )}
      </div>

      <details open>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12 }}>Base Skin</summary>
        <div className="inspector-stack" style={{ marginTop: 6, gap: 5 }}>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={gs.useUpstreamBaseColor}
              onChange={(e) => update({ useUpstreamBaseColor: e.target.checked })}
            />
            Keep upstream BaseColor (layer GlobalSkin details on top)
          </label>
          {!gs.useUpstreamBaseColor && (
            <label>
              Skin Tone Preset (ColorBaseMH)
              <select
                value={gs.skinTone}
                onChange={(e) => update({ skinTone: Number(e.target.value) })}
              >
                <option value={1}>Tone 01 (Fair)</option>
                <option value={2}>Tone 02 (Light)</option>
                <option value={3}>Tone 03 (Medium)</option>
                <option value={4}>Tone 04 (Tan)</option>
                <option value={5}>Tone 05 (Deep)</option>
              </select>
            </label>
          )}
          {colorRow("Skin Tint", gs.skinTint, (skinTint) => update({ skinTint }, false))}
          {slider("AO Strength", "aoStrength", 0, 1, 0.01)}
        </div>
      </details>

      <details open>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12 }}>Pores &amp; Micro-Detail</summary>
        <div className="inspector-stack" style={{ marginTop: 6, gap: 5 }}>
          <label>
            Detail Pore Preset (DP)
            <select
              value={gs.porePreset}
              onChange={(e) => update({ porePreset: Number(e.target.value) })}
            >
              <option value={1}>Detail Pores 01</option>
              <option value={2}>Detail Pores 02</option>
              <option value={3}>Detail Pores 03</option>
              <option value={4}>Detail Pores 04</option>
            </select>
          </label>
          {slider("Pore Strength", "poreStrength", 0, 2, 0.01)}
          {slider("Micro Pore Strength", "microPoreStrength", 0, 2, 0.01)}
          {slider("Micro Pore Scale", "microPoreScale", 1, 64, 0.5, (v) => `${v.toFixed(1)}×`)}
        </div>
      </details>

      <details>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12 }}>Imperfections</summary>
        <div className="inspector-stack" style={{ marginTop: 6, gap: 5 }}>
          {slider("Freckles", "frecklesStrength", 0, 1, 0.01)}
          {slider("Acne", "acneStrength", 0, 1, 0.01)}
          {slider("Blemishes", "blemishStrength", 0, 1, 0.01)}
          {slider("Veins", "veinsStrength", 0, 1, 0.01)}
          {slider("Vitiligo", "vitiligoStrength", 0, 1, 0.01)}
        </div>
      </details>

      <details>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12 }}>Makeup (Head)</summary>
        <div className="inspector-stack" style={{ marginTop: 6, gap: 5 }}>
          {slider("Makeup (Shadow / Blush)", "makeupStrength", 0, 1, 0.01)}
          {colorRow("Makeup Color", gs.makeupColor, (makeupColor) => update({ makeupColor }, false))}
          {slider("Lip Tint", "lipStrength", 0, 1, 0.01)}
          {colorRow("Lip Color", gs.lipColor, (lipColor) => update({ lipColor }, false))}
          <label>
            Eyeliner Style
            <select
              value={gs.eyelinerStyle}
              onChange={(e) => update({ eyelinerStyle: Number(e.target.value) })}
            >
              <option value={0}>Off</option>
              <option value={1}>Eyeliner 01</option>
              <option value={2}>Eyeliner 02</option>
            </select>
          </label>
          {gs.eyelinerStyle > 0 && slider("Eyeliner Strength", "eyelinerStrength", 0, 1, 0.01)}
        </div>
      </details>

      <details>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12 }}>Shading &amp; Subsurface</summary>
        <div className="inspector-stack" style={{ marginTop: 6, gap: 5 }}>
          {slider("Roughness", "roughness", 0.05, 1, 0.01)}
          {slider("Specular", "specular", 0, 1, 0.01)}
          {slider("Specular IOR", "specularIor", 1.0, 2.0, 0.01, (v) => v.toFixed(2))}
          {slider("Oil / Coat", "coat", 0, 1, 0.01)}
          {slider("Coat Roughness", "coatRoughness", 0.02, 1, 0.01)}
          {slider("Subsurface", "subsurface", 0, 1, 0.01)}
          {slider("SSS Scale", "subsurfaceScale", 0.001, 0.05, 0.001, (v) => v.toFixed(3))}
        </div>
      </details>
    </div>
  );
}
