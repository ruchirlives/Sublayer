import { useContext, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { CanvasPickButton, PrimBrowserGraphContext, ReferenceChoice } from "./CanvasReferencePicker";
import { ColorPicker } from "./ColorPicker";
import { PrimSelectionPicker } from "./PrimSelectionPicker";
import { PrimSelectionTable } from "./PrimSelectionTable";
import { defaultFog, type FogSettings } from "./fileRegistry";
import { NumberInput } from "./NumberInput";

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

export function FogInspector({ value, onChange }: { value?: FogSettings; onChange: (value: FogSettings) => void }) {
  const [pickedVolume, setPickedVolume] = useState("");
  const getGraph = useContext(PrimBrowserGraphContext);
  const [browseGraph, setBrowseGraph] = useState("");
  const fog = { ...defaultFog, ...value };
  const silk = fog.volumetricMode === "silk";
  const localized = silk || fog.volumetricMode === "wisps" || fog.volumetricMode === "tendrils";
  const update = (patch: Partial<FogSettings>) => onChange({ ...fog, ...patch });
  const number = (key: keyof FogSettings, label: string, min?: number, max?: number, step: number | "any" = 0.05) => (
    <label>{label}<NumberInput step={step} min={min} max={max} value={fog[key] as number}
      onChange={e => {
        const parsed = e.target.valueAsNumber;
        if (!e.target.value || !Number.isFinite(parsed)) return;
        const clamped = min !== undefined && parsed < min ? min : max !== undefined && parsed > max ? max : parsed;
        update({ [key]: key === "smokeSeed" || key === "smokeTendrilCount" || key === "smokeFilaments" ? Math.round(clamped) : clamped });
      }} /></label>
  );
  const color = (key: "color" | "volumeColor" | "volumetricColor" | "silkSecondaryColor", label: string) => {
    const rgb = fog[key] as [number, number, number];
    return (
      <div className="color-picker-row">
        <span>{label}</span>
        <ColorPicker
          label={label}
          title={`RGB: ${rgb.map(v => v.toFixed(2)).join(", ")}`}
          value={rgbToHex(rgb)}
          onChange={hex => update({ [key]: hexToRgb(hex) })}
        />
      </div>
    );
  };
  return <div className="node-options">
    <p>RTX fog controls. Storm and Aurora do not preview these effects. Original USD and VDB files stay linked and unchanged.</p>
    <label><input type="checkbox" checked={fog.enabled} onChange={e => update({ enabled: e.target.checked })} />Enable Fog node</label>
    <details className="inspector-section" open><summary>Atmospheric haze</summary>
      <p>Fast exponential distance/height haze; no light scattering. Downstream Fog nodes win for the active preview.</p>
      <label><input type="checkbox" checked={fog.atmosphereEnabled} onChange={e => update({ atmosphereEnabled: e.target.checked })} />Enable atmosphere</label>
      {color("color", "Fog color")}
      {number("intensity", "Intensity", 0)}
      {number("distanceDensity", "Distance density", 0)}
      {number("startDistance", "Start distance (m)", 0)}
      {number("endDistance", "End distance (m)", 0)}
      {number("height", "Plane height (m)")}
      {number("heightDensity", "Height density", 0)}
      {number("heightFalloff", "Height falloff", 0)}
    </details>
    <details className="inspector-section" open><summary>Volumetric fog (RTX Path Tracing)</summary>
      <p>Procedural global scattering or localized smoke and silk wisps. Requires RTX Path Tracing.</p>
      <label><input type="checkbox" checked={Boolean(fog.volumetricEnabled)} onChange={e => update({ volumetricEnabled: e.target.checked })} />Enable volumetric fog</label>
      <label>Pattern
        <select value={fog.volumetricMode ?? "perlin"} onChange={e => {
          const mode = e.target.value as FogSettings["volumetricMode"];
          if (mode === "silk") {
            update({ volumetricMode: mode, volumetricDensity: 0.8, volumetricColor: [0.98, 0.78, 0.42], volumetricAnisotropy: 0.15,
              smokeTendrilCount: 2, smokeFilaments: 5, smokeResolution: 512, smokeThickness: 0.018, smokeSwirl: 0.8,
              silkRibbonWidth: 0.14, silkTwist: 0.8, silkFeather: 0.28, silkSecondaryColor: [0.42, 0.88, 0.92], silkSecondaryDensity: 0.75 });
          } else update({ volumetricMode: mode });
        }}>
          <option value="silk">Silk Wisps</option>
          <option value="tendrils">Swirling Smoke Tendrils</option>
          <option value="wisps">Low-lying Wispy Mist</option>
          <option value="perlin">3D Perlin Mist</option>
          <option value="worley">3D Worley Clouds</option>
          <option value="uniform">Uniform Scattering</option>
        </select>
      </label>
      {number("volumetricDensity", "Density", 0)}
      {color("volumetricColor", silk ? "Primary ribbon color" : "Scattering albedo")}
      {silk && <>
        {color("silkSecondaryColor", "Secondary wisp color")}
        {number("silkSecondaryDensity", "Secondary density", 0, 2)}
        {number("silkRibbonWidth", "Ribbon half-width (relative)", 0.025, 0.24, 0.005)}
        {number("silkTwist", "Ribbon twist (turns)", -3, 3)}
        {number("silkFeather", "Edge feathering", 0.05, 1)}
      </>}
      {number("volumetricAnisotropy", "Anisotropy (-0.99 back / 0.99 forward)", -0.99, 0.99)}
      {localized && <>
        {number("smokeTendrilCount", silk ? "Ribbons per color" : "Tendril count", 1, 12, 1)}
        {number("smokeFilaments", silk ? "Filament detail" : "Fine branches per tendril", 0, 8, 1)}
        {number("smokeThickness", "Thickness (relative)", 0.005, 0.12, 0.005)}
        {number("smokeSwirl", "Swirl (turns)", -3, 3, 0.05)}
        {number("smokeTurbulence", "Turbulence", 0, 1)}
        {number("smokeSeed", "Seed", 0, 2147483647, 1)}
        {number("volumetricNoisePhase", "Phase (radians)")}
        <label>Resolution<select value={fog.smokeResolution} onChange={e => update({ smokeResolution: Number(e.target.value) })}>
          <option value={64}>64</option><option value={128}>128</option><option value={256}>256</option><option value={512}>512 (fine detail)</option>
        </select></label>
      </>}
      {!localized && (fog.volumetricMode ?? "perlin") !== "uniform" && <>
        {number("volumetricNoiseScale", "Noise scale (m)", 0.01)}
        {number("volumetricNoiseContrast", "Noise contrast (0–1)", 0, 1)}
        {(fog.volumetricMode ?? "perlin") === "perlin" && <>
          <label>Noise octaves (1–6)<input type="number" step={1} min={1} max={6} value={fog.volumetricNoiseOctaves ?? 3}
            onChange={e => { if (e.target.value && Number.isFinite(e.target.valueAsNumber)) update({ volumetricNoiseOctaves: Math.max(1, Math.min(6, Math.round(e.target.valueAsNumber))) }); }} /></label>
          {number("volumetricNoisePhase", "Noise phase")}
          <label><input type="checkbox" checked={Boolean(fog.volumetricBillowing)} onChange={e => update({ volumetricBillowing: e.target.checked })} />Billowing turbulence</label>
        </>}
      </>}
      <label><input type="checkbox" checked={fog.volumetricAutoBounds ?? true} onChange={e => update({ volumetricAutoBounds: e.target.checked })} />Auto-fit scene bounds</label>
      {!(fog.volumetricAutoBounds ?? true) && (["volumetricCenter", "volumetricSize"] as const).map(key => <fieldset key={key}><legend>{key === "volumetricCenter" ? "Volume center (m)" : "Volume size (m)"}</legend>{(fog[key] as [number, number, number]).map((v, i) => <input key={i} aria-label={`${key} ${["X", "Y", "Z"][i]}`} type="number" step="any" min={key === "volumetricSize" ? 0.01 : undefined} value={v} onChange={e => { if (!e.target.value || !Number.isFinite(e.target.valueAsNumber)) return; const next = [...(fog[key] as [number, number, number])] as [number, number, number]; next[i] = e.target.valueAsNumber; update({ [key]: next }); }} />)}</fieldset>)}
    </details>
    <details className="inspector-section"><summary>Imported VDB shading</summary>
      <p>Connect an existing VDB Source or USD Volume. Overrides density-volume materials only; surface materials pass through. Use RTX Path Tracing. Animated fields and volume instance proxies require a separate editable input.</p>
      <label><input type="checkbox" checked={fog.volumesEnabled} onChange={e => update({ volumesEnabled: e.target.checked })} />Apply volume shading</label>
      <p>Volume prim paths. An empty selection applies to all editable volumes.</p>
      <PrimSelectionTable values={fog.volumePaths} onChange={volumePaths => update({ volumePaths })}
        validate={path => !/^\/(?:[^/\s.*?{}\[\]]+\/)*[^/\s.*?{}\[\]]+$/.test(path) ? "Enter an absolute USD prim path." : undefined} />
      {getGraph && isTauri() && <button type="button" onClick={() => setBrowseGraph(getGraph())}>Browse volumes…</button>}
      {browseGraph && <PrimSelectionPicker graph={browseGraph} selection={fog.volumePaths} open selectType="Volume"
        onChange={volumePaths => update({ volumePaths })} onClose={() => setBrowseGraph("")}
        title="Choose volume prims" description="Select volume prims from the connected stage." />}
      <CanvasPickButton onPick={path => {
        if (fog.volumePaths.length) setPickedVolume(path);
        else update({ volumePaths: [path] });
      }} />
      {pickedVolume && <ReferenceChoice path={pickedVolume} current={fog.volumePaths.join(", ")}
        onCancel={() => setPickedVolume("")}
        onReplace={() => { update({ volumePaths: [pickedVolume] }); setPickedVolume(""); }}
        onAdd={() => { update({ volumePaths: [...new Set([...fog.volumePaths, pickedVolume])] }); setPickedVolume(""); }} />}
      <p>Automatic bounds read the VDB density grid's position and size. If unavailable, turn this off and enter the grid's local center and size. Use a Transform node to move or scale the volume.</p>
      <label><input type="checkbox" checked={fog.volumeAutoBounds} onChange={e => update({ volumeAutoBounds: e.target.checked })} />Automatic VDB bounds</label>
      {!fog.volumeAutoBounds && (["volumeCenter", "volumeSize"] as const).map(key => <fieldset key={key}><legend>{key === "volumeCenter" ? "Boundary center" : "Boundary size"}</legend>{fog[key].map((v, i) => <input key={i} aria-label={`${key} ${["X", "Y", "Z"][i]}`} type="number" step="any" min={key === "volumeSize" ? 0.001 : undefined} value={v} onChange={e => { if (!e.target.value || !Number.isFinite(e.target.valueAsNumber)) return; const next = [...fog[key]] as [number, number, number]; next[i] = e.target.valueAsNumber; update({ [key]: next }); }} />)}</fieldset>)}
      {number("densityScale", "Density multiplier", 0)}
      {color("volumeColor", "Scattering albedo")}
      {number("anisotropy", "Scattering direction (-1 back / 1 forward)", -0.99, 0.99)}
    </details>
  </div>;
}
