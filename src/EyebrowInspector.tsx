import { useState } from "react";
import {
  EYEBROW_PRESETS,
  defaultEyebrowSettings,
  type EyebrowPresetId,
  type EyebrowSettings,
} from "./fileRegistry";

function toHex(rgb: [number, number, number]): string {
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0");
  return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`;
}

function fromHex(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return [0.1, 0.07, 0.05];
  return [
    parseInt(clean.slice(0, 2), 16) / 255,
    parseInt(clean.slice(2, 4), 16) / 255,
    parseInt(clean.slice(4, 6), 16) / 255,
  ];
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="inspector-row" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 6 }}>
      <span style={{ fontSize: 12, opacity: 0.85 }}>{label}</span>
      <div style={{ display: "flex", alignItems: "center", gap: 6, width: "58%" }}>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          style={{ flex: 1 }}
        />
        <span style={{ fontSize: 11, width: 42, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
          {step >= 1 ? Math.round(value) : value.toFixed(step < 0.001 ? 5 : step < 0.01 ? 4 : 2)}
        </span>
      </div>
    </label>
  );
}

export function EyebrowInspector({
  value,
  editingSpline,
  onToggleEditSpline,
  onChange,
  onChangeImmediate,
}: {
  value?: EyebrowSettings;
  editingSpline: boolean;
  onToggleEditSpline: (next: boolean) => void;
  onChange: (next: EyebrowSettings) => void;
  onChangeImmediate?: (next: EyebrowSettings) => void;
}) {
  const cfg: EyebrowSettings = { ...defaultEyebrowSettings, ...(value || {}) };
  const [openFlow, setOpenFlow] = useState(false);
  const [openMain, setOpenMain] = useState(false);
  const [openStray, setOpenStray] = useState(false);
  const [openShading, setOpenShading] = useState(false);
  const [savedCustom, setSavedCustom] = useState<Partial<EyebrowSettings> | null>(() =>
    cfg.preset === "custom" ? { ...cfg } : null,
  );

  const commit = onChangeImmediate || onChange;

  const patch = (p: Partial<EyebrowSettings>, markCustom = true) => {
    const next: EyebrowSettings = {
      ...cfg,
      ...p,
      ...(markCustom && p.preset === undefined ? { preset: "custom" } : {}),
    };
    if (next.preset === "custom") {
      const { points: _pts, targetPrim: _tp, ...rest } = next;
      setSavedCustom(rest);
    }
    onChange(next);
  };

  const applyPreset = (id: EyebrowPresetId) => {
    if (id === "custom") {
      commit({
        ...cfg,
        ...(savedCustom || {}),
        preset: "custom",
      });
      return;
    }
    if (cfg.preset === "custom") {
      const { points: _pts, targetPrim: _tp, ...rest } = cfg;
      setSavedCustom(rest);
    }
    commit({
      ...cfg,
      ...EYEBROW_PRESETS[id],
      preset: id,
    });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Spline Editing Controls */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6, padding: 8, borderRadius: 6, background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.08)" }}>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className={editingSpline ? "primary-btn" : "secondary-btn"}
            style={{ flex: 1 }}
            onClick={() => onToggleEditSpline(!editingSpline)}
          >
            {editingSpline ? "Done Editing Spline" : "Edit Spline in Viewport"}
          </button>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11, opacity: 0.8 }}>
          <span>Points: {cfg.points.length} {cfg.points.length < 2 ? "(Shift+Click mesh to draw)" : ""}</span>
          <div style={{ display: "flex", gap: 4 }}>
            <button
              type="button"
              className="secondary-btn"
              disabled={cfg.points.length < 2}
              onClick={() => patch({ points: [...cfg.points].reverse() }, false)}
              title="Swap inner head and outer tail"
            >
              Reverse
            </button>
            <button
              type="button"
              className="secondary-btn"
              disabled={cfg.points.length === 0}
              onClick={() => patch({ points: [] }, false)}
            >
              Clear
            </button>
          </div>
        </div>
        <label style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11 }}>
          <span style={{ opacity: 0.75 }}>Target Mesh Prim (auto-detected on click)</span>
          <input
            type="text"
            value={cfg.targetPrim}
            placeholder="/Scene/Head"
            onChange={(e) => patch({ targetPrim: e.target.value }, false)}
          />
        </label>
      </div>

      {/* Presets */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <span style={{ fontSize: 12, opacity: 0.85 }}>Preset</span>
        <select
          value={cfg.preset}
          onChange={(e) => applyPreset(e.target.value as EyebrowPresetId)}
          style={{ width: "58%" }}
        >
          <option value="natural">Natural</option>
          <option value="bushy">Thick / Bushy</option>
          <option value="sculpted">Sculpted / Arched</option>
          <option value="sparse">Soft / Sparse</option>
          <option value="custom">Custom</option>
        </select>
      </div>

      {/* Shape & Symmetry */}
      <div style={{ borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 8 }}>
        <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.75, marginBottom: 6, textTransform: "uppercase" }}>
          Shape & Symmetry
        </div>
        <div style={{ display: "flex", gap: 12, marginBottom: 8, fontSize: 12 }}>
          <label style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <input
              type="checkbox"
              checked={cfg.mirrorEnabled}
              onChange={(e) => patch({ mirrorEnabled: e.target.checked }, false)}
            />
            Mirror
          </label>
          {cfg.mirrorEnabled && (
            <label style={{ display: "flex", alignItems: "center", gap: 5 }} title="Mirror guides before randomization for natural asymmetry">
              <input
                type="checkbox"
                checked={cfg.mirrorBeforeRandom}
                onChange={(e) => patch({ mirrorBeforeRandom: e.target.checked }, false)}
              />
              Natural Asymmetry
            </label>
          )}
        </div>
        <SliderRow label="Hair Width Scale" value={cfg.widthScale} min={0.1} max={5.0} step={0.05} onChange={(v) => patch({ widthScale: v }, false)} />
        <SliderRow label="Width" value={cfg.width} min={0.001} max={0.025} step={0.0005} onChange={(v) => patch({ width: v })} />
        <SliderRow label="Head Width" value={cfg.headWidth} min={0.2} max={1.8} step={0.05} onChange={(v) => patch({ headWidth: v })} />
        <SliderRow label="Arch Width" value={cfg.archWidth} min={0.2} max={1.8} step={0.05} onChange={(v) => patch({ archWidth: v })} />
        <SliderRow label="Tail Taper" value={cfg.tailWidth} min={0.05} max={1.0} step={0.02} onChange={(v) => patch({ tailWidth: v })} />
        <SliderRow label="Arch Pos" value={cfg.archPosition} min={0.3} max={0.85} step={0.02} onChange={(v) => patch({ archPosition: v })} />
        <SliderRow label="Edge Feather" value={cfg.edgeFeather} min={0} max={1} step={0.02} onChange={(v) => patch({ edgeFeather: v })} />
      </div>

      {/* Flow & Anatomy */}
      <div style={{ borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 6 }}>
        <button type="button" className="secondary-btn" style={{ width: "100%", textAlign: "left", marginBottom: openFlow ? 6 : 0 }} onClick={() => setOpenFlow(!openFlow)}>
          {openFlow ? "▾" : "▸"} Flow & Anatomy
        </button>
        {openFlow && (
          <div>
            <SliderRow label="Hair Focus" value={cfg.hairFocus} min={0} max={1} step={0.02} onChange={(v) => patch({ hairFocus: v })} />
            <SliderRow label="Ridge Height" value={cfg.profileHeight} min={0.15} max={0.9} step={0.02} onChange={(v) => patch({ profileHeight: v })} />
            <SliderRow label="Head Up Tilt" value={cfg.headUpAngle} min={0} max={1} step={0.02} onChange={(v) => patch({ headUpAngle: v })} />
            <SliderRow label="Lay Flat" value={cfg.layFlat} min={0.1} max={0.96} step={0.02} onChange={(v) => patch({ layFlat: v })} />
            <SliderRow label="Curvature" value={cfg.curvature} min={0} max={1.2} step={0.05} onChange={(v) => patch({ curvature: v })} />
          </div>
        )}
      </div>

      {/* Main Hair */}
      <div style={{ borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 6 }}>
        <button type="button" className="secondary-btn" style={{ width: "100%", textAlign: "left", marginBottom: openMain ? 6 : 0 }} onClick={() => setOpenMain(!openMain)}>
          {openMain ? "▾" : "▸"} Main Hair
        </button>
        {openMain && (
          <div>
            <SliderRow label="Density" value={cfg.density} min={50} max={2500} step={25} onChange={(v) => patch({ density: Math.round(v) })} />
            <SliderRow label="Length" value={cfg.length} min={0.002} max={0.03} step={0.0005} onChange={(v) => patch({ length: v })} />
            <SliderRow label="Length Jitter" value={cfg.lengthRandom} min={0} max={0.7} step={0.02} onChange={(v) => patch({ lengthRandom: v })} />
            <SliderRow label="Root Radius" value={cfg.rootRadius} min={0.00004} max={0.001} step={0.00002} onChange={(v) => patch({ rootRadius: v })} />
            <SliderRow label="Tip Radius" value={cfg.tipRadius} min={0.00001} max={0.0005} step={0.00001} onChange={(v) => patch({ tipRadius: v })} />
            <SliderRow label="Clump" value={cfg.clump} min={0} max={1} step={0.02} onChange={(v) => patch({ clump: v })} />
            <SliderRow label="Curl Amp" value={cfg.curlAmplitude} min={0} max={0.002} step={0.00005} onChange={(v) => patch({ curlAmplitude: v })} />
            <SliderRow label="Seed" value={cfg.seed} min={1} max={999} step={1} onChange={(v) => patch({ seed: Math.round(v) })} />
          </div>
        )}
      </div>

      {/* Extra / Stray Hair */}
      <div style={{ borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 6 }}>
        <button type="button" className="secondary-btn" style={{ width: "100%", textAlign: "left", marginBottom: openStray ? 6 : 0 }} onClick={() => setOpenStray(!openStray)}>
          {openStray ? "▾" : "▸"} Extra / Stray Hair
        </button>
        {openStray && (
          <div>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, marginBottom: 6 }}>
              <input
                type="checkbox"
                checked={cfg.strayEnabled}
                onChange={(e) => patch({ strayEnabled: e.target.checked })}
              />
              Enable Stray Hairs
            </label>
            {cfg.strayEnabled && (
              <>
                <SliderRow label="Stray Ratio" value={cfg.strayRatio} min={0} max={0.6} step={0.02} onChange={(v) => patch({ strayRatio: v })} />
                <SliderRow label="Stray Spread" value={cfg.straySpread} min={1.0} max={2.5} step={0.05} onChange={(v) => patch({ straySpread: v })} />
                <SliderRow label="Stray Clump" value={cfg.strayClump} min={0} max={1} step={0.02} onChange={(v) => patch({ strayClump: v })} />
                <SliderRow label="Stray Length" value={cfg.strayLengthScale} min={0.2} max={1.3} step={0.02} onChange={(v) => patch({ strayLengthScale: v })} />
              </>
            )}
          </div>
        )}
      </div>

      {/* Collision & Shading */}
      <div style={{ borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: 6 }}>
        <button type="button" className="secondary-btn" style={{ width: "100%", textAlign: "left", marginBottom: openShading ? 6 : 0 }} onClick={() => setOpenShading(!openShading)}>
          {openShading ? "▾" : "▸"} Collision & Shading
        </button>
        {openShading && (
          <div>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, marginBottom: 6 }}>
              <input
                type="checkbox"
                checked={cfg.collisionPushOut}
                onChange={(e) => patch({ collisionPushOut: e.target.checked }, false)}
              />
              Surface Collision Push-Out
            </label>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, fontSize: 12 }}>
              <span>Root Color</span>
              <input type="color" value={toHex(cfg.colorRoot)} onChange={(e) => patch({ colorRoot: fromHex(e.target.value) }, false)} />
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, fontSize: 12 }}>
              <span>Tip Color</span>
              <input type="color" value={toHex(cfg.colorTip)} onChange={(e) => patch({ colorTip: fromHex(e.target.value) }, false)} />
            </div>
            <SliderRow label="Color Variation" value={cfg.colorVariation} min={0} max={0.6} step={0.02} onChange={(v) => patch({ colorVariation: v }, false)} />
            <SliderRow label="Roughness" value={cfg.roughness} min={0.05} max={1.0} step={0.02} onChange={(v) => patch({ roughness: v }, false)} />
          </div>
        )}
      </div>
    </div>
  );
}
