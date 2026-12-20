import { useMemo, useState } from "react";

export type FacialPreset = {
  id: string;
  label: string;
  category: "Expressions" | "Eyes & Gaze" | "Visemes";
  controls: Record<string, number>;
};

export const METAHUMAN_FACIAL_PRESETS: FacialPreset[] = [
  { id: "neutral", label: "Neutral", category: "Expressions", controls: {} },
  {
    id: "soft-smile",
    label: "Soft Smile",
    category: "Expressions",
    controls: {
      CTRL_expressions_mouthCornerPullL: 0.45,
      CTRL_expressions_mouthCornerPullR: 0.45,
      CTRL_expressions_cheekRaiseL: 0.25,
      CTRL_expressions_cheekRaiseR: 0.25,
      CTRL_expressions_eyeSquintInnerL: 0.2,
      CTRL_expressions_eyeSquintInnerR: 0.2,
      CTRL_expressions_mouthDimpleL: 0.15,
      CTRL_expressions_mouthDimpleR: 0.15,
    },
  },
  {
    id: "big-smile",
    label: "Big Smile",
    category: "Expressions",
    controls: {
      CTRL_expressions_mouthCornerPullL: 0.85,
      CTRL_expressions_mouthCornerPullR: 0.85,
      CTRL_expressions_cheekRaiseL: 0.65,
      CTRL_expressions_cheekRaiseR: 0.65,
      CTRL_expressions_eyeSquintInnerL: 0.45,
      CTRL_expressions_eyeSquintInnerR: 0.45,
      CTRL_expressions_jawOpen: 0.22,
      CTRL_expressions_mouthUpperLipRaiseL: 0.25,
      CTRL_expressions_mouthUpperLipRaiseR: 0.25,
      CTRL_expressions_mouthLowerLipDepressL: 0.25,
      CTRL_expressions_mouthLowerLipDepressR: 0.25,
    },
  },
  {
    id: "smirk",
    label: "Smirk",
    category: "Expressions",
    controls: {
      CTRL_expressions_mouthCornerPullR: 0.65,
      CTRL_expressions_mouthDimpleR: 0.35,
      CTRL_expressions_cheekRaiseR: 0.25,
      CTRL_expressions_browRaiseOuterR: 0.3,
      CTRL_expressions_eyeSquintInnerR: 0.2,
    },
  },
  {
    id: "surprised",
    label: "Surprised",
    category: "Expressions",
    controls: {
      CTRL_expressions_browRaiseInL: 0.85,
      CTRL_expressions_browRaiseInR: 0.85,
      CTRL_expressions_browRaiseOuterL: 0.85,
      CTRL_expressions_browRaiseOuterR: 0.85,
      CTRL_expressions_eyeWidenL: 0.75,
      CTRL_expressions_eyeWidenR: 0.75,
      CTRL_expressions_jawOpen: 0.55,
      CTRL_expressions_mouthFunnelUL: 0.25,
      CTRL_expressions_mouthFunnelUR: 0.25,
      CTRL_expressions_mouthFunnelDL: 0.25,
      CTRL_expressions_mouthFunnelDR: 0.25,
    },
  },
  {
    id: "angry",
    label: "Angry",
    category: "Expressions",
    controls: {
      CTRL_expressions_browDownL: 0.85,
      CTRL_expressions_browDownR: 0.85,
      CTRL_expressions_browLateralL: 0.65,
      CTRL_expressions_browLateralR: 0.65,
      CTRL_expressions_eyeSquintInnerL: 0.45,
      CTRL_expressions_eyeSquintInnerR: 0.45,
      CTRL_expressions_noseWrinkleL: 0.55,
      CTRL_expressions_noseWrinkleR: 0.55,
      CTRL_expressions_mouthUpperLipRaiseL: 0.35,
      CTRL_expressions_mouthUpperLipRaiseR: 0.35,
      CTRL_expressions_mouthCornerDepressL: 0.35,
      CTRL_expressions_mouthCornerDepressR: 0.35,
      CTRL_expressions_mouthPressU: 0.4,
      CTRL_expressions_mouthPressD: 0.4,
    },
  },
  {
    id: "sad",
    label: "Sad",
    category: "Expressions",
    controls: {
      CTRL_expressions_browRaiseInL: 0.75,
      CTRL_expressions_browRaiseInR: 0.75,
      CTRL_expressions_browDownL: 0.25,
      CTRL_expressions_browDownR: 0.25,
      CTRL_expressions_mouthCornerDepressL: 0.7,
      CTRL_expressions_mouthCornerDepressR: 0.7,
      CTRL_expressions_mouthStretchL: 0.25,
      CTRL_expressions_mouthStretchR: 0.25,
      CTRL_expressions_mouthLowerLipDepressL: 0.2,
      CTRL_expressions_mouthLowerLipDepressR: 0.2,
      CTRL_expressions_eyeLookDownL: 0.25,
      CTRL_expressions_eyeLookDownR: 0.25,
    },
  },
  {
    id: "disgust",
    label: "Disgust",
    category: "Expressions",
    controls: {
      CTRL_expressions_noseWrinkleL: 0.85,
      CTRL_expressions_noseWrinkleR: 0.85,
      CTRL_expressions_mouthUpperLipRaiseL: 0.65,
      CTRL_expressions_mouthUpperLipRaiseR: 0.65,
      CTRL_expressions_browDownL: 0.55,
      CTRL_expressions_browDownR: 0.55,
      CTRL_expressions_eyeSquintInnerL: 0.45,
      CTRL_expressions_eyeSquintInnerR: 0.45,
      CTRL_expressions_mouthCornerDepressL: 0.35,
      CTRL_expressions_mouthCornerDepressR: 0.35,
    },
  },
  {
    id: "fear",
    label: "Fear",
    category: "Expressions",
    controls: {
      CTRL_expressions_browRaiseInL: 0.8,
      CTRL_expressions_browRaiseInR: 0.8,
      CTRL_expressions_browLateralL: 0.5,
      CTRL_expressions_browLateralR: 0.5,
      CTRL_expressions_eyeWidenL: 0.8,
      CTRL_expressions_eyeWidenR: 0.8,
      CTRL_expressions_jawOpen: 0.35,
      CTRL_expressions_mouthStretchL: 0.65,
      CTRL_expressions_mouthStretchR: 0.65,
      CTRL_expressions_mouthCornerDepressL: 0.35,
      CTRL_expressions_mouthCornerDepressR: 0.35,
    },
  },
  {
    id: "cheek-puff",
    label: "Cheek Puff",
    category: "Expressions",
    controls: {
      CTRL_expressions_cheekPuffL: 0.85,
      CTRL_expressions_cheekPuffR: 0.85,
      CTRL_expressions_mouthLipsPurseUL: 0.35,
      CTRL_expressions_mouthLipsPurseUR: 0.35,
      CTRL_expressions_mouthLipsPurseDL: 0.35,
      CTRL_expressions_mouthLipsPurseDR: 0.35,
    },
  },
  {
    id: "kiss",
    label: "Kiss / Pucker",
    category: "Expressions",
    controls: {
      CTRL_expressions_mouthLipsPurseUL: 0.85,
      CTRL_expressions_mouthLipsPurseUR: 0.85,
      CTRL_expressions_mouthLipsPurseDL: 0.85,
      CTRL_expressions_mouthLipsPurseDR: 0.85,
      CTRL_expressions_mouthFunnelUL: 0.45,
      CTRL_expressions_mouthFunnelUR: 0.45,
      CTRL_expressions_mouthFunnelDL: 0.45,
      CTRL_expressions_mouthFunnelDR: 0.45,
    },
  },
  {
    id: "blink",
    label: "Blink",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeBlinkL: 1.0,
      CTRL_expressions_eyeBlinkR: 1.0,
    },
  },
  {
    id: "wink-l",
    label: "Wink L",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeBlinkL: 1.0,
      CTRL_expressions_cheekRaiseL: 0.45,
      CTRL_expressions_mouthCornerPullL: 0.35,
    },
  },
  {
    id: "squint",
    label: "Squint",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeSquintInnerL: 0.75,
      CTRL_expressions_eyeSquintInnerR: 0.75,
      CTRL_expressions_cheekRaiseL: 0.4,
      CTRL_expressions_cheekRaiseR: 0.4,
      CTRL_expressions_browDownL: 0.25,
      CTRL_expressions_browDownR: 0.25,
    },
  },
  {
    id: "look-left",
    label: "Look Left",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeLookLeftL: 0.8,
      CTRL_expressions_eyeLookLeftR: 0.8,
    },
  },
  {
    id: "look-right",
    label: "Look Right",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeLookRightL: 0.8,
      CTRL_expressions_eyeLookRightR: 0.8,
    },
  },
  {
    id: "look-up",
    label: "Look Up",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeLookUpL: 0.7,
      CTRL_expressions_eyeLookUpR: 0.7,
    },
  },
  {
    id: "look-down",
    label: "Look Down",
    category: "Eyes & Gaze",
    controls: {
      CTRL_expressions_eyeLookDownL: 0.7,
      CTRL_expressions_eyeLookDownR: 0.7,
    },
  },
  {
    id: "viseme-ah",
    label: "Ah",
    category: "Visemes",
    controls: {
      CTRL_expressions_jawOpen: 0.55,
      CTRL_expressions_mouthLowerLipDepressL: 0.25,
      CTRL_expressions_mouthLowerLipDepressR: 0.25,
    },
  },
  {
    id: "viseme-oh",
    label: "Oh",
    category: "Visemes",
    controls: {
      CTRL_expressions_jawOpen: 0.45,
      CTRL_expressions_mouthFunnelUL: 0.75,
      CTRL_expressions_mouthFunnelUR: 0.75,
      CTRL_expressions_mouthFunnelDL: 0.75,
      CTRL_expressions_mouthFunnelDR: 0.75,
    },
  },
  {
    id: "viseme-ee",
    label: "Ee",
    category: "Visemes",
    controls: {
      CTRL_expressions_mouthCornerPullL: 0.6,
      CTRL_expressions_mouthCornerPullR: 0.6,
      CTRL_expressions_mouthStretchL: 0.45,
      CTRL_expressions_mouthStretchR: 0.45,
      CTRL_expressions_jawOpen: 0.12,
    },
  },
  {
    id: "viseme-fv",
    label: "F / V",
    category: "Visemes",
    controls: {
      CTRL_expressions_mouthLowerLipBiteL: 0.75,
      CTRL_expressions_mouthLowerLipBiteR: 0.75,
      CTRL_expressions_mouthUpperLipRaiseL: 0.25,
      CTRL_expressions_mouthUpperLipRaiseR: 0.25,
    },
  },
];

const CURATED_REGIONS: { label: string; controls: string[] }[] = [
  {
    label: "Brows",
    controls: [
      "CTRL_expressions_browDownL",
      "CTRL_expressions_browDownR",
      "CTRL_expressions_browRaiseInL",
      "CTRL_expressions_browRaiseInR",
      "CTRL_expressions_browRaiseOuterL",
      "CTRL_expressions_browRaiseOuterR",
      "CTRL_expressions_browLateralL",
      "CTRL_expressions_browLateralR",
    ],
  },
  {
    label: "Eyes",
    controls: [
      "CTRL_expressions_eyeBlinkL",
      "CTRL_expressions_eyeBlinkR",
      "CTRL_expressions_eyeWidenL",
      "CTRL_expressions_eyeWidenR",
      "CTRL_expressions_eyeSquintInnerL",
      "CTRL_expressions_eyeSquintInnerR",
      "CTRL_expressions_eyeLookUpL",
      "CTRL_expressions_eyeLookUpR",
      "CTRL_expressions_eyeLookDownL",
      "CTRL_expressions_eyeLookDownR",
      "CTRL_expressions_eyeLookLeftL",
      "CTRL_expressions_eyeLookLeftR",
      "CTRL_expressions_eyeLookRightL",
      "CTRL_expressions_eyeLookRightR",
    ],
  },
  {
    label: "Nose & Cheeks",
    controls: [
      "CTRL_expressions_noseWrinkleL",
      "CTRL_expressions_noseWrinkleR",
      "CTRL_expressions_noseNostrilDilateL",
      "CTRL_expressions_noseNostrilDilateR",
      "CTRL_expressions_cheekRaiseL",
      "CTRL_expressions_cheekRaiseR",
      "CTRL_expressions_cheekPuffL",
      "CTRL_expressions_cheekPuffR",
      "CTRL_expressions_cheekSuckL",
      "CTRL_expressions_cheekSuckR",
    ],
  },
  {
    label: "Mouth & Lips",
    controls: [
      "CTRL_expressions_mouthCornerPullL",
      "CTRL_expressions_mouthCornerPullR",
      "CTRL_expressions_mouthCornerDepressL",
      "CTRL_expressions_mouthCornerDepressR",
      "CTRL_expressions_mouthDimpleL",
      "CTRL_expressions_mouthDimpleR",
      "CTRL_expressions_mouthStretchL",
      "CTRL_expressions_mouthStretchR",
      "CTRL_expressions_mouthUpperLipRaiseL",
      "CTRL_expressions_mouthUpperLipRaiseR",
      "CTRL_expressions_mouthLowerLipDepressL",
      "CTRL_expressions_mouthLowerLipDepressR",
      "CTRL_expressions_mouthFunnelUL",
      "CTRL_expressions_mouthFunnelUR",
      "CTRL_expressions_mouthFunnelDL",
      "CTRL_expressions_mouthFunnelDR",
      "CTRL_expressions_mouthLipsPurseUL",
      "CTRL_expressions_mouthLipsPurseUR",
      "CTRL_expressions_mouthLipsPurseDL",
      "CTRL_expressions_mouthLipsPurseDR",
      "CTRL_expressions_mouthPressU",
      "CTRL_expressions_mouthPressD",
    ],
  },
  {
    label: "Jaw",
    controls: [
      "CTRL_expressions_jawOpen",
      "CTRL_expressions_jawLeft",
      "CTRL_expressions_jawRight",
      "CTRL_expressions_jawFwd",
      "CTRL_expressions_jawBack",
      "CTRL_expressions_jawChinRaiseDL",
      "CTRL_expressions_jawChinRaiseDR",
    ],
  },
];

function normalizeKey(k: string): string {
  return k.trim().replace(/\./g, "_").toLowerCase();
}

function mirrorControlName(name: string): string | null {
  if (name.endsWith("UL")) return name.slice(0, -2) + "UR";
  if (name.endsWith("UR")) return name.slice(0, -2) + "UL";
  if (name.endsWith("DL")) return name.slice(0, -2) + "DR";
  if (name.endsWith("DR")) return name.slice(0, -2) + "DL";
  if (name.endsWith("L")) return name.slice(0, -1) + "R";
  if (name.endsWith("R")) return name.slice(0, -1) + "L";
  return null;
}

function shortControlLabel(name: string): string {
  return name
    .replace(/^CTRL_expressions[._]/i, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/_/g, " ");
}

export function PoseFacialControls({
  value,
  availableControls,
  onChange,
  onStatus,
}: {
  value: Record<string, number> | undefined;
  availableControls?: string[];
  onChange: (next: Record<string, number>) => void;
  onStatus?: (message: string) => void;
}) {
  const controls = value || {};
  const [activePresetId, setActivePresetId] = useState<string>("neutral");
  const [presetStrength, setPresetStrength] = useState<number>(1.0);
  const [mirrorLR, setMirrorLR] = useState<boolean>(true);
  const [search, setSearch] = useState<string>("");

  const availableLookup = useMemo(() => {
    const map = new Map<string, string>();
    for (const name of availableControls || []) {
      map.set(normalizeKey(name), name);
    }
    return map;
  }, [availableControls]);

  const resolveControlName = (canonical: string): string => {
    if (availableLookup.size === 0) return canonical;
    return availableLookup.get(normalizeKey(canonical)) || canonical;
  };

  const applyPreset = (preset: FacialPreset, strength: number, blend = false) => {
    setActivePresetId(preset.id);
    if (preset.id === "neutral") {
      onChange({});
      return;
    }
    const next: Record<string, number> = blend ? { ...controls } : {};
    for (const [k, v] of Object.entries(preset.controls)) {
      const resolved = resolveControlName(k);
      const scaled = Math.max(0, Math.min(1, Number((v * strength).toFixed(4))));
      if (scaled > 0.0005) {
        next[resolved] = blend ? Math.min(1, Math.max(next[resolved] || 0, scaled)) : scaled;
      }
    }
    onChange(next);
  };

  const setControl = (rawName: string, nextVal: number) => {
    const resolved = resolveControlName(rawName);
    const clamped = Math.max(0, Math.min(1, Number(nextVal.toFixed(4))));
    const next: Record<string, number> = { ...controls };
    if (clamped <= 0.0005) delete next[resolved];
    else next[resolved] = clamped;

    if (mirrorLR) {
      const mirrored = mirrorControlName(resolved);
      if (mirrored && (availableLookup.size === 0 || availableLookup.has(normalizeKey(mirrored)))) {
        const resolvedMirror = resolveControlName(mirrored);
        if (clamped <= 0.0005) delete next[resolvedMirror];
        else next[resolvedMirror] = clamped;
      }
    }
    onChange(next);
  };

  const activeCount = Object.values(controls).filter((v) => Math.abs(v) > 0.0005).length;

  const searchResults = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return [];
    const pool =
      availableControls && availableControls.length > 0
        ? availableControls
        : CURATED_REGIONS.flatMap((r) => r.controls);
    return pool.filter((name) => name.toLowerCase().includes(q)).slice(0, 40);
  }, [search, availableControls]);

  const exportPresetJson = async () => {
    const text = JSON.stringify(controls, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      onStatus?.(`Copied ${activeCount} facial control(s) to clipboard as JSON.`);
    } catch {
      onStatus?.("Clipboard unavailable; cannot copy expression JSON.");
    }
  };

  const importPresetJson = async () => {
    try {
      const text = await navigator.clipboard.readText();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("Expected a JSON object of { controlName: value }");
      }
      const next: Record<string, number> = {};
      for (const [k, v] of Object.entries(parsed)) {
        const num = Number(v);
        if (typeof k === "string" && k.trim() && Number.isFinite(num) && Math.abs(num) > 0.0005) {
          next[resolveControlName(k)] = Math.max(-1, Math.min(1, num));
        }
      }
      onChange(next);
      onStatus?.(`Applied ${Object.keys(next).length} facial control(s) from clipboard JSON.`);
    } catch (err) {
      onStatus?.(`Failed to import expression JSON: ${String(err)}`);
    }
  };

  const renderSliderRow = (canonicalName: string) => {
    const resolved = resolveControlName(canonicalName);
    const val = controls[resolved] ?? controls[canonicalName] ?? 0;
    return (
      <label
        key={resolved}
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(0, 1fr) 92px 34px",
          gap: 6,
          alignItems: "center",
          fontSize: 11,
        }}
        title={resolved}
      >
        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {shortControlLabel(resolved)}
        </span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={val}
          onChange={(e) => setControl(resolved, Number(e.target.value))}
        />
        <span style={{ textAlign: "right", opacity: val > 0 ? 1 : 0.55, fontVariantNumeric: "tabular-nums" }}>
          {Math.round(val * 100)}%
        </span>
      </label>
    );
  };

  return (
    <details className="pose-rig-group" open={activeCount > 0 || undefined}>
      <summary>
        Face &amp; Expressions{activeCount > 0 ? ` (${activeCount} active)` : ""}
      </summary>
      <div className="inspector-stack" style={{ marginTop: 6, gap: 6 }}>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
          <label className="checkbox-row" style={{ margin: 0, fontSize: 11 }}>
            <input
              type="checkbox"
              checked={mirrorLR}
              onChange={(e) => setMirrorLR(e.target.checked)}
            />
            Mirror L/R
          </label>
          <button
            type="button"
            style={{ marginLeft: "auto" }}
            disabled={activeCount === 0}
            onClick={() => {
              setActivePresetId("neutral");
              onChange({});
            }}
          >
            Reset face
          </button>
          <button type="button" title="Copy active facial controls as JSON" onClick={() => void exportPresetJson()}>
            Copy JSON
          </button>
          <button type="button" title="Paste facial controls from JSON clipboard" onClick={() => void importPresetJson()}>
            Paste JSON
          </button>
        </div>

        <label style={{ display: "grid", gridTemplateColumns: "auto 1fr 34px", gap: 6, alignItems: "center", fontSize: 11 }}>
          <span>Preset strength</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={presetStrength}
            onChange={(e) => {
              const s = Number(e.target.value);
              setPresetStrength(s);
              const preset = METAHUMAN_FACIAL_PRESETS.find((p) => p.id === activePresetId);
              if (preset && preset.id !== "neutral") applyPreset(preset, s, false);
            }}
          />
          <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
            {Math.round(presetStrength * 100)}%
          </span>
        </label>

        {(["Expressions", "Eyes & Gaze", "Visemes"] as const).map((cat) => (
          <div key={cat}>
            <div style={{ fontSize: 11, opacity: 0.7, marginBottom: 3 }}>{cat}</div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
              {METAHUMAN_FACIAL_PRESETS.filter((p) => p.category === cat).map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  style={{
                    padding: "2px 7px",
                    fontSize: 11,
                    borderColor: activePresetId === preset.id ? "var(--accent, #60a5fa)" : undefined,
                  }}
                  title={`Apply ${preset.label} (Shift+click to blend with current face)`}
                  onClick={(e) => applyPreset(preset, presetStrength, e.shiftKey)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        ))}

        <input
          type="text"
          aria-label="Search facial controls"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder={
            availableControls && availableControls.length > 0
              ? `Search ${availableControls.length} DNA facial controls…`
              : "Search facial controls…"
          }
          style={{ fontSize: 11 }}
        />

        {search.trim() ? (
          <div className="inspector-stack" style={{ gap: 3, maxHeight: 180, overflowY: "auto" }}>
            {searchResults.length === 0 ? (
              <span className="hint">No matching facial controls.</span>
            ) : (
              searchResults.map(renderSliderRow)
            )}
          </div>
        ) : (
          CURATED_REGIONS.map((region) => (
            <details key={region.label} style={{ fontSize: 11 }}>
              <summary style={{ cursor: "pointer", opacity: 0.85 }}>{region.label}</summary>
              <div className="inspector-stack" style={{ gap: 3, marginTop: 4 }}>
                {region.controls.map(renderSliderRow)}
              </div>
            </details>
          ))
        )}
      </div>
    </details>
  );
}
