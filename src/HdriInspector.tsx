import { useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { NumberInput } from "./NumberInput";
import {
  graphPreview,
  registerFiles,
  type Dependency,
  type HdriDomeItem,
  type HdriSettings,
  type StoredProject,
} from "./fileRegistry";
import { sceneHierarchyKey } from "./previewTarget";

export const defaultHdri: HdriSettings = {
  enabled: true,
  textureDependencyId: null,
  intensity: 1.0,
  exposure: 0.0,
  rotation: 0.0,
  blur: 0.0,
  color: [1, 1, 1],
  textureFormat: "latlong",
  domes: [],
};

type DiscoveredDome = {
  path: string;
  name: string;
  type: string;
  intensity: number;
  exposure: number;
  color: [number, number, number];
  rotation?: number;
  textureFile?: string;
  textureFormat?: HdriSettings["textureFormat"];
};

const PRIMARY_DOME_PATH = "/Scene/OrchFlowHDRI";

function rgbToHex(c: [number, number, number]): string {
  const toHex = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v * 255)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(c[0])}${toHex(c[1])}${toHex(c[2])}`;
}

function hexToRgb(hex: string): [number, number, number] {
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  return [
    Number(r.toFixed(3)),
    Number(g.toFixed(3)),
    Number(b.toFixed(3)),
  ];
}

function nextUniqueDomePath(existingPaths: string[]): string {
  const used = new Set(existingPaths);
  for (let i = 2; i < 100; i++) {
    const candidate = `${PRIMARY_DOME_PATH}_${i}`;
    if (!used.has(candidate)) return candidate;
  }
  return `${PRIMARY_DOME_PATH}_${Date.now()}`;
}

function DomeEditorBody({
  texturePath,
  hasTextureDep,
  intensity,
  exposure,
  rotation,
  blur,
  color,
  textureFormat,
  onBrowseTexture,
  onClearTexture,
  onPatch,
}: {
  texturePath: string;
  hasTextureDep: boolean;
  intensity: number;
  exposure: number;
  rotation: number;
  blur: number;
  color: [number, number, number];
  textureFormat: HdriSettings["textureFormat"];
  onBrowseTexture: () => void;
  onClearTexture?: () => void;
  onPatch: (patch: Partial<Pick<HdriSettings, "intensity" | "exposure" | "rotation" | "blur" | "color" | "textureFormat">>) => void;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "7px", padding: "7px 8px", borderTop: "1px solid #22333b" }}>
      <div>
        <span style={{ fontSize: "10px", color: "#93aaa9", display: "block", marginBottom: "3px" }}>
          Environment Map (.hdr / .exr)
        </span>
        <div style={{ display: "flex", gap: "4px", alignItems: "center" }}>
          <input
            type="text"
            readOnly
            value={texturePath}
            placeholder="No HDRI selected (flat white dome)"
            style={{ flex: 1, fontSize: "10px", padding: "3px 5px", background: "#0e181c" }}
          />
          <button
            type="button"
            onClick={onBrowseTexture}
            style={{ fontSize: "10px", padding: "3px 6px", whiteSpace: "nowrap" }}
          >
            Browse…
          </button>
          {hasTextureDep && onClearTexture && (
            <button
              type="button"
              onClick={onClearTexture}
              style={{ fontSize: "10px", padding: "3px 5px" }}
              title="Clear HDRI texture"
            >
              ×
            </button>
          )}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
        <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
          Intensity
          <NumberInput
            min="0"
            step="0.1"
            value={intensity}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v) && v >= 0) onPatch({ intensity: v });
            }}
            style={{ width: "100%", padding: "3px 4px", fontSize: "10px", marginTop: "2px" }}
          />
        </label>
        <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
          Exposure (EV)
          <NumberInput
            step="0.1"
            value={exposure}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v)) onPatch({ exposure: v });
            }}
            style={{ width: "100%", padding: "3px 4px", fontSize: "10px", marginTop: "2px" }}
          />
        </label>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
        <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
          Rotation (°)
          <NumberInput
            step="1"
            value={rotation}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v)) onPatch({ rotation: v });
            }}
            style={{ width: "100%", padding: "3px 4px", fontSize: "10px", marginTop: "2px" }}
          />
        </label>
        <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
          Format
          <select
            value={textureFormat}
            onChange={(e) =>
              onPatch({ textureFormat: e.target.value as HdriSettings["textureFormat"] })
            }
            style={{ width: "100%", padding: "3px 4px", fontSize: "10px", marginTop: "2px" }}
          >
            <option value="latlong">LatLong</option>
            <option value="automatic">Automatic</option>
            <option value="angular">Angular</option>
            <option value="mirroredBall">Mirrored Ball</option>
          </select>
        </label>
      </div>

      <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px" }}>
          <span>Background Blur</span>
          <span style={{ color: "#93aaa9", fontVariantNumeric: "tabular-nums" }}>
            {Math.round((blur ?? 0) * 100)}%
          </span>
        </div>
        <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
          <input
            type="range"
            aria-label="HDRI Background Blur"
            min="0"
            max="1"
            step="0.01"
            value={blur ?? 0}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v) && v >= 0 && v <= 1) onPatch({ blur: v });
            }}
            style={{ flex: 1, margin: 0 }}
          />
          <NumberInput
            min="0"
            max="1"
            step="0.05"
            value={blur ?? 0}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v) && v >= 0 && v <= 1) onPatch({ blur: v });
            }}
            style={{ width: "52px", padding: "3px 4px", fontSize: "10px" }}
          />
        </div>
      </label>

      <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
        Tint Color
        <div style={{ display: "flex", gap: "4px", alignItems: "center", marginTop: "2px" }}>
          <input
            type="color"
            aria-label="HDRI Tint Picker"
            value={rgbToHex(color)}
            onChange={(e) => onPatch({ color: hexToRgb(e.target.value) })}
            style={{ width: "24px", height: "22px", padding: 0, border: "none", cursor: "pointer", background: "none", flexShrink: 0 }}
          />
          {[0, 1, 2].map((idx) => (
            <NumberInput
              key={idx}
              step="0.05"
              min="0"
              max="10"
              value={color[idx]}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v) || v < 0) return;
                const next: [number, number, number] = [...color];
                next[idx] = v;
                onPatch({ color: next });
              }}
              style={{ width: "100%", padding: "3px 4px", fontSize: "10px" }}
            />
          ))}
        </div>
      </label>
    </div>
  );
}

export function HdriInspector({
  project,
  nodeId,
  value,
  dependencies,
  onChange,
  onStatus,
}: {
  project?: StoredProject;
  nodeId?: string;
  value?: HdriSettings;
  dependencies: Dependency[];
  onChange: (hdri: HdriSettings, nextDependencies?: Dependency[]) => void;
  onStatus: (msg: string) => void;
}) {
  const hdri: HdriSettings = { ...defaultHdri, ...(value || {}) };
  const primaryEnabled = hdri.enabled !== false;
  const domes = hdri.domes || [];

  const [discoveredDomes, setDiscoveredDomes] = useState<DiscoveredDome[]>([]);
  const [scanning, setScanning] = useState(false);
  const [scanNonce, setScanNonce] = useState(0);
  const [expandedKeys, setExpandedKeys] = useState<Record<string, boolean>>({ primary: true });

  const projectRef = useRef(project);
  projectRef.current = project;

  const upstreamSourceId = useMemo(() => {
    if (!project || !nodeId) return null;
    const incoming = project.edges.filter((e) => e.target === nodeId);
    return incoming.length === 1 ? incoming[0].source : null;
  }, [project, nodeId]);

  const upstreamInspectKey = useMemo(() => {
    if (!project || !upstreamSourceId) return "";
    return sceneHierarchyKey(graphPreview(project, upstreamSourceId));
  }, [project, upstreamSourceId]);

  useEffect(() => {
    if (!isTauri() || !projectRef.current || !upstreamSourceId) {
      setDiscoveredDomes([]);
      return;
    }
    let active = true;
    async function scanUpstreamDomes() {
      setScanning(true);
      try {
        const res = (await invoke("inspect_stage_lights", {
          project: projectRef.current,
          nodeId: upstreamSourceId,
        })) as { lights?: DiscoveredDome[] };
        if (active && Array.isArray(res?.lights)) {
          const found = res.lights.filter(
            (l) => l.type === "DomeLight" && !l.path.startsWith("/Render/DefaultLights"),
          );
          setDiscoveredDomes(found);
        }
      } catch {
        // Non-fatal while upstream inputs are pending
      } finally {
        if (active) setScanning(false);
      }
    }
    void scanUpstreamDomes();
    return () => {
      active = false;
    };
  }, [upstreamInspectKey, upstreamSourceId, scanNonce]);

  const toggleExpanded = (key: string) =>
    setExpandedKeys((prev) => ({ ...prev, [key]: !prev[key] }));

  async function pickHdriFile(): Promise<{ id: string; nextDeps: Dependency[]; fileName: string } | null> {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const picked = await open({
        multiple: false,
        filters: [
          {
            name: "HDRI Environment",
            extensions: ["hdr", "exr", "png", "jpg", "jpeg", "tif", "tiff"],
          },
        ],
      });
      if (!picked || typeof picked !== "string") return null;
      const { dependencies: nextDeps, ids } = registerFiles(dependencies, [picked], "asset");
      if (!ids[0]) return null;
      return { id: ids[0], nextDeps, fileName: picked.split(/[\\/]/).pop() || picked };
    } catch (err) {
      onStatus(String(err));
      return null;
    }
  }

  function findOverrideForPath(path: string): HdriDomeItem | undefined {
    return domes.find((d) => d.mode === "override" && d.primPath === path);
  }

  function isUpstreamDomeEnabled(path: string): boolean {
    const ov = findOverrideForPath(path);
    return ov ? ov.enabled : true;
  }

  /** Single-active (solo/radio) switcher: turning one dome ON disables all other domes (upstream + created + primary). */
  function setSoloActive(target: { kind: "primary" } | { kind: "upstream"; path: string } | { kind: "created"; id: string }, turnOn: boolean) {
    const nextPrimaryEnabled = target.kind === "primary" ? turnOn : (turnOn ? false : primaryEnabled);

    // Build updated domes array: preserve existing overrides/created domes, and ensure every discovered upstream dome has an explicit state when soloing
    const nextDomes: HdriDomeItem[] = [];
    const seenOverridePaths = new Set<string>();

    for (const d of domes) {
      if (d.mode === "override") {
        seenOverridePaths.add(d.primPath);
        const isTarget = target.kind === "upstream" && d.primPath === target.path;
        nextDomes.push({
          ...d,
          enabled: isTarget ? turnOn : (turnOn ? false : d.enabled),
        });
      } else {
        const isTarget = target.kind === "created" && d.id === target.id;
        nextDomes.push({
          ...d,
          enabled: isTarget ? turnOn : (turnOn ? false : d.enabled),
        });
      }
    }

    for (const up of discoveredDomes) {
      if (seenOverridePaths.has(up.path)) continue;
      const isTarget = target.kind === "upstream" && up.path === target.path;
      if (isTarget || turnOn) {
        nextDomes.push({
          id: crypto.randomUUID(),
          primPath: up.path,
          mode: "override",
          enabled: isTarget ? turnOn : false,
        });
      }
    }

    onChange({
      ...hdri,
      enabled: nextPrimaryEnabled,
      domes: nextDomes,
    });
  }

  function patchUpstreamOverride(path: string, patch: Partial<HdriDomeItem>, nextDeps?: Dependency[]) {
    const existing = findOverrideForPath(path);
    const nextDomes = existing
      ? domes.map((d) => (d.id === existing.id ? { ...d, ...patch } : d))
      : [
          ...domes,
          {
            id: crypto.randomUUID(),
            primPath: path,
            mode: "override" as const,
            enabled: true,
            ...patch,
          },
        ];
    onChange({ ...hdri, domes: nextDomes }, nextDeps);
  }

  function resetUpstreamOverride(path: string) {
    const nextDomes = domes.filter((d) => !(d.mode === "override" && d.primPath === path));
    onChange({ ...hdri, domes: nextDomes });
    onStatus(`Reset overrides for ${path.split("/").pop() || path}`);
  }

  function addNewDome() {
    const existingPaths = [
      PRIMARY_DOME_PATH,
      ...discoveredDomes.map((d) => d.path),
      ...domes.map((d) => d.primPath),
    ];
    const id = crypto.randomUUID();
    const primPath = nextUniqueDomePath(existingPaths);
    const newDome: HdriDomeItem = {
      id,
      primPath,
      mode: "create",
      enabled: true,
      textureDependencyId: null,
      intensity: 1.0,
      exposure: 0.0,
      rotation: 0.0,
      blur: 0.0,
      color: [1, 1, 1],
      textureFormat: "latlong",
    };

    // Solo the newly added dome: deactivate primary, other created domes, and discovered upstream domes
    const nextDomes: HdriDomeItem[] = domes.map((d) => ({ ...d, enabled: false }));
    const seenOverridePaths = new Set(domes.filter((d) => d.mode === "override").map((d) => d.primPath));
    for (const up of discoveredDomes) {
      if (!seenOverridePaths.has(up.path)) {
        nextDomes.push({
          id: crypto.randomUUID(),
          primPath: up.path,
          mode: "override",
          enabled: false,
        });
      }
    }
    nextDomes.push(newDome);
    setExpandedKeys((prev) => ({ ...prev, [id]: true }));
    onChange({ ...hdri, enabled: false, domes: nextDomes });
    onStatus(`Added HDRI dome ${primPath.split("/").pop()}`);
  }

  function patchCreatedDome(id: string, patch: Partial<HdriDomeItem>, nextDeps?: Dependency[]) {
    const nextDomes = domes.map((d) => (d.id === id ? { ...d, ...patch } : d));
    onChange({ ...hdri, domes: nextDomes }, nextDeps);
  }

  function removeCreatedDome(id: string) {
    const nextDomes = domes.filter((d) => d.id !== id);
    onChange({ ...hdri, domes: nextDomes });
  }

  const createdDomes = domes.filter((d) => d.mode === "create");
  const primaryDep = hdri.textureDependencyId
    ? dependencies.find((d) => d.id === hdri.textureDependencyId)
    : undefined;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px", marginBottom: "12px" }}>
      {/* Header & actions */}
      <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
        <h3 className="field-label" style={{ margin: 0, flex: 1 }}>
          HDRI Dome Lights
        </h3>
        <button
          type="button"
          onClick={addNewDome}
          style={{ fontSize: "10px", padding: "2px 6px" }}
          title="Add a new HDRI DomeLight and solo it"
        >
          ＋ Add Dome
        </button>
        {upstreamSourceId && (
          <button
            type="button"
            disabled={scanning}
            onClick={() => setScanNonce((n) => n + 1)}
            style={{ fontSize: "10px", padding: "2px 6px" }}
            title="Rescan upstream scene for DomeLight prims"
          >
            {scanning ? "Scanning…" : "↻ Scan"}
          </button>
        )}
      </div>

      {/* Discovered Upstream DomeLights */}
      {discoveredDomes.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
          <span style={{ fontSize: "10px", color: "#8b9c96" }}>
            Upstream Scene Domes ({discoveredDomes.length})
          </span>
          {discoveredDomes.map((up) => {
            const ov = findOverrideForPath(up.path);
            const active = isUpstreamDomeEnabled(up.path);
            const key = `up:${up.path}`;
            const isOpen = Boolean(expandedKeys[key]);
            const ovDep = ov?.textureDependencyId
              ? dependencies.find((d) => d.id === ov.textureDependencyId)
              : undefined;
            const hasEdits = Boolean(
              ov &&
                (ov.textureDependencyId !== undefined ||
                  ov.intensity !== undefined ||
                  ov.exposure !== undefined ||
                  ov.rotation !== undefined ||
                  ov.blur !== undefined ||
                  ov.color !== undefined ||
                  ov.textureFormat !== undefined),
            );
            return (
              <div
                key={up.path}
                style={{
                  background: "#162329",
                  border: `1px solid ${active ? "#fbbf2466" : "#263840"}`,
                  borderRadius: "6px",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                    padding: "4px 6px",
                    background: isOpen ? "#1a2a31" : "transparent",
                  }}
                >
                  <button
                    type="button"
                    onClick={() => toggleExpanded(key)}
                    style={{ background: "none", border: "none", padding: "0 2px", fontSize: "10px", color: "#9eb6ab", cursor: "pointer" }}
                  >
                    {isOpen ? "▾" : "▸"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setSoloActive({ kind: "upstream", path: up.path }, !active)}
                    title={active ? "Turn OFF this dome" : "Solo this dome (turns off other domes)"}
                    style={{
                      fontSize: "9px",
                      padding: "1px 6px",
                      borderRadius: "10px",
                      ...(active
                        ? { background: "#3a2e12", borderColor: "#fbbf24", color: "#fde68a" }
                        : { color: "#7e908a" }),
                    }}
                  >
                    {active ? "ON" : "OFF"}
                  </button>
                  <button
                    type="button"
                    onClick={() => toggleExpanded(key)}
                    title={up.path}
                    style={{
                      flex: 1,
                      textAlign: "left",
                      background: "none",
                      border: "none",
                      padding: 0,
                      fontSize: "11px",
                      color: active ? "#e4f0ec" : "#7e908a",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                      cursor: "pointer",
                    }}
                  >
                    {up.name}
                  </button>
                  <span style={{ fontSize: "9px", padding: "0 4px", borderRadius: "3px", background: "#2b3b4e", color: "#b8d4f4" }}>
                    Scene
                  </span>
                  {hasEdits && (
                    <button
                      type="button"
                      onClick={() => resetUpstreamOverride(up.path)}
                      title="Reset parameter overrides to upstream values"
                      style={{ fontSize: "9px", padding: "1px 4px" }}
                    >
                      Reset
                    </button>
                  )}
                </div>
                {isOpen && (
                  <DomeEditorBody
                    texturePath={ovDep?.path || up.textureFile || ""}
                    hasTextureDep={Boolean(ov?.textureDependencyId)}
                    intensity={ov?.intensity ?? up.intensity}
                    exposure={ov?.exposure ?? up.exposure}
                    rotation={ov?.rotation ?? up.rotation ?? 0}
                    blur={ov?.blur ?? 0}
                    color={ov?.color ?? up.color}
                    textureFormat={ov?.textureFormat ?? up.textureFormat ?? "latlong"}
                    onBrowseTexture={async () => {
                      const picked = await pickHdriFile();
                      if (picked) {
                        patchUpstreamOverride(up.path, { textureDependencyId: picked.id }, picked.nextDeps);
                        onStatus(`Overrode ${up.name} HDRI: ${picked.fileName}`);
                      }
                    }}
                    onClearTexture={() => patchUpstreamOverride(up.path, { textureDependencyId: undefined })}
                    onPatch={(p) => patchUpstreamOverride(up.path, p)}
                  />
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Primary Node HDRI Dome (/Scene/OrchFlowHDRI) */}
      <div
        style={{
          background: "#162329",
          border: `1px solid ${primaryEnabled ? "#fbbf2466" : "#263840"}`,
          borderRadius: "6px",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "5px",
            padding: "4px 6px",
            background: expandedKeys.primary ? "#1a2a31" : "transparent",
          }}
        >
          <button
            type="button"
            onClick={() => toggleExpanded("primary")}
            style={{ background: "none", border: "none", padding: "0 2px", fontSize: "10px", color: "#9eb6ab", cursor: "pointer" }}
          >
            {expandedKeys.primary ? "▾" : "▸"}
          </button>
          <button
            type="button"
            onClick={() => setSoloActive({ kind: "primary" }, !primaryEnabled)}
            title={primaryEnabled ? "Turn OFF this dome" : "Solo this dome (turns off other domes)"}
            style={{
              fontSize: "9px",
              padding: "1px 6px",
              borderRadius: "10px",
              ...(primaryEnabled
                ? { background: "#3a2e12", borderColor: "#fbbf24", color: "#fde68a" }
                : { color: "#7e908a" }),
            }}
          >
            {primaryEnabled ? "ON" : "OFF"}
          </button>
          <button
            type="button"
            onClick={() => toggleExpanded("primary")}
            title={PRIMARY_DOME_PATH}
            style={{
              flex: 1,
              textAlign: "left",
              background: "none",
              border: "none",
              padding: 0,
              fontSize: "11px",
              color: primaryEnabled ? "#e4f0ec" : "#7e908a",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
              cursor: "pointer",
            }}
          >
            OrchFlowHDRI
          </button>
          <span style={{ fontSize: "9px", padding: "0 4px", borderRadius: "3px", background: "#1f4a3c", color: "#9ef0d0" }}>
            Node
          </span>
        </div>
        {expandedKeys.primary && (
          <DomeEditorBody
            texturePath={primaryDep?.path || ""}
            hasTextureDep={Boolean(hdri.textureDependencyId)}
            intensity={hdri.intensity}
            exposure={hdri.exposure}
            rotation={hdri.rotation}
            blur={hdri.blur ?? 0}
            color={hdri.color}
            textureFormat={hdri.textureFormat}
            onBrowseTexture={async () => {
              const picked = await pickHdriFile();
              if (picked) {
                onChange({ ...hdri, textureDependencyId: picked.id }, picked.nextDeps);
                onStatus(`Linked HDRI: ${picked.fileName}`);
              }
            }}
            onClearTexture={() => onChange({ ...hdri, textureDependencyId: null })}
            onPatch={(p) => onChange({ ...hdri, ...p })}
          />
        )}
      </div>

      {/* Additional Created HDRI Domes */}
      {createdDomes.map((dome) => {
        const isOpen = Boolean(expandedKeys[dome.id]);
        const domeDep = dome.textureDependencyId
          ? dependencies.find((d) => d.id === dome.textureDependencyId)
          : undefined;
        const shortName = dome.primPath.split("/").filter(Boolean).pop() || dome.primPath;
        return (
          <div
            key={dome.id}
            style={{
              background: "#162329",
              border: `1px solid ${dome.enabled ? "#fbbf2466" : "#263840"}`,
              borderRadius: "6px",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "5px",
                padding: "4px 6px",
                background: isOpen ? "#1a2a31" : "transparent",
              }}
            >
              <button
                type="button"
                onClick={() => toggleExpanded(dome.id)}
                style={{ background: "none", border: "none", padding: "0 2px", fontSize: "10px", color: "#9eb6ab", cursor: "pointer" }}
              >
                {isOpen ? "▾" : "▸"}
              </button>
              <button
                type="button"
                onClick={() => setSoloActive({ kind: "created", id: dome.id }, !dome.enabled)}
                title={dome.enabled ? "Turn OFF this dome" : "Solo this dome (turns off other domes)"}
                style={{
                  fontSize: "9px",
                  padding: "1px 6px",
                  borderRadius: "10px",
                  ...(dome.enabled
                    ? { background: "#3a2e12", borderColor: "#fbbf24", color: "#fde68a" }
                    : { color: "#7e908a" }),
                }}
              >
                {dome.enabled ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                onClick={() => toggleExpanded(dome.id)}
                title={dome.primPath}
                style={{
                  flex: 1,
                  textAlign: "left",
                  background: "none",
                  border: "none",
                  padding: 0,
                  fontSize: "11px",
                  color: dome.enabled ? "#e4f0ec" : "#7e908a",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  cursor: "pointer",
                }}
              >
                {shortName}
              </button>
              <span style={{ fontSize: "9px", padding: "0 4px", borderRadius: "3px", background: "#1f4a3c", color: "#9ef0d0" }}>
                Node
              </span>
              <button
                type="button"
                className="danger"
                onClick={() => removeCreatedDome(dome.id)}
                title="Delete this HDRI dome"
                style={{ fontSize: "9px", padding: "1px 4px" }}
              >
                ✕
              </button>
            </div>
            {isOpen && (
              <>
                <div style={{ padding: "6px 8px 0", borderTop: "1px solid #22333b" }}>
                  <label style={{ margin: 0, fontSize: "10px", color: "#9eb6ab" }}>
                    Prim Path
                    <input
                      type="text"
                      value={dome.primPath}
                      onChange={(e) => patchCreatedDome(dome.id, { primPath: e.target.value })}
                      style={{ width: "100%", padding: "3px 5px", fontSize: "10px", marginTop: "2px" }}
                    />
                  </label>
                </div>
                <DomeEditorBody
                  texturePath={domeDep?.path || ""}
                  hasTextureDep={Boolean(dome.textureDependencyId)}
                  intensity={dome.intensity ?? 1.0}
                  exposure={dome.exposure ?? 0.0}
                  rotation={dome.rotation ?? 0.0}
                  blur={dome.blur ?? 0.0}
                  color={dome.color ?? [1, 1, 1]}
                  textureFormat={dome.textureFormat ?? "latlong"}
                  onBrowseTexture={async () => {
                    const picked = await pickHdriFile();
                    if (picked) {
                      patchCreatedDome(dome.id, { textureDependencyId: picked.id }, picked.nextDeps);
                      onStatus(`Linked HDRI: ${picked.fileName}`);
                    }
                  }}
                  onClearTexture={() => patchCreatedDome(dome.id, { textureDependencyId: null })}
                  onPatch={(p) => patchCreatedDome(dome.id, p)}
                />
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}
