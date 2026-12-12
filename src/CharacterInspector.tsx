import { CanvasReferenceInput, CanvasReferenceSelect } from "./CanvasReferencePicker";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import {
  defaultCharacterSettings,
  registerFiles,
  type AttachmentAxis,
  type CharacterAnimationOverride,
  type CharacterClothCache,
  type CharacterHeadGroom,
  type CharacterJointAttachment,
  type CharacterSettings,
  type CharacterSkeletonBinding,
  type CharacterSkeletonMerge,
  type Dependency,
} from "./fileRegistry";
import { NumberInput } from "./NumberInput";
import { PrimSelectionPicker } from "./PrimSelectionPicker";
import { InspectorHint } from "./InspectorHint";
import { resetJointAttachmentPivot } from "./TransformGizmo";

type SkeletonInfo = {
  path: string;
  name: string;
  joints: string[];
  instanceProxy: boolean;
};

const attachmentAxes: AttachmentAxis[] = ["X", "-X", "Y", "-Y", "Z", "-Z"];
const attachmentScalePresets = [0.01, 1, 100];

type AnimationInfo = {
  path: string;
  name: string;
  jointCount: number;
  startTime: number;
  endTime: number;
  timeSampleCount: number;
  instanceProxy: boolean;
};

type StagePrimInfo = {
  path: string;
  name: string;
  typeName: string;
  isMesh: boolean;
  isCurves?: boolean;
};

type CharacterScanCacheEntry = {
  skeletons: SkeletonInfo[];
  animations: AnimationInfo[];
  prims: StagePrimInfo[];
};

const MAX_CHARACTER_SCAN_CACHE = 32;
const characterScanCache = new Map<string, CharacterScanCacheEntry>();

function characterScanCacheKey(graph: string | null): string | null {
  if (!graph) return null;
  try {
    const parsed = JSON.parse(graph) as {
      targetNodeId?: string;
      nodes?: Array<Record<string, unknown>>;
      edges?: unknown;
      dependencies?: unknown;
    };
    const targetId = parsed.targetNodeId;
    const normalizedNodes = Array.isArray(parsed.nodes)
      ? parsed.nodes.map((n) => {
          if (n && n.id === targetId) {
            const { character: _character, ...rest } = n;
            return rest;
          }
          return n;
        })
      : parsed.nodes;
    return JSON.stringify({
      targetNodeId: targetId,
      nodes: normalizedNodes,
      edges: parsed.edges,
      dependencies: parsed.dependencies,
    });
  } catch {
    return graph;
  }
}

function storeCharacterScanCache(key: string, entry: CharacterScanCacheEntry) {
  if (characterScanCache.has(key)) characterScanCache.delete(key);
  characterScanCache.set(key, entry);
  if (characterScanCache.size > MAX_CHARACTER_SCAN_CACHE) {
    const oldest = characterScanCache.keys().next().value;
    if (oldest !== undefined) characterScanCache.delete(oldest);
  }
}

function makeRuleId(prefix: string): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function hairQueryMatches(rawQuery: string, primPath: string): boolean {
  const terms = rawQuery
    .split(",")
    .map((t) => t.trim().toLowerCase())
    .filter(Boolean);
  const includes = terms.filter((t) => !t.startsWith("!"));
  const excludes = terms
    .filter((t) => t.startsWith("!"))
    .map((t) => t.slice(1).trim())
    .filter(Boolean);
  const low = primPath.toLowerCase();
  const nameLow = (primPath.split("/").pop() || "").toLowerCase();
  const hit = (term: string): boolean => {
    if (term === "*") return true;
    if (/[*?[]/.test(term)) {
      const escaped = term
        .replace(/[.+^${}()|[\]\\]/g, "\\$&")
        .replace(/\*/g, ".*")
        .replace(/\?/g, ".");
      try {
        const re = new RegExp(`^${escaped}$`);
        return re.test(low) || re.test(nameLow);
      } catch {
        return false;
      }
    }
    if (term.startsWith("/")) {
      const trimmed = term.replace(/\/+$/, "");
      return low === trimmed || low.startsWith(`${trimmed}/`);
    }
    return low.includes(term);
  };
  if (excludes.some(hit)) return false;
  if (includes.length === 0 || includes.includes("*")) return true;
  return includes.some(hit);
}

function characterQueryMatches(rawQuery: string, primPath: string): boolean {
  if (hairQueryMatches(rawQuery, primPath)) return true;
  const parts = primPath.split("/");
  if (parts.length >= 4 && parts[1] === "Scene" && parts[2].startsWith("Branch_")) {
    const unbranched = "/Scene/" + parts.slice(3).join("/");
    return hairQueryMatches(rawQuery, unbranched);
  }
  return false;
}

function filterOutermostStagePrims(prims: StagePrimInfo[]): StagePrimInfo[] {
  const sorted = [...prims].sort((a, b) => a.path.localeCompare(b.path));
  const out: StagePrimInfo[] = [];
  const prefixes: string[] = [];
  for (const p of sorted) {
    if (prefixes.some((pref) => p.path === pref || p.path.startsWith(`${pref}/`))) continue;
    out.push(p);
    prefixes.push(p.path);
  }
  return out;
}

function CharacterOptions({ title, count, active, children }: {
  title: string;
  count: number;
  active?: boolean;
  children: ReactNode;
}) {
  const details = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    if (active && details.current) details.current.open = true;
  }, [active]);
  return (
    <details className="inspector-section" ref={details}>
      <summary><strong>{title}</strong>{count > 0 && <span className="inspector-section-count"> · {count}</span>}</summary>
      <div className="inspector-section-body">{children}</div>
    </details>
  );
}

export function CharacterInspector({
  value,
  graph,
  inputLabels,
  dependencies,
  currentFrame,
  onChange,
  onStatus,
  activeJointGizmoId,
  onToggleJointGizmo,
  onSnapJointPivotToOrbit,
}: {
  value: CharacterSettings | null | undefined;
  graph: string | null;
  inputLabels: ReadonlyMap<string, string>;
  dependencies: Dependency[];
  currentFrame?: number;
  onChange: (next: CharacterSettings, nextDependencies?: Dependency[]) => void;
  onStatus?: (msg: string) => void;
  activeJointGizmoId?: string | null;
  onToggleJointGizmo?: (ruleId: string) => void;
  onSnapJointPivotToOrbit?: (ruleId: string) => void;
}) {
  const cfg: CharacterSettings = {
    ...defaultCharacterSettings,
    ...(value || {}),
    skeletonMerges: value?.skeletonMerges || [],
    animationOverrides: value?.animationOverrides || [],
    jointAttachments: value?.jointAttachments || [],
    skeletonBindings: value?.skeletonBindings || [],
    clothCaches: value?.clothCaches || [],
    headGrooms: value?.headGrooms || [],
  };

  const [draft, setDraft] = useState<CharacterSettings>(cfg);
  const skeletonMerges = draft.skeletonMerges ?? [];
  const [skinningPicker, setSkinningPicker] = useState<"body" | "clothing" | null>(null);
  const [skinningPicks, setSkinningPicks] = useState<string[]>([]);
  const [skinningPickerError, setSkinningPickerError] = useState("");
  const clothingRows = draft.skinnedClothing ?? [];
  const canPickSkinningMeshes = !!graph && isTauri();
  function characterInputGraph() {
    if (!graph) return "";
    const input = JSON.parse(graph);
    return JSON.stringify({
      ...input,
      nodes: input.nodes.map((node: { id: string }) => {
        if (node.id === input.targetNodeId) return { ...node, _inspectCharacterInputs: true };
        const label = inputLabels.get(node.id);
        return label ? { ...node, label } : node;
      }),
    });
  }
  const skinningPickerGraph = skinningPicker ? characterInputGraph() : "";
  const debounceRef = useRef<number | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  useEffect(() => {
    setDraft(cfg);
  }, [value]);

  useEffect(() => {
    return () => {
      scanSeqRef.current += 1;
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
      }
    };
  }, []);

  const commitNow = (patch: Partial<CharacterSettings>, nextDeps?: Dependency[]) => {
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    const next = { ...draft, ...patch };
    setDraft(next);
    onChangeRef.current(next, nextDeps);
  };

  const commitDebounced = (patch: Partial<CharacterSettings>) => {
    const next = { ...draft, ...patch };
    setDraft(next);
    if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      debounceRef.current = null;
      onChangeRef.current(next);
    }, 250);
  };

  function setClothingBody(path: string) {
    if (path === (draft.clothingBodyPath ?? "")) return;
    commitNow({
      clothingBodyPath: path,
      skinnedClothing: clothingRows.map(row => ({ ...row, transferWeights: false, transferFrame: undefined })),
    });
  }

  function openSkinningPicker(kind: "body" | "clothing") {
    setSkinningPicks(kind === "body"
      ? (draft.clothingBodyPath ? [draft.clothingBodyPath] : [])
      : clothingRows.flatMap(row => row.primPath ? [row.primPath] : []));
    setSkinningPickerError("");
    setSkinningPicker(kind);
  }

  function applySkinningPicks() {
    if (skinningPicker === "body") {
      setClothingBody(skinningPicks[0] ?? "");
    } else {
      const picks = new Set(skinningPicks);
      const next = clothingRows.filter(row => !row.primPath || picks.delete(row.primPath));
      for (const path of picks) {
        next.push({ id: makeRuleId("clothing"), primPath: path, transferWeights: false });
      }
      if (next.length > 256) {
        setSkinningPickerError("A Character node can store up to 256 clothing rows.");
        return;
      }
      commitNow({ skinnedClothing: next });
    }
    setSkinningPicker(null);
  }

  const scanKey = characterScanCacheKey(graph);
  const cachedScan = scanKey ? characterScanCache.get(scanKey) ?? null : null;
  const [skeletons, setSkeletons] = useState<SkeletonInfo[] | null>(() => cachedScan?.skeletons ?? null);
  const [animations, setAnimations] = useState<AnimationInfo[] | null>(() => cachedScan?.animations ?? null);
  const [stagePrims, setStagePrims] = useState<StagePrimInfo[] | null>(() => cachedScan?.prims ?? null);
  const [scanning, setScanning] = useState(false);
  const [exportingBody, setExportingBody] = useState(false);
  const [scanError, setScanError] = useState("");
  const scanSeqRef = useRef(0);
  const graphRef = useRef(graph);
  graphRef.current = graph;

  async function scanSkeletons(targetGraph = graphRef.current, targetKey = scanKey) {
    if (!targetGraph || !targetKey || !isTauri()) return;
    const seq = ++scanSeqRef.current;
    setScanning(true);
    setScanError("");
    try {
      const res = await invoke<{
        skeletons?: SkeletonInfo[];
        animations?: AnimationInfo[];
        prims?: StagePrimInfo[];
      }>("usd_request", {
        request: { operation: "inspect_stage_skeletons", graph: JSON.parse(targetGraph) },
      });
      const entry: CharacterScanCacheEntry = {
        skeletons: res?.skeletons || [],
        animations: res?.animations || [],
        prims: res?.prims || [],
      };
      storeCharacterScanCache(targetKey, entry);
      if (scanSeqRef.current !== seq) return;
      setSkeletons(entry.skeletons);
      setAnimations(entry.animations);
      setStagePrims(entry.prims);
    } catch (e) {
      if (scanSeqRef.current !== seq) return;
      setScanError(String(e));
    } finally {
      if (scanSeqRef.current === seq) setScanning(false);
    }
  }

  useEffect(() => {
    if (!scanKey || !graphRef.current) {
      scanSeqRef.current += 1;
      setSkeletons(null);
      setAnimations(null);
      setStagePrims(null);
      setScanError("");
      setScanning(false);
      return;
    }
    const hit = characterScanCache.get(scanKey);
    if (hit) {
      scanSeqRef.current += 1;
      setSkeletons(hit.skeletons);
      setAnimations(hit.animations);
      setStagePrims(hit.prims);
      setScanError("");
      setScanning(false);
      return;
    }
    if (isTauri()) {
      void scanSkeletons(graphRef.current, scanKey);
    }
  }, [scanKey]);

  const resolveJointsForSkeleton = (skelPath: string): string[] => {
    if (!skeletons || skeletons.length === 0) return [];
    const wanted = (skelPath || draft.baseSkeletonPath || "").trim();
    const match =
      (wanted && skeletons.find((s) => s.path === wanted || s.path.endsWith(wanted))) ||
      skeletons[0];
    return match?.joints || [];
  };

  const addAnimationOverride = () => {
    const firstAnim = animations?.[0]?.path || "";
    const nextRule: CharacterAnimationOverride = {
      id: makeRuleId("anim"),
      enabled: true,
      skeletonPath: draft.baseSkeletonPath || "",
      animationPath: firstAnim,
      mode: "pose",
      poseTime: animations?.[0]?.startTime ?? 0,
    };
    commitNow({ animationOverrides: [...draft.animationOverrides, nextRule] });
  };

  const updateAnimationOverride = (
    id: string,
    patch: Partial<CharacterAnimationOverride>,
    immediate = false
  ) => {
    const next = draft.animationOverrides.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ animationOverrides: next });
    else commitDebounced({ animationOverrides: next });
  };

  const removeAnimationOverride = (id: string) => {
    commitNow({ animationOverrides: draft.animationOverrides.filter((r) => r.id !== id) });
  };

  const addSkeletonMerge = () => {
    const resolvedBase = draft.baseSkeletonPath || skeletons?.[0]?.path || "";
    const usedAttached = new Set(skeletonMerges.map((r) => r.attachedSkeletonPath));
    const suggestedAttached =
      skeletons?.find((s) => s.path !== resolvedBase && !usedAttached.has(s.path))?.path || "";
    const nextRule: CharacterSkeletonMerge = {
      id: makeRuleId("merge"),
      enabled: true,
      baseSkeletonPath: draft.baseSkeletonPath || "",
      attachedSkeletonPath: suggestedAttached,
      alignToAnchor: true,
    };
    commitNow({ skeletonMerges: [...skeletonMerges, nextRule] });
  };

  const updateSkeletonMerge = (
    id: string,
    patch: Partial<CharacterSkeletonMerge>,
    immediate = false
  ) => {
    const next = skeletonMerges.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ skeletonMerges: next });
    else commitDebounced({ skeletonMerges: next });
  };

  const removeSkeletonMerge = (id: string) => {
    commitNow({ skeletonMerges: skeletonMerges.filter((r) => r.id !== id) });
  };

  const addSkeletonBinding = () => {
    const nextRule: CharacterSkeletonBinding = {
      id: makeRuleId("skel"),
      enabled: true,
      targetQuery: "",
      skeletonPath: draft.baseSkeletonPath || "",
      deactivateSourceSkeletons: true,
    };
    commitNow({ skeletonBindings: [...draft.skeletonBindings, nextRule] });
  };

  const updateSkeletonBinding = (
    id: string,
    patch: Partial<CharacterSkeletonBinding>,
    immediate = false
  ) => {
    const next = draft.skeletonBindings.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ skeletonBindings: next });
    else commitDebounced({ skeletonBindings: next });
  };

  const removeSkeletonBinding = (id: string) => {
    commitNow({ skeletonBindings: draft.skeletonBindings.filter((r) => r.id !== id) });
  };

  const addJointAttachment = () => {
    const joints = resolveJointsForSkeleton("");
    const nextRule: CharacterJointAttachment = {
      id: makeRuleId("joint"),
      enabled: true,
      targetQuery: "",
      skeletonPath: draft.baseSkeletonPath || "",
      jointName: joints[0] || "",
      offsetTranslation: [0, 0, 0],
      offsetRotation: [0, 0, 0],
      offsetScale: [1, 1, 1],
    };
    commitNow({ jointAttachments: [...draft.jointAttachments, nextRule] });
  };

  const updateJointAttachment = (
    id: string,
    patch: Partial<CharacterJointAttachment>,
    immediate = false
  ) => {
    const next = draft.jointAttachments.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ jointAttachments: next });
    else commitDebounced({ jointAttachments: next });
  };

  const removeJointAttachment = (id: string) => {
    commitNow({ jointAttachments: draft.jointAttachments.filter((r) => r.id !== id) });
  };

  const addClothCache = () => {
    const nextRule: CharacterClothCache = {
      id: makeRuleId("cloth"),
      enabled: true,
      dependencyId: null,
      attachToRoot: true,
      axis: "preserve",
      frontAxis: "preserve",
      scale: 1.0,
      timeOffset: 0.0,
    };
    commitNow({ clothCaches: [...draft.clothCaches, nextRule] });
  };

  const updateClothCache = (
    id: string,
    patch: Partial<CharacterClothCache>,
    immediate = false,
    nextDeps?: Dependency[]
  ) => {
    const next = draft.clothCaches.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ clothCaches: next }, nextDeps);
    else commitDebounced({ clothCaches: next });
  };

  const removeClothCache = (id: string) => {
    commitNow({ clothCaches: draft.clothCaches.filter((r) => r.id !== id) });
  };

  const addHeadGroom = () => {
    const nextRule: CharacterHeadGroom = {
      id: makeRuleId("groom"),
      enabled: true,
      sourceMode: "upstream",
      dependencyId: null,
      targetQuery: "",
      attachMode: "joint",
      skeletonPath: draft.baseSkeletonPath || "",
      headJointName: "",
      headMeshPath: "",
    };
    commitNow({ headGrooms: [...draft.headGrooms, nextRule] });
  };

  const updateHeadGroom = (
    id: string,
    patch: Partial<CharacterHeadGroom>,
    immediate = false,
    nextDeps?: Dependency[]
  ) => {
    const next = draft.headGrooms.map((r) => (r.id === id ? { ...r, ...patch } : r));
    if (immediate) commitNow({ headGrooms: next }, nextDeps);
    else commitDebounced({ headGrooms: next });
  };

  const removeHeadGroom = (id: string) => {
    commitNow({ headGrooms: draft.headGrooms.filter((r) => r.id !== id) });
  };

  async function browseHeadGroom(id: string) {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const picked = await open({
        multiple: false,
        filters: [
          {
            name: "Hair Groom (Alembic / USD)",
            extensions: ["abc", "usd", "usda", "usdc"],
          },
        ],
      });
      if (!picked || typeof picked !== "string") return;
      const { dependencies: nextDeps, ids } = registerFiles(
        dependencies,
        [picked],
        "usd"
      );
      updateHeadGroom(id, { dependencyId: ids[0], sourceMode: "file" }, true, nextDeps);
      onStatus?.(`Linked head groom: ${picked.split(/[\\/]/).pop()}`);
    } catch (e) {
      onStatus?.(`Head groom browse failed: ${String(e)}`);
    }
  }

  async function browseClothCache(id: string) {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const picked = await open({
        multiple: false,
        filters: [
          {
            name: "Simulated Cloth Cache",
            extensions: ["usd", "usda", "usdc", "abc"],
          },
        ],
      });
      if (!picked || typeof picked !== "string") return;
      const { dependencies: nextDeps, ids } = registerFiles(
        dependencies,
        [picked],
        "usd"
      );
      updateClothCache(id, { dependencyId: ids[0] }, true, nextDeps);
      onStatus?.(`Linked cloth cache: ${picked.split(/[\\/]/).pop()}`);
    } catch (e) {
      onStatus?.(`Cloth cache browse failed: ${String(e)}`);
    }
  }

  async function exportAnimatedBody() {
    if (!graph || !isTauri()) return;
    try {
      const { save } = await import("@tauri-apps/plugin-dialog");
      const outputPath = await save({
        defaultPath: "character_body_anim.usd",
        filters: [{ name: "USD Stage", extensions: ["usd", "usda", "usdc"] }],
      });
      if (!outputPath) return;
      setExportingBody(true);
      setScanError("");
      const res = await invoke<{
        path?: string;
        meshCount?: number;
        frameCount?: number;
      }>("usd_request", {
        request: {
          operation: "export_character_body",
          graph: JSON.parse(graph),
          outputPath,
        },
      });
      onStatus?.(
        `Exported animated body USD (${res?.meshCount ?? 0} mesh(es), ${res?.frameCount ?? 1} frame(s)) to ${res?.path || outputPath}`
      );
    } catch (e) {
      setScanError(String(e));
      onStatus?.(`Export animated body failed: ${String(e)}`);
    } finally {
      setExportingBody(false);
    }
  }

  function skeletonField(value: string, label: string, onChange: (path: string, immediate: boolean) => void) {
    if (!skeletons?.length) {
      return <input aria-label={label} value={value} title={value} placeholder="Base skeleton"
        onChange={event => onChange(event.target.value, false)} />;
    }
    return (
      <CanvasReferenceSelect aria-label={label} value={value} title={value}
        onValueChange={path => onChange(path, true)}>
        <option value="">Base skeleton</option>
        {value && !skeletons.some(skeleton => skeleton.path === value) && <option value={value}>{value}</option>}
        {skeletons.map(skeleton => <option key={skeleton.path} value={skeleton.path} title={skeleton.path}>{skeleton.name}</option>)}
      </CanvasReferenceSelect>
    );
  }

  return (
    <div className="inspector-stack character-inspector">
      <div className="inspector-section-toolbar">
        <button type="button" onClick={() => void scanSkeletons()} disabled={!graph || scanning}>
          {scanning ? "Scanning…" : "Scan inputs"}
        </button>
        <button type="button" onClick={exportAnimatedBody} disabled={!graph || exportingBody} title="Bake animated body meshes to USD for Marvelous Designer">
          {exportingBody ? "Exporting…" : "Export body USD…"}
        </button>
      </div>
      {scanError && <p className="hint" style={{ color: "#f87171", margin: 0 }}>{scanError}</p>}
      {skeletons !== null && (
        <small style={{ opacity: 0.75, fontSize: "11px" }}>
          Found {skeletons.length} skeleton(s), {animations?.length || 0} animation(s).
        </small>
      )}

      <label>
        <span className="field-label">Default Base Skeleton</span>
        {skeletons && skeletons.length > 0 ? (
          <CanvasReferenceSelect
            value={draft.baseSkeletonPath}
            onValueChange={path => commitNow({ baseSkeletonPath: path })}
          >
            <option value="">Auto-detect first skeleton</option>
            {skeletons.map((s) => (
              <option key={s.path} value={s.path}>
                {s.name} ({s.joints.length} joints) — {s.path}
              </option>
            ))}
          </CanvasReferenceSelect>
        ) : (
          <input
            type="text"
            title={draft.baseSkeletonPath}
            value={draft.baseSkeletonPath}
            onChange={(e) => commitDebounced({ baseSkeletonPath: e.target.value })}
            placeholder="Auto-detect (or /Scene/Branch_.../Skeleton)"
          />
        )}
      </label>

      <section className="inspector-section inspector-stack">
        <div className="inspector-section-toolbar">
          <strong>Merge skeletons (Head + Body)</strong>
          <button type="button" onClick={addSkeletonMerge}>Add merge</button>
        </div>
        <p className="hint">
          Stitch an attached skeleton (e.g. MetaHuman/Blender/USD head rig) onto a base body skeleton by shared joint names, grafting facial joints and remapping skin weights.
        </p>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table character-binding-table" aria-label="Skeleton merges">
            <colgroup><col className="inspector-row-toggle" /><col /><col /><col className="inspector-row-action" /></colgroup>
            <thead><tr>
              <th scope="col">On</th><th scope="col">Base (Body)</th><th scope="col">Attached (Head)</th>
              <th scope="col" aria-label="Actions" />
            </tr></thead>
            <tbody>
              {!skeletonMerges.length && <tr><td colSpan={4} className="inspector-table-empty">No merged skeletons.</td></tr>}
              {skeletonMerges.map(rule => (
                <tr key={rule.id}>
                  <td><input type="checkbox" aria-label="Enable skeleton merge" checked={rule.enabled}
                    onChange={event => updateSkeletonMerge(rule.id, { enabled: event.target.checked }, true)} /></td>
                  <td>{skeletonField(rule.baseSkeletonPath, "Base skeleton", (baseSkeletonPath, immediate) =>
                    updateSkeletonMerge(rule.id, { baseSkeletonPath }, immediate))}</td>
                  <td><div className="inspector-cell-fields">
                    {skeletons?.length ? (
                      <CanvasReferenceSelect aria-label="Attached skeleton" value={rule.attachedSkeletonPath} title={rule.attachedSkeletonPath}
                        onValueChange={attachedSkeletonPath => updateSkeletonMerge(rule.id, { attachedSkeletonPath }, true)}>
                        <option value="">Choose skeleton…</option>
                        {rule.attachedSkeletonPath && !skeletons.some(s => s.path === rule.attachedSkeletonPath) && (
                          <option value={rule.attachedSkeletonPath}>{rule.attachedSkeletonPath}</option>
                        )}
                        {skeletons.map(s => (
                          <option key={s.path} value={s.path} title={s.path}>{s.name} ({s.joints.length})</option>
                        ))}
                      </CanvasReferenceSelect>
                    ) : (
                      <input aria-label="Attached skeleton" value={rule.attachedSkeletonPath} title={rule.attachedSkeletonPath}
                        placeholder="/Scene/…/HeadSkeleton"
                        onChange={event => updateSkeletonMerge(rule.id, { attachedSkeletonPath: event.target.value })} />
                    )}
                    <label className="checkbox-row" title="Align attached anchor joint onto base anchor joint; uncheck to keep current world placement">
                      <input type="checkbox" checked={rule.alignToAnchor}
                        onChange={event => updateSkeletonMerge(rule.id, { alignToAnchor: event.target.checked }, true)} />
                      Align
                    </label>
                  </div></td>
                  <td><button type="button" className="inspector-remove-row" aria-label="Remove skeleton merge"
                    title="Remove skeleton merge" onClick={() => removeSkeletonMerge(rule.id)}>×</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="inspector-section inspector-stack">
        <div className="inspector-section-toolbar">
          <strong>Animation overrides</strong>
          <button type="button" onClick={addAnimationOverride}>Add override</button>
        </div>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table character-animation-table" aria-label="Animation overrides">
            <colgroup><col className="inspector-row-toggle" /><col /><col /><col className="character-mode-col" /><col className="inspector-row-action" /></colgroup>
            <thead><tr><th scope="col">On</th><th scope="col">Skeleton</th><th scope="col">Animation</th><th scope="col">Playback</th><th scope="col" aria-label="Actions" /></tr></thead>
            <tbody>
              {!draft.animationOverrides.length && <tr><td colSpan={5} className="inspector-table-empty">Uses the source animation.</td></tr>}
              {draft.animationOverrides.map(rule => (
                <tr key={rule.id}>
                  <td><input type="checkbox" aria-label="Enable animation override" checked={rule.enabled}
                    onChange={event => updateAnimationOverride(rule.id, { enabled: event.target.checked }, true)} /></td>
                  <td>{skeletonField(rule.skeletonPath, "Override skeleton", (skeletonPath, immediate) =>
                    updateAnimationOverride(rule.id, { skeletonPath }, immediate))}</td>
                  <td>{animations?.length ? (
                    <select aria-label="Animation prim" value={rule.animationPath} title={rule.animationPath}
                      onChange={event => updateAnimationOverride(rule.id, { animationPath: event.target.value }, true)}>
                      <option value="">Choose animation…</option>
                      {rule.animationPath && !animations.some(a => a.path === rule.animationPath) &&
                        <option value={rule.animationPath}>{rule.animationPath}</option>}
                      {animations.map(a => <option key={a.path} value={a.path} title={a.path}>{a.name} ({a.startTime}–{a.endTime})</option>)}
                    </select>
                  ) : (
                    <input aria-label="Animation prim" title={rule.animationPath} value={rule.animationPath}
                      onChange={event => updateAnimationOverride(rule.id, { animationPath: event.target.value })}
                      placeholder="/Scene/…/Animation" />
                  )}</td>
                  <td><div className="inspector-cell-fields">
                    <select aria-label="Playback mode" value={rule.mode}
                      onChange={event => updateAnimationOverride(rule.id, { mode: event.target.value as "pose" | "clip" }, true)}>
                      <option value="pose">Pose</option><option value="clip">Clip</option>
                    </select>
                    {rule.mode === "pose" && <NumberInput aria-label="Pose frame" title="Pose frame" value={rule.poseTime} step={1}
                      onChange={event => {
                        const poseTime = Number(event.target.value);
                        if (Number.isFinite(poseTime)) updateAnimationOverride(rule.id, { poseTime });
                      }} />}
                  </div></td>
                  <td><button type="button" className="inspector-remove-row" aria-label="Remove animation override"
                    title="Remove animation override" onClick={() => removeAnimationOverride(rule.id)}>×</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="inspector-section inspector-stack">
        <div className="inspector-section-toolbar">
          <strong>Rebind skinned meshes</strong>
          <button type="button" onClick={addSkeletonBinding}>Add binding</button>
        </div>
        <p className="hint">Assign already-weighted meshes to a compatible skeleton. Their existing joint weights are reused.</p>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table character-binding-table" aria-label="Skeleton rebindings">
            <colgroup><col className="inspector-row-toggle" /><col /><col /><col className="inspector-row-action" /></colgroup>
            <thead><tr>
              <th scope="col">On</th><th scope="col">Prim or pattern</th><th scope="col">Skeleton</th>
              <th scope="col" aria-label="Actions" />
            </tr></thead>
            <tbody>
              {!draft.skeletonBindings.length && <tr><td colSpan={4} className="inspector-table-empty">No skeleton rebindings.</td></tr>}
              {draft.skeletonBindings.map(rule => (
                <tr key={rule.id}>
                  <td><input type="checkbox" aria-label="Enable skeleton binding" checked={rule.enabled}
                    onChange={event => updateSkeletonBinding(rule.id, { enabled: event.target.checked }, true)} /></td>
                  <td><CanvasReferenceInput multiplePrims aria-label="Prim or pattern to rebind" value={rule.targetQuery}
                    onValueChange={targetQuery => updateSkeletonBinding(rule.id, { targetQuery })}
                    placeholder="*Shirt*, *Pants*" /></td>
                  <td><div className="inspector-cell-fields">
                    {skeletonField(rule.skeletonPath, "Binding skeleton", (skeletonPath, immediate) =>
                      updateSkeletonBinding(rule.id, { skeletonPath }, immediate))}
                    <label className="checkbox-row" title="Deactivate duplicate source skeletons and animations">
                      <input type="checkbox" checked={rule.deactivateSourceSkeletons}
                        onChange={event => updateSkeletonBinding(rule.id, { deactivateSourceSkeletons: event.target.checked }, true)} />
                      Mute source
                    </label>
                  </div></td>
                  <td><button type="button" className="inspector-remove-row" aria-label="Remove skeleton binding"
                    title="Remove skeleton binding" onClick={() => removeSkeletonBinding(rule.id)}>×</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="inspector-section inspector-stack">
        <div className="inspector-section-toolbar">
          <strong>Transfer clothing weights <InspectorHint label="Clothing pattern syntax"
            text="Patterns match mesh names or full paths if they contain a slash. Use a term, * wildcards, or regex starting with ^ or ending with $. The weight source mesh is excluded." /></strong>
          <button type="button" disabled={!canPickSkinningMeshes} onClick={() => openSkinningPicker("clothing")}>
            Pick clothing…
          </button>
          <button type="button" disabled={clothingRows.length >= 256} onClick={() => commitNow({
            skinnedClothing: [...clothingRows, { id: makeRuleId("clothing"), primPath: "", transferWeights: false }],
          })}>Add path</button>
          <button type="button" disabled={clothingRows.length >= 256} onClick={() => commitNow({
            skinnedClothing: [...clothingRows, { id: makeRuleId("clothing"), primPath: "", meshPattern: "", transferWeights: false }],
          })}>Add pattern</button>
        </div>
        <p className="hint">Copy joint weights from the body to clothing and bind it to the body&apos;s skeleton at the current pose.</p>
        <div className="character-body-picker inspector-section-toolbar">
          <label>
            Weight source mesh
            <CanvasReferenceInput value={draft.clothingBodyPath ?? ""} placeholder="/Scene/…/Body"
              onValueChange={setClothingBody} />
          </label>
          <button type="button" disabled={!canPickSkinningMeshes} onClick={() => openSkinningPicker("body")}>
            Browse meshes…
          </button>
        </div>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table character-clothing-table" aria-label="Clothing weight transfers">
            <colgroup><col /><col className="character-transfer-col" /><col className="inspector-row-action" /></colgroup>
            <thead><tr>
              <th scope="col">Clothing target</th>
              <th scope="col">Weights</th><th scope="col" aria-label="Actions" />
            </tr></thead>
            <tbody>
              {!clothingRows.length && <tr><td colSpan={3} className="inspector-table-empty">Pick clothing meshes or add a pattern.</td></tr>}
              {clothingRows.map(row => {
                const selector = row.meshPattern ?? row.primPath;
                const mode = row.transferMode ?? "voxelHeat";
                const update = (patch: Partial<typeof row>, debounced = false) => (debounced ? commitDebounced : commitNow)({
                  skinnedClothing: clothingRows.map(item => item.id === row.id ? { ...item, ...patch } : item),
                });
                return <tr key={row.id}>
                  <td>{row.meshPattern !== undefined
                    ? <input aria-label="Clothing mesh pattern" placeholder="*Jacket*" title={selector}
                        value={selector} maxLength={512} onChange={event => update({
                          meshPattern: event.target.value, transferWeights: false, transferFrame: undefined,
                        }, true)} />
                    : <CanvasReferenceInput aria-label="Clothing mesh prim" value={row.primPath}
                        placeholder="/Scene/…/Garment" onValueChange={path => update({ primPath: path, transferWeights: false, transferFrame: undefined })} />}
                  </td>
                  <td><div className="inspector-cell-fields">
                    <select aria-label="Weight transfer method" value={mode}
                      onChange={e => update({ transferMode: e.target.value as "voxelHeat" | "surface" })}>
                      <option value="voxelHeat" title="Voxel Heat (GPU)">Voxel heat</option>
                      <option value="surface">Closest surface</option>
                    </select>
                    <div className="inspector-transfer-actions">
                      <span className="inspector-section-count">{row.transferWeights ? "From body" : "Source"}</span>
                      {row.transferWeights ? (
                        <button type="button" onClick={() => update({ transferWeights: false, transferFrame: undefined })}>Use source</button>
                      ) : (
                        <button type="button" disabled={!draft.clothingBodyPath?.trim() || !selector.trim() ||
                          row.primPath === draft.clothingBodyPath ||
                          clothingRows.some(item => item.id !== row.id &&
                            (row.meshPattern === undefined ? item.primPath === row.primPath : item.meshPattern?.trim() === selector.trim()))}
                          onClick={() => update({ transferWeights: true, transferFrame: currentFrame ?? 0, transferMode: mode })}>Transfer</button>
                      )}
                    </div>
                  </div></td>
                  <td><button type="button" className="inspector-remove-row" aria-label={`Remove clothing ${selector || "row"}`}
                    title="Remove clothing row" onClick={() => commitNow({ skinnedClothing: clothingRows.filter(item => item.id !== row.id) })}>×</button></td>
                </tr>;
              })}
            </tbody>
          </table>
        </div>
        {skinningPicker && <PrimSelectionPicker
          open={!!skinningPickerGraph} graph={skinningPickerGraph}
          selection={skinningPicks} onChange={setSkinningPicks}
          onClose={() => setSkinningPicker(null)} onDone={applySkinningPicks}
          selectType="Mesh" single={skinningPicker === "body"}
          title={skinningPicker === "body" ? "Pick the skinning body mesh" : "Pick clothing meshes"}
          description={skinningPickerError || (skinningPicker === "body"
            ? "Choose the mesh that supplies the skeleton weights."
            : "Select the meshes to include as individual clothing rows. Pattern rows stay in the table.")}
          selectionHint={skinningPicker === "body" ? "Choose one mesh." : "Choose one or more meshes."}
        />}
      </section>

      <CharacterOptions title="Joint attachments" count={draft.jointAttachments.length} active={!!activeJointGizmoId}>
        <div className="inspector-section-toolbar">
          <button type="button" onClick={addJointAttachment} style={{ padding: "2px 7px", fontSize: "11px" }}>
            + Add Attachment
          </button>
        </div>
        {draft.jointAttachments.length === 0 && (
          <p className="hint" style={{ margin: 0 }}>Attach rigid props, Xforms, lights, or grooms to skeleton joints.</p>
        )}
        {draft.jointAttachments.map((rule) => {
          const joints = resolveJointsForSkeleton(rule.skeletonPath);
          const forward = rule.forwardAxis ?? "Z";
          const up = rule.upAxis ?? "Y";
          const parallel = (a: AttachmentAxis, b: AttachmentAxis) => a.slice(-1) === b.slice(-1);
          return (
            <div
              key={rule.id}
              style={{
                padding: "6px",
                borderRadius: "4px",
                border: "1px solid rgba(255,255,255,0.12)",
                background: "rgba(0,0,0,0.16)",
                display: "flex",
                flexDirection: "column",
                gap: "5px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
                <label style={{ display: "flex", alignItems: "center", gap: "5px", fontSize: "11px", margin: 0 }}>
                  <input
                    type="checkbox"
                    checked={rule.enabled}
                    onChange={(e) => updateJointAttachment(rule.id, { enabled: e.target.checked }, true)}
                  />
                  Enabled
                </label>
                <div style={{ display: "flex", gap: "4px", alignItems: "center" }}>
                  {onToggleJointGizmo && (
                    <button
                      type="button"
                      disabled={!rule.enabled || !rule.targetQuery.trim() || !rule.jointName.trim()}
                      onClick={() => onToggleJointGizmo(rule.id)}
                      title="Toggle 3D viewport gizmo (Q/W/E/R, X for World/Local) to adjust attachment offset"
                      style={{
                        padding: "1px 6px",
                        fontSize: "11px",
                        ...(activeJointGizmoId === rule.id
                          ? {
                              background: "rgba(99, 102, 241, 0.45)",
                              borderColor: "rgba(129, 140, 248, 0.9)",
                            }
                          : {}),
                      }}
                    >
                      {activeJointGizmoId === rule.id ? "Gizmo On" : "Gizmo"}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => removeJointAttachment(rule.id)}
                    style={{ padding: "1px 6px", fontSize: "11px" }}
                  >
                    Remove
                  </button>
                </div>
              </div>
              <label>
                <span className="field-label">Prim / Xform Wildcard</span>
                <CanvasReferenceInput multiplePrims
                  getBrowseGraph={graph ? characterInputGraph : undefined}
                  type="text"
                  value={rule.targetQuery}
                  onValueChange={path => updateJointAttachment(rule.id, { targetQuery: path })}
                  placeholder="*Helmet*, *Sword*, /Scene/Branch_.../Prop"
                />
              </label>
              <label>
                <span className="field-label">Skeleton</span>
                {skeletons && skeletons.length > 0 ? (
                  <CanvasReferenceSelect
                    value={rule.skeletonPath}
                    onValueChange={path => updateJointAttachment(rule.id, { skeletonPath: path }, true)}
                  >
                    <option value="">Default Base Skeleton</option>
                    {skeletons.map((s) => (
                      <option key={s.path} value={s.path}>{s.path}</option>
                    ))}
                  </CanvasReferenceSelect>
                ) : (
                  <input
                    type="text"
                    title={rule.skeletonPath}
                    value={rule.skeletonPath}
                    onChange={(e) => updateJointAttachment(rule.id, { skeletonPath: e.target.value })}
                    placeholder="Default Base Skeleton"
                  />
                )}
              </label>
              <label>
                <span className="field-label">Joint</span>
                {joints.length > 0 ? (
                  <select
                    value={rule.jointName}
                    onChange={(e) => updateJointAttachment(rule.id, { jointName: e.target.value }, true)}
                  >
                    <option value="">Select joint...</option>
                    {joints.map((j) => (
                      <option key={j} value={j}>{j}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={rule.jointName}
                    onChange={(e) => updateJointAttachment(rule.id, { jointName: e.target.value })}
                    placeholder="head, hand_r, spine_03..."
                  />
                )}
              </label>
              <div className="inspector-pair">
                <label title="Attachment-local axis that points along the joint's +Z">
                  Forward
                  <select value={forward} onChange={event => {
                    const axis = event.target.value as AttachmentAxis;
                    updateJointAttachment(rule.id, { forwardAxis: axis, upAxis: parallel(axis, up) ? forward : up }, true);
                  }}>
                    {attachmentAxes.map(axis => <option key={axis} value={axis}>{axis.startsWith("-") ? axis : "+" + axis}</option>)}
                  </select>
                </label>
                <label title="Attachment-local axis that points along the joint's +Y">
                  Up
                  <select value={up} onChange={event => {
                    const axis = event.target.value as AttachmentAxis;
                    updateJointAttachment(rule.id, { upAxis: axis, forwardAxis: parallel(axis, forward) ? up : forward }, true);
                  }}>
                    {attachmentAxes.map(axis => <option key={axis} value={axis}>{axis.startsWith("-") ? axis : "+" + axis}</option>)}
                  </select>
                </label>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                <span className="field-label">Offset Translate (joint units)</span>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "4px" }}>
                  {[0, 1, 2].map((idx) => (
                    <NumberInput
                      key={idx}
                      value={rule.offsetTranslation[idx]}
                      step={0.01}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (!Number.isFinite(v)) return;
                        const next: [number, number, number] = [...rule.offsetTranslation] as [number, number, number];
                        next[idx] = v;
                        updateJointAttachment(rule.id, { offsetTranslation: next });
                      }}
                    />
                  ))}
                </div>
                <span className="field-label">Offset Rotate (deg)</span>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "4px" }}>
                  {[0, 1, 2].map((idx) => (
                    <NumberInput
                      key={idx}
                      value={rule.offsetRotation[idx]}
                      step={1}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (!Number.isFinite(v)) return;
                        const next: [number, number, number] = [...rule.offsetRotation] as [number, number, number];
                        next[idx] = v;
                        updateJointAttachment(rule.id, { offsetRotation: next });
                      }}
                    />
                  ))}
                </div>
                <span className="field-label">Offset Scale</span>
                <div className="inspector-section-toolbar">
                  {attachmentScalePresets.map(scale => (
                    <button key={scale} type="button"
                      aria-pressed={rule.offsetScale.every(value => Math.abs(value - scale) < 1e-6)}
                      className="nav-action"
                      onClick={() => updateJointAttachment(rule.id, { offsetScale: [scale, scale, scale] }, true)}>
                      ×{scale}
                    </button>
                  ))}
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "4px" }}>
                  {[0, 1, 2].map((idx) => (
                    <NumberInput
                      key={idx}
                      value={rule.offsetScale[idx]}
                      step={0.05}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (!Number.isFinite(v) || v === 0) return;
                        const next: [number, number, number] = [...rule.offsetScale] as [number, number, number];
                        next[idx] = v;
                        updateJointAttachment(rule.id, { offsetScale: next });
                      }}
                    />
                  ))}
                </div>
                <div style={{ display: "flex", gap: "4px", flexWrap: "wrap", marginTop: "3px" }}>
                  {onSnapJointPivotToOrbit && (
                    <button
                      type="button"
                      disabled={!rule.enabled || !rule.targetQuery.trim() || !rule.jointName.trim()}
                      onClick={() => onSnapJointPivotToOrbit(rule.id)}
                      title="Snap the gizmo rotation/scale pivot to the current viewport orbit pivot without moving the attachment"
                      style={{ padding: "2px 6px", fontSize: "11px" }}
                    >
                      Pivot → Orbit
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={!rule.enabled || !rule.targetQuery.trim() || !rule.jointName.trim()}
                    onClick={() => {
                      const p = rule.offsetPivot ?? [0, 0, 0];
                      const r5 = (n: number) => Math.round(n * 100000) / 100000;
                      updateJointAttachment(
                        rule.id,
                        {
                          offsetTranslation: [r5(-p[0]), r5(-p[1]), r5(-p[2])],
                          offsetRotation: [0, 0, 0],
                        },
                        true,
                      );
                    }}
                    title="Move the attachment so the gizmo snaps to the target joint's exact location and rotation"
                    style={{ padding: "2px 6px", fontSize: "11px" }}
                  >
                    Snap → Joint
                  </button>
                  {rule.offsetPivot && rule.offsetPivot.some((v) => Math.abs(v) > 1e-6) && (
                    <button
                      type="button"
                      onClick={() => {
                        updateJointAttachment(
                          rule.id,
                          {
                            offsetPivot: undefined,
                            offsetTranslation: resetJointAttachmentPivot(rule),
                          },
                          true,
                        );
                      }}
                      title="Reset gizmo pivot back to the prim's origin without moving the attachment"
                      style={{ padding: "2px 6px", fontSize: "11px" }}
                    >
                      Reset Pivot
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={
                      rule.offsetTranslation.every((v) => Math.abs(v) < 1e-6) &&
                      rule.offsetRotation.every((v) => Math.abs(v) < 1e-6) &&
                      rule.offsetScale.every((v) => Math.abs(v - 1) < 1e-6) &&
                      !(rule.offsetPivot && rule.offsetPivot.some((v) => Math.abs(v) > 1e-6))
                    }
                    onClick={() => {
                      updateJointAttachment(
                        rule.id,
                        {
                          offsetTranslation: [0, 0, 0],
                          offsetRotation: [0, 0, 0],
                          offsetScale: [1, 1, 1],
                          offsetPivot: undefined,
                        },
                        true,
                      );
                    }}
                    title="Reset translation, rotation, scale, and pivot offsets to default"
                    style={{ padding: "2px 6px", fontSize: "11px" }}
                  >
                    Reset Offsets
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </CharacterOptions>

      <CharacterOptions title="Animated cloth caches" count={draft.clothCaches.length}>
        <div className="inspector-section-toolbar">
          <button type="button" onClick={addClothCache} style={{ padding: "2px 7px", fontSize: "11px" }}>
            + Add Cloth Cache
          </button>
        </div>
        {draft.clothCaches.length === 0 && (
          <p className="hint" style={{ margin: 0 }}>
            Attach simulated .usd/.abc cloth caches to the character root with axis &amp; scale overrides.
          </p>
        )}
        {draft.clothCaches.map((rule) => {
          const dep = rule.dependencyId
            ? dependencies.find((d) => d.id === rule.dependencyId)
            : undefined;
          return (
            <div
              key={rule.id}
              style={{
                padding: "6px",
                borderRadius: "4px",
                border: "1px solid rgba(255,255,255,0.12)",
                background: "rgba(0,0,0,0.16)",
                display: "flex",
                flexDirection: "column",
                gap: "5px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
                <label style={{ display: "flex", alignItems: "center", gap: "5px", fontSize: "11px", margin: 0 }}>
                  <input
                    type="checkbox"
                    checked={rule.enabled}
                    onChange={(e) => updateClothCache(rule.id, { enabled: e.target.checked }, true)}
                  />
                  Enabled
                </label>
                <button
                  type="button"
                  onClick={() => removeClothCache(rule.id)}
                  style={{ padding: "1px 6px", fontSize: "11px" }}
                >
                  Remove
                </button>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                <button type="button" onClick={() => browseClothCache(rule.id)} style={{ padding: "3px 8px", fontSize: "11px" }}>
                  Browse Cache...
                </button>
                <span style={{ fontSize: "11px", opacity: 0.85, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }} title={dep?.path || ""}>
                  {dep ? dep.path.split(/[\\/]/).pop() : "No cache file linked"}
                </span>
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", margin: 0 }}>
                <input
                  type="checkbox"
                  checked={rule.attachToRoot}
                  onChange={(e) => updateClothCache(rule.id, { attachToRoot: e.target.checked }, true)}
                />
                Attach to character root
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                <label>
                  <span className="field-label">Up Axis</span>
                  <select
                    value={rule.axis}
                    onChange={(e) => updateClothCache(rule.id, { axis: e.target.value }, true)}
                  >
                    {["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"].map((ax) => (
                      <option key={ax} value={ax}>{ax}</option>
                    ))}
                  </select>
                </label>
                <label>
                  <span className="field-label">Front Axis</span>
                  <select
                    value={rule.frontAxis}
                    onChange={(e) => updateClothCache(rule.id, { frontAxis: e.target.value }, true)}
                  >
                    {["preserve", "Y", "-Y", "Z", "-Z", "X", "-X"].map((ax) => (
                      <option key={ax} value={ax}>{ax}</option>
                    ))}
                  </select>
                </label>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                <label>
                  <span className="field-label">Uniform Scale</span>
                  <NumberInput
                    value={rule.scale}
                    min={0.0001}
                    step={0.01}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v > 0) updateClothCache(rule.id, { scale: v });
                    }}
                  />
                </label>
                <label>
                  <span className="field-label">Time Offset</span>
                  <NumberInput
                    value={rule.timeOffset}
                    step={1}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v)) updateClothCache(rule.id, { timeOffset: v });
                    }}
                  />
                </label>
              </div>
            </div>
          );
        })}
      </CharacterOptions>

      <CharacterOptions title="Head grooms" count={draft.headGrooms.length}>
        <div className="inspector-section-toolbar">
          <button type="button" onClick={addHeadGroom}>Add groom</button>
        </div>
        <p className="hint">Grooms keep their input alignment and follow the selected head joint or mesh.</p>
        <div className="inspector-table-scroll inspector-table-panel">
          <table className="inspector-table character-groom-table" aria-label="Head groom attachments">
            <colgroup><col className="inspector-row-toggle" /><col /><col className="inspector-row-action" /></colgroup>
            <thead><tr><th scope="col">On</th><th scope="col">Groom attachment</th><th scope="col" aria-label="Actions" /></tr></thead>
            <tbody>
              {!draft.headGrooms.length && <tr><td colSpan={3} className="inspector-table-empty">No groom attachments.</td></tr>}
              {draft.headGrooms.map(rule => {
                const file = dependencies.find(dep => dep.id === rule.dependencyId);
                const joints = resolveJointsForSkeleton(rule.skeletonPath);
                const meshes = stagePrims?.filter(prim => prim.isMesh) ?? [];
                const curves = stagePrims?.filter(prim => prim.isCurves) ?? [];
                const matches = rule.targetQuery.trim() && stagePrims
                  ? filterOutermostStagePrims(stagePrims.filter(prim => characterQueryMatches(rule.targetQuery, prim.path)))
                  : null;
                return (
                  <tr key={rule.id}>
                    <td><input type="checkbox" aria-label="Enable groom attachment" checked={rule.enabled}
                      onChange={event => updateHeadGroom(rule.id, { enabled: event.target.checked }, true)} /></td>
                    <td>
                      <div className="inspector-cell-fields">
                        <div className="inspector-pair">
                          <label>Source
                            <select value={rule.sourceMode} onChange={event => updateHeadGroom(rule.id, {
                              sourceMode: event.target.value as CharacterHeadGroom["sourceMode"],
                            }, true)}>
                              <option value="upstream">Connected input</option>
                              <option value="file">External file</option>
                            </select>
                          </label>
                          <label>Follow
                            <select value={rule.attachMode} onChange={event => updateHeadGroom(rule.id, {
                              attachMode: event.target.value as CharacterHeadGroom["attachMode"],
                            }, true)}>
                              <option value="joint">Head joint</option>
                              <option value="surface">Head mesh surface</option>
                            </select>
                          </label>
                        </div>
                        {rule.sourceMode === "file" ? (
                          <button type="button" className="groom-file-button" title={file?.path} onClick={() => void browseHeadGroom(rule.id)}>
                            {file?.path.split(/[\\/]/).pop() ?? "Browse groom file…"}
                          </button>
                        ) : (
                          <label>Curve prim or pattern
                            <CanvasReferenceInput multiplePrims list={"groom-curves-" + rule.id} value={rule.targetQuery}
                              placeholder="*Hair* or /Scene/…/Curves" onValueChange={targetQuery => updateHeadGroom(rule.id, { targetQuery })} />
                            <datalist id={"groom-curves-" + rule.id}>
                              {curves.map(curve => <option key={curve.path} value={curve.path}>{curve.name}</option>)}
                            </datalist>
                            {matches && <span className="hint">{matches.length ? matches.length + " matching prims" : "No matching prims"}</span>}
                          </label>
                        )}
                        {rule.attachMode === "joint" ? (
                          <div className="inspector-pair">
                            <label>Skeleton
                              {skeletonField(rule.skeletonPath, "Groom skeleton", (skeletonPath, immediate) =>
                                updateHeadGroom(rule.id, { skeletonPath }, immediate))}
                            </label>
                            <label>Joint
                              {joints.length ? (
                                <select value={rule.headJointName} title={rule.headJointName}
                                  onChange={event => updateHeadGroom(rule.id, { headJointName: event.target.value }, true)}>
                                  <option value="">Auto-detect</option>
                                  {rule.headJointName && !joints.includes(rule.headJointName) &&
                                    <option value={rule.headJointName}>{rule.headJointName}</option>}
                                  {joints.map(joint => <option key={joint} value={joint} title={joint}>{joint.split("/").pop()}</option>)}
                                </select>
                              ) : (
                                <input value={rule.headJointName} title={rule.headJointName} placeholder="Auto-detect"
                                  onChange={event => updateHeadGroom(rule.id, { headJointName: event.target.value })} />
                              )}
                            </label>
                          </div>
                        ) : (
                          <label>Head mesh
                            {meshes.length ? (
                              <CanvasReferenceSelect value={rule.headMeshPath} title={rule.headMeshPath}
                                onValueChange={headMeshPath => updateHeadGroom(rule.id, { headMeshPath }, true)}>
                                <option value="">Auto-detect</option>
                                {rule.headMeshPath && !meshes.some(mesh => mesh.path === rule.headMeshPath) &&
                                  <option value={rule.headMeshPath}>{rule.headMeshPath}</option>}
                                {meshes.map(mesh => <option key={mesh.path} value={mesh.path} title={mesh.path}>{mesh.name}</option>)}
                              </CanvasReferenceSelect>
                            ) : (
                              <CanvasReferenceInput value={rule.headMeshPath} placeholder="Auto-detect"
                                onValueChange={headMeshPath => updateHeadGroom(rule.id, { headMeshPath })} />
                            )}
                          </label>
                        )}
                      </div>
                    </td>
                    <td><button type="button" className="inspector-remove-row" aria-label="Remove groom attachment"
                      title="Remove groom attachment" onClick={() => removeHeadGroom(rule.id)}>×</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </CharacterOptions>
    </div>
  );
}
