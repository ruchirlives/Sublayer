import { InstancerViewport } from "./InstancerViewport";
import type { InstancerEditor, InstancerHandle } from "./instancer";
import type { InstancerSettings } from "./fileRegistry";
import { PoseViewportEditor, type LivePoseOverride, type PoseViewportProps } from "./PoseViewportEditor";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode, type RefObject } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { isViewportRenderingPhase, LatestRenderQueue, previewSize, viewportPreparationKey } from "./renderQueue";
import { paintViewportBitmap } from "./viewportImage";
import {
  compositeHybridPasses,
  DEFAULT_HYBRID_SETTINGS,
  projectWorldToScreen,
  type HybridDot,
  type HybridPassCache,
  type HybridSettings,
  type HybridWireframePlacement,
} from "./hybridCompositor";
import { HybridDotOverlay } from "./HybridDotOverlay";
import { hairGuideGraph, viewportGraphContext } from "./viewportGraph";
import { NumberInput } from "./NumberInput";
import { strandPresets, type HairPostEffect } from "./fileRegistry";
import type { AnatomyFitRecord, CacheEditDelta, CacheEditMask, HairGroomDelta, Transform, ViewportCamera, ViewportSettings } from "./fileRegistry";
import { alignTransformToWorldPose, TransformGizmo } from "./TransformGizmo";
import { LightViewportOverlay, type LightOverlayConfig } from "./LightViewportOverlay";
import { EyebrowViewportOverlay, type EyebrowOverlayConfig, type SplineMirrorFrame } from "./EyebrowViewportOverlay";
import { WarpViewportOverlay, type WarpOverlayConfig } from "./WarpViewportOverlay";

type Delegate = { id: string; name: string; support: string };
type OvrtxMode = "realtime" | "pathTracing";
type CameraAnchor = { session: string; fit: number; center: [number, number, number]; radius: number; unitScale?: number; translation?: [number, number, number]; transformTarget?: string | null; gizmoOffset?: [number, number, number] | null; gizmoParentBasis?: [[number, number, number], [number, number, number], [number, number, number]] | null };
type OrbitPick = { prim: string; point?: [number, number, number] | null };
export type TransformEditScope = { key: string; prim?: string; rowIds?: string[]; editRowId?: string };
type TransformEditFrame = { key: string; paths: string[]; pivot?: [number, number, number]; translation?: [number, number, number]; parentBasis?: CameraAnchor["gizmoParentBasis"] };
type PickResult = { sourcePrim?: string; origin?: [number, number, number]; error?: string; prim: string; material?: string | null; point: Frame["pickedPoint"]; mirrorFrame?: SplineMirrorFrame | null; distance?: number | null; orbit?: OrbitPick | null };
type GizmoStrokeResult = {
  center: [number, number, number];
  basis: [[number, number, number], [number, number, number], [number, number, number]];
  polygonCount: number;
  hitCount: number;
};
type Capabilities = {
  version: string;
  viewport: boolean;
  renderers: Delegate[];
  gpu?: string;
  viewportError?: string;
};
type SurfaceDotProjected = {
  id: string;
  mirrorId?: string | null;
  nx: number;
  ny: number;
  depth: number;
  visible: boolean;
  pinned: boolean;
  label?: string;
  tissue?: "bone" | "cartilage" | "muscle" | "soft";
  active?: boolean;
  constrained?: boolean;
  hudLabel?: string;
};
type Frame = {
  instancerHandles?: InstancerHandle[];
  viewProjection?:number[][];
  explodedAnchors?: Array<{ ruleId: string; jointWorld: [number, number, number]; explodedWorld?: [number, number, number] | null }>;
  explodedJoints?: Array<{ name: string; world: [number, number, number] }>;
  poseBones?: { worldPoints: number[][]; worldAxes: number[][][] } | null;
  image: string;
  imageBitmap?: ImageBitmap;
  viewportImageId?: string;
  reusedViewportImage?: boolean;
  width: number;
  height: number;
  renderer: string;
  gpu: string;
  converged: boolean;
  cameraAnchor?: CameraAnchor;
  transformEdit?: TransformEditFrame | null;
  raySamples?:{current:number;target:number};
  frame: number;
  renderMs: number;
  hairSimMs?: number | null;
  hairUploadMs?: number | null;
  groomEncodeMs?: number | null;
  hairSolveStats?: {
    totalStrands: number;
    guideStrands: number;
    fullSolveStrands: number;
    guideSolveGpuMs?: number;
    followerGpuMs?: number;
  } | null;
  captureMs: number;
  totalMs: number;
  roundTripMs: number;
  pngBytes: number;
  interactive?: boolean;
  pickedObject?: {sourcePrim?: string; origin?: [number,number,number];error?:string} | null;
  pickedPrim?: string | null;
  pickedMaterial?: string | null;
  pickedMirrorFrame?: SplineMirrorFrame | null;
  pickedPoint?: [number, number, number] | null;
  pickedOrbit?: OrbitPick | null;
  pickedDistance?: number | null;
  encoding?: string;
  projection?: "perspective" | "orthographic";
  upAxis: string;
  materialMode?: "scene" | "solid" | "mixed";
  selectionInfo?: { materialCount: number; meshCount: number };
  missingAssets?: { path: string; usedBy: string[] }[];
  warnings?: string[];
  graphStats?: {
    uniqueSourceAssets: number;
    prototypes: number;
    instances: number;
    nodeTimings?: Record<string, { ms: number; cached?: boolean }>;
  };
  vramUsedMb?: number | null;
  vramTotalMb?: number | null;
  cachedScenes?: number;
  updateKind?: "resize" | "camera" | "refining" | "transform-overlay" | "cache-hit" | "retained-scene" | "material-delta" | "material-delta-fast" | "full-rebuild" | "hair-delta" | "hair-brush" | "groom-commit" | "groom-xform-delta" | "pose-delta" | "cache-delta" | "postfx-delta" | "stage-diff-noop" | "stage-diff-sync" | "delete-visibility-delta" | "frame-live-anim" | "frame-reopen" | "cloth-sim-step";
  rtxFullCompile?: boolean;
  rtxFullCompileReason?: string | null;
  rtxFullCompileCount?: number;
  sceneMs?: number;
  stepMs?: number;
  hairGroomDeltas?: Record<string, HairGroomDelta>;
  hairGroomNodeId?: string;
  hairGroomGraphHandle?: string | null;
  hairPinnedCount?: number;
  anatomyFitNodeId?: string;
  anatomyFits?: Record<string, AnatomyFitRecord>;
  cacheEditNodeId?: string;
  cacheEditLayerId?: string;
  cacheEditDeltas?: Record<string, CacheEditDelta>;
  cacheEditMasks?: Record<string, CacheEditMask>;
  cacheSimMs?: number;
  surfaceDots?: SurfaceDotProjected[];
  cameraSync?: { panX: number; panY: number; zoom: number } | null;
  cameraTransform?: { translate: [number, number, number]; rotate: [number, number, number] } | null;
  sentCamera?: { panX: number; panY: number; zoom: number; frameFit: number; orbitPivotSeq?: number };
  presentedCamera?: ViewportCamera;
  gizmoStrokeResult?: GizmoStrokeResult | null;
  gizmoStrokeId?: number;
  pickId?: number;
  nativePopupOpen?: boolean;
};
const home: ViewportCamera = { yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0, projection: "perspective" };
const VIEW_PRESETS = [
  { id: "persp", label: "3/4 Persp", yaw: 35, pitch: 20, projection: "perspective" as const },
  { id: "front", label: "Front", yaw: 0, pitch: 0, projection: "orthographic" as const },
  { id: "back", label: "Back", yaw: 180, pitch: 0, projection: "orthographic" as const },
  { id: "right", label: "Right", yaw: 90, pitch: 0, projection: "orthographic" as const },
  { id: "left", label: "Left", yaw: -90, pitch: 0, projection: "orthographic" as const },
  { id: "top", label: "Top", yaw: 0, pitch: 90, projection: "orthographic" as const },
  { id: "bottom", label: "Bottom", yaw: 0, pitch: -90, projection: "orthographic" as const },
] as const;

function normalizeDeg180(deg: number): number {
  const m = ((deg + 180) % 360 + 360) % 360;
  return m === 0 && deg > 0 ? 180 : m - 180;
}
function hashContent(value: string): string {
  let h1 = 0xdeadbeef, h2 = 0x41c64e6d;
  for (let i = 0; i < value.length; i++) {
    const ch = value.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
}

type AnimationRegion = {
  centre?: [number, number, number];
  size: [number, number, number];
  guide?: [number, number, number][];
};

function AnimationVolumeOverlay({ region, matrix }: { region: AnimationRegion; matrix: number[][] }) {
  const { centre, size, guide = [] } = region;
  function project(point: number[]) {
    const p = [...point, 1];
    const projected = [0, 1, 3].map(col => p.reduce((sum, value, row) => sum + value * matrix[row][col], 0));
    return projected[2] > 0 ? [50 + 50 * projected[0] / projected[2], 50 - 50 * projected[1] / projected[2]] : null;
  }
  const points = centre && size?.every(v => Number.isFinite(v) && v > 0)
    ? Array.from({ length: 8 }, (_, i) => project(centre.map((value, axis) =>
      value + (i & (1 << axis) ? 0.5 : -0.5) * size[axis])))
    : [];
  const controls = guide.map(project);
  return <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-label="Flight volume and guide points"
    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none", zIndex: 3 }}>
    {points.flatMap((a, i) => a ? [1, 2, 4].flatMap(mask => {
      const j = i ^ mask;
      const b = points[j];
      return j > i && b ? [<line key={i + "-" + j} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]}
        stroke="#90e0bd" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />] : [];
    }) : [])}
    {controls.map((a, i) => {
      if (!a) return null;
      const b = controls[i + 1] ?? (controls.length >= 3 && i + 1 === controls.length ? controls[0] : null);
      return <g key={i}>
        {b && <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#f0c574" strokeWidth="2"
          strokeDasharray="5 3" vectorEffect="non-scaling-stroke" />}
        <circle cx={a[0]} cy={a[1]} r=".35" fill="#f0c574" />
      </g>;
    })}
  </svg>;
}

export function NativeViewport({
  path,
  graph: sourceGraph,
  confirmPreviewFlatten = false,
  instancerEditor,
  emptyTitle,
  emptyMessage,
  previewControls,
  graphModeRequest,
  cameraModeRequest,
  reloadRequest,
  selectedPrim,
  isolatedPrim: isolatedPrimProp,
  onIsolatedPrimChange,
  hiddenPrims: hiddenPrimsProp,
  onHiddenPrimsChange,
  selectedNodeId,
  cameraKey,
  comparison,
  viewportSettings,
  transformGizmo,
  lightOverlay,
  eyebrowOverlay,
  warpOverlay,
  characterExplodedOverlay,
  frontOrthoRequest,
  orthoViewRequest,
  perspRequest,
  lockOrbit = false,
  poseEditor,
  onRuntime,
  onMode,
  canvasModeHeld = false,
  onSelectPrim,
  onCanvasReferencePick,
  onSurfacePick,
  referencePickId,
  onAddToMaterialX,
  onViewportSettingsChange,
  onViewportError,
  onSceneReady,
  onNodeTimings,
  onCommitHairGroom,
  onCommitHairFx,
  onCommitCacheEdit,
  onCommitAnatomyFit,
  onTimeChange,
  onPlaybackRangeChange,
  motionPluginRevision,
  animationRegion,
  onCameraTransformChange,
  onRenderCameraChange,
  captureFrameRef,
  hybridStateRef,
  framingOverlay,
  dofPickActive,
  onPickFocusDistance,
  onCancelDofPick,
  seekFrameRequest,
  furPaint,
  furRefreshSeq,
}: {
  path: string;
  graph?: string;
  confirmPreviewFlatten?: boolean;
  instancerEditor?: InstancerEditor | null;
  emptyTitle?: string;
  emptyMessage?: string;
  previewControls?: ReactNode;
  graphModeRequest?: number;
  cameraModeRequest?: number;
  reloadRequest?: number | { seq: number; nodeId?: string };
  selectedPrim?:string;
  isolatedPrim?: string | null;
  onIsolatedPrimChange?: (next: string | null) => void;
  hiddenPrims?: string[];
  onHiddenPrimsChange?: (next: string[]) => void;
  selectedNodeId?: string | null;
  cameraKey?:string;
  comparison?:string;
  viewportSettings?: ViewportSettings;
  poseEditor?: PoseViewportProps | null;
  transformGizmo?: {
    nodeId: string;
    transform: Transform;
    scope?: TransformEditScope;
    onChange: (next: Transform, paths?: string[]) => void;
    onCommit?: () => void;
  } | null;
  lightOverlay?: LightOverlayConfig | null;
  eyebrowOverlay?: EyebrowOverlayConfig | null;
  warpOverlay?: WarpOverlayConfig | null;
  characterExplodedOverlay?: ReactNode | ((ctx: {
    viewProjection?: number[][];
    explodedAnchors?: Array<{ ruleId: string; jointWorld: [number, number, number]; explodedWorld?: [number, number, number] | null }>;
    explodedJoints?: Array<{ name: string; world: [number, number, number] }>;
  }) => ReactNode);
  frontOrthoRequest?: number;
  orthoViewRequest?: { preset: "front" | "right" | "back"; seq: number } | null;
  perspRequest?: number;
  lockOrbit?: boolean;
  onRuntime: (text: string) => void;
  onMode: (scene: boolean) => void;
  canvasModeHeld?: boolean;
  onCanvasReferencePick?: (hit: PickResult) => void;
  onSurfacePick?: (point: NonNullable<PickResult["point"]> | null) => void;
  referencePickId?: string;
  onSelectPrim?: (path: string) => void;
  onAddToMaterialX?: (primPath: string) => void;
  onViewportSettingsChange?: (patch: Partial<ViewportSettings>) => void;
  onViewportError?: (error: string) => void;
  onSceneReady?: () => void;
  onNodeTimings?: (timings: Record<string, { ms: number; cached?: boolean }>) => void;
  onCommitHairFx?: (nodeId: string, effect: HairPostEffect | undefined) => void;
  onCommitHairGroom?: (nodeId: string, groomDeltas: Record<string, HairGroomDelta>) => void;
  onCommitAnatomyFit?: (nodeId: string, fits: Record<string, AnatomyFitRecord>) => void;
  onCommitCacheEdit?: (
    nodeId: string,
    layerId: string,
    deltas: Record<string, CacheEditDelta>,
    masks: Record<string, CacheEditMask>,
  ) => void;
  onCameraTransformChange?: (transform: { translate: [number, number, number]; rotate: [number, number, number] }) => void;
  onRenderCameraChange?: (camera: unknown) => void;
  captureFrameRef?: RefObject<(() => Promise<Blob>) | null>;
  hybridStateRef?: RefObject<{ settings: HybridSettings; dots: HybridDot[] } | null>;
  framingOverlay?: React.ReactNode;
  dofPickActive?: boolean;
  onPickFocusDistance?: (distance: number | null) => void;
  onCancelDofPick?: () => void;
  onTimeChange?: (frame: number) => void;
  onPlaybackRangeChange?: (range: [number, number]) => void;
  motionPluginRevision?: number;
  animationRegion?: AnimationRegion;
  seekFrameRequest?: { frame: number; seq: number } | null;
  furPaint?: {
    nodeId: string;
    assignmentId: string;
    parameter: string;
    tool: "paint" | "erase" | "smooth" | "fill";
    radius: number;
    strength: number;
    falloff: number;
    value: number;
    hideFurWhilePainting: boolean;
    mirrorX?: boolean;
    showMaskOnMesh?: boolean;
  } | null;
  furRefreshSeq?: number;
}) {
  const [instancerPreview, setInstancerPreview] = useState<InstancerSettings | null>(null);
  const [combMode, setCombMode] = useState(false);
  const [hairPopupOpen, setHairPopupOpen] = useState(false);
  const [livePhysics, setLivePhysics] = useState(false);
  const [previewHairFx, setPreviewHairFx] = useState(false);
  const guideGraph = useMemo(() => hairGuideGraph(sourceGraph), [sourceGraph]);
  const hasHairFx = guideGraph !== sourceGraph;
  const viewingHairFx = hairPopupOpen && hasHairFx && previewHairFx;
  const guidesOnly = hasHairFx && !viewingHairFx && (combMode || hairPopupOpen || livePhysics);
  const graph = useMemo(() => {
    if (!sourceGraph) return sourceGraph;
    const hideFur = Boolean(furPaint?.hideFurWhilePainting);
    const input = guidesOnly && guideGraph ? guideGraph : sourceGraph;
    if ((!instancerPreview || !instancerEditor) && !hideFur) return input;
    const parsed = JSON.parse(input);
    parsed.nodes = parsed.nodes.map((n: Record<string, unknown> & { id: string; fur?: Record<string, unknown> }) => {
      let out = n;
      if (instancerPreview && instancerEditor && out.id === instancerEditor.nodeId) {
        out = { ...out, instancer: instancerPreview };
      }
      if (hideFur && furPaint && out.id === furPaint.nodeId && out.fur) {
        out = { ...out, fur: { ...out.fur, _paintingActive: true } };
      }
      return out;
    });
    return JSON.stringify(parsed);
  }, [sourceGraph, guideGraph, guidesOnly, instancerPreview, instancerEditor?.nodeId, furPaint?.nodeId, furPaint?.hideFurWhilePainting]);
  const host = useRef<HTMLDivElement>(null);
  const onCommitHairGroomRef = useRef(onCommitHairGroom);
  onCommitHairGroomRef.current = onCommitHairGroom;
  const onCommitCacheEditRef = useRef(onCommitCacheEdit);
  onCommitCacheEditRef.current = onCommitCacheEdit;
  const onCommitAnatomyFitRef = useRef(onCommitAnatomyFit);
  onCommitAnatomyFitRef.current = onCommitAnatomyFit;
  const graphTargetNodeIdRef = useRef<string | null>(null);
  try {
    graphTargetNodeIdRef.current = graph ? (JSON.parse(graph) as { targetNodeId?: string }).targetNodeId ?? null : null;
  } catch {
    graphTargetNodeIdRef.current = null;
  }
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [renderer, setRenderer] = useState(viewportSettings?.renderer || "");
  const [ovrtxMode, setOvrtxMode] = useState<OvrtxMode>(viewportSettings?.ovrtxMode || "pathTracing");
  const [camera, setCamera] = useState<ViewportCamera>(viewportSettings?.camera ?? home);
  const [cameraSession] = useState(() => crypto.randomUUID());
  const [frameFit, setFrameFit] = useState(0);
  const [frameTarget, setFrameTarget] = useState<string | undefined>(undefined);
  const [orbitPivot, setOrbitPivot] = useState<{ target: string; point?: [number, number, number] | null; seq: number } | null>(null);
  const orbitPivotSeqRef = useRef(0);
  const nextPickId = useRef(0);
  const pendingPick = useRef<{
    id: number;
    context: string;
    coords: [number, number];
    meshOnly?: boolean;
    surface?: boolean;
    orbit?: boolean;
    skipVolumes?: boolean;
    targetPrim?: string;
    path?: string;
    renderer?: string;
    resolve: (result: PickResult | null) => void;
  } | null>(null);
  const pendingGizmoStroke = useRef<{
    id: number;
    coords: [number, number, number, number];
    resolve: (res: GizmoStrokeResult | null) => void;
  } | null>(null);
  const nextGizmoStrokeId = useRef(0);
  const [gizmoStrokeLine, setGizmoStrokeLine] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [isolatedPrimState, setIsolatedPrimState] = useState<string | null>(null);
  const [hiddenPrimsState, setHiddenPrimsState] = useState<string[]>([]);
  const furDragRef = useRef(false);
  const furPaintInFlightRef = useRef(false);
  const lastFurPaintMsRef = useRef(0);
  useEffect(() => {
    if (furRefreshSeq && furRefreshSeq > 0) {
      setRevision((r) => r + 1);
    }
  }, [furRefreshSeq]);
  const isolatedPrim = isolatedPrimProp !== undefined ? isolatedPrimProp : isolatedPrimState;
  const hiddenPrims = hiddenPrimsProp !== undefined ? hiddenPrimsProp : hiddenPrimsState;
  const setIsolatedPrim = useCallback((next: string | null | ((cur: string | null) => string | null)) => {
    const resolved = typeof next === "function" ? next(isolatedPrim) : next;
    if (onIsolatedPrimChange) onIsolatedPrimChange(resolved);
    else setIsolatedPrimState(resolved);
  }, [isolatedPrim, onIsolatedPrimChange]);
  const setHiddenPrims = useCallback((next: string[] | ((cur: string[]) => string[])) => {
    const resolved = typeof next === "function" ? next(hiddenPrims) : next;
    if (onHiddenPrimsChange) onHiddenPrimsChange(resolved);
    else setHiddenPrimsState(resolved);
  }, [hiddenPrims, onHiddenPrimsChange]);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; prim: string | null; material?: string | null; orbit?: OrbitPick | null; picking: boolean } | null>(null);
  const [upAxis, setUpAxis] = useState<"Y" | "Z">(viewportSettings?.upAxis || "Y");
  const [purpose, setPurpose] = useState<"render" | "proxy" | "both">("render");
  const [complexity, setComplexity] = useState<"low" | "medium" | "high">("medium");
  const [drawMode, setDrawMode] = useState<"shaded" | "solid" | "wireframe" | "points" | "bounds">("shaded");
  const [size, setSize] = useState({ width: 960, height: 640 });
  const [frame, setFrame] = useState<Frame | null>(null);
  const [lastHairFrame, setLastHairFrame] = useState<
    (Pick<Frame, "hairSimMs" | "hairUploadMs" | "groomEncodeMs" | "hairSolveStats"> & { groomCommitMs?: number }) | null
  >(null);
  const [error, setError] = useState("");
  const onSceneReadyRef = useRef(onSceneReady);
  onSceneReadyRef.current = onSceneReady;
  const onNodeTimingsRef = useRef(onNodeTimings);
  onNodeTimingsRef.current = onNodeTimings;
  useEffect(() => {
    onViewportError?.(error);
  }, [error, onViewportError]);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const [activeStatus, setActiveStatus] = useState<string | null>(null);
  const [cancelledContext, setCancelledContext] = useState<string | null>(null);
  const [presentedContext, setPresentedContext] = useState("");
  const latestContextKeyRef = useRef("");
  const lastPreviewNode = useRef(selectedNodeId);
  const activePreviewRequest = useRef<{ id: string; cancelled: boolean; rendering: boolean; preparationKey: string } | null>(null);
  const confirmPreviewFlattenRef = useRef(confirmPreviewFlatten);
  confirmPreviewFlattenRef.current = confirmPreviewFlatten;
  const declinedFlattenContext = useRef<string | null>(null);
  const [baseSceneMode, setSceneMode] = useState(false);
  const sceneMode = baseSceneMode !== canvasModeHeld;
  useEffect(() => onMode(sceneMode), [onMode, sceneMode]);
  const [revision, setRevision] = useState(0);
  const [reloadTrigger, setReloadTrigger] = useState(0);
  const previousReload = useRef(0);
  const reloadNodeIdRef = useRef<string | undefined>(undefined);
  const [retry, setRetry] = useState(0);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [simulating, setSimulating] = useState(false);
  const [simSession, setSimSession] = useState<{ id: number; originFrame: number; reset?: boolean } | null>(null);
  const [simSingleStepFrame, setSimSingleStepFrame] = useState<number | null>(null);
  const [playStart, setPlayStart] = useState(1);
  const [playEnd, setPlayEnd] = useState(48);
  useEffect(() => {
    onPlaybackRangeChange?.([playStart, playEnd]);
  }, [onPlaybackRangeChange, playStart, playEnd]);
  const hasCacheEditInGraph = useMemo(() => {
    if (!graph) return false;
    return graph.includes('"operation":"cache_edit"');
  }, [graph]);
  const [playLoop, setPlayLoop] = useState(true);
  useEffect(() => {
    onTimeChange?.(time);
  }, [time, onTimeChange]);
  useEffect(() => {
    if (seekFrameRequest && Number.isFinite(seekFrameRequest.frame)) {
      setTime(seekFrameRequest.frame);
    }
  }, [seekFrameRequest]);
  const [cacheSculptMode, setCacheSculptMode] = useState(false);
  const [cacheBrushTool, setCacheBrushTool] = useState<
    "clothDrag" | "clothRelax" | "clothInflate" | "grab" | "smooth" | "inflate" | "muscle" | "fat" | "bone" | "cartilage" | "skinStretch" | "pinch" | "flatten" | "mask" | "unmask"
  >("clothDrag");
  const isAnatomyDotTool = (t: string) =>
    t === "muscle" || t === "fat" || t === "bone" || t === "cartilage" || t === "skinStretch";
  const [dotEditMode, setDotEditMode] = useState<"transform" | "scale">("transform");
  const [dotAnatomyConstrain, setDotAnatomyConstrain] = useState(true);
  const [hoveredDotId, setHoveredDotId] = useState<string | null>(null);
  const dotDragRef = useRef<{ dotId: string; strokeId: number; nx: number; ny: number; moved: boolean } | null>(null);
  const [cacheBrushRadius, setCacheBrushRadius] = useState(0.08);
  const [cacheBrushRadiusText, setCacheBrushRadiusText] = useState("0.08");
  const [cacheBrushStrength, setCacheBrushStrength] = useState(0.75);
  const [anatomyGravity, setAnatomyGravity] = useState(0.65);
  const [anatomyIntensity, setAnatomyIntensity] = useState(1.0);
  const [anatomyGlobalAmount, setAnatomyGlobalAmount] = useState(150.0);
  const [anatomySimSubsteps, setAnatomySimSubsteps] = useState(10);
  const [anatomySimIterations, setAnatomySimIterations] = useState(8);
  const [anatomySkinTension, setAnatomySkinTension] = useState(1.0);
  const [anatomyLivePhysics, setAnatomyLivePhysics] = useState(false);
  const [showEcorcheBone, setShowEcorcheBone] = useState(false);
  const [showEcorcheMuscle, setShowEcorcheMuscle] = useState(false);
  const [showEcorcheFat, setShowEcorcheFat] = useState(false);
  const [showEcorcheCart, setShowEcorcheCart] = useState(false);
  const [showEcorcheSkin, setShowEcorcheSkin] = useState(true);
  const [anatomyBusyMsg, setAnatomyBusyMsg] = useState<string | null>(null);
  const anatomyInitializedRef = useRef(false);
  const applyAllTimerRef = useRef<number | null>(null);
  const applyAllAccumRef = useRef<{ amount: number; clicks: number; tool: string }>({ amount: 0, clicks: 0, tool: "fat" });
  const [cacheBrushStrengthText, setCacheBrushStrengthText] = useState("0.75");
  const [cacheBrushMirror, setCacheBrushMirror] = useState(false);
  const [cacheBrushInvert, setCacheBrushInvert] = useState(false);
  const [showCacheMask, setShowCacheMask] = useState(false);
  const [cacheBrush, setCacheBrush] = useState<{
    nx: number;
    ny: number;
    prevNx: number;
    prevNy: number;
    radius: number;
    screenRadiusFrac?: number;
    strength: number;
    tool: string;
    invert?: boolean;
    mirror?: boolean;
    newStroke?: boolean;
    commitUsd?: boolean;
    commitOnly?: boolean;
    undoStroke?: boolean;
    clearMask?: boolean;
    invertMask?: boolean;
    dotAction?: "add" | "remove" | "clear" | "facePreset" | "dragStart" | "dragMove" | "dragEnd" | "togglePin";
    dotMode?: "transform" | "scale";
    dotId?: string;
    alongNormal?: boolean;
    anatomyConstrain?: boolean;
    strokeId?: number;
    seq: number;
  } | null>(null);
  const cacheDragRef = useRef<{ nx: number; ny: number; strokeId: number; moved: boolean } | null>(null);
  const lastCacheCursor = useRef<{ strokeId: number; nx: number; ny: number } | null>(null);
  const cacheStrokeIdRef = useRef(0);
  const cacheSeqRef = useRef(0);
  const lastDispatchedCacheSeq = useRef(0);
  const [clothPopupOpen, setClothPopupOpen] = useState(false);
  useEffect(() => {
    if (!hairPopupOpen || !hasHairFx) setPreviewHairFx(false);
    if (!hairPopupOpen && !combMode) setLivePhysics(false);
  }, [hairPopupOpen, hasHairFx, combMode]);
  const [clothLivePhysics, setClothLivePhysics] = useState(false);
  const [clothLiveTick, setClothLiveTick] = useState(0);
  const clothLiveResetRef = useRef(false);
  const clothLiveCommitRef = useRef(false);
  const clothDragIdRef = useRef(0);
  const clothMousePullRef = useRef<{ active: boolean; dragId: number; nx: number; ny: number } | null>(null);
  const [clothPopupTool, setClothPopupTool] = useState<
    "orbit" | "pull" | "clothDrag" | "clothRelax" | "clothInflate" | "grab" | "smooth" | "inflate" | "muscle" | "fat" | "bone" | "cartilage" | "skinStretch" | "pinch" | "flatten" | "mask" | "unmask"
  >("pull");
  const popupCacheBrushRef = useRef<{ nx: number; ny: number; strokeId: number; moved: boolean } | null>(null);
  const popupDotDragRef = useRef<{ dotId: string; strokeId: number; nx: number; ny: number; moved: boolean } | null>(null);
  const cacheSculptDirtyRef = useRef(false);
  const [popupCamera, setPopupCamera] = useState<ViewportCamera>(home);
  const [popupFrameFit, setPopupFrameFit] = useState(0);
  const [popupFrameCacheEdit, setPopupFrameCacheEdit] = useState(false);
  const [popupSize, setPopupSize] = useState<{ width: number; height: number }>({ width: 1480, height: 780 });
  const popupNavRef = useRef<{ mode: "orbit" | "pan" | "dolly"; x: number; y: number; cam: ViewportCamera } | null>(null);
  const popupBrushRef = useRef<{ nx: number; ny: number } | null>(null);
  const popupLineRef = useRef<{ nx: number; ny: number } | null>(null);
  const popupResizeTimerRef = useRef<number | null>(null);
  const [popupHoverSeq, setPopupHoverSeq] = useState(0);
  const popupHoverPendingRef = useRef(false);
  const [nativePopup, setNativePopup] = useState(false);
  const rgbaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hybrid, setHybrid] = useState<HybridSettings>(() => {
    const saved = viewportSettings?.hybrid?.settings as Partial<HybridSettings> | undefined;
    return saved
      ? { ...DEFAULT_HYBRID_SETTINGS, ...saved, playing: false, addDotMode: false }
      : DEFAULT_HYBRID_SETTINGS;
  });
  const [hybridDots, setHybridDots] = useState<HybridDot[]>(() => {
    const saved = viewportSettings?.hybrid?.dots as HybridDot[] | undefined;
    return Array.isArray(saved) ? saved : [];
  });
  const hybridHydratedRef = useRef(false);
  const [hybridBusy, setHybridBusy] = useState(false);
  const [hybridRefineSpp, setHybridRefineSpp] = useState<number | null>(null);
  const [hybridError, setHybridError] = useState<string | null>(null);
  const [hybridCapturedCamKey, setHybridCapturedCamKey] = useState<string | null>(null);
  const currentHybridCamKey = `${camera.yaw.toFixed(4)}:${camera.pitch.toFixed(4)}:${camera.zoom.toFixed(4)}:${camera.panX.toFixed(4)}:${camera.panY.toFixed(4)}:${camera.projection}:${time}`;
  const hybridPassesRef = useRef<HybridPassCache>({ beauty: null, clay: null, wireframe: null });
  const hybridOverlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hybridCaptureGenRef = useRef(0);

  const decodePassBufferWithMeta = useCallback(async (buf: ArrayBuffer): Promise<{ bitmap: ImageBitmap | null; meta: Frame }> => {
    const view = new DataView(buf);
    const metaLen = view.getUint32(0, true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, metaLen))) as Frame;
    if (buf.byteLength <= 4 + metaLen) return { bitmap: null, meta };
    if (meta.encoding === "rgba" && buf.byteLength >= 4 + metaLen + meta.width * meta.height * 4) {
      const rgba = new Uint8ClampedArray(buf, 4 + metaLen, meta.width * meta.height * 4);
      return { bitmap: await createImageBitmap(new ImageData(rgba, meta.width, meta.height)), meta };
    }
    const mime = meta.encoding === "jpeg" ? "image/jpeg" : "image/png";
    const blob = new Blob([new Uint8Array(buf, 4 + metaLen)], { type: mime });
    return { bitmap: await createImageBitmap(blob), meta };
  }, []);

  const decodePassBuffer = useCallback(async (buf: ArrayBuffer): Promise<ImageBitmap | null> => {
    const res = await decodePassBufferWithMeta(buf);
    return res.bitmap;
  }, [decodePassBufferWithMeta]);

  const hybridSyncedAnchorRef = useRef<CameraAnchor | undefined>(undefined);

  const refreshWireframePassOnly = useCallback(async (fadeStart: number, fadeEnd: number) => {
    if (!path || !renderer || !hybrid.enabled) return;
    const stormId =
      capabilities?.renderers.find((r) => r.id === "HdStormRendererPlugin" || r.name === "Storm")?.id ||
      "HdStormRendererPlugin";
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.min(2560, Math.max(64, Math.round((size.width || rgbaCanvasRef.current?.width || 1280) * dpr)));
    const h = Math.min(2560, Math.max(64, Math.round((size.height || rgbaCanvasRef.current?.height || 720) * dpr)));
    const wfScale = Math.min(2, 4096 / Math.max(w, h));
    const wfW = Math.max(64, Math.round(w * wfScale));
    const wfH = Math.max(64, Math.round(h * wfScale));
    const activeAnchor = hybridSyncedAnchorRef.current ?? frame?.cameraAnchor;
    try {
      const wfReq = {
        operation: "render",
        path,
        ...(graph ? { graph } : {}),
        cameraAnchor: activeAnchor,
        ...(activeAnchor ? { anchorCenter: activeAnchor.center, anchorRadius: activeAnchor.radius, forceAnchor: true } : {}),
        cameraSession,
        frameFit,
        frameTarget,
        orbitPivotTarget: orbitPivot?.target,
        orbitPivotPoint: orbitPivot?.point ?? undefined,
        orbitPivotSeq: orbitPivot?.seq,
        width: wfW,
        height: wfH,
        ...camera,
        frame: time,
        upAxis,
        purpose,
        complexity,
        isolatedPrim,
        hiddenPrims,
        interactive: false,
        preparedPreview: true,
        keepHydraAlive: true,
        confirmPreviewFlatten: false,
        renderer: stormId,
        drawMode: "wireframe",
        materials: "solid",
        wireframeOverlay: true,
        ...(fadeEnd < 5.95 ? { wireframeFadeStart: fadeStart, wireframeFadeEnd: fadeEnd } : {}),
      };
      const wfBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: wfReq });
      const wfBmp = await decodePassBuffer(wfBuf);
      hybridPassesRef.current = { ...hybridPassesRef.current, wireframe: wfBmp };
      if (hybridOverlayCanvasRef.current) {
        compositeHybridPasses(
          hybridOverlayCanvasRef.current,
          hybridPassesRef.current,
          { ...hybrid, wireframeFadeStart: fadeStart, wireframeFadeEnd: fadeEnd },
          hybridDots,
          frame?.viewProjection,
        );
      }
    } catch (err) {
      setHybridError(`Wire: ${String(err)}`);
    }
  }, [
    camera, cameraSession, capabilities?.renderers, complexity, decodePassBuffer,
    frame?.cameraAnchor, frame?.viewProjection, frameFit, frameTarget, graph,
    hiddenPrims, hybrid, hybridDots, isolatedPrim, orbitPivot?.point, orbitPivot?.seq,
    orbitPivot?.target, path, purpose, renderer, size.height, size.width, time, upAxis,
  ]);
  const captureHybridPasses = useCallback(async (overrideSettings?: Partial<HybridSettings>) => {
    if (!path || !renderer) return;
    const cfg = { ...hybrid, ...overrideSettings };
    const stormId =
      capabilities?.renderers.find((r) => r.id === "HdStormRendererPlugin" || r.name === "Storm")?.id ||
      "HdStormRendererPlugin";
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.min(2560, Math.max(64, Math.round((size.width || rgbaCanvasRef.current?.width || 1280) * dpr)));
    const h = Math.min(2560, Math.max(64, Math.round((size.height || rgbaCanvasRef.current?.height || 720) * dpr)));
    const gen = ++hybridCaptureGenRef.current;
    const captureCamKey = `${camera.yaw.toFixed(4)}:${camera.pitch.toFixed(4)}:${camera.zoom.toFixed(4)}:${camera.panX.toFixed(4)}:${camera.panY.toFixed(4)}:${camera.projection}:${time}`;
    setHybridBusy(true);
    setHybridRefineSpp(null);
    setHybridError(null);
    try {
      const baseReq = {
        operation: "render",
        path,
        ...(graph ? { graph } : {}),
        cameraAnchor: frame?.cameraAnchor,
        cameraSession,
        frameFit,
        frameTarget,
        orbitPivotTarget: orbitPivot?.target,
        orbitPivotPoint: orbitPivot?.point ?? undefined,
        orbitPivotSeq: orbitPivot?.seq,
        width: w,
        height: h,
        ...camera,
        frame: time,
        upAxis,
        purpose,
        complexity,
        isolatedPrim,
        hiddenPrims,
        interactive: false,
        preparedPreview: true,
        keepHydraAlive: true,
        confirmPreviewFlatten: false,
      };
      const isRtxPt = renderer === "OmniverseRTX" && ovrtxMode === "pathTracing";
      const renderBeautyAndClay = async (spp: number) => {
        const errors: string[] = [];
        let beautyBmp: ImageBitmap | null = hybridPassesRef.current.beauty as ImageBitmap | null;
        let clayBmp: ImageBitmap | null = hybridPassesRef.current.clay as ImageBitmap | null;
        let beautyAnchor: CameraAnchor | undefined = frame?.cameraAnchor;
        // Render Clay first and Beauty second so the RTX worker is always left in
        // normal shaded ("auto") state for instant zero-hitch viewport orbiting.
        try {
          const clayReq =
            renderer === "OmniverseRTX"
              ? { ...baseReq, renderer: "OmniverseRTX", ovrtxMode, materials: "solid", samples: spp }
              : { ...baseReq, renderer, drawMode: "solid", materials: "solid" };
          const clayBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: clayReq });
          if (hybridCaptureGenRef.current !== gen) return null;
          const cRes = await decodePassBufferWithMeta(clayBuf);
          clayBmp = cRes.bitmap;
          if (cRes.meta.cameraAnchor) {
            beautyAnchor = cRes.meta.cameraAnchor;
            hybridSyncedAnchorRef.current = cRes.meta.cameraAnchor;
          }
        } catch (err) {
          errors.push(`Clay: ${String(err)}`);
        }
        try {
          const beautyReq =
            renderer === "OmniverseRTX"
              ? { ...baseReq, cameraAnchor: beautyAnchor ?? baseReq.cameraAnchor, renderer: "OmniverseRTX", ovrtxMode, materials: "auto", samples: spp }
              : { ...baseReq, cameraAnchor: beautyAnchor ?? baseReq.cameraAnchor, renderer, drawMode: "shaded", materials: "auto" };
          const beautyBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: beautyReq });
          if (hybridCaptureGenRef.current !== gen) return null;
          const bRes = await decodePassBufferWithMeta(beautyBuf);
          beautyBmp = bRes.bitmap;
          if (bRes.meta.cameraAnchor) {
            beautyAnchor = bRes.meta.cameraAnchor;
            hybridSyncedAnchorRef.current = bRes.meta.cameraAnchor;
          }
        } catch (err) {
          errors.push(`Beauty: ${String(err)}`);
        }
        return { beautyBmp, clayBmp, beautyAnchor, errors };
      };

      // 1. Initial fast pass (8 spp for RTX Path Tracing, plus Storm Wireframe)
      const initial = await renderBeautyAndClay(isRtxPt ? 8 : 16);
      if (!initial || hybridCaptureGenRef.current !== gen) return;
      const errors = [...initial.errors];

      let wfBmp: ImageBitmap | null = null;
      try {
        const wfScale = Math.min(2, 4096 / Math.max(w, h));
        const wfW = Math.max(64, Math.round(w * wfScale));
        const wfH = Math.max(64, Math.round(h * wfScale));
        const syncAnchor = initial.beautyAnchor ?? frame?.cameraAnchor;
        const wfReq = {
          ...baseReq,
          cameraAnchor: syncAnchor,
          ...(syncAnchor ? { anchorCenter: syncAnchor.center, anchorRadius: syncAnchor.radius, forceAnchor: true } : {}),
          width: wfW,
          height: wfH,
          renderer: stormId,
          drawMode: "wireframe",
          materials: "solid",
          wireframeOverlay: true,
          ...(cfg.wireframeFadeEnd < 5.95
            ? { wireframeFadeStart: cfg.wireframeFadeStart, wireframeFadeEnd: cfg.wireframeFadeEnd }
            : {}),
        };
        const wfBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: wfReq });
        if (hybridCaptureGenRef.current !== gen) return;
        wfBmp = await decodePassBuffer(wfBuf);
      } catch (err) {
        errors.push(`Wire: ${String(err)}`);
      }

      if (errors.length > 0) {
        setHybridError(errors.join(" · "));
      }
      hybridPassesRef.current = { beauty: initial.beautyBmp, clay: initial.clayBmp, wireframe: wfBmp };
      if (hybridOverlayCanvasRef.current) {
        compositeHybridPasses(
          hybridOverlayCanvasRef.current,
          hybridPassesRef.current,
          cfg,
          hybridDots,
          frame?.viewProjection,
        );
      }
      setHybridCapturedCamKey(captureCamKey);
      setHybridBusy(false);

      // 2. Progressive refinement up to 512 samples in RTX Path Tracing mode
      if (isRtxPt && errors.length === 0) {
        for (const spp of [32, 128, 512]) {
          if (hybridCaptureGenRef.current !== gen) break;
          setHybridRefineSpp(spp);
          const refined = await renderBeautyAndClay(spp);
          if (!refined || hybridCaptureGenRef.current !== gen) break;
          hybridPassesRef.current = {
            beauty: refined.beautyBmp ?? hybridPassesRef.current.beauty,
            clay: refined.clayBmp ?? hybridPassesRef.current.clay,
            wireframe: wfBmp,
          };
          if (hybridOverlayCanvasRef.current) {
            compositeHybridPasses(
              hybridOverlayCanvasRef.current,
              hybridPassesRef.current,
              cfg,
              hybridDots,
              frame?.viewProjection,
            );
          }
        }
        if (hybridCaptureGenRef.current === gen) {
          setHybridRefineSpp(null);
        }
      }
    } catch (err) {
      if (hybridCaptureGenRef.current === gen) {
        setHybridError(String(err));
      }
      console.error("Hybrid pass capture failed:", err);
    } finally {
      if (hybridCaptureGenRef.current === gen) {
        setHybridBusy(false);
        setHybridRefineSpp(null);
      }
    }
  }, [
    camera, cameraSession, capabilities?.renderers, complexity, decodePassBuffer, decodePassBufferWithMeta,
    frame?.cameraAnchor, frame?.viewProjection, frameFit, frameTarget, graph, hiddenPrims, hybrid,
    hybridDots, isolatedPrim, orbitPivot?.point, orbitPivot?.seq, orbitPivot?.target, ovrtxMode, path, purpose, renderer, size.height, size.width, time, upAxis,
  ]);

  const lastPersistedHybridRef = useRef<string>("");
  const onViewportSettingsChangeRef = useRef(onViewportSettingsChange);
  onViewportSettingsChangeRef.current = onViewportSettingsChange;
  useEffect(() => {
    if (hybridStateRef) {
      hybridStateRef.current = { settings: hybrid, dots: hybridDots };
    }
    const { playing: _p, addDotMode: _a, ...persistedSettings } = hybrid;
    const payload = {
      settings: { ...persistedSettings, playing: false, addDotMode: false },
      dots: hybridDots,
    };
    const serialized = JSON.stringify(payload);
    if (!hybridHydratedRef.current) {
      hybridHydratedRef.current = true;
      lastPersistedHybridRef.current = serialized;
      return;
    }
    if (serialized === lastPersistedHybridRef.current) return;
    lastPersistedHybridRef.current = serialized;
    onViewportSettingsChangeRef.current?.({ hybrid: payload });
  }, [hybrid, hybridDots, hybridStateRef]);

  useEffect(() => {
    if (!hybrid.enabled || !hybridOverlayCanvasRef.current) return;
    compositeHybridPasses(
      hybridOverlayCanvasRef.current,
      hybridPassesRef.current,
      hybrid,
      hybridDots,
      frame?.viewProjection,
    );
  }, [hybrid, hybridDots, frame?.viewProjection]);

  useEffect(() => {
    if (!hybrid.enabled || !hybrid.playing) return;
    let raf = 0;
    let start = performance.now();
    const tick = (now: number) => {
      const elapsed = (now - start) / 1000;
      const pos = 0.5 - 0.5 * Math.cos(elapsed * 1.1);
      setHybrid((prev) => (prev.playing ? { ...prev, wipePos: pos } : prev));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [hybrid.enabled, hybrid.playing]);
  const paintedContextRef = useRef("");
  const [brushTool, setBrushTool] = useState<"comb" | "surfaceComb" | "grab" | "smooth" | "physics" | "clump" | "part" | "puff" | "lengthen" | "shorten" | "cut" | "drawLock" | "add" | "delete" | "pin" | "unpin">("comb");
  const [brushCursor, setBrushCursor] = useState<{ x: number; y: number } | null>(null);
  const [brushRadius, setBrushRadius] = useState(0.06);
  const [brushRadiusText, setBrushRadiusText] = useState("0.06");
  const [brushStrength, setBrushStrength] = useState(1.0);
  const [brushStrengthText, setBrushStrengthText] = useState("1.0");
  const [brushVertexPct, setBrushVertexPct] = useState<100 | 50 | 25>(100);
  const [drawTipPct, setDrawTipPct] = useState(25);
  const [drawTipPctText, setDrawTipPctText] = useState("25");
  const [drawDensity, setDrawDensity] = useState(120);
  const [hairBrush, setHairBrushState] = useState<{
    nx: number;
    ny: number;
    prevNx: number;
    prevNy: number;
    radius: number;
    screenRadiusFrac?: number;
    strength: number;
    vertexPct?: 100 | 50 | 25;
    tool?: "comb" | "surfaceComb" | "grab" | "smooth" | "physics" | "clump" | "part" | "puff" | "lengthen" | "shorten" | "cut" | "drawLock" | "add" | "delete" | "pin" | "unpin";
    cutLine?: [number, number, number, number];
    lengthenDrag?: [number, number, number, number];
    drawCurve?: [number, number][];
    drawTipPct?: number;
    drawDensity?: number;
    undoStroke?: boolean;
    smoothAll?: boolean;
    clearPins?: boolean;
    newStroke?: boolean;
    strokeId?: number;
    livePhysics?: boolean;
    settleOnly?: boolean;
    commitUsd?: boolean;
    seq: number;
  } | null>(null);
  const latestHairBrush = useRef<typeof hairBrush>(null);
  function setHairBrush(brush: typeof hairBrush) {
    latestHairBrush.current = brush;
    setHairBrushState(brush);
  }
  const [brushingActive, setBrushingActive] = useState(false);
  const [showPins, setShowPins] = useState(false);
  const [pinnedCount, setPinnedCount] = useState(0);
  const [cutLine, setCutLine] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    nx1: number;
    ny1: number;
    nx2: number;
    ny2: number;
  } | null>(null);
  const cutLineRef = useRef<typeof cutLine>(null);
  const [lengthenDrag, setLengthenDrag] = useState<typeof cutLine>(null);
  const lengthenDragRef = useRef<typeof cutLine>(null);
  const [drawCurve, setDrawCurve] = useState<{ x: number; y: number; nx: number; ny: number }[] | null>(null);
  const drawCurveRef = useRef<{ x: number; y: number; nx: number; ny: number }[] | null>(null);
  const popupDrawCurveRef = useRef<[number, number][] | null>(null);
  const brushSeqRef = useRef(0);
  const lastDispatchedHairSeq = useRef(0);
  const lastCombCursor = useRef<{ strokeId: number; nx: number; ny: number } | null>(null);
  const brushStrokeIdRef = useRef(0);
  const brushNewStrokeRef = useRef(false);
  const brushDragRef = useRef<{ nx: number; ny: number } | null>(null);
  const lastTopoBrushMsRef = useRef(0);
  const hairGroomDirtyRef = useRef(false);
  const materials = "auto";
  const [interacting, setInteracting] = useState(false);
  const [gizmoDragging, setGizmoDragging] = useState(false);
  const gizmoDraggingRef = useRef(false);
  const [poseInteracting, setPoseInteracting] = useState(false);
  const [livePoseOverride, setLivePoseOverride] = useState<LivePoseOverride | null>(null);
  const onGizmoInteractingChange = useCallback((active: boolean) => {
    gizmoDraggingRef.current = active;
    setGizmoDragging(active);
    setInteracting(active);
    if (active) setActiveStatus(null);
  }, []);
  const onPoseInteractingChange = useCallback((active: boolean) => {
    setPoseInteracting(active);
    onGizmoInteractingChange(active);
  }, [onGizmoInteractingChange]);

  const sameCamera = (
    a: typeof camera | null | undefined,
    b: typeof camera | null | undefined,
  ) =>
    Boolean(a && b) &&
    a!.yaw === b!.yaw &&
    a!.pitch === b!.pitch &&
    a!.zoom === b!.zoom &&
    a!.panX === b!.panX &&
    a!.panY === b!.panY &&
    (a!.projection ?? "perspective") === (b!.projection ?? "perspective") &&
    a!.fov === b!.fov &&
    a!.dofEnabled === b!.dofEnabled &&
    a!.focusDistance === b!.focusDistance &&
    a!.fStop === b!.fStop &&
    a!.anchorRadius === b!.anchorRadius &&
    (a!.anchorCenter === b!.anchorCenter ||
      (Array.isArray(a!.anchorCenter) &&
        Array.isArray(b!.anchorCenter) &&
        a!.anchorCenter[0] === b!.anchorCenter[0] &&
        a!.anchorCenter[1] === b!.anchorCenter[1] &&
        a!.anchorCenter[2] === b!.anchorCenter[2]));

  const activePresetId = useMemo(() => {
    const proj = camera.projection ?? "perspective";
    const normYaw = normalizeDeg180(camera.yaw);
    for (const p of VIEW_PRESETS) {
      if (p.projection !== proj) continue;
      if (Math.abs(camera.pitch - p.pitch) > 0.05) continue;
      if (Math.abs(p.pitch) >= 89.95 && Math.abs(normYaw) <= 0.05) return p.id;
      const diffYaw = Math.abs(normalizeDeg180(normYaw - p.yaw));
      if (diffYaw <= 0.05) return p.id;
    }
    return "custom";
  }, [camera.yaw, camera.pitch, camera.projection]);

  const applyViewPreset = useCallback((presetId: (typeof VIEW_PRESETS)[number]["id"]) => {
    const preset = VIEW_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setCamera((c) => ({
      ...c,
      yaw: preset.yaw,
      pitch: preset.pitch,
      panX: 0,
      panY: 0,
      projection: preset.projection,
    }));
  }, []);

  useEffect(() => {
    if (!frontOrthoRequest) return;
    applyViewPreset("front");
  }, [frontOrthoRequest, applyViewPreset]);

  useEffect(() => {
    if (!orthoViewRequest) return;
    applyViewPreset(orthoViewRequest.preset);
  }, [orthoViewRequest, applyViewPreset]);

  useEffect(() => {
    if (!perspRequest) return;
    applyViewPreset("persp");
  }, [perspRequest, applyViewPreset]);

  const toggleProjection = useCallback(() => {
    setCamera((c) => ({
      ...c,
      projection: c.projection === "orthographic" ? "perspective" : "orthographic",
    }));
  }, []);

  useEffect(() => {
    if (!sceneMode) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.altKey || event.metaKey || event.shiftKey) return;
      const isCtrl = event.ctrlKey;
      const code = event.code;
      const key = event.key;
      if (code === "Numpad1" || key === "1") {
        event.preventDefault();
        applyViewPreset(isCtrl ? "back" : "front");
      } else if (code === "Numpad3" || key === "3") {
        event.preventDefault();
        applyViewPreset(isCtrl ? "left" : "right");
      } else if (code === "Numpad7" || key === "7") {
        event.preventDefault();
        applyViewPreset(isCtrl ? "bottom" : "top");
      } else if (!isCtrl && (code === "Numpad5" || key === "5")) {
        event.preventDefault();
        toggleProjection();
      } else if (!isCtrl && (code === "Numpad9" || key === "9")) {
        event.preventDefault();
        setCamera((c) =>
          Math.abs(c.pitch) >= 89.95
            ? { ...c, pitch: -c.pitch }
            : { ...c, yaw: normalizeDeg180(c.yaw + 180) },
        );
      } else if (!isCtrl && (code === "Numpad0" || key === "0")) {
        event.preventDefault();
        applyViewPreset("persp");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sceneMode, applyViewPreset, toggleProjection]);

  useEffect(() => {
    if (interacting || !viewportSettings?.camera) return;
    if (!sameCamera(viewportSettings.camera, camera)) {
      setCamera(viewportSettings.camera);
    }
  }, [viewportSettings?.camera]);

  useEffect(() => {
    if (interacting) return;
    if (sameCamera(viewportSettings?.camera, camera)) {
      return;
    }
    onViewportSettingsChange?.({ camera });
  }, [camera, interacting]);

  useEffect(() => {
    if (viewportSettings?.renderer) setRenderer(viewportSettings.renderer);
    if (viewportSettings?.ovrtxMode) setOvrtxMode(viewportSettings.ovrtxMode);
    if (viewportSettings?.upAxis) setUpAxis(viewportSettings.upAxis);
  }, [
    viewportSettings?.renderer,
    viewportSettings?.ovrtxMode,
    viewportSettings?.upAxis,
  ]);
  const wheelEnd = useRef<ReturnType<typeof setTimeout> | null>(null);
  const queue = useRef<LatestRenderQueue<
    Record<string, unknown>,
    Frame
  > | null>(null);
  const drag = useRef<{
    x: number;
    y: number;
    pan: boolean;
    dolly: boolean;
    camera: typeof home;
  } | null>(null);
  const cameraAnchor = useRef<CameraAnchor | undefined>(undefined);
  useEffect(()=>{
    setSceneMode(false);setInteracting(false);drag.current=null;
    if(wheelEnd.current !== null)clearTimeout(wheelEnd.current);
  },[graphModeRequest]);
  useEffect(() => {
    if (cameraModeRequest) setSceneMode(true);
  }, [cameraModeRequest]);
  useEffect(() => {
    const seq = typeof reloadRequest === "number" ? reloadRequest : (reloadRequest?.seq ?? 0);
    if (!seq) return;
    reloadNodeIdRef.current = typeof reloadRequest === "object" ? reloadRequest?.nodeId : undefined;
    setReloadTrigger((r) => r + 1);
    setRevision((r) => r + 1);
  }, [reloadRequest]);


  useEffect(() => {
    if (error || !path || !capabilities?.viewport) {
      setPlaying(false);
      setSimulating(false);
    }
  }, [error, path, capabilities?.viewport]);

  useEffect(() => {
    if (!brushingActive || busy || brushTool === "comb" || brushTool === "surfaceComb") return;
    const delayMs = brushTool === "add" || brushTool === "delete" ? 60 : 16;
    const timer = window.setTimeout(() => {
      const cur = brushDragRef.current;
      if (!cur) return;
      if (brushTool === "add" || brushTool === "delete") {
        lastTopoBrushMsRef.current = performance.now();
      }
      const isNewStroke = brushNewStrokeRef.current;
      brushNewStrokeRef.current = false;
      if (brushTool !== "pin" && brushTool !== "unpin") {
        hairGroomDirtyRef.current = true;
      }
      setHairBrush({
        nx: cur.nx,
        ny: cur.ny,
        prevNx: cur.nx,
        prevNy: cur.ny,
        radius: brushRadius,
        strength: brushStrength,
        tool: brushTool,
        newStroke: isNewStroke,
        strokeId: brushStrokeIdRef.current,
        seq: ++brushSeqRef.current,
      });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [brushingActive, busy, hairBrush, brushRadius, brushStrength, brushTool]);

  useEffect(() => {
    if (!playing || busy || error || !path || !capabilities?.viewport) return;
    const delayMs = renderer === "OmniverseRTX" ? 16 : 16;
    const timer = window.setTimeout(() => {
      setTime((cur) => {
        if (cur < playStart) return playStart;
        if (cur >= playEnd) {
          if (!playLoop) {
            setPlaying(false);
      setSimulating(false);
            return playEnd;
          }
          return playStart;
        }
        return cur + 1;
      });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [playing, busy, error, path, capabilities?.viewport, renderer, playStart, playEnd, playLoop, time]);

  useEffect(() => {
    if (!simulating || busy || error || !path || !capabilities?.viewport) return;
    const delayMs = clothPopupOpen ? 4 : (renderer === "OmniverseRTX" ? 30 : 20);
    const timer = window.setTimeout(() => {
      setTime((cur) => {
        if (cur >= playEnd) {
          setSimulating(false);
          return playEnd;
        }
        return cur + 1;
      });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [simulating, busy, error, path, capabilities?.viewport, renderer, playEnd, time, clothPopupOpen]);

  useEffect(() => {
    if (simSingleStepFrame === null || busy) return;
    if (time === simSingleStepFrame) {
      setSimSingleStepFrame(null);
    }
  }, [simSingleStepFrame, busy, time]);

  useEffect(() => {
    if (clothPopupOpen && renderer !== "OmniverseRTX") {
      setClothLivePhysics(false);
      setClothPopupOpen(false);
    }
  }, [clothPopupOpen, renderer]);
  useEffect(() => {
    if (!clothLivePhysics || !clothPopupOpen || busy || error || !path || !capabilities?.viewport) return;
    const id = window.setTimeout(() => {
      setClothLiveTick((t) => t + 1);
    }, 4);
    return () => window.clearTimeout(id);
  }, [clothLivePhysics, clothPopupOpen, busy, error, path, capabilities?.viewport, clothLiveTick]);

  useEffect(() => {
    const registeredGraphs=new Set<string>();
    const activeObjectUrl = { current: "" };
    let presentedImage: { id: string; url: string; bitmap?: ImageBitmap } | null = null;
    let nextImageId = 0;
    let committedRenderGraph: { graph: string; handle: string } | null = null;
    const textDecoder = new TextDecoder();
    const revokePreviousUrl = (nextUrl = "") => {
      if (activeObjectUrl.current && activeObjectUrl.current !== nextUrl) {
        URL.revokeObjectURL(activeObjectUrl.current);
      }
      activeObjectUrl.current = nextUrl;
    };
    const resolvePendingPick = (result: Frame) => {
      const pick = pendingPick.current;
      if (pick && pick.id === result.pickId) {
        pendingPick.current = null;
        pick.resolve(
          result.pickedPrim
            ? {
                ...result.pickedObject,
                prim: result.pickedPrim,
                material: result.pickedMaterial,
                point: result.pickedPoint,
                mirrorFrame: result.pickedMirrorFrame,
                distance: result.pickedDistance ?? null,
                orbit: result.pickedOrbit,
              }
            : null,
        );
      }
      const stroke = pendingGizmoStroke.current;
      if (stroke && stroke.id === result.gizmoStrokeId) {
        pendingGizmoStroke.current = null;
        stroke.resolve(result.gizmoStrokeResult ?? null);
      }
    };
    const scheduler = new LatestRenderQueue<Record<string, unknown>, Frame>({
      render: async (request) => {
        const {graph,...cameraRequest}=request;
        const graphKey=typeof request.graphKey==="string" ? request.graphKey : "";
        const registrationKey=String(request.renderer)+":"+graphKey;
        const commitHandle = request.renderer === "OmniverseRTX" && committedRenderGraph && committedRenderGraph.graph === graph
          ? committedRenderGraph.handle : undefined;
        const anchor = cameraAnchor.current;
        const retainedAnchor = request.renderer === "OmniverseRTX" &&
          anchor?.session === request.cameraSession && anchor?.fit === request.frameFit ? anchor : undefined;
        const isExplicitReload = typeof request.reloadTrigger === "number" && request.reloadTrigger > 0 && request.reloadTrigger !== previousReload.current;
        let hb = cameraRequest.hairBrush as (NonNullable<typeof hairBrush> & { nodeId?: string }) | undefined;
        if (hb && hb.seq <= lastDispatchedHairSeq.current) {
          delete cameraRequest.hairBrush;
          hb = undefined;
        }
        if (hb) lastDispatchedHairSeq.current = hb.seq;
        let cb = cameraRequest.cacheBrush as (NonNullable<typeof cacheBrush> & { nodeId?: string }) | undefined;
        if (cb && cb.seq <= lastDispatchedCacheSeq.current) {
          delete cameraRequest.cacheBrush;
          cb = undefined;
        }
        if (cb) {
          lastDispatchedCacheSeq.current = cb.seq;
          if (cb.strokeId !== undefined && !cb.commitOnly && !cb.undoStroke) {
            const sid = cb.strokeId;
            const prev = lastCacheCursor.current;
            if (prev?.strokeId === sid) {
              cb = { ...cb, prevNx: prev.nx, prevNy: prev.ny };
              cameraRequest.cacheBrush = cb;
            }
            lastCacheCursor.current = { strokeId: sid, nx: cb.nx, ny: cb.ny };
          }
        }
        if (hb?.strokeId !== undefined && (hb.tool === "comb" || hb.tool === "surfaceComb")) {
          const strokeId = hb.strokeId;
          const previous = lastCombCursor.current;
          if (previous?.strokeId === strokeId) {
            hb = { ...hb, prevNx: previous.nx, prevNy: previous.ny };
            cameraRequest.hairBrush = hb;
          }
          lastCombCursor.current = { strokeId, nx: hb.nx, ny: hb.ny };
        }
        if (hb?.strokeId === brushStrokeIdRef.current &&
          hb?.nodeId === activeHairNodeIdRef.current && brushDragRef.current) {
          brushDragRef.current = { nx: hb.nx, ny: hb.ny };
        }
        const curPick = pendingPick.current;
        const pick =
          !hb &&
          curPick &&
          (curPick.context === latestContextKeyRef.current ||
            (curPick.meshOnly && curPick.path === request.path && curPick.renderer === request.renderer))
            ? curPick
            : null;
        const curStroke = !hb && !pick ? pendingGizmoStroke.current : null;
        if (request.renderer === "OmniverseRTX") {
          cameraRequest.viewportImageId = `${cameraSession}:${++nextImageId}`;
          cameraRequest.presentedViewportImageId = presentedImage?.id;
        }
        const renderContext = latestContextKeyRef.current;
        // Edit commits must finish even if their owning inspector is left.
        const preview = !hb && !cb && !curStroke && !pick && !cameraRequest.clothSimStep
          ? { id: crypto.randomUUID(), cancelled: false, rendering: false, preparationKey: viewportPreparationKey(request) } : null;
        const sendFrame = (request: Record<string, unknown>) => {
          if (preview?.cancelled) throw new Error("Operation cancelled");
          if (preview) preview.rendering = false;
          return invoke<ArrayBuffer>("render_viewport_frame", {
            request: preview ? { ...request, viewportRequestId: preview.id } : request,
          });
        };
        const render=async(register:boolean, handle?: string)=>{
          const viewportRequest = {
            ...cameraRequest,
            pick: pick?.coords,
            ...(curStroke ? { gizmoStroke: curStroke.coords } : {}),
            ...(pick?.meshOnly ? { pickMeshOnly: true } : {}),
            ...(pick?.surface ? { pickSurface: true } : {}),
            ...(pick?.orbit ? { pickOrbit: true } : {}),
            ...(pick?.skipVolumes ? { pickSkipVolumes: true } : {}),
            ...(pick?.targetPrim ? { pickTargetPrim: pick.targetPrim } : {}),
            cameraAnchor: retainedAnchor,
            ...(handle ? { graphKey: handle } : {}),
            ...(register ? { graph } : {}),
            reload: isExplicitReload,
            ...(isExplicitReload && reloadNodeIdRef.current ? { reloadNodeId: reloadNodeIdRef.current } : {}),
            confirmPreviewFlatten: confirmPreviewFlattenRef.current,
          };
          let buf: ArrayBuffer;
          try {
            buf = await sendFrame(viewportRequest);
          } catch (error) {
            const prefix = "RTX_PREVIEW_FLATTEN_CONFIRMATION_REQUIRED\n";
            const message = String(error);
            if (!message.startsWith(prefix)) throw error;
            const diagnostics = message.slice(prefix.length);
            if (preview?.cancelled || queue.current !== scheduler || latestContextKeyRef.current !== renderContext) {
              throw new Error("Operation cancelled");
            }
            const { confirm } = await import("@tauri-apps/plugin-dialog");
            const approved = !confirmPreviewFlattenRef.current || await confirm(
              `Flatten the USD scene for this RTX preview?\n\n${diagnostics}`,
              { title: "Flatten USD preview?", kind: "warning", okLabel: "Flatten" },
            );
            if (preview?.cancelled || queue.current !== scheduler || latestContextKeyRef.current !== renderContext) {
              throw new Error("Operation cancelled");
            }
            if (!approved) {
              declinedFlattenContext.current = renderContext;
              setCancelledContext(renderContext);
              setPlaying(false);
              setSimulating(false);
              scheduler.abortAll();
              throw new Error("Operation cancelled");
            }
            buf = await sendFrame({ ...viewportRequest, previewFlattenApproved: true });
          }
          if (typeof request.reloadTrigger === "number") {
            previousReload.current = request.reloadTrigger;
            if (isExplicitReload) reloadNodeIdRef.current = undefined;
          }
          const view = new DataView(buf);
          const metaLen = view.getUint32(0, true);
          const meta = JSON.parse(textDecoder.decode(new Uint8Array(buf, 4, metaLen))) as Frame;
          if (!meta.image && buf.byteLength > 4 + metaLen) {
            if (meta.encoding === "rgba" && buf.byteLength >= 4 + metaLen + meta.width * meta.height * 4) {
              const rgba = new Uint8ClampedArray(buf, 4 + metaLen, meta.width * meta.height * 4);
              meta.imageBitmap = await createImageBitmap(new ImageData(rgba, meta.width, meta.height));
              meta.image = "";
            } else {
              const mime = meta.encoding === "jpeg" ? "image/jpeg" : "image/png";
              const blob = new Blob([new Uint8Array(buf, 4 + metaLen)], { type: mime });
              meta.image = URL.createObjectURL(blob);
            }
          }
          return meta;
        };
        let result:Frame;
        let usedCommitHandle = Boolean(commitHandle);
        activePreviewRequest.current = preview;
        try {
          try {
            result = await render(!commitHandle && !!graph && (!graphKey || !registeredGraphs.has(registrationKey)), commitHandle);
          } catch (error) {
            if (!graph || !String(error).includes("Unknown render graph handle")) throw error;
            if (usedCommitHandle) committedRenderGraph = null;
            else registeredGraphs.clear();
            usedCommitHandle = false;
            result = await render(true);
          }
        } finally {
          if (activePreviewRequest.current === preview) activePreviewRequest.current = null;
        }
        if(graphKey && !usedCommitHandle){if(registeredGraphs.size>=32)registeredGraphs.clear();registeredGraphs.add(registrationKey);}
        // Groom data belongs to the dispatched edit even if the image is stale.
        if (hb?.commitUsd && queue.current === scheduler) {
          if (hb.seq >= brushSeqRef.current) {
            hairGroomDirtyRef.current = false;
          }
          setActiveStatus(null);
          if (hb.nodeId && result.hairGroomNodeId === hb.nodeId && result.hairGroomDeltas) {
            const groomEncodeMs = result.groomEncodeMs;
            if (typeof groomEncodeMs === "number") {
              setLastHairFrame((previous) => ({ ...previous, groomEncodeMs, groomCommitMs: result.roundTripMs }));
            }
            if (typeof graph === "string") {
              const committedGraph = JSON.parse(graph);
              const hairNode = committedGraph.nodes?.find(
                (node: { id: string; operation: string }) => node.id === hb.nodeId && node.operation === "hair",
              );
              if (hairNode?.hair) {
                if (Object.keys(result.hairGroomDeltas).length) {
                  hairNode.hair.groomDeltas = result.hairGroomDeltas;
                } else {
                  delete hairNode.hair.groomDeltas;
                }
                const updatedGraph = JSON.stringify(committedGraph);
                const updatedGraphKey = hashContent(updatedGraph);
                if (result.hairGroomGraphHandle) {
                  committedRenderGraph = { graph: updatedGraph, handle: result.hairGroomGraphHandle };
                }
                // A second stroke can already be queued before React publishes
                // this commit. Dispatch it against the geometry just saved.
                scheduler.updateQueued((queued) => queued.graph === graph &&
                  queued.renderer === request.renderer
                  ? { ...queued, graph: updatedGraph, graphKey: updatedGraphKey }
                  : queued);
                const previous = previousViewportRequest.current;
                if (previous?.request.graph === graph && previous.request.renderer === request.renderer) {
                  previousViewportRequest.current = {
                    ...previous,
                    request: { ...previous.request, graph: updatedGraph, graphKey: updatedGraphKey },
                  };
                }
              }
            }
            onCommitHairGroomRef.current?.(hb.nodeId, result.hairGroomDeltas);
          }
        }
        if (result.anatomyFitNodeId && result.anatomyFits) {
          onCommitAnatomyFitRef.current?.(result.anatomyFitNodeId, result.anatomyFits);
          delete result.anatomyFits;
        }
        if (
          result.cacheEditNodeId &&
          result.cacheEditDeltas !== undefined
        ) {
          onCommitCacheEditRef.current?.(
            result.cacheEditNodeId,
            result.cacheEditLayerId || "",
            result.cacheEditDeltas,
            result.cacheEditMasks || {},
          );
        }
        // Keep the old image visible until its replacement is decoded, and apply
        // backpressure to decoding as well as rendering/transport.
        if (result.encoding === "popup") {
          result.image = presentedImage?.url ?? "";
          result.imageBitmap = presentedImage?.bitmap;
          if (request.nativePopup && result.nativePopupOpen === false) {
            setNativePopup(false);
            setHairPopupOpen(false);
            setClothPopupOpen(false);
            setSimulating(false);
          }
        } else if (result.reusedViewportImage && presentedImage && result.viewportImageId === presentedImage.id) {
          result.image = presentedImage.url;
          result.imageBitmap = presentedImage.bitmap;
        } else if (result.imageBitmap) {
          // Raw RGBA ImageBitmap is already decoded on the worker/compositor.
        } else {
          if (!result.image) throw new Error("Renderer returned a frame without image data");
          const image = new Image();
          image.src = result.image;
          try {
            await image.decode();
            result.imageBitmap = await createImageBitmap(image);
          } catch (decodeError) {
            if (result.image.startsWith("blob:")) URL.revokeObjectURL(result.image);
            throw decodeError;
          }
        }
        result.sentCamera = {
          panX: Number(request.panX ?? 0), panY: Number(request.panY ?? 0), zoom: Number(request.zoom ?? 1),
          frameFit: Number(request.frameFit ?? 0),
          orbitPivotSeq: typeof request.orbitPivotSeq === "number" ? request.orbitPivotSeq : undefined,
        };
        result.presentedCamera = {
          yaw: Number(request.yaw), pitch: Number(request.pitch),
          projection: request.projection === "orthographic" ? "orthographic" : "perspective",
          fov: typeof request.fov === "number" ? request.fov : undefined,
          panX: result.cameraSync?.panX ?? result.sentCamera.panX,
          panY: result.cameraSync?.panY ?? result.sentCamera.panY,
          zoom: result.cameraSync?.zoom ?? result.sentCamera.zoom,
        };
        onRenderCameraChange?.({
          yaw: Number(request.yaw ?? 35),
          pitch: Number(request.pitch ?? 20),
          zoom: result.cameraSync?.zoom ?? Number(request.zoom ?? 1),
          panX: result.cameraSync?.panX ?? Number(request.panX ?? 0),
          panY: result.cameraSync?.panY ?? Number(request.panY ?? 0),
          projection: request.projection === "orthographic" ? "orthographic" : "perspective",
          fov: typeof request.fov === "number" ? request.fov : 45,
          dofEnabled: Boolean(request.dofEnabled),
          focusDistance: typeof request.focusDistance === "number" ? request.focusDistance : 5,
          fStop: typeof request.fStop === "number" ? request.fStop : 5.6,
          upAxis: request.upAxis ?? "Y",
          cameraSession: request.cameraSession,
          frameFit: Number(request.frameFit ?? 0),
          cameraAnchor: result.cameraAnchor ?? request.cameraAnchor ?? undefined,
        });
        result.pickId = pick?.id;
        result.gizmoStrokeId = curStroke?.id;
        return result;
      },
      present: (result) => {
        // Paint before retiring the previous decoded frame. The canvas stays mounted
        // across PNG/JPEG/RGBA transitions and retains its last pixels during decode.
        if (paintViewportBitmap(rgbaCanvasRef.current, result)) {
          paintedContextRef.current = latestContextKeyRef.current;
        }
        if (presentedImage?.bitmap && presentedImage.bitmap !== result.imageBitmap) {
          presentedImage.bitmap.close();
        }
        presentedImage = { id: result.viewportImageId ?? "", url: result.image, bitmap: result.imageBitmap };
        revokePreviousUrl(result.image.startsWith("blob:") ? result.image : "");
        if (result.cameraAnchor) cameraAnchor.current = result.cameraAnchor;
        if (result.cameraTransform) onCameraTransformChange?.(result.cameraTransform);
        if (result.cameraSync && result.sentCamera) {
          const sync = result.cameraSync;
          const sent = result.sentCamera;
          const rebase = (c: typeof sync) => ({
            panX: c.panX + (sync.panX - sent.panX),
            panY: c.panY + (sync.panY - sent.panY),
            zoom: c.zoom * (sync.zoom / sent.zoom),
          });
          const anchorSync = result.cameraAnchor
            ? { anchorCenter: [...result.cameraAnchor.center] as [number, number, number], anchorRadius: result.cameraAnchor.radius }
            : {};
          scheduler.updatePending((pending) => pending.frameFit === sent.frameFit
            ? { ...pending, ...rebase({ panX: Number(pending.panX), panY: Number(pending.panY), zoom: Number(pending.zoom) }), ...anchorSync }
            : pending);
          if (drag.current) drag.current.camera = { ...drag.current.camera, ...rebase(drag.current.camera), ...anchorSync };
          setCamera((c) => ({ ...c, ...rebase(c), ...anchorSync }));
          setOrbitPivot((pivot) => pivot?.seq === sent.orbitPivotSeq ? null : pivot);
        }
        if (typeof result.hairPinnedCount === "number") {
          setPinnedCount(result.hairPinnedCount);
        }
        setFrame(result);
        onSceneReadyRef.current?.();
        if (result.graphStats?.nodeTimings) {
          onNodeTimingsRef.current?.(result.graphStats.nodeTimings);
        }
        if (result.hairSolveStats?.totalStrands) {
          setLastHairFrame((previous) => ({
            ...previous,
            hairSimMs: result.hairSimMs,
            hairUploadMs: result.hairUploadMs,
            hairSolveStats: result.hairSolveStats,
          }));
        }
        resolvePendingPick(result);
        setPresentedContext(latestContextKeyRef.current);
        setActiveStatus(null);
        setError("");
      },
      discard: (result) => {
        resolvePendingPick(result);
        if (result.imageBitmap && result.imageBitmap !== presentedImage?.bitmap) result.imageBitmap.close();
        if (result.image.startsWith("blob:") && result.image !== activeObjectUrl.current) {
          URL.revokeObjectURL(result.image);
        }
      },
      error: (error) => {
        const msg = String(error);
        if (!msg.includes("Operation cancelled")) {
          setError(msg);
        }
        setActiveStatus(null);
      },
      busy: (b) => {
        busyRef.current = b;
        setBusy(b);
        if (b) {
          setError("");
        } else {
          pendingPick.current?.resolve(null);
          pendingPick.current = null;
          setActiveStatus(null);
        }
      },
      schedule: (callback) => window.requestAnimationFrame(callback),
      cancel: (id) => window.cancelAnimationFrame(id),
    });
    queue.current = scheduler;
    return () => {
      scheduler.dispose();
      presentedImage?.bitmap?.close();
      presentedImage = null;
      pendingPick.current?.resolve(null);
      pendingPick.current = null;
      revokePreviousUrl("");
      if (queue.current === scheduler) queue.current = null;
      if (wheelEnd.current !== null) clearTimeout(wheelEnd.current);
    };
  }, []);

  useEffect(() => {
    if (!isTauri()) return;
    let unlisten: (() => void) | undefined;
    listen<{ phase?: string; details?: string; source?: string }>("renderer-status", (event) => {
      if (event.payload?.source === "inspection") return;
      const phase = event.payload?.phase;
      if (!phase) return;
      const preview = activePreviewRequest.current;
      if (preview && isViewportRenderingPhase(phase)) {
        preview.rendering = true;
      }
      if (busyRef.current && !gizmoDraggingRef.current) {
        setActiveStatus(phase);
      }
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) unlisten();
    };
  }, []);
  useEffect(() => {
    if (!isTauri()) {
      onRuntime("Browser mode · launch desktop for native Hydra rendering");
      return;
    }
    let active = true;
    invoke<Capabilities>("usd_request", {
      request: { operation: "capabilities" },
    })
      .then((c) => {
        if (!active) return;
        setCapabilities(c);
        setError(
          c.viewport ? "" : c.viewportError || "Imaging runtime unavailable",
        );
        setRenderer((current) =>
          c.renderers.some((r) => r.id === current)
            ? current
            : c.renderers.find((r) => r.name === "Storm")?.id ||
              c.renderers[0]?.id ||
              "",
        );
        onRuntime(
          `OpenUSD ${c.version} · ${c.viewport ? c.gpu : "inspection only; imaging unavailable"}`,
        );
      })
      .catch((e) => {
        if (active) {
          setError(String(e));
          onRuntime(String(e));
        }
      });
    return () => {
      active = false;
    };
  }, [onRuntime, retry]);
  useEffect(() => {
    let timer: number | null = null;
    let hasInitial = false;
    const observer = new ResizeObserver((entries) => {
      const { width, height } = entries[0].contentRect;
      if (width < 1 || height < 1) return;
      // Retain full display size; interaction requests use a cheaper preview.
      const factor = Math.min(1, 1440 / width, 1080 / height);
      const nextW = Math.max(64, Math.round(width * factor));
      const nextH = Math.max(64, Math.round(height * factor));
      const apply = () =>
        setSize((prev) => (prev.width === nextW && prev.height === nextH ? prev : { width: nextW, height: nextH }));
      if (!hasInitial) {
        hasInitial = true;
        apply();
        return;
      }
      if (timer !== null) window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        timer = null;
        apply();
      }, 150);
    });
    if (host.current) observer.observe(host.current);
    return () => {
      if (timer !== null) window.clearTimeout(timer);
      observer.disconnect();
    };
  }, []);
  useEffect(() => {
    setIsolatedPrim(null);
    setHiddenPrims([]);
    setContextMenu(null);
    setError("");
    drag.current = null;
    setInteracting(false);
    if (wheelEnd.current !== null) clearTimeout(wheelEnd.current);
  }, [cameraKey || path]);
  const graphKey=useMemo(()=>graph?hashContent(graph):undefined,[graph]);
  const contextGraphKey = useMemo(() => {
    if (!graph) return undefined;
    try {
      return hashContent(viewportGraphContext(graph));
    } catch {
      return graphKey;
    }
  }, [graph, graphKey]);
  const gizmoNodeId = useMemo(() => {
    if (!graph || !transformGizmo?.nodeId) return undefined;
    try {
      const spec = JSON.parse(graph);
      if (transformGizmo.nodeId.startsWith("joint:")) {
        const [, charNodeId, ruleId] = transformGizmo.nodeId.split(":");
        return spec.nodes?.some(
          (node: { id: string; operation: string; character?: { jointAttachments?: Array<{ id: string; enabled?: boolean }> } }) =>
            node.id === charNodeId &&
            node.operation === "character" &&
            (node.character?.jointAttachments || []).some((ja) => ja.id === ruleId && ja.enabled !== false),
        )
          ? transformGizmo.nodeId
          : undefined;
      }
      return spec.nodes?.some((node: { id: string; operation: string }) =>
        node.id === transformGizmo.nodeId && ["transform", "backgroundPlane"].includes(node.operation),
      ) ? transformGizmo.nodeId : undefined;
    } catch {
      return undefined;
    }
  }, [graph, transformGizmo?.nodeId]);
  const scopedGizmo = frame?.transformEdit?.key === transformGizmo?.scope?.key ? frame?.transformEdit : undefined;
  const scopedOffset = scopedGizmo?.pivot && frame?.cameraAnchor?.center
    ? scopedGizmo.pivot.map((value, axis) => value - frame.cameraAnchor!.center[axis]) as [number, number, number]
    : undefined;
  const activeHairNodeId = useMemo(() => {
    if (!graph) return null;
    try {
      const g = JSON.parse(graph) as {
        targetNodeId?: string;
        nodes?: Array<{ id?: string; operation?: string; hair?: { simEnabled?: boolean } }>;
      };
      const candidateId = selectedNodeId || g?.targetNodeId;
      const cand = candidateId ? g?.nodes?.find((n) => n.id === candidateId) : undefined;
      if (cand?.operation === "hair" && cand?.hair?.simEnabled) {
        return cand.id ?? null;
      }
      const target = g?.targetNodeId ? g?.nodes?.find((n) => n.id === g.targetNodeId) : undefined;
      if (target?.operation === "hair" && target?.hair?.simEnabled) {
        return target.id ?? null;
      }
      return null;
    } catch {
      return null;
    }
  }, [graph, selectedNodeId]);
  const hasSimulatedHair = Boolean(activeHairNodeId);
  const activeHairNodeIdRef = useRef<string | null>(null);
  activeHairNodeIdRef.current = activeHairNodeId;
  const activeCacheEditNodeId = useMemo(() => {
    if (!graph) return null;
    try {
      const g = JSON.parse(graph) as {
        targetNodeId?: string;
        nodes?: Array<{ id?: string; operation?: string }>;
      };
      const candidateId = selectedNodeId || g?.targetNodeId;
      const cand = candidateId ? g?.nodes?.find((n) => n.id === candidateId) : undefined;
      if (cand?.operation === "cache_edit") return cand.id ?? null;
      const target = g?.targetNodeId ? g?.nodes?.find((n) => n.id === g.targetNodeId) : undefined;
      if (target?.operation === "cache_edit") return target.id ?? null;
      return null;
    } catch {
      return null;
    }
  }, [graph, selectedNodeId]);
  const hasCacheEdit = Boolean(activeCacheEditNodeId);
  useEffect(() => {
    if (!hasCacheEdit && cacheSculptMode) setCacheSculptMode(false);
  }, [hasCacheEdit, cacheSculptMode]);
  useEffect(() => {
    if (!cacheSculptMode || !hasCacheEdit) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "[" || e.key === "]") {
        setCacheBrushRadius((prev) => {
          const next = Math.min(100, Math.max(0.002, Number((prev * (e.key === "[" ? 0.85 : 1.18)).toFixed(3))));
          setCacheBrushRadiusText(String(next));
          return next;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cacheSculptMode, hasCacheEdit]);
  useEffect(() => {
    if (!hasSimulatedHair && combMode) setCombMode(false);
    if (!hasSimulatedHair && livePhysics) setLivePhysics(false);
  }, [hasSimulatedHair, combMode, livePhysics]);
  const popupHairFx = useMemo(() => {
    if (!sourceGraph || !activeHairNodeId) return undefined;
    return JSON.parse(sourceGraph).nodes.find((n: {id: string}) => n.id === activeHairNodeId)?.hair?.postEffect as HairPostEffect | undefined;
  }, [sourceGraph, activeHairNodeId]);
  const fxCallback = useRef(onCommitHairFx);
  fxCallback.current = onCommitHairFx;
  const popupStateRef = useRef({
    popupCamera,
    camera,
    viewingHairFx, hasHairFx, popupHairFx, activeHairNodeId,
    brushTool,
    brushRadius,
    brushStrength,
    drawTipPct,
    drawDensity,
    ovrtxMode,
    popupSize,
    livePhysics,
    clothPopupOpen,
    clothLivePhysics,
    clothPopupTool,
    cacheBrushTool,
    cacheBrushRadius,
    cacheBrushStrength,
    anatomyGravity,
    anatomyIntensity,
    anatomyGlobalAmount,
    anatomySimSubsteps,
    anatomySimIterations,
    anatomySkinTension,
    anatomyLivePhysics,
    showEcorcheBone,
    showEcorcheMuscle,
    showEcorcheFat,
    showEcorcheCart,
    showEcorcheSkin,
    dotEditMode,
    dotAnatomyConstrain,
    surfaceDots: frame?.surfaceDots ?? [],
    cacheBrushInvert,
    cacheBrushMirror,
    showCacheMask,
    playing,
    playLoop,
    simulating,
    simSession,
    time,
    playStart,
    playEnd,
  });
  popupStateRef.current = {
    popupCamera,
    camera,
    viewingHairFx, hasHairFx, popupHairFx, activeHairNodeId,
    brushTool,
    brushRadius,
    brushStrength,
    drawTipPct,
    drawDensity,
    ovrtxMode,
    popupSize,
    livePhysics,
    clothPopupOpen,
    clothLivePhysics,
    clothPopupTool,
    cacheBrushTool,
    cacheBrushRadius,
    cacheBrushStrength,
    anatomyGravity,
    anatomyIntensity,
    anatomyGlobalAmount,
    anatomySimSubsteps,
    anatomySimIterations,
    anatomySkinTension,
    anatomyLivePhysics,
    showEcorcheBone,
    showEcorcheMuscle,
    showEcorcheFat,
    showEcorcheCart,
    showEcorcheSkin,
    dotEditMode,
    dotAnatomyConstrain,
    surfaceDots: frame?.surfaceDots ?? [],
    cacheBrushInvert,
    cacheBrushMirror,
    showCacheMask,
    playing,
    playLoop,
    simulating,
    simSession,
    time,
    playStart,
    playEnd,
  };

  useEffect(() => {
    if (!hairPopupOpen && !clothPopupOpen) return;
    let unlisten: (() => void) | null = null;
    listen<{
      type: string;
      action?: string;
      command?: string;
      button?: number;
      x?: number;
      y?: number;
      width?: number;
      height?: number;
      deltaY?: number;
      shiftKey?: boolean;
      altKey?: boolean;
      key?: string;
      vertexPct?: number;
      drawTipPct?: number;
      drawDensity?: number;
      fxKey?: keyof HairPostEffect;
      fxValue?: string | number;
    }>("hair-popup-input", (ev) => {
      const e = ev.payload;
      const st = popupStateRef.current;
      if (e.type === "resize") {
        const rw = Math.max(64, Math.round(e.width || 1180));
        const rh = Math.max(64, Math.round(e.height || 722));
        if (popupResizeTimerRef.current !== null) window.clearTimeout(popupResizeTimerRef.current);
        popupResizeTimerRef.current = window.setTimeout(() => {
          setPopupSize({ width: rw, height: rh });
        }, 100);
        return;
      }
      if (e.type === "toolbar") {
        if (e.action === "closed") {
          if (st.clothPopupOpen) {
            setSimulating(false);
            setPlaying(false);
            setClothLivePhysics(false);
            clothMousePullRef.current = null;
            setSimSingleStepFrame(null);
            popupCacheBrushRef.current = null;
            popupDotDragRef.current = null;
            if (cacheSculptDirtyRef.current) {
              cacheSculptDirtyRef.current = false;
              commitCacheBrush({
                nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                tool: st.cacheBrushTool, commitUsd: true, commitOnly: true,
                seq: ++cacheSeqRef.current,
              });
            }
            setClothPopupOpen(false);
            return;
          }
          if (hairGroomDirtyRef.current) finishHairStroke(previousViewportRequest.current, true);
          setHairPopupOpen(false);
          return;
        }
        const cmd = e.command || "";
        if (st.clothPopupOpen) {
          if (cmd === "tool:orbit") {
            setClothPopupTool("orbit");
            clothMousePullRef.current = null;
          } else if (cmd === "tool:pull") {
            setClothPopupTool("pull");
            setSimulating(false);
            setPlaying(false);
            if (!st.clothLivePhysics) {
              setClothLivePhysics(true);
              setClothLiveTick((t) => t + 1);
            }
          } else if (cmd === "toggle:livePhysics") {
            const nextLive = !st.clothLivePhysics;
            setSimulating(false);
            setPlaying(false);
            clothMousePullRef.current = null;
            if (nextLive) {
              setClothPopupTool("pull");
              setClothLivePhysics(true);
              setClothLiveTick((t) => t + 1);
            } else {
              if (st.clothPopupTool === "pull") setClothPopupTool("orbit");
              clothLiveCommitRef.current = true;
              setClothLivePhysics(false);
              setClothLiveTick((t) => t + 1);
            }
          } else if (cmd.startsWith("tool:")) {
            const toolId = cmd.slice(5) as typeof cacheBrushTool;
            if (st.clothLivePhysics) {
              clothLiveCommitRef.current = true;
              setClothLivePhysics(false);
              clothMousePullRef.current = null;
            }
            setClothPopupTool(toolId);
            setCacheBrushTool(toolId);
            setCacheSculptMode(true);
            setSimulating(false);
            setPlaying(false);
          } else if (cmd === "toggle:mirror") {
            setCacheBrushMirror((v) => !v);
          } else if (cmd === "toggle:invert") {
            setCacheBrushInvert((v) => !v);
          } else if (cmd === "toggle:showMask") {
            setShowCacheMask((v) => !v);
          } else if (cmd === "toggle:showEcorcheBone") {
            setShowEcorcheBone((v) => !v);
          } else if (cmd === "toggle:showEcorcheMuscle") {
            setShowEcorcheMuscle((v) => !v);
          } else if (cmd === "toggle:showEcorcheFat") {
            setShowEcorcheFat((v) => !v);
          } else if (cmd === "toggle:showEcorcheSkin") {
            setShowEcorcheSkin((v) => !v);
          } else if (cmd === "toggle:showEcorcheCart") {
            setShowEcorcheCart((v) => !v);
          } else if (cmd === "toggle:dotScale") {
            setDotEditMode((m) => (m === "scale" ? "transform" : "scale"));
          } else if (cmd === "toggle:dotAnatLock") {
            setDotAnatomyConstrain((v) => !v);
          } else if (cmd === "action:dotFacePreset") {
            const activeTool = isAnatomyDotTool(st.clothPopupTool) ? st.clothPopupTool : "muscle";
            if (!isAnatomyDotTool(st.clothPopupTool)) {
              setClothPopupTool(activeTool);
              setCacheBrushTool(activeTool);
              setCacheSculptMode(true);
            }
            commitCacheBrush({
              nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: activeTool, dotAction: "facePreset", dotMode: st.dotEditMode,
              mirror: st.cacheBrushMirror, anatomyConstrain: st.dotAnatomyConstrain,
              commitUsd: false, seq: ++cacheSeqRef.current,
            });
          } else if (cmd === "action:dotClear") {
            const activeTool = isAnatomyDotTool(st.clothPopupTool) ? st.clothPopupTool : "muscle";
            commitCacheBrush({
              nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: activeTool, dotAction: "clear", dotMode: st.dotEditMode,
              mirror: st.cacheBrushMirror, anatomyConstrain: st.dotAnatomyConstrain,
              commitUsd: false, seq: ++cacheSeqRef.current,
            });
          } else if (cmd === "action:radiusDown" || cmd === "action:radiusUp") {
            setCacheBrushRadius((prev) => {
              const next = Math.min(100, Math.max(0.002, Number((prev * (cmd === "action:radiusDown" ? 0.85 : 1.18)).toFixed(3))));
              setCacheBrushRadiusText(String(next));
              return next;
            });
          } else if (cmd === "action:strengthDown" || cmd === "action:strengthUp") {
            setCacheBrushStrength((prev) => {
              const next = Math.min(4.0, Math.max(0.05, Number((prev * (cmd === "action:strengthDown" ? 0.85 : 1.18)).toFixed(2))));
              setCacheBrushStrengthText(String(next));
              return next;
            });
          } else if (cmd === "set:anatomyGravity" && typeof (e as Record<string, unknown>).anatomyGravity === "number" && Number.isFinite((e as Record<string, unknown>).anatomyGravity as number)) {
            setAnatomyGravity(Math.min(10.0, Math.max(0.0, Number(((e as Record<string, unknown>).anatomyGravity as number).toFixed(2)))));
          } else if (cmd === "set:anatomyIntensity" && typeof (e as Record<string, unknown>).anatomyIntensity === "number" && Number.isFinite((e as Record<string, unknown>).anatomyIntensity as number)) {
            setAnatomyIntensity(Math.min(100.0, Math.max(0.1, Number(((e as Record<string, unknown>).anatomyIntensity as number).toFixed(2)))));
          } else if (cmd === "action:gravDown" || cmd === "action:gravUp") {
            setAnatomyGravity((prev) =>
              Math.min(2.0, Math.max(0.0, Number((prev + (cmd === "action:gravDown" ? -0.15 : 0.15)).toFixed(2)))),
            );
          } else if (cmd === "action:intDown" || cmd === "action:intUp") {
            setAnatomyIntensity((prev) =>
              Math.min(5.0, Math.max(0.1, Number((prev + (cmd === "action:intDown" ? -0.25 : 0.25)).toFixed(2)))),
            );
          } else if (cmd === "set:anatomyGlobalAmount" && typeof (e as Record<string, unknown>).anatomyGlobalAmount === "number" && Number.isFinite((e as Record<string, unknown>).anatomyGlobalAmount as number)) {
            setAnatomyGlobalAmount(Math.min(10000.0, Math.max(0.0, Number(((e as Record<string, unknown>).anatomyGlobalAmount as number).toFixed(2)))));
          } else if (cmd === "set:simSubsteps" && typeof (e as Record<string, unknown>).simSubsteps === "number") {
            setAnatomySimSubsteps(Math.min(32, Math.max(1, Math.round((e as Record<string, unknown>).simSubsteps as number))));
          } else if (cmd === "set:simIterations" && typeof (e as Record<string, unknown>).simIterations === "number") {
            setAnatomySimIterations(Math.min(32, Math.max(1, Math.round((e as Record<string, unknown>).simIterations as number))));
          } else if (cmd === "set:skinTension" && typeof (e as Record<string, unknown>).skinTension === "number" && Number.isFinite((e as Record<string, unknown>).skinTension as number)) {
            setAnatomySkinTension(Math.min(10.0, Math.max(0.1, Number(((e as Record<string, unknown>).skinTension as number).toFixed(2)))));
          } else if (cmd === "action:anatomyApplyAll") {
            const directAmt = (e as Record<string, unknown>).anatomyGlobalAmount;
            const chosenAmt =
              typeof directAmt === "number" && Number.isFinite(directAmt)
                ? Math.min(10000.0, Math.max(0.0, Number(directAmt.toFixed(2))))
                : st.anatomyGlobalAmount;
            if (typeof directAmt === "number" && Number.isFinite(directAmt)) {
              setAnatomyGlobalAmount(chosenAmt);
            }
            const gTool = ["fat", "muscle", "skinStretch"].includes(st.cacheBrushTool) ? st.cacheBrushTool : "fat";
            const acc = applyAllAccumRef.current;
            if (acc.tool !== gTool) {
              acc.amount = 0;
              acc.clicks = 0;
              acc.tool = gTool;
            }
            acc.amount = chosenAmt;
            acc.clicks += 1;
            setAnatomyBusyMsg(`Applying ${gTool} (${acc.amount.toFixed(0)}%)...`);
            if (applyAllTimerRef.current !== null) window.clearTimeout(applyAllTimerRef.current);
            applyAllTimerRef.current = window.setTimeout(() => {
              applyAllTimerRef.current = null;
              const totalAmt = applyAllAccumRef.current.amount;
              const toolToRun = applyAllAccumRef.current.tool;
              applyAllAccumRef.current = { amount: 0, clicks: 0, tool: toolToRun };
              const cur = popupStateRef.current;
              setAnatomyBusyMsg(`Applying ${toolToRun} (Amt ${totalAmt.toFixed(2)}) to all groups...`);
              commitCacheBrush({
                nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                radius: cur.cacheBrushRadius, strength: cur.cacheBrushStrength,
                tool: toolToRun as typeof cacheBrushTool, anatomyGlobal: true, anatomyGlobalAmount: totalAmt,
                invert: cur.cacheBrushInvert, mirror: cur.cacheBrushMirror, commitUsd: true,
                seq: ++cacheSeqRef.current,
              } as unknown as NonNullable<typeof cacheBrush>);
            }, 350);
          } else if (cmd === "toggle:anatomyPhysics") {
            const nextAnat = !st.anatomyLivePhysics;
            if (nextAnat && !anatomyInitializedRef.current) {
              setAnatomyBusyMsg("Initializing soft-body anatomy solver...");
            }
            if (nextAnat && st.clothLivePhysics) {
              clothLiveCommitRef.current = true;
              setClothLivePhysics(false);
              clothMousePullRef.current = null;
            }
            if (!nextAnat && st.anatomyLivePhysics) {
              // Commit settled soft-body result once when toggling AnatomyPhys off
              commitCacheBrush({
                nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                tool: "fat", anatomyRelax: true, commitUsd: true,
                mirror: st.cacheBrushMirror,
                seq: ++cacheSeqRef.current,
              } as unknown as NonNullable<typeof cacheBrush>);
            }
            setAnatomyLivePhysics(nextAnat);
          } else if (cmd === "action:anatomyReset") {
            if (st.anatomyLivePhysics) setAnatomyLivePhysics(false);
            commitCacheBrush({
              nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: "fat", anatomyReset: true, commitUsd: true,
              seq: ++cacheSeqRef.current,
            } as unknown as NonNullable<typeof cacheBrush>);
          } else if (cmd === "action:anatomyPrepare") {
            setAnatomyBusyMsg("Fitting anatomy and preparing solver...");
            commitCacheBrush({
              nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: "fat", anatomyPrepare: true, commitUsd: false,
              seq: ++cacheSeqRef.current,
            } as unknown as NonNullable<typeof cacheBrush>);
          } else if (cmd === "action:undo") {
            commitCacheBrush({
              nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: st.cacheBrushTool, undoStroke: true, commitUsd: true,
              seq: ++cacheSeqRef.current,
            });
          } else if (cmd === "toggle:simRunning") {
            if (st.simulating) {
              setSimulating(false);
            } else {
              setPlaying(false);
              setClothLivePhysics(false);
              clothMousePullRef.current = null;
              setSimSingleStepFrame(null);
              clothLiveCommitRef.current = false;
              setSimSession((prev) => ({ id: (prev?.id ?? 0) + 1, originFrame: st.time }));
              setSimulating(true);
            }
          } else if (cmd === "action:stepFrame") {
            setPlaying(false);
            setSimulating(false);
            setClothLivePhysics(false);
            clothMousePullRef.current = null;
            const nextF = Math.min(st.playEnd, st.time + 1);
            setSimSession((prev) => prev ? { id: prev.id, originFrame: prev.originFrame } : { id: 1, originFrame: st.time });
            setSimSingleStepFrame(nextF);
            setTime(nextF);
          } else if (cmd === "action:resetSim") {
            setPlaying(false);
            setSimulating(false);
            clothMousePullRef.current = null;
            if (st.clothLivePhysics || st.clothPopupTool === "pull") {
              clothLiveResetRef.current = true;
              setClothLiveTick((t) => t + 1);
            } else {
              const resetOrigin = st.simSession?.originFrame ?? st.playStart;
              setSimSession((prev) => ({
                id: (prev?.id ?? 0) + 1,
                originFrame: resetOrigin,
                reset: true,
              }));
              setSimSingleStepFrame(resetOrigin);
              setTime(resetOrigin);
            }
          } else if (cmd === "action:jumpStart") {
            setPlaying(false);
            setSimulating(false);
            setSimSingleStepFrame(null);
            setTime(st.playStart);
          } else if (cmd === "action:prevFrame") {
            setPlaying(false);
            setSimulating(false);
            setSimSingleStepFrame(null);
            setTime(Math.max(st.playStart, st.time - 1));
          } else if (cmd === "toggle:playing") {
            if (st.playing) {
              setPlaying(false);
            } else {
              setSimulating(false);
              setSimSingleStepFrame(null);
              if (st.time >= st.playEnd && !st.playLoop) {
                setTime(st.playStart);
              }
              setPlaying(true);
            }
          } else if (cmd === "action:nextFrame") {
            setPlaying(false);
            setSimulating(false);
            setSimSingleStepFrame(null);
            setTime(Math.min(st.playEnd, st.time + 1));
          } else if (cmd === "toggle:playLoop") {
            setPlayLoop((v) => !v);
          } else if (cmd === "toggle:realtime") {
            onViewportSettingsChange?.({ ovrtxMode: st.ovrtxMode === "realtime" ? "pathTracing" : "realtime" });
          } else if (cmd === "action:frame") {
            setPopupCamera({ ...home, yaw: 0, pitch: 0, projection: "orthographic" });
            setPopupFrameCacheEdit(true);
            setPopupFrameFit((value) => value + 1);
          }
          return;
        }
        if (cmd === "set:hairFx" && st.activeHairNodeId && e.fxKey) {
          const current = st.popupHairFx;
          const next = e.fxKey === "preset"
            ? strandPresets[e.fxValue as HairPostEffect["preset"]]
            : current && typeof e.fxValue === "number" ? { ...current, [e.fxKey]: e.fxValue } : current;
          if (hairGroomDirtyRef.current) finishHairStroke();
          popupHoverPendingRef.current = false;
          fxCallback.current?.(st.activeHairNodeId, next);
          return;
        }
        if (cmd === "toggle:previewHairFx") {
          if (st.hasHairFx) {
            if (hairGroomDirtyRef.current) finishHairStroke();
            popupHoverPendingRef.current = false;
            setLivePhysics(false);
            setHairBrush(null);
            setPreviewHairFx(!st.viewingHairFx);
          } else {
            setPopupHoverSeq(v => v + 1);
          }
          return;
        }
        if (cmd.startsWith("tool:")) {
          setBrushTool(cmd.slice(5) as typeof brushTool);
        } else if (cmd === "set:drawTipPct" && typeof e.drawTipPct === "number") {
          const clamped = Math.max(0, Math.min(100, Math.round(e.drawTipPct)));
          setDrawTipPct(clamped);
          setDrawTipPctText(String(clamped));
        } else if (cmd === "set:drawDensity" && typeof e.drawDensity === "number") {
          setDrawDensity(Math.max(16, Math.min(300, Math.round(e.drawDensity))));
        } else if (cmd === "toggle:livePhysics") {
          const next = !st.livePhysics;
          setLivePhysics(next);
          if (!next && hairGroomDirtyRef.current) finishHairStroke();
        } else if (cmd === "toggle:showPins") {
          setShowPins((v) => !v);
        } else if (cmd === "toggle:realtime") {
          onViewportSettingsChange?.({ ovrtxMode: st.ovrtxMode === "realtime" ? "pathTracing" : "realtime" });
        } else if (cmd === "action:undo") {
          commitHairBrush({
            nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
            radius: st.brushRadius, strength: st.brushStrength,
            tool: st.brushTool, undoStroke: true, seq: ++brushSeqRef.current,
          });
        } else if (cmd === "action:smoothAll") {
          hairGroomDirtyRef.current = true;
          commitHairBrush({
            nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
            radius: st.brushRadius, strength: st.brushStrength,
            tool: st.brushTool, smoothAll: true, seq: ++brushSeqRef.current,
          });
        } else if (cmd === "action:radiusDown" || cmd === "action:radiusUp") {
          setBrushRadius((prev) => {
            const next = Math.min(1000, Math.max(0.001, Number((prev * (cmd === "action:radiusDown" ? 0.85 : 1.18)).toFixed(3))));
            setBrushRadiusText(String(next));
            return next;
          });
        } else if (cmd === "action:strengthDown" || cmd === "action:strengthUp") {
          setBrushStrength((prev) => {
            const next = Math.min(5, Math.max(0.1, Number((prev * (cmd === "action:strengthDown" ? 0.85 : 1.18)).toFixed(2))));
            setBrushStrengthText(String(next));
            return next;
          });
        } else if (cmd === "set:vertexPct") {
          const pct = e.vertexPct === 25 ? 25 : e.vertexPct === 50 ? 50 : 100;
          setBrushVertexPct(pct);
        } else if (cmd === "action:frame") {
          setPopupCamera({ ...st.camera });
        }
        return;
      }
      if (e.type === "keydown") {
        if (st.clothPopupOpen) {
          if (e.key === "[" || e.key === "]") {
            setCacheBrushRadius((prev) => {
              const next = Math.min(100, Math.max(0.002, Number((prev * (e.key === "[" ? 0.85 : 1.18)).toFixed(3))));
              setCacheBrushRadiusText(String(next));
              return next;
            });
          } else if (e.key === "Escape") {
            setSimulating(false);
            setPlaying(false);
            setClothLivePhysics(false);
            clothMousePullRef.current = null;
            setSimSingleStepFrame(null);
            popupCacheBrushRef.current = null;
            popupDotDragRef.current = null;
            if (cacheSculptDirtyRef.current) {
              cacheSculptDirtyRef.current = false;
              commitCacheBrush({
                nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                tool: st.cacheBrushTool, commitUsd: true, commitOnly: true,
                seq: ++cacheSeqRef.current,
              });
            }
            setClothPopupOpen(false);
          } else if (e.key === " ") {
            if (st.playing) {
              setPlaying(false);
            } else if (st.simulating) {
              setSimulating(false);
            } else {
              const nextLive = !st.clothLivePhysics;
              clothMousePullRef.current = null;
              if (nextLive) {
                setClothPopupTool("pull");
                setClothLivePhysics(true);
                setClothLiveTick((t) => t + 1);
              } else {
                if (st.clothPopupTool === "pull") setClothPopupTool("orbit");
                clothLiveCommitRef.current = true;
                setClothLivePhysics(false);
                setClothLiveTick((t) => t + 1);
              }
            }
          }
          return;
        }
        if (e.key === "[" || e.key === "]") {
          setBrushRadius((prev) => {
            const next = Math.min(1000, Math.max(0.001, Number((prev * (e.key === "[" ? 0.85 : 1.18)).toFixed(3))));
            setBrushRadiusText(String(next));
            return next;
          });
        } else if (e.key === "Escape") {
          if (hairGroomDirtyRef.current) finishHairStroke(previousViewportRequest.current, true);
          setHairPopupOpen(false);
        }
        return;
      }
      const w = Math.max(1, e.width || st.popupSize.width);
      const h = Math.max(1, e.height || st.popupSize.height);
      const nx = Math.min(1, Math.max(0, (e.x ?? 0) / w));
      const ny = Math.min(1, Math.max(0, (e.y ?? 0) / h));
      if (e.type === "wheel") {
        const factor = (e.deltaY ?? 0) < 0 ? 0.9 : 1.1;
        setPopupCamera((c) => ({ ...c, zoom: Math.min(100, Math.max(0.002, c.zoom * factor)) }));
        return;
      }
      if (e.type === "mousedown") {
        const btn = e.button ?? 0;
        if (st.clothPopupOpen) {
          const pulling = st.clothLivePhysics && st.clothPopupTool === "pull" && btn === 0 && !e.altKey;
          if (pulling) {
            setSimulating(false);
            setPlaying(false);
            clothMousePullRef.current = { active: true, dragId: ++clothDragIdRef.current, nx, ny };
            setClothLiveTick((t) => t + 1);
            return;
          }
          const isDotTool = isAnatomyDotTool(st.clothPopupTool);
          if (isDotTool && !e.altKey && (btn === 0 || btn === 2)) {
            const dots = st.surfaceDots || [];
            let hitDot: SurfaceDotProjected | null = null;
            let bestD2 = 16 * 16;
            const px = nx * w;
            const py = ny * h;
            for (const d of dots) {
              if (!d.visible) continue;
              const dx = d.nx * w - px;
              const dy = d.ny * h - py;
              const d2 = dx * dx + dy * dy;
              if (d2 < bestD2) {
                bestD2 = d2;
                hitDot = d;
              }
            }
            if (btn === 2 && hitDot) {
              commitCacheBrush({
                nx: hitDot.nx, ny: hitDot.ny, prevNx: hitDot.nx, prevNy: hitDot.ny,
                radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                tool: st.clothPopupTool,
                dotAction: e.shiftKey ? "togglePin" : "remove",
                dotMode: st.dotEditMode,
                dotId: hitDot.id,
                mirror: st.cacheBrushMirror,
                anatomyConstrain: st.dotAnatomyConstrain,
                commitUsd: false,
                seq: ++cacheSeqRef.current,
              });
              return;
            }
            if (btn === 0) {
              setSimulating(false);
              setPlaying(false);
              if (hitDot) {
                const sid = ++cacheStrokeIdRef.current;
                popupDotDragRef.current = { dotId: hitDot.id, strokeId: sid, nx, ny, moved: false };
                cacheSculptDirtyRef.current = true;
                startCacheBrush({
                  nx, ny, prevNx: nx, prevNy: ny,
                  radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                  tool: st.clothPopupTool,
                  dotAction: "dragStart",
                  dotMode: st.dotEditMode,
                  dotId: hitDot.id,
                  mirror: st.cacheBrushMirror,
                  alongNormal: Boolean(e.shiftKey),
                  anatomyConstrain: st.dotAnatomyConstrain,
                  newStroke: true,
                  strokeId: sid,
                  seq: ++cacheSeqRef.current,
                });
                return;
              }
              if (!e.shiftKey) {
                commitCacheBrush({
                  nx, ny, prevNx: nx, prevNy: ny,
                  radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
                  tool: st.clothPopupTool,
                  dotAction: "add",
                  dotMode: st.dotEditMode,
                  mirror: st.cacheBrushMirror,
                  anatomyConstrain: st.dotAnatomyConstrain,
                  commitUsd: false,
                  seq: ++cacheSeqRef.current,
                });
                return;
              }
            }
          }
          const sculpting = st.clothPopupTool !== "orbit" && st.clothPopupTool !== "pull" && !isDotTool && btn === 0 && !e.altKey;
          if (sculpting) {
            setSimulating(false);
            setPlaying(false);
            const sid = ++cacheStrokeIdRef.current;
            popupCacheBrushRef.current = { nx, ny, strokeId: sid, moved: false };
            cacheSculptDirtyRef.current = true;
            startCacheBrush({
              nx, ny, prevNx: nx, prevNy: ny,
              radius: st.cacheBrushRadius,
              screenRadiusFrac: getCacheBrushPxRad(w, h, st.popupCamera, st.cacheBrushRadius) / (h * .5),
              strength: st.cacheBrushStrength,
              tool: st.clothPopupTool,
              mirror: st.cacheBrushMirror,
              invert: st.cacheBrushInvert !== Boolean(e.shiftKey),
              newStroke: true,
              strokeId: sid,
              seq: ++cacheSeqRef.current,
            });
            return;
          }
          const isDolly = Boolean(e.altKey && btn === 2);
          const mode: "orbit" | "pan" | "dolly" = isDolly
            ? "dolly"
            : (btn === 2 || btn === 1 || e.shiftKey ? "pan" : "orbit");
          popupNavRef.current = { mode, x: e.x ?? 0, y: e.y ?? 0, cam: st.popupCamera };
          return;
        }
        if (btn === 2 || btn === 1 || e.altKey || e.shiftKey) {
          const isDolly = Boolean(e.altKey && btn === 2);
          const mode: "orbit" | "pan" | "dolly" = isDolly ? "dolly" : (btn === 2 || e.shiftKey ? "pan" : "orbit");
          popupNavRef.current = { mode, x: e.x ?? 0, y: e.y ?? 0, cam: st.popupCamera };
          return;
        }
        if (btn === 0) {
          brushStrokeIdRef.current += 1;
          if (st.brushTool === "drawLock") {
            popupDrawCurveRef.current = [[nx, ny]];
            popupHoverPendingRef.current = true;
            setPopupHoverSeq((v) => v + 1);
          } else if (st.brushTool === "cut" || st.brushTool === "lengthen") {
            popupLineRef.current = { nx, ny };
          } else {
            popupBrushRef.current = { nx, ny };
            hairGroomDirtyRef.current = true;
            setHairBrush({
              nx, ny, prevNx: nx, prevNy: ny,
              radius: st.brushRadius, strength: st.brushStrength,
              tool: st.brushTool, newStroke: true,
              strokeId: brushStrokeIdRef.current, seq: ++brushSeqRef.current,
            });
          }
        }
        return;
      }
      if (e.type === "mousemove") {
        if (popupNavRef.current) {
          const d = popupNavRef.current;
          const dx = (e.x ?? 0) - d.x;
          const dy = (e.y ?? 0) - d.y;
          if (d.mode === "dolly") {
            setPopupCamera({
              ...d.cam,
              zoom: Math.max(0.002, Math.min(100, d.cam.zoom * Math.exp((dy - dx) * 0.005))),
            });
          } else if (d.mode === "orbit") {
            setPopupCamera({
              ...d.cam,
              yaw: d.cam.yaw - dx * 0.4,
              pitch: Math.max(-89, Math.min(89, d.cam.pitch + dy * 0.4)),
            });
          } else {
            setPopupCamera({
              ...d.cam,
              panX: d.cam.panX - (dx / 250) * d.cam.zoom,
              panY: d.cam.panY + (dy / 250) * d.cam.zoom,
            });
          }
          return;
        }
        if (st.clothPopupOpen) {
          if (clothMousePullRef.current?.active) {
            clothMousePullRef.current = { active: true, dragId: clothMousePullRef.current.dragId, nx, ny };
            return;
          }
          if (popupDotDragRef.current) {
            const prev = popupDotDragRef.current;
            popupDotDragRef.current = {
              ...prev,
              nx,
              ny,
              moved: prev.moved || Math.hypot(nx - prev.nx, ny - prev.ny) > 1e-4,
            };
            cacheSculptDirtyRef.current = true;
            setCacheBrush({
              nx, ny, prevNx: prev.nx, prevNy: prev.ny,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: st.clothPopupTool,
              dotAction: "dragMove",
              dotMode: st.dotEditMode,
              dotId: prev.dotId,
              mirror: st.cacheBrushMirror,
              alongNormal: Boolean(e.shiftKey),
              anatomyConstrain: st.dotAnatomyConstrain,
              strokeId: prev.strokeId,
              seq: ++cacheSeqRef.current,
            });
          } else if (popupCacheBrushRef.current) {
            const prev = popupCacheBrushRef.current;
            popupCacheBrushRef.current = {
              nx, ny, strokeId: prev.strokeId, moved: prev.moved || nx !== prev.nx || ny !== prev.ny,
            };
            cacheSculptDirtyRef.current = true;
            setCacheBrush({
              nx, ny, prevNx: prev.nx, prevNy: prev.ny,
              radius: st.cacheBrushRadius,
              screenRadiusFrac: getCacheBrushPxRad(w, h, st.popupCamera, st.cacheBrushRadius) / (h * .5),
              strength: st.cacheBrushStrength,
              tool: (st.clothPopupTool === "orbit" || st.clothPopupTool === "pull") ? st.cacheBrushTool : st.clothPopupTool,
              mirror: st.cacheBrushMirror,
              invert: st.cacheBrushInvert !== Boolean(e.shiftKey),
              anatomyGravity: st.anatomyGravity,
              anatomyIntensity: st.anatomyIntensity,
              strokeId: prev.strokeId,
              seq: ++cacheSeqRef.current,
            } as unknown as NonNullable<typeof cacheBrush>);
          } else if (st.clothPopupTool !== "orbit" && st.clothPopupTool !== "pull" && !st.simulating && !st.playing && !st.clothLivePhysics) {
            popupHoverPendingRef.current = true;
            setPopupHoverSeq((v) => v + 1);
          }
          return;
        }
        if (popupDrawCurveRef.current) {
          const pts = popupDrawCurveRef.current;
          const last = pts[pts.length - 1];
          if (pts.length < 256 && Math.hypot(nx - last[0], ny - last[1]) >= 0.004) {
            pts.push([nx, ny]);
          }
          popupHoverPendingRef.current = true;
          setPopupHoverSeq((v) => v + 1);
          return;
        }
        if (popupBrushRef.current) {
          const prev = popupBrushRef.current;
          popupBrushRef.current = { nx, ny };
          hairGroomDirtyRef.current = true;
          setHairBrush({
            nx, ny, prevNx: prev.nx, prevNy: prev.ny,
            radius: st.brushRadius, strength: st.brushStrength,
            tool: st.brushTool,
            strokeId: brushStrokeIdRef.current, seq: ++brushSeqRef.current,
          });
        } else if (!st.livePhysics) {
          popupHoverPendingRef.current = true;
          setPopupHoverSeq((v) => v + 1);
        }
        return;
      }
      if (e.type === "mouseup") {
        if (popupNavRef.current) {
          popupNavRef.current = null;
          return;
        }
        if (st.clothPopupOpen) {
          if (clothMousePullRef.current?.active) {
            clothMousePullRef.current = null;
            return;
          }
          if (popupDotDragRef.current) {
            const prev = popupDotDragRef.current;
            popupDotDragRef.current = null;
            cacheSculptDirtyRef.current = false;
            commitCacheBrush({
              nx, ny, prevNx: prev.nx, prevNy: prev.ny,
              radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
              tool: st.clothPopupTool,
              dotAction: "dragEnd",
              dotMode: st.dotEditMode,
              dotId: prev.dotId,
              mirror: st.cacheBrushMirror,
              alongNormal: Boolean(e.shiftKey),
              anatomyConstrain: st.dotAnatomyConstrain,
              commitUsd: true,
              commitOnly: !prev.moved && Math.hypot(nx - prev.nx, ny - prev.ny) < 1e-4,
              strokeId: prev.strokeId,
              seq: ++cacheSeqRef.current,
            });
            return;
          }
          if (popupCacheBrushRef.current) {
            const prev = popupCacheBrushRef.current;
            popupCacheBrushRef.current = null;
            cacheSculptDirtyRef.current = false;
            commitCacheBrush({
              nx, ny, prevNx: prev.nx, prevNy: prev.ny,
              radius: st.cacheBrushRadius,
              screenRadiusFrac: getCacheBrushPxRad(w, h, st.popupCamera, st.cacheBrushRadius) / (h * .5),
              strength: st.cacheBrushStrength,
              tool: (st.clothPopupTool === "orbit" || st.clothPopupTool === "pull") ? st.cacheBrushTool : st.clothPopupTool,
              mirror: st.cacheBrushMirror,
              invert: st.cacheBrushInvert !== Boolean(e.shiftKey),
              commitUsd: true,
              commitOnly: !prev.moved && Math.hypot(nx - prev.nx, ny - prev.ny) < 1e-4,
              strokeId: prev.strokeId,
              seq: ++cacheSeqRef.current,
            });
          }
          return;
        }
        if (popupDrawCurveRef.current) {
          const pts = popupDrawCurveRef.current;
          popupDrawCurveRef.current = null;
          const last = pts[pts.length - 1];
          if (Math.hypot(nx - last[0], ny - last[1]) >= 0.002) {
            pts.push([nx, ny]);
          }
          if (pts.length >= 2) {
            hairGroomDirtyRef.current = true;
            commitHairBrush({
              nx, ny, prevNx: pts[0][0], prevNy: pts[0][1],
              radius: st.brushRadius, strength: st.brushStrength,
              tool: "drawLock", drawCurve: pts, drawTipPct: st.drawTipPct, drawDensity: st.drawDensity, newStroke: true,
              strokeId: brushStrokeIdRef.current, seq: ++brushSeqRef.current,
            });
          } else {
            popupHoverPendingRef.current = true;
            setPopupHoverSeq((v) => v + 1);
          }
          return;
        }
        if (popupLineRef.current) {
          const start = popupLineRef.current;
          popupLineRef.current = null;
          const payload: NonNullable<typeof hairBrush> = {
            nx, ny, prevNx: start.nx, prevNy: start.ny,
            radius: st.brushRadius, strength: st.brushStrength,
            tool: st.brushTool, newStroke: true,
            strokeId: brushStrokeIdRef.current, seq: ++brushSeqRef.current,
          };
          if (st.brushTool === "cut") payload.cutLine = [start.nx, start.ny, nx, ny];
          if (st.brushTool === "lengthen") payload.lengthenDrag = [start.nx, start.ny, nx, ny];
          hairGroomDirtyRef.current = true;
          setHairBrush(payload);
          return;
        }
        if (popupBrushRef.current) {
          popupBrushRef.current = null;
          setHairBrush(null);
        }
      }
    }).then((fn) => { unlisten = fn; });
    return () => { unlisten?.(); };
  }, [hairPopupOpen, clothPopupOpen]);

  useEffect(() => {
    if (!livePhysics || !hasSimulatedHair || brushingActive || busy || error || !path || !capabilities?.viewport) return;
    hairGroomDirtyRef.current = true;
    setHairBrush({
      nx: 0.5,
      ny: 0.5,
      prevNx: 0.5,
      prevNy: 0.5,
      radius: brushRadius,
      strength: brushStrength,
      tool: "physics",
      livePhysics: true,
      strokeId: brushStrokeIdRef.current,
      seq: ++brushSeqRef.current,
    });
  }, [livePhysics, hasSimulatedHair, brushingActive, busy, error, path, capabilities?.viewport, hairBrush, brushRadius, brushStrength]);
  useEffect(() => {
    if (!combMode || !hasSimulatedHair) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.key === "[" || event.key === "]") {
        event.preventDefault();
        setBrushRadius((prev) => {
          const factor = event.key === "[" ? 0.85 : 1.18;
          const next = Math.min(1000.0, Math.max(0.001, Number((prev * factor).toFixed(3))));
          setBrushRadiusText(String(next));
          return next;
        });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [combMode, hasSimulatedHair]);
  const effectiveShowCacheMask =
    (cacheSculptMode || clothPopupOpen) &&
    (showCacheMask ||
      (clothPopupOpen ? clothPopupTool : cacheBrushTool) === "mask" ||
      (clothPopupOpen ? clothPopupTool : cacheBrushTool) === "unmask");
  const request = useMemo(
    () => {
      const popupHoverOnly = popupHoverPendingRef.current;
      popupHoverPendingRef.current = false;
      return {
      operation: "render",
      popupHoverOnly,
      comparison,
      cameraSession,
      frameFit: clothPopupOpen && popupFrameCacheEdit ? -popupFrameFit : frameFit,
      frameTarget: clothPopupOpen && popupFrameCacheEdit ? "__cache_edit_target__" : frameTarget,
      orbitPivotTarget: orbitPivot?.target,
      orbitPivotPoint: orbitPivot?.point ?? undefined,
      orbitPivotSeq: orbitPivot?.seq,
      isolatedPrim: isolatedPrim || undefined,
      hiddenPrims: hiddenPrims.length ? hiddenPrims : undefined,
      upAxis,
      purpose,
      complexity,
      drawMode,
      selection:selectedPrim?[selectedPrim]:[],
      path,
      graph,
      graphKey,
      renderer,
      ovrtxMode: renderer === "OmniverseRTX" ? ovrtxMode : undefined,
      anatomyLivePreview: (clothPopupOpen || cacheSculptMode) && anatomyLivePhysics,
      ...((hairPopupOpen || clothPopupOpen)
        ? { width: popupSize.width, height: popupSize.height }
        : previewSize(size.width, size.height, renderer === "OmniverseRTX" ? false : interacting,
            (combMode || livePhysics) && Boolean(activeHairNodeId))),
      ...((hairPopupOpen || clothPopupOpen) ? popupCamera : camera),
      interactive: interacting || playing || simulating || livePhysics || anatomyLivePhysics || hairPopupOpen || clothPopupOpen || Boolean(cacheBrush),
      transformGizmoNodeId: gizmoNodeId,
      transformEdit: transformGizmo?.scope,
      frame: time,
      motionPluginRevision,
      materials,
      activeHairNodeId: activeHairNodeId || undefined,
      prepareHairSession: (combMode || livePhysics) && Boolean(activeHairNodeId),
      activeCacheEditNodeId: activeCacheEditNodeId || undefined,
      hairEditing: (combMode || livePhysics || hairPopupOpen) && Boolean(activeHairNodeId),
      nativePopup: renderer === "OmniverseRTX" && (nativePopup || hairPopupOpen || clothPopupOpen),
      closeNativePopup: renderer === "OmniverseRTX" && !nativePopup && !hairPopupOpen && !clothPopupOpen,
      popupSkipImage: renderer === "OmniverseRTX" && (nativePopup || hairPopupOpen || clothPopupOpen),
      popupMode: clothPopupOpen ? "cloth" : "hair",
      popupTool: clothPopupOpen ? clothPopupTool : undefined,
      popupToggles: clothPopupOpen
        ? {
            livePhysics: clothLivePhysics,
            anatomyPhysics: anatomyLivePhysics,
            simRunning: simulating,
            playing,
            playLoop,
            mirror: cacheBrushMirror,
            invert: cacheBrushInvert,
            showMask: effectiveShowCacheMask,
            showEcorcheBone,
            showEcorcheMuscle,
            showEcorcheFat,
            showEcorcheCart,
            showEcorcheSkin,
            dotScale: dotEditMode === "scale",
            dotAnatLock: dotAnatomyConstrain,
            realtime: ovrtxMode === "realtime",
          }
        : hairPopupOpen ? { hasHairFx, previewHairFx: viewingHairFx, livePhysics, showPins, realtime: ovrtxMode === "realtime" } : undefined,
      popupHairFx: hairPopupOpen ? popupHairFx ?? null : undefined,
      ecorcheVis: (clothPopupOpen || cacheSculptMode)
        ? { bone: showEcorcheBone, muscle: showEcorcheMuscle, fat: showEcorcheFat, cartilage: showEcorcheCart, skin: showEcorcheSkin }
        : undefined,
      popupStatus: clothPopupOpen
        ? `F ${time}/${playEnd} | ${anatomyLivePhysics ? "AnatomyPhys (Live)" : clothLivePhysics ? "ClothPhys (LMB Pull)" : simulating ? "Sim" : playing ? "Play" : clothPopupTool === "orbit" ? "Nav" : clothPopupTool === "pull" ? "Pull" : clothPopupTool}${isAnatomyDotTool(clothPopupTool) ? ` (${dotEditMode === "scale" ? "Scale" : "Transform"}${dotAnatomyConstrain ? " · AnatLock" : ""}${(frame?.surfaceDots?.length ?? 0) > 0 ? ` · ${frame!.surfaceDots!.length} dots` : ""}) | Grav ${anatomyGravity.toFixed(2)} | Int ${anatomyIntensity.toFixed(2)}${anatomyBusyMsg ? ` | ${anatomyBusyMsg}` : ""}` : ` | Rad ${cacheBrushRadius.toFixed(3)}`}`
        : hairPopupOpen
          ? viewingHairFx ? "Preview FX | Comb guides" : `Rad: ${brushRadius.toFixed(3)} | Str: ${brushStrength.toFixed(2)} | Tip: ${drawTipPct}% | Den: ${drawDensity} | ${brushTool}`
          : undefined,
      popupBrushRadiusPx: (hairPopupOpen || (clothPopupOpen && clothPopupTool !== "orbit" && clothPopupTool !== "pull" && !clothLivePhysics && !["muscle", "fat", "bone", "cartilage", "skinStretch"].includes(clothPopupTool)))
        ? (() => {
            if (clothPopupOpen) return getCacheBrushPxRad(popupSize.width, popupSize.height, popupCamera, cacheBrushRadius);
            const anchorRadius = Math.max(0.05, cameraAnchor.current?.radius ?? 0.5);
            const unitScale = Math.max(1e-4, cameraAnchor.current?.unitScale ?? 1.0);
            const aspectMin = Math.min(popupSize.width / Math.max(1, popupSize.height), 1);
            const fitTan = Math.tan((22.5 * Math.PI) / 180);
            const baseFovRad = Math.atan(fitTan * aspectMin);
            const camDist = (anchorRadius / Math.sin(baseFovRad)) * 1.15 * Math.max(0.002, popupCamera.zoom);
            const tanHalfFov =
              popupCamera.projection === "orthographic"
                ? fitTan
                : Math.tan((((popupCamera.fov ?? 45) * 0.5) * Math.PI) / 180);
            return Math.max(
              6,
              Math.min(
                popupSize.height * 0.45,
                ((brushRadius * unitScale) / Math.max(1e-4, camDist * tanHalfFov)) * (popupSize.height * 0.5),
              ),
            );
          })()
        : undefined,
      popupDrawCurve: hairPopupOpen && popupDrawCurveRef.current && popupDrawCurveRef.current.length >= 2 ? [...popupDrawCurveRef.current] : undefined,
      hairBrush: hairBrush
        ? { ...hairBrush, vertexPct: brushVertexPct, nodeId: activeHairNodeId || undefined }
        : undefined,
      cacheBrush: cacheBrush
        ? {
            ...cacheBrush,
            nodeId: activeCacheEditNodeId || undefined,
            anatomyGravity,
            anatomyIntensity,
            simSubsteps: anatomySimSubsteps,
            simIterations: anatomySimIterations,
            skinTension: anatomySkinTension,
          }
        : undefined,
      clothSimStep:
        (simulating || simSingleStepFrame === time) && simSession
          ? {
              active: true,
              session: simSession.id,
              originFrame: simSession.originFrame,
              reset: Boolean(simSession.reset && time === simSession.originFrame),
            }
          : undefined,
      clothLiveStep:
        clothPopupOpen && (clothLivePhysics || clothLiveResetRef.current || clothLiveCommitRef.current)
          ? (() => {
              const reset = clothLiveResetRef.current;
              const commit = clothLiveCommitRef.current;
              clothLiveResetRef.current = false;
              clothLiveCommitRef.current = false;
              const mp = clothMousePullRef.current;
              const mousePull = mp?.active
                ? {
                    active: true,
                    dragId: mp.dragId,
                    nx: mp.nx,
                    ny: mp.ny,
                    radius: cacheBrushRadius,
                    strength: cacheBrushStrength,
                  }
                : undefined;
              return { active: true, tick: clothLiveTick, reset, commit, mousePull };
            })()
          : undefined,
      showHairPins: (combMode || hairPopupOpen) && (showPins || brushTool === "pin" || brushTool === "unpin"),
      showCacheMask: effectiveShowCacheMask,
      poseInteracting: poseInteracting || undefined,
      livePose: livePoseOverride ?? undefined,
      revision,
      reloadTrigger,
      };
    },
    [
      path,
      graph,
      graphKey,
      renderer,
      ovrtxMode,
      size,
      camera,
      time,
      motionPluginRevision,
      materials,
      activeHairNodeId,
      activeCacheEditNodeId,
      hairBrush,
      cacheBrush,
      playing,
      simulating,
      simSession,
      simSingleStepFrame,
      combMode,
      effectiveShowCacheMask,
      hairPopupOpen, viewingHairFx, hasHairFx, popupHairFx,
      clothPopupOpen,
      clothLivePhysics,
      clothLiveTick,
      clothPopupTool,
      playing,
      playLoop,
      cacheBrushInvert,
      cacheBrushMirror,
      cacheBrushRadius,
      cacheBrushStrength,
    anatomyGravity,
    anatomyIntensity,
    anatomyGlobalAmount,
    anatomySimSubsteps,
    anatomySimIterations,
    anatomySkinTension,
    anatomyLivePhysics,
    showEcorcheBone,
    showEcorcheMuscle,
    showEcorcheFat,
    showEcorcheCart,
    showEcorcheSkin,
    dotEditMode,
    dotAnatomyConstrain,
      playEnd,
      popupCamera,
      popupFrameFit,
      popupFrameCacheEdit,
      popupSize,
      popupHoverSeq,
      brushRadius,
      brushStrength,
      brushVertexPct,
      drawTipPct,
      drawDensity,
      livePhysics,
      nativePopup,
      showPins,
      brushTool,
      revision,
      reloadTrigger,
      interacting,
      poseInteracting,
      livePoseOverride,
      gizmoNodeId,
      transformGizmo?.scope,
      selectedPrim,
      isolatedPrim,
      hiddenPrims,
      comparison,
      cameraSession,
      frameFit,
      frameTarget,
      orbitPivot,
      upAxis,
      purpose,
      complexity,
      drawMode,
    ],
  );
  const context = JSON.stringify([comparison,selectedPrim,isolatedPrim,hiddenPrims,transformGizmo?.scope?.key,
    path,
    contextGraphKey,
    renderer,
    request.ovrtxMode,
    time,
    materials,
    revision,
    frameFit,
    upAxis,
    purpose,
    complexity,
    drawMode,
  ]);
  const currentContextKey = `${context}:${reloadTrigger}`;
  useEffect(() => {
    if (!captureFrameRef) return;
    captureFrameRef.current = () => {
      const canvas = rgbaCanvasRef.current;
      if (!path || !canvas || !frame || paintedContextRef.current !== currentContextKey || nativePopup || hairPopupOpen || clothPopupOpen) {
        return Promise.reject(new Error("Wait for the current camera view to render in Sublayer, then capture again."));
      }
      return new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((png) => png ? resolve(png) : reject(new Error("Could not encode the camera frame.")), "image/png");
      });
    };
    return () => { captureFrameRef.current = null; };
  }, [captureFrameRef, currentContextKey, frame, hairPopupOpen, clothPopupOpen, nativePopup, path]);
  useEffect(() => {
    if (interacting) {
      hybridCaptureGenRef.current += 1;
      setHybridBusy(false);
      setHybridRefineSpp(null);
      setHybridCapturedCamKey(null);
    }
  }, [interacting]);
  useEffect(() => {
    if (confirmPreviewFlatten || declinedFlattenContext.current === null) return;
    const declinedContext = declinedFlattenContext.current;
    declinedFlattenContext.current = null;
    setCancelledContext((current) => current === declinedContext ? null : current);
  }, [confirmPreviewFlatten]);
  const previousViewportRequest = useRef<{ context: string; request: typeof request } | null>(null);

  function commitHairBrush(
    brush: NonNullable<typeof hairBrush>,
    source = previousViewportRequest.current,
    closingPopup = false,
  ) {
    const nodeId = source?.request.activeHairNodeId;
    if (!source || !nodeId || !queue.current) return;
    const original = source.request;
    const lastSample = latestHairBrush.current;
    const unsentSample = lastSample && lastSample.seq > lastDispatchedHairSeq.current ? lastSample : null;
    if (unsentSample && !brush.settleOnly) {
      queue.current.enqueueRequired(source.context, {
        ...original, hairBrush: { ...unsentSample, nodeId },
      });
    }
    const finalBrush = brush.settleOnly && unsentSample && !unsentSample.livePhysics
      ? { ...unsentSample, seq: brush.seq }
      : brush;
    const keepPopup = !closingPopup && renderer === "OmniverseRTX" && (nativePopup || hairPopupOpen);
    queue.current.enqueueRequired(
      source.context,
      {
        ...original,
        popupHoverOnly: false,
        popupDrawCurve: undefined,
        nativePopup: keepPopup,
        closeNativePopup: closingPopup && renderer === "OmniverseRTX",
        popupSkipImage: keepPopup,
        hairBrush: { ...finalBrush, nodeId, commitUsd: true },
      },
    );
    hairGroomDirtyRef.current = false;
    setHairBrush(null);
    setInteracting(false);
  }

  function startCacheBrush(brush: NonNullable<typeof cacheBrush>) {
    const source = previousViewportRequest.current;
    const nodeId = source?.request.activeCacheEditNodeId;
    if (!source || !nodeId || !queue.current) return;
    // The first dab must run before a release, even when the view already
    // has a frame in flight and ordinary preview requests are replaceable.
    queue.current.enqueueRequired(source.context, {
      ...source.request,
      interactive: true,
      cacheBrush: {
        ...brush,
        nodeId,
        anatomyGravity: popupStateRef.current.anatomyGravity,
        anatomyIntensity: popupStateRef.current.anatomyIntensity,
        simSubsteps: popupStateRef.current.anatomySimSubsteps,
        simIterations: popupStateRef.current.anatomySimIterations,
        skinTension: popupStateRef.current.anatomySkinTension,
      },
    });
  }

  function commitCacheBrush(
    brush: NonNullable<typeof cacheBrush>,
    source = previousViewportRequest.current,
  ) {
    const nodeId = source?.request.activeCacheEditNodeId || activeCacheEditNodeId;
    if (!source || !nodeId || !queue.current) {
      setCacheBrush(null);
      setInteracting(false);
      return;
    }
    if (brush.strokeId !== undefined) {
      queue.current.updatePending((pending) => {
        const pendingBrush = pending.cacheBrush as typeof cacheBrush;
        return pendingBrush?.strokeId === brush.strokeId ? { ...pending, cacheBrush: undefined } : pending;
      });
    }
    const isLightDotAction = Boolean(
      brush.dotAction &&
      brush.dotAction !== "dragEnd"
    );
    if ((brush.tool === "fat" || brush.tool === "muscle" || brush.tool === "skinStretch") && !brush.undoStroke && !isLightDotAction && !(brush as Record<string, unknown>).anatomyRelax) {
      setAnatomyBusyMsg(
        anatomyInitializedRef.current
          ? "Solving soft-body tissue..."
          : "Building soft-body tissue cage & GPU solver (first time)...",
      );
    }
    const anatomyRelax = Boolean((brush as Record<string, unknown>).anatomyRelax);
    const liveAnatomyTick = anatomyRelax && !brush.commitUsd;
    const reqPayload = {
      ...source.request,
      popupHoverOnly: false,
      anatomyLivePreview: anatomyRelax ? liveAnatomyTick : source.request.anatomyLivePreview,
      ovrtxMode: source.request.ovrtxMode,
      interactive: liveAnatomyTick ? true : source.request.interactive,
      popupSkipImage: popupStateRef.current.clothPopupOpen ? true : source.request.popupSkipImage,
      cacheBrush: {
        ...brush,
        nodeId,
        anatomyGravity: popupStateRef.current.anatomyGravity,
        anatomyIntensity: popupStateRef.current.anatomyIntensity,
        simSubsteps: popupStateRef.current.anatomySimSubsteps,
        simIterations: popupStateRef.current.anatomySimIterations,
        skinTension: popupStateRef.current.anatomySkinTension,
        commitUsd: brush.commitUsd !== undefined ? brush.commitUsd : true,
      },
    };
    if (liveAnatomyTick) {
      // Live AnatomyPhys ticks use the replaceable pending slot so ticks never pile up
      // in the required FIFO queue when toggling AnatomyPhys off.
      queue.current.enqueue(source.context, reqPayload);
    } else {
      if (anatomyRelax && brush.commitUsd) {
        // Drop any stale unstarted live AnatomyPhys tick immediately on stop
        queue.current.updatePending((pending) => {
          const pb = pending.cacheBrush as Record<string, unknown> | undefined;
          return pb?.anatomyRelax && !pb?.commitUsd ? { ...pending, cacheBrush: undefined } : pending;
        });
      }
      queue.current.enqueueRequired(source.context, reqPayload);
    }
    setCacheBrush(null);
    setInteracting(false);
  }

  function finishHairStroke(source = previousViewportRequest.current, closingPopup = false) {
    commitHairBrush({
      nx: 0.5,
      ny: 0.5,
      prevNx: 0.5,
      prevNy: 0.5,
      radius: brushRadius,
      strength: brushStrength,
      tool: brushTool,
      settleOnly: true,
      seq: ++brushSeqRef.current,
    }, source, closingPopup);
  }

  latestContextKeyRef.current = currentContextKey;
  const showBusyStatus =
    busy && !gizmoDragging && !hairBrush && !playing && !simulating && (!frame || presentedContext !== currentContextKey || activeStatus !== null);
  const [busyElapsedSec, setBusyElapsedSec] = useState(0);
  useEffect(() => {
    if (!anatomyLivePhysics || (!clothPopupOpen && !cacheSculptMode)) return;
    const id = window.setInterval(() => {
      if (busyRef.current) return;
      const st = popupStateRef.current;
      commitCacheBrush({
        nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
        radius: st.cacheBrushRadius, strength: st.cacheBrushStrength,
        tool: "fat", anatomyRelax: true, commitUsd: false,
        mirror: st.cacheBrushMirror,
        seq: ++cacheSeqRef.current,
      } as unknown as NonNullable<typeof cacheBrush>);
    }, 33);
    return () => window.clearInterval(id);
  }, [anatomyLivePhysics, clothPopupOpen, cacheSculptMode]);

  useEffect(() => {
    anatomyInitializedRef.current = false;
    setAnatomyLivePhysics(false);
  }, [activeCacheEditNodeId]);
  useEffect(() => {
    if (!busy && anatomyBusyMsg) {
      anatomyInitializedRef.current = true;
      setAnatomyBusyMsg(null);
    }
  }, [busy, anatomyBusyMsg]);
  useEffect(() => {
    if (!showBusyStatus) {
      setBusyElapsedSec(0);
      return;
    }
    const started = Date.now();
    const id = window.setInterval(() => {
      setBusyElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(id);
  }, [showBusyStatus, activeStatus]);
  useEffect(() => {
    if (lastPreviewNode.current !== selectedNodeId) {
      lastPreviewNode.current = selectedNodeId;
      const preview = activePreviewRequest.current;
      if (preview && !preview.cancelled && !preview.rendering && preview.preparationKey !== viewportPreparationKey(request)) {
        preview.cancelled = true;
        queue.current?.clear();
        setActiveStatus(null);
        void invoke("cancel_viewport_request", { requestId: preview.id }).catch(() => {});
      }
    }
    const previous = previousViewportRequest.current;
    const changedHairOwner = previous?.request.activeHairNodeId && (
      previous.request.activeHairNodeId !== request.activeHairNodeId ||
      previous.request.graphKey !== request.graphKey ||
      previous.request.renderer !== request.renderer ||
      previous.request.ovrtxMode !== request.ovrtxMode
    );
    if (changedHairOwner) {
      if (hairGroomDirtyRef.current) finishHairStroke(previous);
      if (brushDragRef.current || cutLineRef.current || lengthenDragRef.current) {
        setInteracting(false);
      }
      brushDragRef.current = null;
      cutLineRef.current = null;
      lengthenDragRef.current = null;
      drawCurveRef.current = null;
      popupDrawCurveRef.current = null;
      setCutLine(null);
      setLengthenDrag(null);
      setDrawCurve(null);
      setBrushingActive(false);
      setHairBrush(null);
    }
    if (!isTauri() || !capabilities?.viewport || !path || !renderer) {
      previousViewportRequest.current = null;
      queue.current?.clear();
      if (!path) setPresentedContext("");
      return;
    }
    if (cancelledContext) {
      if (cancelledContext === currentContextKey) return;
      setCancelledContext(null);
    }
    const next = changedHairOwner ? { ...request, hairBrush: undefined } : request;
    previousViewportRequest.current = { context, request: next };
    queue.current?.enqueue(context, next);
  }, [request, context, currentContextKey, cancelledContext, capabilities, path, renderer, selectedNodeId]);
  useEffect(() => {
    setFrame(null);
  }, [renderer, request.ovrtxMode]);
  useEffect(() => {
    if (!contextMenu) return;
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setContextMenu(null);
    };
    const onWindowPointerDown = (e: globalThis.PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && target.closest(".scene-context-menu")) return;
      setContextMenu(null);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointerdown", onWindowPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointerdown", onWindowPointerDown);
    };
  }, [contextMenu]);
  useEffect(()=>{
    if (!path || presentedContext !== currentContextKey || renderer !== "OmniverseRTX" ||
        interacting || busy || error || cancelledContext === currentContextKey ||
        !frame || frame.renderer !== renderer || frame.converged) return;
    const timer=setTimeout(()=>queue.current?.enqueue(context,request),40);
    return ()=>clearTimeout(timer);
  },[path,presentedContext,renderer,interacting,busy,error,cancelledContext,currentContextKey,frame,context,request]);

  const cancelCompilation = useCallback(async () => {
    setCancelledContext(currentContextKey);
    queue.current?.abortAll();
    setActiveStatus(null);
    setError("");
    if (isTauri()) {
      try {
        await invoke("cancel_usd_operation");
      } catch {
        // Ignore IPC termination error
      }
    }
  }, [currentContextKey]);

  const clickStart = useRef<{ x: number; y: number; ctrl: boolean; button: number; dolly?: boolean } | null>(null);
  const pickPrimAtClientPoint = useCallback(
    async (
      clientX: number,
      clientY: number,
      select = true,
      pickCamera?: ViewportCamera,
      options?: { meshOnly?: boolean; targetPrim?: string; surface?: boolean; orbit?: boolean; skipVolumes?: boolean },
    ): Promise<PickResult | null> => {
      if (!host.current || !queue.current || !capabilities?.viewport || !path || !renderer) return null;
      const rect = host.current.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const u = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const v = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
      const scheduler = queue.current;
      const picked = await new Promise<PickResult | null>((resolve) => {
        pendingPick.current?.resolve(null);
        pendingPick.current = {
          id: ++nextPickId.current,
          context: currentContextKey,
          coords: [u, v],
          meshOnly: options?.meshOnly,
          surface: options?.surface,
          orbit: options?.orbit,
          skipVolumes: options?.skipVolumes,
          targetPrim: options?.targetPrim,
          path,
          renderer,
          resolve,
        };
        scheduler.enqueue(context, { ...request, ...pickCamera, interactive: false });
      });
      if (picked && select) onSelectPrim?.(picked.prim);
      return picked;
    },
    [request, onSelectPrim, context, currentContextKey, capabilities, path, renderer],
  );
  const switchToGraphMode = useCallback(() => {
    setSceneMode(false);
    setContextMenu(null);
    drag.current = null;
    if (hairGroomDirtyRef.current) finishHairStroke();
    setInteracting(false);
    if (wheelEnd.current !== null) clearTimeout(wheelEnd.current);
  }, []);
  const switchToSceneMode = useCallback(() => {
    setSceneMode(true);
  }, []);
  useEffect(() => {
    if (!dofPickActive) return;
    if (!baseSceneMode) switchToSceneMode();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancelDofPick?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dofPickActive, baseSceneMode, switchToSceneMode, onCancelDofPick]);
  const graphPickRef = useRef({ sceneMode, canvasModeHeld, pickPrimAtClientPoint, onCanvasReferencePick, onSurfacePick });
  graphPickRef.current = { sceneMode, canvasModeHeld, pickPrimAtClientPoint, onCanvasReferencePick, onSurfacePick };
  const [hoveredPick, setHoveredPick] = useState<{
    path: string; x: number; y: number; alignRight: boolean; above: boolean;
  } | null>(null);
  useEffect(() => {
    setHoveredPick(null);
    if (!referencePickId) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let generation = 0;
    const invalidate = () => {
      clearTimeout(timer);
      generation++;
      setHoveredPick(null);
    };
    const onMove = (event: globalThis.PointerEvent) => {
      invalidate();
      if (event.buttons || event.pointerType === "touch" || !host.current ||
        !(event.target instanceof Element) ||
        !event.target.closest(".scene-input, .react-flow__pane") ||
        event.target.closest(".react-flow__node, .react-flow__edge, .react-flow__controls, .react-flow__minimap")) return;
      const rect = host.current.getBoundingClientRect();
      const { clientX, clientY } = event;
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      if (x < 0 || x > rect.width || y < 0 || y > rect.height) return;
      const requestGeneration = generation;
      // Picking uses the render queue. Wait for the pointer to settle and
      // give any click already in flight priority over this preview.
      timer = setTimeout(async () => {
        if (pendingPick.current) return;
        const hit = await graphPickRef.current.pickPrimAtClientPoint(clientX, clientY, false, undefined, { skipVolumes: true });
        if (hit && requestGeneration === generation) {
          setHoveredPick({ path: hit.prim, x, y, alignRight: x > rect.width / 2, above: y > rect.height - 44 });
        }
      }, 180);
    };
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerdown", invalidate, true);
    window.addEventListener("pointerout", invalidate);
    window.addEventListener("wheel", invalidate, true);
    window.addEventListener("blur", invalidate);
    return () => {
      clearTimeout(timer);
      generation++;
      window.removeEventListener("pointermove", onMove, true);
      window.removeEventListener("pointerdown", invalidate, true);
      window.removeEventListener("pointerout", invalidate);
      window.removeEventListener("wheel", invalidate, true);
      window.removeEventListener("blur", invalidate);
    };
  }, [referencePickId, currentContextKey, sceneMode]);
  useEffect(() => {
    let pending: { x: number; y: number; pointerId: number; complete?: (hit: PickResult) => void; surface?: typeof onSurfacePick } | null = null;
    const onDown = (event: globalThis.PointerEvent) => {
      const { onCanvasReferencePick: complete, onSurfacePick: surface } = graphPickRef.current;
      const picking = Boolean(complete || surface);
      if (!picking && (graphPickRef.current.sceneMode || graphPickRef.current.canvasModeHeld)) return;
      if (event.button !== 0 || (!picking && !(event.ctrlKey || event.metaKey))) return;
      if (picking && event.target instanceof Element && event.target.closest(".react-flow__node, .react-flow__edge, .react-flow__controls, .react-flow__minimap, .viewport-controls, aside")) return;
      if (!host.current) return;
      if (
        event.target instanceof Element &&
        event.target.closest(".viewport-bar, .viewport-caption, .override-backdrop, button, input, select, textarea, a")
      ) {
        return;
      }
      const rect = host.current.getBoundingClientRect();
      if (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      ) {
        return;
      }
      pending = { x: event.clientX, y: event.clientY, pointerId: event.pointerId, complete, surface };
      if (picking) {
        event.preventDefault();
        event.stopPropagation();
      }
    };
    const onUp = (event: globalThis.PointerEvent) => {
      const start = pending;
      if (!start || start.pointerId !== event.pointerId) return;
      pending = null;
      if (start.complete || start.surface) {
        event.preventDefault();
        event.stopPropagation();
        if (Math.hypot(event.clientX - start.x, event.clientY - start.y) < 6) {
          if (start.surface && !graphPickRef.current.onSurfacePick) return;
          void graphPickRef.current.pickPrimAtClientPoint(event.clientX, event.clientY, false, undefined,
            { surface: Boolean(start.surface), skipVolumes: true }).then(hit => {
            if (start.surface) start.surface(hit?.point ?? null);
            else if (hit) start.complete?.(hit);
          });
        }
        return;
      }
      if (graphPickRef.current.sceneMode || graphPickRef.current.canvasModeHeld || !(event.ctrlKey || event.metaKey)) return;
      if (Math.hypot(event.clientX - start.x, event.clientY - start.y) < 6) {
        void graphPickRef.current.pickPrimAtClientPoint(event.clientX, event.clientY);
      }
    };
    const onCancel = () => {
      pending = null;
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onCancel, true);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("pointerup", onUp, true);
      window.removeEventListener("pointercancel", onCancel, true);
    };
  }, []);

  function getCacheBrushPxRad(viewWidth: number, viewHeight: number, viewCamera = camera, radius = cacheBrushRadius): number {
    const anchorRadius = Math.max(0.05, cameraAnchor.current?.radius ?? 0.5);
    const aspectMin = Math.min(viewWidth / Math.max(1, viewHeight), 1);
    const fitTan = Math.tan((22.5 * Math.PI) / 180);
    const baseFovRad = Math.atan(fitTan * aspectMin);
    const camDist = (anchorRadius / Math.sin(baseFovRad)) * 1.15 * Math.max(0.002, viewCamera.zoom);
    const tanHalfFov =
      viewCamera.projection === "orthographic"
        ? fitTan
        : Math.tan((((viewCamera.fov ?? 45) * 0.5) * Math.PI) / 180);
    // Scale brush radius relative to scene anchor so cursor is always intuitive regardless of asset units
    const worldRad = radius * Math.max(0.1, anchorRadius);
    return Math.max(
      8,
      Math.min(viewHeight * 0.45, (worldRad / Math.max(1e-4, camDist * tanHalfFov)) * (viewHeight * 0.5)),
    );
  }

  function pointerDown(event: PointerEvent<HTMLDivElement>) {
    if (!sceneMode) return;
    if (contextMenu) setContextMenu(null);
    if (wheelEnd.current !== null) clearTimeout(wheelEnd.current);
    const isCtrl = !canvasModeHeld && (event.ctrlKey || event.metaKey);
    const isDolly = isCtrl && event.button === 2;
    clickStart.current = {
      x: event.clientX,
      y: event.clientY,
      ctrl: isCtrl && event.button === 0,
      button: event.button,
      dolly: isDolly,
    };
    if (dofPickActive && event.button === 0 && !isDolly) {
      // Don't start orbit/pan drag when picking DoF focus distance
      return;
    }
    if (isCtrl && !isDolly) {
      // Don't start orbit/pan drag when Ctrl-clicking for selection or Ctrl-dragging gizmo alignment
      if (event.button === 0 && transformGizmo && gizmoNodeId && !onSurfacePick && !dofPickActive) {
        try {
          event.currentTarget.setPointerCapture(event.pointerId);
        } catch {
          // ignore if capture is unavailable
        }
      }
      return;
    }
    if (furPaint && event.button === 0 && !event.altKey && !isDolly) {
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0) {
        const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
        furDragRef.current = true;
        furPaintInFlightRef.current = true;
        lastFurPaintMsRef.current = performance.now();
        setInteracting(true);
        void invoke<{ previewDataUrl?: string }>("usd_request", {
          request: {
            operation: "fur_mask_action",
            nodeId: furPaint.nodeId,
            assignmentId: furPaint.assignmentId,
            action: furPaint.tool,
            nx,
            ny,
            radius: furPaint.radius,
            strength: furPaint.strength,
            falloff: furPaint.falloff,
            value: furPaint.value,
            mirrorX: Boolean(furPaint.mirrorX),
            showMaskOnMesh: Boolean(furPaint.showMaskOnMesh),
            skipOverlay: true,
            newStroke: true,
            frame: time,
          },
        })
          .then((res) => {
            if (res?.previewDataUrl) {
              window.dispatchEvent(
                new CustomEvent("sublayer:fur-mask-preview", {
                  detail: { nodeId: furPaint.nodeId, assignmentId: furPaint.assignmentId, url: res.previewDataUrl },
                }),
              );
            }
          })
          .catch(() => {})
          .finally(() => {
            furPaintInFlightRef.current = false;
          });
        event.currentTarget.setPointerCapture(event.pointerId);
        return;
      }
    }
    if (cacheSculptMode && hasCacheEdit && event.button === 0 && !event.altKey && !isDolly) {
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0) {
        const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
        if (isAnatomyDotTool(cacheBrushTool)) {
          // Clicking on the mesh surface places a new surface dot (and mirror partner if Mirror is ON)
          commitCacheBrush({
            nx,
            ny,
            prevNx: nx,
            prevNy: ny,
            radius: cacheBrushRadius,
            strength: cacheBrushStrength,
            tool: cacheBrushTool,
            dotAction: "add",
            dotMode: dotEditMode,
            mirror: cacheBrushMirror,
            anatomyConstrain: dotAnatomyConstrain,
            commitUsd: false,
            seq: ++cacheSeqRef.current,
          });
          return;
        }
        const strokeId = ++cacheStrokeIdRef.current;
        cacheDragRef.current = { nx, ny, strokeId, moved: false };
        lastCacheCursor.current = { strokeId, nx, ny };
        const pxRad = getCacheBrushPxRad(rect.width, rect.height);
        const screenRadiusFrac = pxRad / Math.max(1, rect.height * 0.5);
        setInteracting(true);
        startCacheBrush({
          nx,
          ny,
          prevNx: nx,
          prevNy: ny,
          radius: cacheBrushRadius,
          screenRadiusFrac,
          strength: cacheBrushStrength,
          tool: cacheBrushTool,
          mirror: cacheBrushMirror,
          invert: cacheBrushInvert || (!canvasModeHeld && event.shiftKey),
          newStroke: true,
          strokeId,
          seq: ++cacheSeqRef.current,
        });
        event.currentTarget.setPointerCapture(event.pointerId);
        return;
      }
    }
    if (combMode && hasSimulatedHair && event.button === 0 && (canvasModeHeld || !event.shiftKey) && !isDolly) {
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0) {
        const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
        if (brushTool === "drawLock") {
          const x = event.clientX - rect.left;
          const y = event.clientY - rect.top;
          const nextCurve = [{ x, y, nx, ny }];
          drawCurveRef.current = nextCurve;
          setDrawCurve(nextCurve);
          setInteracting(true);
          event.currentTarget.setPointerCapture(event.pointerId);
          return;
        }
        if (brushTool === "cut") {
          const x = event.clientX - rect.left;
          const y = event.clientY - rect.top;
          const nextLine = { x1: x, y1: y, x2: x, y2: y, nx1: nx, ny1: ny, nx2: nx, ny2: ny };
          cutLineRef.current = nextLine;
          setCutLine(nextLine);
          setInteracting(true);
          event.currentTarget.setPointerCapture(event.pointerId);
          return;
        }
        if (brushTool === "lengthen") {
          const x = event.clientX - rect.left;
          const y = event.clientY - rect.top;
          const nextLine = { x1: x, y1: y, x2: x, y2: y, nx1: nx, ny1: ny, nx2: nx, ny2: ny };
          lengthenDragRef.current = nextLine;
          setLengthenDrag(nextLine);
          setInteracting(true);
          event.currentTarget.setPointerCapture(event.pointerId);
          return;
        }
        brushDragRef.current = { nx, ny };
        brushNewStrokeRef.current = false;
        const nextStrokeId = ++brushStrokeIdRef.current;
        lastCombCursor.current = { strokeId: nextStrokeId, nx, ny };
        if (brushTool !== "pin" && brushTool !== "unpin") {
          hairGroomDirtyRef.current = true;
        }
        setBrushingActive(true);
        setInteracting(true);
        setHairBrush({
          nx,
          ny,
          prevNx: nx,
          prevNy: ny,
          radius: brushRadius,
          strength: brushStrength,
          tool: brushTool,
          newStroke: true,
          strokeId: nextStrokeId,
          seq: ++brushSeqRef.current,
        });
        event.currentTarget.setPointerCapture(event.pointerId);
        return;
      }
    }
    setInteracting(true);
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      x: event.clientX,
      y: event.clientY,
      pan: !isDolly && (lockOrbit || (!canvasModeHeld && event.shiftKey) || event.button === 2),
      dolly: isDolly,
      camera,
    };
  }
  function endInteraction() {
    drag.current = null;
    brushDragRef.current = null;
    cutLineRef.current = null;
    setCutLine(null);
    lengthenDragRef.current = null;
    setLengthenDrag(null);
    drawCurveRef.current = null;
    setDrawCurve(null);
    popupDrawCurveRef.current = null;
    setBrushingActive(false);
    if (hairGroomDirtyRef.current) finishHairStroke();
    setHairBrush(null);
    setInteracting(false);
  }
  async function handlePointerUp(event: PointerEvent<HTMLDivElement>) {
    const cs = clickStart.current;
    clickStart.current = null;
    const dist = cs ? Math.hypot(event.clientX - cs.x, event.clientY - cs.y) : Infinity;
    if (furDragRef.current) {
      furDragRef.current = false;
      setInteracting(false);
      if (furPaint) {
        void invoke<{ previewDataUrl?: string; inlineMaskPng?: string }>("usd_request", {
          request: {
            operation: "fur_mask_action",
            nodeId: furPaint.nodeId,
            assignmentId: furPaint.assignmentId,
            action: "preview",
            showMaskOnMesh: Boolean(furPaint.showMaskOnMesh),
            forceOverlay: true,
            frame: time,
          },
        })
          .then((res) => {
            if (res?.previewDataUrl || res?.inlineMaskPng) {
              window.dispatchEvent(
                new CustomEvent("sublayer:fur-mask-preview", {
                  detail: {
                    nodeId: furPaint.nodeId,
                    assignmentId: furPaint.assignmentId,
                    url: res.previewDataUrl || "",
                    inlineMaskPng: res.inlineMaskPng,
                  },
                }),
              );
            }
            setRevision((r) => r + 1);
          })
          .catch(() => {
            setRevision((r) => r + 1);
          });
      } else {
        setRevision((r) => r + 1);
      }
      return;
    }
    if (drawCurveRef.current) {
      const pts = drawCurveRef.current;
      drawCurveRef.current = null;
      setDrawCurve(null);
      setInteracting(false);
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0 && pts.length > 0) {
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        const nx = Math.max(0, Math.min(1, x / rect.width));
        const ny = Math.max(0, Math.min(1, y / rect.height));
        const last = pts[pts.length - 1];
        if (Math.hypot(x - last.x, y - last.y) > 2) {
          pts.push({ x, y, nx, ny });
        }
      }
      if (pts.length >= 2) {
        const first = pts[0];
        const last = pts[pts.length - 1];
        commitHairBrush({
          nx: last.nx,
          ny: last.ny,
          prevNx: first.nx,
          prevNy: first.ny,
          radius: brushRadius,
          strength: brushStrength,
          tool: "drawLock",
          drawCurve: pts.map((p) => [p.nx, p.ny]),
          drawTipPct,
          drawDensity,
          newStroke: true,
          seq: ++brushSeqRef.current,
        });
      }
      return;
    }
    if (cutLineRef.current) {
      const line = cutLineRef.current;
      cutLineRef.current = null;
      setCutLine(null);
      setInteracting(false);
      if (Math.hypot(line.x2 - line.x1, line.y2 - line.y1) > 4) {
        commitHairBrush({
          nx: line.nx2,
          ny: line.ny2,
          prevNx: line.nx1,
          prevNy: line.ny1,
          radius: brushRadius,
          strength: brushStrength,
          tool: "cut",
          cutLine: [line.nx1, line.ny1, line.nx2, line.ny2],
          newStroke: true,
          seq: ++brushSeqRef.current,
        });
      }
      return;
    }
    if (lengthenDragRef.current) {
      const line = lengthenDragRef.current;
      lengthenDragRef.current = null;
      setLengthenDrag(null);
      setInteracting(false);
      if (Math.hypot(line.x2 - line.x1, line.y2 - line.y1) > 4) {
        commitHairBrush({
          nx: line.nx2,
          ny: line.ny2,
          prevNx: line.nx1,
          prevNy: line.ny1,
          radius: brushRadius,
          strength: brushStrength,
          tool: "lengthen",
          lengthenDrag: [line.nx1, line.ny1, line.nx2, line.ny2],
          newStroke: true,
          seq: ++brushSeqRef.current,
        });
      }
      return;
    }
    if (cacheDragRef.current) {
      const prev = cacheDragRef.current;
      cacheDragRef.current = null;
      const rect = host.current?.getBoundingClientRect();
      const nx = rect && rect.width > 0 ? Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) : prev.nx;
      const ny = rect && rect.height > 0 ? Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)) : prev.ny;
      commitCacheBrush({
        nx,
        ny,
        prevNx: prev.nx,
        prevNy: prev.ny,
        radius: cacheBrushRadius,
        screenRadiusFrac: rect && rect.height > 0
          ? getCacheBrushPxRad(rect.width, rect.height) / (rect.height * .5)
          : undefined,
        strength: cacheBrushStrength,
        tool: cacheBrushTool,
        mirror: cacheBrushMirror,
          invert: cacheBrushInvert || (!canvasModeHeld && event.shiftKey),
        commitUsd: true,
        commitOnly: !prev.moved && Math.hypot(nx - prev.nx, ny - prev.ny) < 1e-4,
        strokeId: prev.strokeId,
        seq: ++cacheSeqRef.current,
      });
      return;
    }
    if (brushDragRef.current) {
      brushDragRef.current = null;
      setBrushingActive(false);
      if (livePhysics || combMode) {
        hairGroomDirtyRef.current = true;
        setHairBrush(null);
        setInteracting(false);
      } else {
        finishHairStroke();
      }
      return;
    }
    if (drag.current) {
      const preClickCamera = drag.current.camera;
      if (dist >= 6) {
        pointerMove(event);
      } else {
        // Restore pre-jitter camera if it was a right-click rather than a drag
        setCamera(drag.current.camera);
      }
      endInteraction();
      if (cs && cs.button === 2 && !cs.dolly && dist < 6) {
        const rect = host.current?.getBoundingClientRect();
        const x = rect ? Math.min(Math.max(8, event.clientX - rect.left), Math.max(8, rect.width - 196)) : event.clientX;
        const y = rect ? Math.min(Math.max(8, event.clientY - rect.top), Math.max(8, rect.height - 330)) : event.clientY;
        const menu = { x, y, prim: null, material: null, orbit: null, picking: true };
        setContextMenu(menu);
        const picked = await pickPrimAtClientPoint(event.clientX, event.clientY, false, preClickCamera, { orbit: true });
        setContextMenu((cur) => cur === menu ? { ...cur, prim: picked?.prim ?? null, material: picked?.material ?? null, orbit: picked?.orbit, picking: false } : cur);
      } else if (cs?.button === 0 && dist < 6 && transformGizmo?.scope && gizmoNodeId) {
        const hit = await pickPrimAtClientPoint(event.clientX, event.clientY, false, preClickCamera, { skipVolumes: true });
        if (latestContextKeyRef.current === currentContextKey) onSelectPrim?.(hit?.prim ?? "");
      }
      return;
    }
    endInteraction();
    if (dofPickActive && cs && cs.button === 0 && !cs.dolly) {
      if (dist < 6) {
        const picked = await pickPrimAtClientPoint(event.clientX, event.clientY, false, undefined, { skipVolumes: true });
        const d = picked?.distance;
        onPickFocusDistance?.(typeof d === "number" && Number.isFinite(d) && d > 0 ? d : null);
      }
      return;
    }
    setGizmoStrokeLine(null);
    if (cs && cs.ctrl) {
      if (dist < 6) {
        if (transformGizmo?.scope && gizmoNodeId) {
          const hit = await pickPrimAtClientPoint(event.clientX, event.clientY, false, undefined, { skipVolumes: true });
          if (latestContextKeyRef.current === currentContextKey) onSelectPrim?.(hit?.prim ?? "");
        } else await pickPrimAtClientPoint(event.clientX, event.clientY);
      } else if (
        transformGizmo &&
        gizmoNodeId &&
        !onSurfacePick &&
        !dofPickActive &&
        host.current &&
        queue.current &&
        capabilities?.viewport &&
        path &&
        renderer
      ) {
        const rect = host.current.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const u0 = Math.max(0, Math.min(1, (cs.x - rect.left) / rect.width));
          const v0 = Math.max(0, Math.min(1, (cs.y - rect.top) / rect.height));
          const u1 = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
          const v1 = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
          const scheduler = queue.current;
          const res = await new Promise<GizmoStrokeResult | null>((resolve) => {
            pendingGizmoStroke.current?.resolve(null);
            pendingGizmoStroke.current = {
              id: ++nextGizmoStrokeId.current,
              coords: [u0, v0, u1, v1],
              resolve,
            };
            scheduler.enqueue(context, { ...request, interactive: false });
          });
          const anchor = frame?.cameraAnchor ?? cameraAnchor.current;
          if (res && anchor?.center && (!transformGizmo.scope || scopedGizmo?.pivot)) {
            const aligned = alignTransformToWorldPose(
              transformGizmo.transform,
              res.center,
              res.basis,
              anchor.center,
              scopedGizmo?.translation ?? anchor.translation,
              scopedOffset ?? anchor.gizmoOffset ?? undefined,
              (transformGizmo.scope ? scopedGizmo?.parentBasis : anchor.gizmoParentBasis) ?? undefined,
            );
            if (aligned) {
              transformGizmo.onChange(aligned, frame?.transformEdit?.paths);
              transformGizmo.onCommit?.();
            }
          }
        }
      }
    }
  }
  function pointerMove(event: PointerEvent<HTMLDivElement>) {
    if (clickStart.current?.ctrl && transformGizmo && gizmoNodeId && !onSurfacePick && !dofPickActive) {
      const cs = clickStart.current;
      const dist = Math.hypot(event.clientX - cs.x, event.clientY - cs.y);
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0 && dist >= 6) {
        setGizmoStrokeLine({
          x0: cs.x - rect.left,
          y0: cs.y - rect.top,
          x1: event.clientX - rect.left,
          y1: event.clientY - rect.top,
        });
      }
      return;
    }
    if ((combMode && hasSimulatedHair) || (cacheSculptMode && hasCacheEdit) || Boolean(furPaint)) {
      const rect = host.current?.getBoundingClientRect();
      if (rect && rect.width > 0 && rect.height > 0) {
        setBrushCursor({ x: event.clientX - rect.left, y: event.clientY - rect.top });
      }
    }
    if (furDragRef.current && furPaint) {
      if (furPaintInFlightRef.current) return;
      const now = performance.now();
      if (now - lastFurPaintMsRef.current < 40) return;
      lastFurPaintMsRef.current = now;
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      furPaintInFlightRef.current = true;
      void invoke<{ previewDataUrl?: string }>("usd_request", {
        request: {
          operation: "fur_mask_action",
          nodeId: furPaint.nodeId,
          assignmentId: furPaint.assignmentId,
          action: furPaint.tool,
          nx,
          ny,
          radius: furPaint.radius,
          strength: furPaint.strength,
          falloff: furPaint.falloff,
          value: furPaint.value,
          mirrorX: Boolean(furPaint.mirrorX),
          showMaskOnMesh: Boolean(furPaint.showMaskOnMesh),
          skipOverlay: true,
          newStroke: false,
          frame: time,
        },
      })
        .then((res) => {
          if (res?.previewDataUrl) {
            window.dispatchEvent(
              new CustomEvent("sublayer:fur-mask-preview", {
                detail: { nodeId: furPaint.nodeId, assignmentId: furPaint.assignmentId, url: res.previewDataUrl },
              }),
            );
          }
        })
        .catch(() => {})
        .finally(() => {
          furPaintInFlightRef.current = false;
        });
      return;
    }
    if (cacheDragRef.current) {
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      const prev = cacheDragRef.current;
      cacheDragRef.current = {
        nx, ny, strokeId: prev.strokeId, moved: prev.moved || nx !== prev.nx || ny !== prev.ny,
      };
      const pxRad = getCacheBrushPxRad(rect.width, rect.height);
      const screenRadiusFrac = pxRad / Math.max(1, rect.height * 0.5);
      setCacheBrush({
        nx,
        ny,
        prevNx: prev.nx,
        prevNy: prev.ny,
        radius: cacheBrushRadius,
        screenRadiusFrac,
        strength: cacheBrushStrength,
        tool: cacheBrushTool,
        mirror: cacheBrushMirror,
          invert: cacheBrushInvert || (!canvasModeHeld && event.shiftKey),
        strokeId: prev.strokeId,
        seq: ++cacheSeqRef.current,
      });
      return;
    }
    if (drawCurveRef.current) {
      const curPts = drawCurveRef.current;
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const nx = Math.max(0, Math.min(1, x / rect.width));
      const ny = Math.max(0, Math.min(1, y / rect.height));
      const last = curPts[curPts.length - 1];
      if (curPts.length < 256 && Math.hypot(x - last.x, y - last.y) >= 3) {
        const nextPts = [...curPts, { x, y, nx, ny }];
        drawCurveRef.current = nextPts;
        setDrawCurve(nextPts);
      }
      return;
    }
    if (cutLineRef.current) {
      const curLine = cutLineRef.current;
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      const nextLine = {
        ...curLine,
        x2: event.clientX - rect.left,
        y2: event.clientY - rect.top,
        nx2: nx,
        ny2: ny,
      };
      cutLineRef.current = nextLine;
      setCutLine(nextLine);
      return;
    }
    if (lengthenDragRef.current) {
      const curLine = lengthenDragRef.current;
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      const nextLine = {
        ...curLine,
        x2: event.clientX - rect.left,
        y2: event.clientY - rect.top,
        nx2: nx,
        ny2: ny,
      };
      lengthenDragRef.current = nextLine;
      setLengthenDrag(nextLine);
      return;
    }
    if (brushDragRef.current) {
      const rect = host.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return;
      const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
      const prev = brushDragRef.current;
      brushDragRef.current = { nx, ny };
      if (brushTool === "add" || brushTool === "delete") {
        const now = performance.now();
        if (now - lastTopoBrushMsRef.current < 60) return;
        lastTopoBrushMsRef.current = now;
      }
      const isNewStroke = brushNewStrokeRef.current;
      brushNewStrokeRef.current = false;
      if (brushTool !== "pin" && brushTool !== "unpin") {
        hairGroomDirtyRef.current = true;
      }
      setHairBrush({
        nx,
        ny,
        prevNx: prev.nx,
        prevNy: prev.ny,
        radius: brushRadius,
        strength: brushStrength,
        tool: brushTool,
        newStroke: isNewStroke,
        strokeId: brushStrokeIdRef.current,
        seq: ++brushSeqRef.current,
      });
      return;
    }
    const start = drag.current;
    if (!start) return;
    const dx = event.clientX - start.x,
      dy = event.clientY - start.y;
    setCamera(
      start.dolly
        ? {
            ...start.camera,
            zoom: Math.max(
              0.002,
              Math.min(100, start.camera.zoom * Math.exp((dy - dx) * 0.005)),
            ),
          }
        : start.pan
          ? {
              ...start.camera,
              panX: start.camera.panX - (dx / 250) * start.camera.zoom,
              panY: start.camera.panY + (dy / 250) * start.camera.zoom,
            }
          : {
              ...start.camera,
              yaw: start.camera.yaw - dx * 0.4,
              pitch: Math.max(-90, Math.min(90, start.camera.pitch + dy * 0.4)),
            },
    );
  }
  return (
    <>
      <div ref={host} className="native-viewport">
        <canvas
          ref={rgbaCanvasRef}
          className="hydra-frame"
          style={{ display: frame ? "block" : "none", objectFit: "contain" }}
        />
        {hybrid.enabled && (
          <canvas
            ref={hybridOverlayCanvasRef}
            className="hydra-frame"
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "contain",
              pointerEvents: "none",
              zIndex: 0,
              display:
                !interacting && !hybridBusy && hybridCapturedCamKey === currentHybridCamKey
                  ? "block"
                  : "none",
            }}
          />
        )}
        {hybrid.enabled && (
          <HybridDotOverlay
            dots={hybridDots}
            showDots={hybrid.showDots}
            addDotMode={sceneMode && hybrid.addDotMode}
            interactive={sceneMode}
            viewProjection={frame?.viewProjection}
            onAddDot={(u, v, clientX, clientY) => {
              const id = `dot-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
              const defaultWeights =
                hybridDots.length === 0
                  ? { beauty: 1, clay: 0, wireframe: 0 }
                  : hybridDots.length === 1
                    ? { beauty: 0, clay: 1, wireframe: 0 }
                    : { beauty: 0, clay: 0.25, wireframe: 0.75 };
              setHybridDots((prev) => [
                ...prev,
                { id, worldPos: null, screenPos: [u, v], weights: defaultWeights },
              ]);
              setHybrid((h) => ({ ...h, addDotMode: false }));
              void pickPrimAtClientPoint(clientX, clientY, false, undefined, { surface: true }).then((hit) => {
                if (hit?.point && hit.point.length === 3) {
                  const pt: [number, number, number] = [hit.point[0], hit.point[1], hit.point[2]];
                  const proj = projectWorldToScreen(pt, frame?.viewProjection);
                  if (proj && Math.hypot(proj[0] - u, proj[1] - v) < 0.2) {
                    setHybridDots((prev) =>
                      prev.map((d) => (d.id === id ? { ...d, worldPos: pt } : d)),
                    );
                  }
                }
              });
            }}
            onMoveDot={(id, u, v, snapClient) => {
              setHybridDots((prev) =>
                prev.map((d) => (d.id === id ? { ...d, worldPos: null, screenPos: [u, v] } : d)),
              );
              if (snapClient) {
                void pickPrimAtClientPoint(snapClient.x, snapClient.y, false, undefined, { surface: true }).then((hit) => {
                  if (hit?.point && hit.point.length === 3) {
                    const pt: [number, number, number] = [hit.point[0], hit.point[1], hit.point[2]];
                    const proj = projectWorldToScreen(pt, frame?.viewProjection);
                    if (proj && Math.hypot(proj[0] - u, proj[1] - v) < 0.2) {
                      setHybridDots((prev) =>
                        prev.map((d) => (d.id === id ? { ...d, worldPos: pt } : d)),
                      );
                    }
                  }
                });
              }
            }}
            onUpdateWeights={(id, weights) => {
              setHybridDots((prev) => prev.map((d) => (d.id === id ? { ...d, weights } : d)));
            }}
            onDeleteDot={(id) => {
              setHybridDots((prev) => prev.filter((d) => d.id !== id));
            }}
          />
        )}
        {sceneMode && hybrid.enabled && (
          <div
            style={{
              position: "absolute",
              left: 12,
              bottom: 48,
              zIndex: 28,
              background: "rgba(10, 15, 18, 0.9)",
              border: "1px solid rgba(148, 163, 184, 0.3)",
              borderRadius: 8,
              padding: "8px 10px",
              display: "flex",
              flexDirection: "column",
              gap: 6,
              fontSize: 11,
              color: "#e2e8f0",
              minWidth: 235,
              backdropFilter: "blur(6px)",
            }}
            onPointerDown={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <strong style={{ fontSize: 11 }}>
                Hybrid ({renderer === "OmniverseRTX" ? "RTX Clay" : "Storm Clay"} + Wire)
                {hybridRefineSpp ? ` · ${hybridRefineSpp}/512` : ""}
              </strong>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  type="button"
                  className={!hybridBusy && hybridCapturedCamKey !== currentHybridCamKey ? "chosen" : ""}
                  disabled={hybridBusy}
                  onClick={() => void captureHybridPasses()}
                  title="Capture Beauty, Clay, and Wireframe passes for the current camera"
                >
                  {hybridBusy ? "Capturing..." : "Capture"}
                </button>
                <button
                  type="button"
                  className={hybrid.playing ? "chosen" : ""}
                  onClick={() => setHybrid((h) => ({ ...h, playing: !h.playing }))}
                >
                  {hybrid.playing ? "Stop" : "Sweep"}
                </button>
              </div>
            </div>
            {hybridError && (
              <div style={{ color: "#f87171", fontSize: 10, maxWidth: 230, wordBreak: "break-word" }}>
                {hybridError}
              </div>
            )}
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
              <button
                type="button"
                className={hybrid.addDotMode ? "chosen" : ""}
                onClick={() => setHybrid((h) => ({ ...h, addDotMode: !h.addDotMode, showDots: true }))}
                title="Click on a surface to attach a 3-way blend dot (Right-Click a dot to edit its Shaded/Clay/Wireframe balance)"
              >
                {hybrid.addDotMode ? "Click Surface..." : "+ Dot"}
              </button>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <input
                  type="checkbox"
                  checked={hybrid.showDots}
                  onChange={(e) => setHybrid((h) => ({ ...h, showDots: e.target.checked }))}
                />
                <span>Dots ({hybridDots.length})</span>
              </label>
              {hybridDots.length > 0 && (
                <button
                  type="button"
                  onClick={() => setHybridDots([])}
                  title="Remove all surface dots and return to linear wipe"
                >
                  Clear
                </button>
              )}
            </div>
            {hybridDots.length === 0 && (
              <>
                <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span>Wipe {Math.round(hybrid.wipePos * 100)}%</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.005}
                    value={hybrid.wipePos}
                    onChange={(e) => setHybrid((h) => ({ ...h, playing: false, wipePos: Number(e.target.value) }))}
                  />
                </label>
                <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span>Angle {Math.round(hybrid.wipeAngle)}°</span>
                  <input
                    type="range"
                    min={0}
                    max={360}
                    step={1}
                    value={hybrid.wipeAngle}
                    onChange={(e) => setHybrid((h) => ({ ...h, wipeAngle: Number(e.target.value) }))}
                  />
                </label>
              </>
            )}
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span>Blend {Math.round(hybrid.feather * 100)}%</span>
              <input
                type="range"
                min={0}
                max={0.4}
                step={0.01}
                value={hybrid.feather}
                onChange={(e) => setHybrid((h) => ({ ...h, feather: Number(e.target.value) }))}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span>Wire {Math.round(hybrid.wireframeOpacity * 100)}%</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={hybrid.wireframeOpacity}
                onChange={(e) => setHybrid((h) => ({ ...h, wireframeOpacity: Number(e.target.value) }))}
              />
            </label>
            {hybridError && (
              <div style={{ color: "#f87171", fontSize: 10, maxWidth: 230, wordBreak: "break-word" }}>
                {hybridError}
              </div>
            )}
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
              {hybridDots.length === 0 ? (
                <select
                  aria-label="Wireframe placement"
                  value={hybrid.wireframePlacement}
                  onChange={(e) =>
                    setHybrid((h) => ({ ...h, wireframePlacement: e.target.value as HybridWireframePlacement }))
                  }
                  style={{ width: "100%" }}
                >
                  <option value="all">Wire: Everywhere</option>
                  <option value="clay">Wire: Clay Side</option>
                  <option value="transition">Wire: Blend Band</option>
                </select>
              ) : (
                <span style={{ opacity: 0.7 }}>Right-click dot to blend</span>
              )}
            </div>
            <label
              style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}
              title="Distance fade for distant wireframe lines (in multiples of camera-to-subject distance; drag right for Off)"
            >
              <span>
                Wire Fade {hybrid.wireframeFadeEnd >= 5.95 ? "Off" : `${hybrid.wireframeFadeEnd.toFixed(1)}×`}
              </span>
              <input
                type="range"
                min={1.0}
                max={6.0}
                step={0.1}
                value={Math.max(1.0, hybrid.wireframeFadeEnd)}
                onChange={(e) => {
                  const end = Number(e.target.value);
                  const start = Math.max(0.85, Number((end * 0.55).toFixed(2)));
                  setHybrid((h) => ({ ...h, wireframeFadeStart: start, wireframeFadeEnd: end }));
                }}
                onMouseUp={(e) => {
                  const end = Number((e.target as HTMLInputElement).value);
                  const start = Math.max(0.85, Number((end * 0.55).toFixed(2)));
                  void refreshWireframePassOnly(start, end);
                }}
                onTouchEnd={(e) => {
                  const end = Number((e.target as HTMLInputElement).value);
                  const start = Math.max(0.85, Number((end * 0.55).toFixed(2)));
                  void refreshWireframePassOnly(start, end);
                }}
              />
            </label>
          </div>
        )}
        {framingOverlay}
        {animationRegion && frame?.viewProjection && <AnimationVolumeOverlay
          region={animationRegion} matrix={frame.viewProjection} />}
        {dofPickActive && (
          <div
            style={{
              position: "absolute",
              top: 12,
              left: "50%",
              transform: "translateX(-50%)",
              zIndex: 25,
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
              padding: "6px 12px",
              borderRadius: 999,
              background: "rgba(15, 23, 42, 0.88)",
              border: "1px solid rgba(96, 165, 250, 0.65)",
              color: "#e2e8f0",
              fontSize: 12,
              boxShadow: "0 4px 16px rgba(0,0,0,0.4)",
            }}
          >
            <span>◎ Click a surface in the viewport to set Focus Distance</span>
            <button
              type="button"
              onClick={() => onCancelDofPick?.()}
              style={{
                padding: "2px 8px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid rgba(255,255,255,0.2)",
                background: "rgba(255,255,255,0.08)",
                color: "inherit",
                cursor: "pointer",
              }}
            >
              Cancel (Esc)
            </button>
          </div>
        )}
        {!frame && (
          <div className="placeholder">
            <div>◈</div>
            <h1>{!path && emptyTitle ? emptyTitle : busy ? "Rendering scene…" : error ? "Unable to preview scene" : path ? "Scene preview" : "Your stage, connected."}</h1>
            <p>OPENUSD / HYDRA</p>
            <small>
              {!isTauri()
                ? "Native preview requires the desktop app."
                : !path
                  ? emptyMessage || "Assign a USD root layer or published output to preview."
                  : busy
                    ? activeStatus || "Rendering…"
                    : error || "Choose an available renderer."}
            </small>
          </div>
        )}
        <div
          className={"scene-input " + (sceneMode ? "enabled" : "")}
          style={dofPickActive || onCanvasReferencePick || onSurfacePick || (cacheSculptMode && hasCacheEdit && isAnatomyDotTool(cacheBrushTool)) ? { cursor: "crosshair" } : undefined}
          onContextMenu={(e) => e.preventDefault()}
          onMouseDown={(e) => {
            if (e.detail > 1) e.preventDefault();
          }}
          onPointerDown={pointerDown}
          onPointerMove={pointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => setBrushCursor(null)}
          onPointerCancel={endInteraction}
          onLostPointerCapture={endInteraction}
          onWheel={(e) => {
            if (sceneMode) {
              setInteracting(true);
              if (wheelEnd.current !== null) clearTimeout(wheelEnd.current);
              // Only the final refinement waits for wheel input to settle.
              wheelEnd.current = setTimeout(() => {
                if (!drag.current) setInteracting(false);
              }, 140);
              setCamera((c) => ({
                ...c,
                zoom: Math.max(
                  0.002,
                  Math.min(100, c.zoom * Math.exp(e.deltaY * 0.001)),
                ),
              }));
            }
          }}
        />
        {combMode && hasSimulatedHair && lengthenDrag && (
          <svg
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
              zIndex: 6,
            }}
          >
            <line
              x1={lengthenDrag.x1}
              y1={lengthenDrag.y1}
              x2={lengthenDrag.x2}
              y2={lengthenDrag.y2}
              stroke="rgba(56, 189, 248, 0.95)"
              strokeWidth={2}
              strokeDasharray="6 4"
            />
            <circle cx={lengthenDrag.x2} cy={lengthenDrag.y2} r={4} fill="rgba(56, 189, 248, 0.95)" />
          </svg>
        )}
        {combMode && hasSimulatedHair && drawCurve && drawCurve.length >= 2 && (
          <svg
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
              zIndex: 6,
            }}
          >
            <polyline
              points={drawCurve.map((p) => `${p.x},${p.y}`).join(" ")}
              fill="none"
              stroke="rgba(52, 211, 153, 0.95)"
              strokeWidth={2.5}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <circle cx={drawCurve[0].x} cy={drawCurve[0].y} r={4.5} fill="rgba(52, 211, 153, 0.95)" />
            <circle cx={drawCurve[drawCurve.length - 1].x} cy={drawCurve[drawCurve.length - 1].y} r={3.5} fill="rgba(167, 243, 208, 0.95)" />
          </svg>
        )}
        {combMode && hasSimulatedHair && cutLine && (
          <svg
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
              zIndex: 6,
            }}
          >
            <line
              x1={cutLine.x1}
              y1={cutLine.y1}
              x2={cutLine.x2}
              y2={cutLine.y2}
              stroke="rgba(239, 68, 68, 0.95)"
              strokeWidth={2}
              strokeDasharray="6 4"
            />
          </svg>
        )}
        {furPaint && brushCursor && (() => {
          const anchorRadius = Math.max(0.05, cameraAnchor.current?.radius ?? 0.5);
          const unitScale = Math.max(1e-4, cameraAnchor.current?.unitScale ?? 1.0);
          const aspectMin = Math.min(size.width / Math.max(1, size.height), 1);
          const fitTan = Math.tan((22.5 * Math.PI) / 180);
          const baseFovRad = Math.atan(fitTan * aspectMin);
          const camDist = (anchorRadius / Math.sin(baseFovRad)) * 1.15 * Math.max(0.002, camera.zoom);
          const tanHalfFov =
            camera.projection === "orthographic"
              ? fitTan
              : Math.tan((((camera.fov ?? 45) * 0.5) * Math.PI) / 180);
          const worldRad = Math.max(1e-4, furPaint.radius) * unitScale;
          const pxRad = Math.max(
            6,
            Math.min(size.height * 0.45, (worldRad / Math.max(1e-4, camDist * tanHalfFov)) * (size.height * 0.5)),
          );
          const innerPxRad = pxRad * Math.max(0, 1 - Math.max(0, Math.min(1, furPaint.falloff)));
          const rgb =
            furPaint.tool === "erase"
              ? "244, 63, 94"
              : furPaint.tool === "smooth"
                ? "56, 189, 248"
                : "16, 185, 129";
          return (
            <>
              <div
                style={{
                  position: "absolute",
                  left: brushCursor.x - pxRad,
                  top: brushCursor.y - pxRad,
                  width: pxRad * 2,
                  height: pxRad * 2,
                  borderRadius: "50%",
                  border: `1.5px solid rgba(${rgb}, 0.95)`,
                  background: `radial-gradient(circle, rgba(${rgb}, 0.2) 0%, rgba(${rgb}, 0.06) 55%, rgba(${rgb}, 0) 100%)`,
                  boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.5)",
                  pointerEvents: "none",
                  zIndex: 8,
                }}
              />
              {innerPxRad >= 4 && innerPxRad < pxRad - 3 && (
                <div
                  style={{
                    position: "absolute",
                    left: brushCursor.x - innerPxRad,
                    top: brushCursor.y - innerPxRad,
                    width: innerPxRad * 2,
                    height: innerPxRad * 2,
                    borderRadius: "50%",
                    border: `1px dashed rgba(${rgb}, 0.65)`,
                    pointerEvents: "none",
                    zIndex: 8,
                  }}
                />
              )}
              <div
                style={{
                  position: "absolute",
                  left: brushCursor.x - 2,
                  top: brushCursor.y - 2,
                  width: 4,
                  height: 4,
                  borderRadius: "50%",
                  background: `rgba(${rgb}, 0.95)`,
                  boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.7)",
                  pointerEvents: "none",
                  zIndex: 9,
                }}
              />
            </>
          );
        })()}
        {sceneMode && cacheSculptMode && hasCacheEdit && isAnatomyDotTool(cacheBrushTool) && Array.isArray(frame?.surfaceDots) && frame.surfaceDots.length > 0 && (() => {
          const dots = frame.surfaceDots;
          const hoveredDot = hoveredDotId ? dots.find((d) => d.id === hoveredDotId) : null;
          const tissueRing: Record<string, string> = {
            bone: "#f8fafc",
            cartilage: "#22d3ee",
            muscle: "#fb7185",
            soft: "#fbbf24",
          };
          const tissueLabel: Record<string, string> = {
            bone: "Bone",
            cartilage: "Cartilage",
            muscle: "Muscle",
            soft: "Soft",
          };
          const activeElemLabel: Record<string, string> = {
            muscle: "Muscle",
            fat: "Fat",
            bone: "Bone",
            cartilage: "Cartilage",
            skinStretch: "Skin",
          };
          const modeLabel = dotEditMode === "scale" ? "Scale" : "Transform";
          return (
            <div
              style={{
                position: "absolute",
                inset: 0,
                pointerEvents: "none",
                zIndex: 11,
                overflow: "hidden",
              }}
            >
              {dots.map((dot) => {
                if (!dot.visible || dot.nx < 0 || dot.nx > 1 || dot.ny < 0 || dot.ny > 1) return null;
                const isHovered = hoveredDotId === dot.id;
                const isMirrorHighlight = Boolean(
                  cacheBrushMirror && hoveredDot && hoveredDot.mirrorId === dot.id,
                );
                const isActive = Boolean(dot.active || dotDragRef.current?.dotId === dot.id);
                const ringColor = dot.constrained
                  ? "#f59e0b"
                  : isActive
                    ? "#38bdf8"
                    : tissueRing[dot.tissue || "soft"] || "#f8fafc";
                const scale = isActive ? 1.4 : isHovered || isMirrorHighlight ? 1.3 : 1.0;
                const tipText = dot.hudLabel
                  ? dot.hudLabel
                  : [
                      dot.label || "Dot",
                      dot.tissue ? tissueLabel[dot.tissue] : null,
                      `${activeElemLabel[cacheBrushTool] || cacheBrushTool} (${modeLabel})`,
                      dot.constrained ? "Anat. Limit" : null,
                      !dot.pinned ? "Unpinned" : null,
                    ]
                      .filter(Boolean)
                      .join(" · ");
                return (
                  <div
                    key={dot.id}
                    title={`${tipText} — Drag to ${dotEditMode === "scale" ? "scale (outward/up = grow, inward/down = shrink)" : "transform (Shift+Drag: normal)"} · Right-click: remove · Shift+Right-click: toggle pin`}
                    onPointerEnter={() => setHoveredDotId(dot.id)}
                    onPointerLeave={() => setHoveredDotId((cur) => (cur === dot.id ? null : cur))}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      commitCacheBrush({
                        nx: dot.nx,
                        ny: dot.ny,
                        prevNx: dot.nx,
                        prevNy: dot.ny,
                        radius: cacheBrushRadius,
                        strength: cacheBrushStrength,
                        tool: cacheBrushTool,
                        dotAction: e.shiftKey ? "togglePin" : "remove",
                        dotMode: dotEditMode,
                        dotId: dot.id,
                        mirror: cacheBrushMirror,
                        anatomyConstrain: dotAnatomyConstrain,
                        commitUsd: false,
                        seq: ++cacheSeqRef.current,
                      });
                    }}
                    onPointerDown={(e) => {
                      if (e.button !== 0 || e.altKey) return;
                      e.stopPropagation();
                      e.preventDefault();
                      const rect = host.current?.getBoundingClientRect();
                      if (!rect || rect.width <= 0 || rect.height <= 0) return;
                      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                      const strokeId = ++cacheStrokeIdRef.current;
                      dotDragRef.current = { dotId: dot.id, strokeId, nx, ny, moved: false };
                      setInteracting(true);
                      startCacheBrush({
                        nx,
                        ny,
                        prevNx: nx,
                        prevNy: ny,
                        radius: cacheBrushRadius,
                        strength: cacheBrushStrength,
                        tool: cacheBrushTool,
                        dotAction: "dragStart",
                        dotMode: dotEditMode,
                        dotId: dot.id,
                        mirror: cacheBrushMirror,
                        alongNormal: e.shiftKey,
                        anatomyConstrain: dotAnatomyConstrain,
                        newStroke: true,
                        strokeId,
                        seq: ++cacheSeqRef.current,
                      });
                      e.currentTarget.setPointerCapture(e.pointerId);
                    }}
                    onPointerMove={(e) => {
                      const d = dotDragRef.current;
                      if (!d || d.dotId !== dot.id) return;
                      e.stopPropagation();
                      const rect = host.current?.getBoundingClientRect();
                      if (!rect || rect.width <= 0 || rect.height <= 0) return;
                      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                      const prevNx = d.nx;
                      const prevNy = d.ny;
                      dotDragRef.current = {
                        ...d,
                        nx,
                        ny,
                        moved: d.moved || Math.hypot(nx - prevNx, ny - prevNy) > 1e-4,
                      };
                      setCacheBrush({
                        nx,
                        ny,
                        prevNx,
                        prevNy,
                        radius: cacheBrushRadius,
                        strength: cacheBrushStrength,
                        tool: cacheBrushTool,
                        dotAction: "dragMove",
                        dotMode: dotEditMode,
                        dotId: dot.id,
                        mirror: cacheBrushMirror,
                        alongNormal: e.shiftKey,
                        anatomyConstrain: dotAnatomyConstrain,
                        strokeId: d.strokeId,
                        seq: ++cacheSeqRef.current,
                      });
                    }}
                    onPointerUp={(e) => {
                      const d = dotDragRef.current;
                      if (!d || d.dotId !== dot.id) return;
                      e.stopPropagation();
                      dotDragRef.current = null;
                      const rect = host.current?.getBoundingClientRect();
                      const nx = rect && rect.width > 0 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : d.nx;
                      const ny = rect && rect.height > 0 ? Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)) : d.ny;
                      commitCacheBrush({
                        nx,
                        ny,
                        prevNx: d.nx,
                        prevNy: d.ny,
                        radius: cacheBrushRadius,
                        strength: cacheBrushStrength,
                        tool: cacheBrushTool,
                        dotAction: "dragEnd",
                        dotMode: dotEditMode,
                        dotId: dot.id,
                        mirror: cacheBrushMirror,
                        alongNormal: e.shiftKey,
                        anatomyConstrain: dotAnatomyConstrain,
                        commitUsd: true,
                        commitOnly: !d.moved,
                        strokeId: d.strokeId,
                        seq: ++cacheSeqRef.current,
                      });
                    }}
                    onPointerCancel={() => {
                      const d = dotDragRef.current;
                      if (!d || d.dotId !== dot.id) return;
                      dotDragRef.current = null;
                      commitCacheBrush({
                        nx: d.nx,
                        ny: d.ny,
                        prevNx: d.nx,
                        prevNy: d.ny,
                        radius: cacheBrushRadius,
                        strength: cacheBrushStrength,
                        tool: cacheBrushTool,
                        dotAction: "dragEnd",
                        dotMode: dotEditMode,
                        dotId: dot.id,
                        mirror: cacheBrushMirror,
                        anatomyConstrain: dotAnatomyConstrain,
                        commitUsd: true,
                        commitOnly: true,
                        strokeId: d.strokeId,
                        seq: ++cacheSeqRef.current,
                      });
                    }}
                    style={{
                      position: "absolute",
                      left: `${dot.nx * 100}%`,
                      top: `${dot.ny * 100}%`,
                      width: 11,
                      height: 11,
                      marginLeft: -5.5,
                      marginTop: -5.5,
                      borderRadius: "50%",
                      background: dot.pinned ? "rgba(255, 255, 255, 0.94)" : "rgba(15, 23, 42, 0.45)",
                      border: `2px solid ${ringColor}`,
                      boxShadow: isActive
                        ? `0 0 0 3px ${dot.constrained ? "rgba(245, 158, 11, 0.45)" : "rgba(56, 189, 248, 0.45)"}, 0 1px 4px rgba(0, 0, 0, 0.85)`
                        : isHovered || isMirrorHighlight
                          ? `0 0 0 2.5px rgba(56, 189, 248, 0.4), 0 1px 4px rgba(0, 0, 0, 0.85)`
                          : "0 0 0 1.2px rgba(0, 0, 0, 0.78), 0 1px 3px rgba(0, 0, 0, 0.65)",
                      transform: `scale(${scale})`,
                      transition: isActive ? "none" : "transform 80ms ease-out",
                      cursor: isActive ? "grabbing" : "grab",
                      pointerEvents: "auto",
                    }}
                  >
                    {(isHovered || isActive) && (
                      <div
                        style={{
                          position: "absolute",
                          left: "50%",
                          bottom: 14,
                          transform: "translateX(-50%)",
                          whiteSpace: "nowrap",
                          padding: "2px 6px",
                          borderRadius: 4,
                          background: "rgba(15, 23, 42, 0.88)",
                          border: `1px solid ${ringColor}`,
                          color: "#f8fafc",
                          fontSize: 10,
                          lineHeight: 1.2,
                          pointerEvents: "none",
                          boxShadow: "0 2px 8px rgba(0, 0, 0, 0.5)",
                        }}
                      >
                        {tipText}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          );
        })()}
        {sceneMode && cacheSculptMode && hasCacheEdit && brushCursor && !isAnatomyDotTool(cacheBrushTool) && (() => {
          let patchFalloff = 1.4;
          if (graph && activeCacheEditNodeId) {
            try {
              const g = JSON.parse(graph) as {
                nodes?: Array<{ id?: string; cacheEdit?: { clothDragPinFalloff?: number } }>;
              };
              const ce = g.nodes?.find((n) => n.id === activeCacheEditNodeId)?.cacheEdit;
              if (typeof ce?.clothDragPinFalloff === "number" && ce.clothDragPinFalloff >= 1.05) {
                patchFalloff = ce.clothDragPinFalloff;
              }
            } catch {
              // ignore
            }
          }
          const pxRad = getCacheBrushPxRad(size.width, size.height);
          const isCloth = cacheBrushTool.startsWith("cloth");
          const outerPxRad = Math.min(size.height * 0.65, pxRad * patchFalloff);
          const anatomyColours: Record<string, string> = {
            muscle: "244, 114, 102",
            fat: "250, 204, 80",
            bone: "230, 230, 255",
            cartilage: "45, 212, 191",
            skinStretch: "244, 168, 212",
          };
          const anatomyColour = anatomyColours[cacheBrushTool];
          const rgb = anatomyColour ?? (
            cacheBrushTool === "mask"
              ? "249, 115, 22"
              : cacheBrushTool === "unmask"
                ? "16, 185, 129"
                : isCloth
                  ? "56, 189, 248"
                  : "168, 85, 247");
          if (anatomyColour) {
            return (
              <>
                <div
                  style={{
                    position: "absolute",
                    left: brushCursor.x - 10,
                    top: brushCursor.y - 1,
                    width: 20,
                    height: 2,
                    background: `rgba(${rgb}, 0.95)`,
                    boxShadow: "0 0 2px rgba(0, 0, 0, 0.85)",
                    pointerEvents: "none",
                    zIndex: 8,
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    left: brushCursor.x - 1,
                    top: brushCursor.y - 10,
                    width: 2,
                    height: 20,
                    background: `rgba(${rgb}, 0.95)`,
                    boxShadow: "0 0 2px rgba(0, 0, 0, 0.85)",
                    pointerEvents: "none",
                    zIndex: 8,
                  }}
                />
              </>
            );
          }
          return (
            <>
              {isCloth && (
                <div
                  style={{
                    position: "absolute",
                    left: brushCursor.x - outerPxRad,
                    top: brushCursor.y - outerPxRad,
                    width: outerPxRad * 2,
                    height: outerPxRad * 2,
                    borderRadius: "50%",
                    border: `1.5px dashed rgba(${rgb}, 0.62)`,
                    boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.35)",
                    pointerEvents: "none",
                    zIndex: 7,
                  }}
                />
              )}
              <div
                style={{
                  position: "absolute",
                  left: brushCursor.x - pxRad,
                  top: brushCursor.y - pxRad,
                  width: pxRad * 2,
                  height: pxRad * 2,
                  borderRadius: "50%",
                  border: `1.5px solid rgba(${rgb}, 0.95)`,
                  background: `radial-gradient(circle, rgba(${rgb}, 0.22) 0%, rgba(${rgb}, 0.08) 55%, rgba(${rgb}, 0) 100%)`,
                  boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.5)",
                  pointerEvents: "none",
                  zIndex: 8,
                }}
              />
              <div
                style={{
                  position: "absolute",
                  left: brushCursor.x - 2,
                  top: brushCursor.y - 2,
                  width: 4,
                  height: 4,
                  borderRadius: "50%",
                  background: `rgba(${rgb}, 0.95)`,
                  boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.7)",
                  pointerEvents: "none",
                  zIndex: 9,
                }}
              />
            </>
          );
        })()}
        {combMode && hasSimulatedHair && brushTool !== "cut" && brushCursor && (() => {
          const anchorRadius = Math.max(0.05, cameraAnchor.current?.radius ?? 0.5);
          const unitScale = Math.max(1e-4, cameraAnchor.current?.unitScale ?? 1.0);
          const aspectMin = Math.min(size.width / Math.max(1, size.height), 1);
          const fitTan = Math.tan((22.5 * Math.PI) / 180);
          const baseFovRad = Math.atan(fitTan * aspectMin);
          const camDist = (anchorRadius / Math.sin(baseFovRad)) * 1.15 * Math.max(0.002, camera.zoom);
          const tanHalfFov =
            camera.projection === "orthographic"
              ? fitTan
              : Math.tan((((camera.fov ?? 45) * 0.5) * Math.PI) / 180);
          const pxRad = Math.max(
            6,
            Math.min(size.height * 0.45, ((brushRadius * unitScale) / Math.max(1e-4, camDist * tanHalfFov)) * (size.height * 0.5)),
          );
          return (
            <div
              style={{
                position: "absolute",
                left: brushCursor.x - pxRad,
                top: brushCursor.y - pxRad,
                width: pxRad * 2,
                height: pxRad * 2,
                borderRadius: "50%",
                border: `1.5px solid ${
                  brushTool === "pin"
                    ? "rgba(249, 115, 22, 0.92)"
                    : brushTool === "unpin"
                    ? "rgba(16, 185, 129, 0.92)"
                    : brushTool === "delete"
                    ? "rgba(239, 68, 68, 0.92)"
                    : brushTool === "add" || brushTool === "drawLock"
                    ? "rgba(34, 197, 94, 0.92)"
                    : brushTool === "lengthen" || brushTool === "shorten"
                    ? "rgba(56, 189, 248, 0.92)"
                    : "rgba(255, 220, 120, 0.85)"
                }`,
                boxShadow: "0 0 0 1px rgba(0,0,0,0.45)",
                pointerEvents: "none",
                zIndex: 6,
              }}
            />
          );
        })()}
        {instancerEditor?.enabled && graphTargetNodeIdRef.current !== instancerEditor.nodeId && <div style={{position:"absolute",bottom:70,left:16,zIndex:8,background:"#13241e",padding:8}}>Preview the Instancer output to edit. <button onClick={instancerEditor.onPreviewNode}>Preview this node</button></div>}
        {instancerEditor && <InstancerViewport key={instancerEditor.nodeId} editor={instancerEditor} host={host}
          active={sceneMode && instancerEditor.enabled}
          camera={frame?.presentedCamera ?? camera} upAxis={upAxis} width={size.width} height={size.height}
          center={frame?.cameraAnchor?.center ?? [0,0,0]} radius={frame?.cameraAnchor?.radius ?? 1}
          matrix={frame?.viewProjection} handles={frame?.instancerHandles ?? []}
          pick={(x,y) => pickPrimAtClientPoint(x,y,false)} onPreview={setInstancerPreview} onError={setError}
          onNavigate={(dx,dy,done) => {setInteracting(!done);setCamera({...camera,yaw:camera.yaw-dx*0.4,pitch:Math.max(-90,Math.min(90,camera.pitch+dy*0.4))});}}

        />}
        {poseEditor && graph && frame && <PoseViewportEditor editor={poseEditor} graph={graph} frame={time} matrix={frame.viewProjection} width={size.width} height={size.height} interactive={sceneMode} onInteractingChange={onPoseInteractingChange} onLiveRotateJoint={setLivePoseOverride} liveBones={frame.poseBones ?? null} />}
        {lightOverlay && frame?.viewProjection && (
          <LightViewportOverlay
            overlay={lightOverlay}
            matrix={frame.viewProjection}
            camera={frame.presentedCamera ?? camera}
            upAxis={upAxis}
            width={size.width}
            height={size.height}
            anchorCenter={frame.cameraAnchor?.center ?? cameraAnchor.current?.center ?? [0, 0, 0]}
            anchorRadius={frame.cameraAnchor?.radius ?? cameraAnchor.current?.radius ?? 1}
            interactive={sceneMode}
            onInteractingChange={onGizmoInteractingChange}
          />
        )}
        {!onSurfacePick && transformGizmo && gizmoNodeId && frame?.cameraAnchor?.transformTarget === gizmoNodeId &&
          (!transformGizmo.scope || scopedOffset) && (
          <TransformGizmo
            key={transformGizmo.scope?.key ?? gizmoNodeId}
            transform={transformGizmo.transform}
            camera={frame.presentedCamera ?? camera}
            upAxis={upAxis}
            width={size.width}
            height={size.height}
            radius={frame.cameraAnchor?.radius ?? cameraAnchor.current?.radius ?? 1}
            anchorTranslation={scopedGizmo?.translation ?? frame.cameraAnchor?.translation ?? cameraAnchor.current?.translation}
            originOffset={scopedOffset ?? frame.cameraAnchor?.gizmoOffset ?? undefined}
            parentBasis={(transformGizmo.scope ? scopedGizmo?.parentBasis : frame.cameraAnchor?.gizmoParentBasis) ?? undefined}
            interactive={sceneMode}
            onChange={(next) => transformGizmo.onChange(next, scopedGizmo?.paths)}
            onCommit={transformGizmo.onCommit}
            onInteractingChange={onGizmoInteractingChange}
          />
        )}
        {gizmoStrokeLine && (
          <svg
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
              zIndex: 25,
            }}
          >
            {(() => {
              const { x0, y0, x1, y1 } = gizmoStrokeLine;
              const dx = x1 - x0;
              const dy = y1 - y0;
              const len = Math.hypot(dx, dy) || 1;
              const ux = dx / len;
              const uy = dy / len;
              const headLen = 11;
              const headW = 5;
              const ax1 = x1 - ux * headLen - uy * headW;
              const ay1 = y1 - uy * headLen + ux * headW;
              const ax2 = x1 - ux * headLen + uy * headW;
              const ay2 = y1 - uy * headLen - ux * headW;
              return (
                <>
                  <line
                    x1={x0}
                    y1={y0}
                    x2={x1}
                    y2={y1}
                    stroke="#000"
                    strokeOpacity={0.55}
                    strokeWidth={4}
                    strokeLinecap="round"
                  />
                  <line
                    x1={x0}
                    y1={y0}
                    x2={x1}
                    y2={y1}
                    stroke="#22c55e"
                    strokeWidth={2}
                    strokeDasharray="6 4"
                    strokeLinecap="round"
                  />
                  <circle cx={x0} cy={y0} r={3.5} fill="#22c55e" stroke="#000" strokeWidth={1} />
                  <polygon
                    points={`${x1},${y1} ${ax1},${ay1} ${ax2},${ay2}`}
                    fill="#22c55e"
                    stroke="#000"
                    strokeWidth={0.9}
                  />
                </>
              );
            })()}
          </svg>
        )}
        {eyebrowOverlay && frame?.viewProjection && (
          <EyebrowViewportOverlay
            overlay={eyebrowOverlay}
            matrix={frame.viewProjection}
            width={size.width}
            height={size.height}
            pick={(x, y, opts) => pickPrimAtClientPoint(x, y, false, undefined, { meshOnly: true, targetPrim: opts?.targetPrim })}
          />
        )}
        {warpOverlay && frame?.viewProjection && (
          <WarpViewportOverlay
            overlay={warpOverlay}
            graph={graph}
            upAxis={upAxis}
            matrix={frame.viewProjection}
            width={size.width}
            height={size.height}
            pick={(x, y, opts) => pickPrimAtClientPoint(x, y, false, undefined, { meshOnly: true, targetPrim: opts?.targetPrim })}
          />
        )}
        {typeof characterExplodedOverlay === "function"
          ? characterExplodedOverlay({
              viewProjection: frame?.viewProjection,
              explodedAnchors: frame?.explodedAnchors,
              explodedJoints: frame?.explodedJoints,
            })
          : characterExplodedOverlay}
        {sceneMode && contextMenu && (
          <div
            className="scene-context-menu"
            style={{ left: contextMenu.x, top: contextMenu.y }}
            onContextMenu={(e) => e.preventDefault()}
            onPointerDown={(e) => e.stopPropagation()}
          >
            <div className="scene-context-header">
              {contextMenu.picking
                ? "Picking prim…"
                : contextMenu.prim || "No prim under cursor"}
            </div>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.prim || !onSelectPrim}
              onClick={() => {
                const target = contextMenu.prim;
                setContextMenu(null);
                if (target && onSelectPrim) onSelectPrim(target);
              }}
            >
              Select
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.material || !onSelectPrim}
              title={contextMenu.material || "No bound material on this prim"}
              onClick={() => {
                const target = contextMenu.material;
                setContextMenu(null);
                if (target && onSelectPrim) onSelectPrim(target);
              }}
            >
              Select material
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.prim || !onAddToMaterialX}
              title={onAddToMaterialX ? (contextMenu.prim ? `Add ${contextMenu.prim} to selected MaterialX row` : undefined) : "Open the MaterialX editor to add to the selected row"}
              onClick={() => {
                const target = contextMenu.prim;
                setContextMenu(null);
                if (target && onAddToMaterialX) onAddToMaterialX(target);
              }}
            >
              Add mesh to MaterialX row
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.material || !onAddToMaterialX}
              title={onAddToMaterialX ? (contextMenu.material || "No bound material on this prim") : "Open the MaterialX editor to add to the selected row"}
              onClick={() => {
                const target = contextMenu.material;
                setContextMenu(null);
                if (target && onAddToMaterialX) onAddToMaterialX(target);
              }}
            >
              Add material to MaterialX row
            </button>
            <button
              type="button"
              disabled={!selectedPrim || !onSelectPrim}
              onClick={() => {
                setContextMenu(null);
                if (onSelectPrim) onSelectPrim("");
              }}
            >
              Deselect
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.prim}
              onClick={() => {
                const target = contextMenu.prim;
                setContextMenu(null);
                if (!target) return;
                setHiddenPrims((prev) => (prev.includes(target) ? prev : [...prev, target]));
              }}
            >
              Hide prim
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.prim}
              onClick={() => {
                const target = contextMenu.prim;
                setContextMenu(null);
                if (!target) return;
                setIsolatedPrim((cur) => (cur === target ? null : target));
              }}
            >
              {isolatedPrim && contextMenu.prim === isolatedPrim ? "Unisolate prim" : "Isolate prim"}
            </button>
            <button
              type="button"
              disabled={hiddenPrims.length === 0 && !isolatedPrim}
              onClick={() => {
                setContextMenu(null);
                setHiddenPrims([]);
                setIsolatedPrim(null);
              }}
            >
              Show all
            </button>
            <button
              type="button"
              disabled={contextMenu.picking || !contextMenu.orbit}
              onClick={() => {
                const hit = contextMenu.orbit;
                setContextMenu(null);
                if (!hit) return;
                setOrbitPivot({ target: hit.prim, point: hit.point, seq: ++orbitPivotSeqRef.current });
              }}
            >
              Set orbit pivot
            </button>
          </div>
        )}
        {anatomyBusyMsg && (
          <div
            style={{
              position: "absolute",
              left: "50%",
              bottom: 52,
              transform: "translateX(-50%)",
              zIndex: 30,
              minWidth: 260,
              padding: "10px 16px",
              borderRadius: 10,
              background: "rgba(18, 20, 26, 0.90)",
              border: "1px solid rgba(250, 204, 80, 0.45)",
              boxShadow: "0 8px 24px rgba(0, 0, 0, 0.45)",
              color: "#f4f4f6",
              fontSize: 12,
              pointerEvents: "none",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
              <span>{anatomyBusyMsg}</span>
              {busyElapsedSec > 0 && <span style={{ opacity: 0.7 }}>{busyElapsedSec}s</span>}
            </div>
            <div
              style={{
                width: "100%",
                height: 4,
                borderRadius: 2,
                background: "rgba(255, 255, 255, 0.14)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: "45%",
                  height: "100%",
                  borderRadius: 2,
                  background: "linear-gradient(90deg, #facc15, #f97316)",
                  animation: "pulse 1.1s ease-in-out infinite",
                }}
              />
            </div>
          </div>
        )}
        {showBusyStatus && (
          <div className="viewport-busy-hud" role="status" aria-live="polite" style={{ display: "grid", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span className="viewport-busy-dot" />
              <span className="viewport-busy-text">
                {activeStatus || "Preparing scene…"}
                {busyElapsedSec >= 2 ? ` (${busyElapsedSec}s)` : ""}
              </span>
              <button
                type="button"
                className="viewport-busy-cancel"
                title="Cancel graph compilation / scene preparation"
                onClick={(e) => {
                  e.stopPropagation();
                  void cancelCompilation();
                }}
              >
                Cancel
              </button>
            </div>
            <div
              style={{
                width: "100%",
                height: 2,
                borderRadius: 2,
                background: "rgba(255,255,255,0.12)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: "35%",
                  height: "100%",
                  borderRadius: 2,
                  background: "#a0dfb5",
                  animation: "operation-progress 1.4s ease-in-out infinite",
                }}
              />
            </div>
          </div>
        )}
        {!showBusyStatus && cancelledContext === currentContextKey && (
          <div className="viewport-busy-hud" role="status" aria-live="polite">
            <span className="viewport-busy-text">
              {declinedFlattenContext.current === currentContextKey ? "USD flattening cancelled" : "Compilation cancelled"}
            </span>
            <button
              type="button"
              className="viewport-busy-cancel"
              title="Resume compiling and rendering this view"
              onClick={(e) => {
                e.stopPropagation();
                declinedFlattenContext.current = null;
                setCancelledContext(null);
              }}
            >
              Resume
            </button>
          </div>
        )}
      </div>
      {referencePickId && hoveredPick && <div className="reference-pick-label" aria-hidden="true"
        style={{
          left: hoveredPick.x + (hoveredPick.alignRight ? -14 : 14),
          top: hoveredPick.y + (hoveredPick.above ? -12 : 14),
          transform: `translate(${hoveredPick.alignRight ? "-100%" : "0"}, ${hoveredPick.above ? "-100%" : "0"})`,
        }}>
        {hoveredPick.path.split("/").pop() || hoveredPick.path}
      </div>}
      <div className="toolbar viewport-controls">
        <div className="mode-buttons">
          <button
            className={!sceneMode ? "chosen" : ""}
            disabled={canvasModeHeld}
            onClick={switchToGraphMode}
          >
            Graph
          </button>
          <button
            className={sceneMode ? "chosen" : ""}
            disabled={canvasModeHeld}
            onClick={switchToSceneMode}
          >
            Scene
          </button>
          <button
            onClick={() => {
              setCamera((c) =>
                c.projection === "orthographic"
                  ? { ...c, panX: 0, panY: 0, zoom: 1, anchorCenter: undefined, anchorRadius: undefined }
                  : { ...c, yaw: home.yaw, pitch: home.pitch, panX: 0, panY: 0, zoom: 1, anchorCenter: undefined, anchorRadius: undefined },
              );
              setFrameTarget(undefined);
              setFrameFit((value) => value + 1);
            }}
          >
            Frame all
          </button>
          <button
            disabled={!selectedPrim}
            title={selectedPrim ? `Frame selected prim: ${selectedPrim}` : "Select a prim to frame"}
            onClick={() => {
              if (selectedPrim) {
                setCamera((c) =>
                  c.projection === "orthographic"
                    ? { ...c, panX: 0, panY: 0, zoom: 1, anchorCenter: undefined, anchorRadius: undefined }
                    : { ...c, yaw: home.yaw, pitch: home.pitch, panX: 0, panY: 0, zoom: 1, anchorCenter: undefined, anchorRadius: undefined },
                );
                setFrameTarget(selectedPrim);
                setFrameFit((value) => value + 1);
              }
            }}
          >
            Frame selection
          </button>
          <button
            disabled={!selectedPrim && !isolatedPrim}
            className={isolatedPrim ? "chosen" : ""}
            title={
              isolatedPrim
                ? `Isolate active for: ${isolatedPrim} (click to restore)`
                : selectedPrim
                ? `Isolate ${selectedPrim}`
                : "Select a prim to isolate"
            }
            onClick={() => {
              setIsolatedPrim((current) => (current ? null : selectedPrim || null));
            }}
          >
            {isolatedPrim ? "Isolated" : "Isolate"}
          </button>
          <button
            disabled={!path || !capabilities?.viewport}
            title="Re-read the USD stage and re-render the viewport"
            onClick={() => {
              reloadNodeIdRef.current = undefined;
              setReloadTrigger((r) => r + 1);
              setRevision((r) => r + 1);
            }}
          >
            Reload stage
          </button>
          <button
            disabled={!isTauri()}
            title="Flush cached GPU scenes, geometry, and shaders from VRAM"
            onClick={async () => {
              if (!isTauri()) return;
              const { confirm } = await import("@tauri-apps/plugin-dialog");
              const confirmed = await confirm(
                "Flush cached GPU scenes, geometry, and shaders from VRAM and re-render? Your node graph and project files will not be affected.",
                { title: "Flush GPU cache", kind: "warning" },
              );
              if (!confirmed) return;
              try {
                await invoke("usd_request", { request: { operation: "clear_scene" } });
              } catch {
                // ignore
              }
              setFrame(null);
              reloadNodeIdRef.current = undefined;
              setReloadTrigger((r) => r + 1);
              setRevision((r) => r + 1);
            }}
          >
            Flush GPU
          </button>
          {frame?.vramUsedMb != null && frame?.vramTotalMb != null && (
            <span
              title={`${frame.cachedScenes ?? 1} scene(s) resident in GPU memory`}
              style={{
                fontSize: "11px",
                padding: "3px 7px",
                borderRadius: "4px",
                background: "#0e181c",
                border:
                  frame.vramUsedMb / frame.vramTotalMb > 0.85
                    ? "1px solid #d97757"
                    : "1px solid #283a42",
                color:
                  frame.vramUsedMb / frame.vramTotalMb > 0.85
                    ? "#f4a261"
                    : "#9eb6ab",
                whiteSpace: "nowrap",
              }}
            >
              VRAM {(frame.vramUsedMb / 1024).toFixed(1)} / {(frame.vramTotalMb / 1024).toFixed(1)} GB
              {frame.cachedScenes ? ` (${frame.cachedScenes})` : ""}
            </span>
          )}
          {hasCacheEdit && (
            <div className="viewport-control-group">
              <button
                type="button"
                className={cacheSculptMode ? "chosen" : ""}
                title="Toggle Cache Sculptor Mesh Sculpting & Cloth Physics Brushes on the main viewport"
                onClick={() => {
                  const next = !cacheSculptMode;
                  if (next) {
                    switchToSceneMode();
                  } else if (anatomyLivePhysics && !clothPopupOpen) {
                    commitCacheBrush({
                      nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                      radius: cacheBrushRadius, strength: cacheBrushStrength,
                      tool: "fat", anatomyRelax: true, commitUsd: true,
                      mirror: cacheBrushMirror,
                      seq: ++cacheSeqRef.current,
                    } as unknown as NonNullable<typeof cacheBrush>);
                    setAnatomyLivePhysics(false);
                  }
                  setCacheSculptMode(next);
                }}
              >
                {cacheSculptMode ? "Sculpt / Cloth (Active)" : "Sculpt / Cloth"}
              </button>
              {renderer === "OmniverseRTX" && (
                <button
                  type="button"
                  className={clothPopupOpen ? "chosen" : ""}
                  title="Open or close the dedicated RTX Sculpt & Simulation window"
                  onClick={() => {
                    const next = !clothPopupOpen;
                    if (next) {
                      setHairPopupOpen(false);
                      setSimulating(false);
                      setPlaying(false);
                      setPopupCamera({ ...camera });
                      setPopupFrameCacheEdit(false);
                    setClothPopupTool(cacheSculptMode ? cacheBrushTool : "grab");
                    } else {
                      setClothLivePhysics(false);
                      clothMousePullRef.current = null;
                      setSimulating(false);
                      setPlaying(false);
                      setSimSingleStepFrame(null);
                    }
                    setClothPopupOpen(next);
                  }}
                >
                  {clothPopupOpen ? "RTX Sculpt (Open)" : "RTX Sculpt"}
                </button>
              )}
              {cacheSculptMode && (
                <>
                  {([
                    ["clothDrag", "Cloth Drag", "GPU XPBD Cloth Physics Drag Brush (preserves cloth length, folds & body collision)"],
                    ["clothRelax", "Cloth Relax", "GPU XPBD Cloth Drape / Relax Brush (settles wrinkles & fixes poke-through)"],
                    ["clothInflate", "Cloth Push", "GPU XPBD Cloth Push / Un-poke Brush (normal displacement with cloth physics)"],
                    ["grab", "Grab", "Screen-plane sculpt grab brush"],
                    ["smooth", "Smooth", "Volume-preserving Taubin surface smooth brush"],
                    ["inflate", "Inflate", "Displace along surface normals (Shift to push in)"],
                    ["muscle", "Muscle", "Surface dots on Muscle: click surface to place dots, drag to Transform or Scale the underlying muscle."],
                    ["fat", "Fat", "Surface dots on Fat: click surface to place dots, drag to Transform or Scale subcutaneous fat."],
                    ["bone", "Bone", "Surface dots on Bone: click surface to place dots, drag to Transform or Scale underlying bone contours."],
                    ["cartilage", "Cartilage", "Surface dots on Cartilage: click surface to place dots, drag to Transform or Scale nose/ear cartilage."],
                    ["skinStretch", "Skin", "Surface dots on Skin: click surface to place dots, drag to Transform (slide) or Scale (tighten/loosen) skin over anatomy."],
                    ["pinch", "Pinch", "Sharpen folds and creases toward cursor"],
                    ["flatten", "Flatten", "Flatten surface toward local average plane"],
                    ["mask", "Mask", "Paint vertex mask / pin weights to lock cloth or mesh regions"],
                    ["unmask", "Unmask", "Erase vertex mask / pin weights"],
                  ] as const).map(([id, label, title]) => (
                    <button
                      key={id}
                      type="button"
                      className={cacheBrushTool === id ? "chosen" : ""}
                      onClick={() => {
                        setCacheBrushTool(id);
                        if (clothPopupOpen) {
                          setClothPopupTool(id);
                          if (clothLivePhysics) {
                            clothLiveCommitRef.current = true;
                            clothMousePullRef.current = null;
                            setClothLivePhysics(false);
                            setClothLiveTick((t) => t + 1);
                          }
                          setSimulating(false);
                          setPlaying(false);
                        } else {
                          switchToSceneMode();
                        }
                      }}
                      title={title}
                    >
                      {label}
                    </button>
                  ))}
                  <label title="Brush radius (m) — hotkeys [ and ]">
                    Rad
                    <input
                      type="text"
                      inputMode="decimal"
                      value={cacheBrushRadiusText}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setCacheBrushRadiusText(raw);
                        const v = Number(raw);
                        if (raw.trim() !== "" && Number.isFinite(v) && v >= 0.002 && v <= 100) {
                          setCacheBrushRadius(v);
                        }
                      }}
                      onBlur={() => {
                        const v = Number(cacheBrushRadiusText);
                        const clamped = Number.isFinite(v) ? Math.min(100, Math.max(0.002, v)) : cacheBrushRadius;
                        setCacheBrushRadius(clamped);
                        setCacheBrushRadiusText(String(Number(clamped.toFixed(3))));
                      }}
                      style={{ width: "48px" }}
                    />
                  </label>
                  <label title="Brush strength">
                    Str
                    <input
                      type="text"
                      inputMode="decimal"
                      value={cacheBrushStrengthText}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setCacheBrushStrengthText(raw);
                        const v = Number(raw);
                        if (raw.trim() !== "" && Number.isFinite(v) && v >= 0.05 && v <= 4.0) {
                          setCacheBrushStrength(v);
                        }
                      }}
                      onBlur={() => {
                        const v = Number(cacheBrushStrengthText);
                        const clamped = Number.isFinite(v) ? Math.min(4.0, Math.max(0.05, v)) : cacheBrushStrength;
                        setCacheBrushStrength(clamped);
                        setCacheBrushStrengthText(String(Number(clamped.toFixed(2))));
                      }}
                      style={{ width: "42px" }}
                    />
                  </label>
                  {isAnatomyDotTool(cacheBrushTool) && (
                    <>
                      <button
                        type="button"
                        className={dotEditMode === "transform" ? "chosen" : ""}
                        onClick={() => setDotEditMode("transform")}
                        title="Transform mode: drag dots in 3D to reposition/reshape the selected anatomical element (Shift+Drag: normal)"
                      >
                        Transform
                      </button>
                      <button
                        type="button"
                        className={dotEditMode === "scale" ? "chosen" : ""}
                        onClick={() => setDotEditMode("scale")}
                        title="Scale mode: drag dots outward/up to grow or inward/down to shrink the selected anatomical element"
                      >
                        Scale
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          commitCacheBrush({
                            nx: 0.5,
                            ny: 0.5,
                            prevNx: 0.5,
                            prevNy: 0.5,
                            radius: cacheBrushRadius,
                            strength: cacheBrushStrength,
                            tool: cacheBrushTool,
                            dotAction: "facePreset",
                            dotMode: dotEditMode,
                            mirror: cacheBrushMirror,
                            anatomyConstrain: dotAnatomyConstrain,
                            commitUsd: false,
                            seq: ++cacheSeqRef.current,
                          });
                        }}
                        title="Auto-place classic MetaHuman facial landmark dots on the face"
                      >
                        Face Preset
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          commitCacheBrush({
                            nx: 0.5,
                            ny: 0.5,
                            prevNx: 0.5,
                            prevNy: 0.5,
                            radius: cacheBrushRadius,
                            strength: cacheBrushStrength,
                            tool: cacheBrushTool,
                            dotAction: "clear",
                            dotMode: dotEditMode,
                            commitUsd: false,
                            seq: ++cacheSeqRef.current,
                          });
                        }}
                        title="Remove all placed surface dots (preserves sculpted mesh)"
                      >
                        Clear Dots
                      </button>
                      <button
                        type="button"
                        className={dotAnatomyConstrain ? "chosen" : ""}
                        onClick={() => setDotAnatomyConstrain((v) => !v)}
                        title="Constrain dot movement by underlying bone, cartilage, and muscle limits"
                      >
                        AnatLock
                      </button>
                      <span
                        style={{
                          fontSize: "11px",
                          color: "rgba(226, 232, 240, 0.78)",
                          padding: "0 4px",
                          whiteSpace: "nowrap",
                        }}
                        title="Bone = white · Cartilage = cyan · Muscle = coral · Soft = gold"
                      >
                        {(frame?.surfaceDots?.length ?? 0) > 0
                          ? `${frame!.surfaceDots!.length} dots`
                          : "Click surface to place dots"}
                      </span>
                    </>
                  )}
                  {["muscle", "fat", "bone", "cartilage", "skinStretch"].includes(cacheBrushTool) && (
                    <>
                      <label title="Anatomy sag gravity (0–10)">
                        Grav
                        <NumberInput
                          value={anatomyGravity}
                          min={0}
                          max={10}
                          step={0.05}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomyGravity(Math.min(10, Math.max(0, v)));
                          }}
                          style={{ width: "48px" }}
                        />
                      </label>
                      <label title="Anatomy intensity multiplier (0.1–100)">
                        Int
                        <NumberInput
                          value={anatomyIntensity}
                          min={0.1}
                          max={100}
                          step={0.5}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomyIntensity(Math.min(100, Math.max(0.1, v)));
                          }}
                          style={{ width: "48px" }}
                        />
                      </label>
                      <label title={cacheBrushTool === "fat" || cacheBrushTool === "muscle" ? "Target percentage of base size (100% = rest, 150% = 1.5× base, 0% = depleted)" : "Global amount to apply to all anatomical groups"}>
                        {cacheBrushTool === "fat" || cacheBrushTool === "muscle" ? "%" : "Amt"}
                        <NumberInput
                          value={anatomyGlobalAmount}
                          min={0}
                          max={10000}
                          step={5}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomyGlobalAmount(Math.min(10000, Math.max(0, v)));
                          }}
                          style={{ width: "54px" }}
                        />
                      </label>
                      <button
                        type="button"
                        onClick={() => {
                          const gTool = ["fat", "muscle", "skinStretch"].includes(cacheBrushTool) ? cacheBrushTool : "fat";
                          setAnatomyBusyMsg(`Applying ${gTool} to all groups...`);
                          commitCacheBrush({
                            nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                            radius: cacheBrushRadius, strength: cacheBrushStrength,
                            tool: gTool, anatomyGlobal: true, anatomyGlobalAmount,
                            invert: cacheBrushInvert, mirror: cacheBrushMirror, commitUsd: true,
                            seq: ++cacheSeqRef.current,
                          } as unknown as NonNullable<typeof cacheBrush>);
                        }}
                        title="Apply the selected anatomy brush to all groups at once"
                      >
                        Apply All
                      </button>
                      <label title="Anatomy soft-body substeps (1–32)">
                        Sub
                        <NumberInput
                          value={anatomySimSubsteps}
                          min={1}
                          max={32}
                          step={1}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomySimSubsteps(Math.min(32, Math.max(1, Math.round(v))));
                          }}
                          style={{ width: "38px" }}
                        />
                      </label>
                      <label title="Anatomy soft-body solver iterations (1–32)">
                        Iter
                        <NumberInput
                          value={anatomySimIterations}
                          min={1}
                          max={32}
                          step={1}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomySimIterations(Math.min(32, Math.max(1, Math.round(v))));
                          }}
                          style={{ width: "38px" }}
                        />
                      </label>
                      <label title="Skin membrane tension (0.1–10.0)">
                        Tens
                        <NumberInput
                          value={anatomySkinTension}
                          min={0.1}
                          max={10}
                          step={0.1}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            if (Number.isFinite(v)) setAnatomySkinTension(Math.min(10, Math.max(0.1, Number(v.toFixed(2)))));
                          }}
                          style={{ width: "42px" }}
                        />
                      </label>
                    </>
                  )}
                  <button
                    type="button"
                    className={anatomyLivePhysics ? "chosen" : ""}
                    aria-pressed={anatomyLivePhysics}
                    onClick={() => {
                      const nextAnat = !anatomyLivePhysics;
                      if (nextAnat && !anatomyInitializedRef.current) {
                        setAnatomyBusyMsg("Initializing soft-body anatomy solver...");
                      }
                      if (nextAnat && clothLivePhysics) {
                        clothLiveCommitRef.current = true;
                        setClothLivePhysics(false);
                        clothMousePullRef.current = null;
                      }
                      if (!nextAnat && anatomyLivePhysics) {
                        commitCacheBrush({
                          nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                          radius: cacheBrushRadius, strength: cacheBrushStrength,
                          tool: "fat", anatomyRelax: true, commitUsd: true,
                          mirror: cacheBrushMirror,
                          seq: ++cacheSeqRef.current,
                        } as unknown as NonNullable<typeof cacheBrush>);
                      }
                      setAnatomyLivePhysics(nextAnat);
                    }}
                    title="Toggle live soft-body anatomy gravity relaxation on the main canvas"
                  >
                    {anatomyLivePhysics ? "AnatomyPhys (Live)" : "AnatomyPhys"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setAnatomyBusyMsg("Fitting anatomy and preparing solver...");
                      commitCacheBrush({
                        nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                        radius: cacheBrushRadius, strength: cacheBrushStrength,
                        tool: "fat", anatomyPrepare: true, commitUsd: false,
                        seq: ++cacheSeqRef.current,
                      } as unknown as NonNullable<typeof cacheBrush>);
                    }}
                    title="Fit Z-Anatomy écorché and prepare the soft-body tissue solver"
                  >
                    Fit
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (anatomyLivePhysics) setAnatomyLivePhysics(false);
                      commitCacheBrush({
                        nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                        radius: cacheBrushRadius, strength: cacheBrushStrength,
                        tool: "fat", anatomyReset: true, commitUsd: true,
                        seq: ++cacheSeqRef.current,
                      } as unknown as NonNullable<typeof cacheBrush>);
                    }}
                    title="Reset anatomy fat, muscle, and tissue deformation to fitted rest"
                  >
                    AnatRst
                  </button>
                  {renderer === "OmniverseRTX" && (
                    <>
                      {([
                        ["vBone", showEcorcheBone, () => setShowEcorcheBone((v) => !v), "Toggle fitted skeleton visibility"],
                        ["vMusc", showEcorcheMuscle, () => setShowEcorcheMuscle((v) => !v), "Toggle fitted muscle visibility"],
                        ["vFat", showEcorcheFat, () => setShowEcorcheFat((v) => !v), "Toggle live subcutaneous fat visibility"],
                        ["vCart", showEcorcheCart, () => setShowEcorcheCart((v) => !v), "Toggle fitted cartilage visibility"],
                        ["vSkin", showEcorcheSkin, () => setShowEcorcheSkin((v) => !v), "Toggle outer skin mesh visibility"],
                      ] as const).map(([lbl, active, toggle, tip]) => (
                        <button
                          key={lbl}
                          type="button"
                          className={active ? "chosen" : ""}
                          aria-pressed={active}
                          onClick={toggle}
                          title={tip}
                        >
                          {lbl}
                        </button>
                      ))}
                    </>
                  )}
                  {anatomyBusyMsg && (
                    <span
                      style={{
                        fontSize: "11px",
                        padding: "2px 6px",
                        borderRadius: "4px",
                        background: "#1c2a30",
                        color: "#b7e4c7",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {anatomyBusyMsg}
                    </span>
                  )}
                  <button
                    type="button"
                    className={cacheBrushInvert ? "chosen" : ""}
                    onClick={() => setCacheBrushInvert((v) => !v)}
                    title="Invert brush direction (or hold Shift while dragging)"
                  >
                    Invert
                  </button>
                  <button
                    type="button"
                    className={cacheBrushMirror ? "chosen" : ""}
                    aria-pressed={cacheBrushMirror}
                    disabled={cacheBrushTool.startsWith("cloth")}
                    onClick={() => setCacheBrushMirror((v) => !v)}
                    title="Mirror sculpt and mask strokes across the mesh's rest-pose X axis"
                  >
                    Mirror
                  </button>
                  <button
                    type="button"
                    className={showCacheMask || cacheBrushTool === "mask" || cacheBrushTool === "unmask" ? "chosen" : ""}
                    onClick={() => setShowCacheMask((v) => !v)}
                    title="Visualize vertex mask / pin weights as smooth vertex shading (auto-enabled for Mask/Unmask brushes)"
                  >
                    Show Mask
                  </button>
                  <button
                    type="button"
                    title="Undo last sculpt / cloth brush stroke"
                    onClick={() => {
                      commitCacheBrush({
                        nx: 0.5, ny: 0.5, prevNx: 0.5, prevNy: 0.5,
                        radius: cacheBrushRadius, strength: cacheBrushStrength,
                        tool: cacheBrushTool, undoStroke: true, commitUsd: true,
                        seq: ++cacheSeqRef.current,
                      });
                    }}
                  >
                    Undo Stroke
                  </button>
                </>
              )}
            </div>
          )}
          {hasSimulatedHair && (
            <div className="viewport-control-group">
              <button
                type="button"
                className={combMode || hairPopupOpen ? "chosen" : ""}
                title="Open the dedicated Native Hair Grooming & Live Physics pop-up window"
                onClick={() => {
                  if (renderer === "OmniverseRTX") {
                    const next = !hairPopupOpen;
                    if (next) {
                      setSimulating(false);
                      setClothPopupOpen(false);
                      setPopupCamera({ ...camera });
                    } else if (hairGroomDirtyRef.current) {
                      finishHairStroke(previousViewportRequest.current, true);
                    }
                    setPreviewHairFx(false);
                    setHairPopupOpen(next);
                    return;
                  }
                  const next = !combMode;
                  if (!next && hairGroomDirtyRef.current) {
                    finishHairStroke();
                  }
                  setCombMode(next);
                }}
              >
                {combMode || hairPopupOpen ? "Comb (Active)" : "Comb Hair"}
              </button>
              {combMode && (
                <>
                  {(["comb", "surfaceComb", "grab", "smooth", "physics", "clump", "part", "puff", "lengthen", "shorten", "cut", "drawLock", "add", "delete", "pin", "unpin"] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      className={brushTool === t ? "chosen" : ""}
                      onClick={() => setBrushTool(t)}
                      title={
                        t === "surfaceComb"
                          ? "Surface Comb (arc along scalp surface)"
                          : t === "drawLock"
                          ? "Draw Hair Lock (drag over a 3D object to create a lock along the curve)"
                          : `Hair ${t} brush`
                      }
                    >
                      {t === "surfaceComb" ? "Surface" : t === "drawLock" ? "Draw" : t[0].toUpperCase() + t.slice(1)}
                    </button>
                  ))}
                  <label title="Brush radius (m)">
                    Rad
                    <input
                      type="text"
                      inputMode="decimal"
                      value={brushRadiusText}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setBrushRadiusText(raw);
                        const v = Number(raw);
                        if (raw.trim() !== "" && Number.isFinite(v) && v >= 0.001 && v <= 1000.0) {
                          setBrushRadius(v);
                        }
                      }}
                      onBlur={() => {
                        const v = Number(brushRadiusText);
                        const clamped = Number.isFinite(v)
                          ? Math.min(1000.0, Math.max(0.001, v))
                          : brushRadius;
                        setBrushRadius(clamped);
                        setBrushRadiusText(String(Number(clamped.toFixed(3))));
                      }}
                      style={{ width: "50px" }}
                    />
                  </label>
                  <label title="Brush strength">
                    Str
                    <input
                      type="text"
                      inputMode="decimal"
                      value={brushStrengthText}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setBrushStrengthText(raw);
                        const v = Number(raw);
                        if (raw.trim() !== "" && Number.isFinite(v) && v >= 0.1 && v <= 5.0) {
                          setBrushStrength(v);
                        }
                      }}
                      onBlur={() => {
                        const v = Number(brushStrengthText);
                        const clamped = Number.isFinite(v)
                          ? Math.min(5.0, Math.max(0.1, v))
                          : brushStrength;
                        setBrushStrength(clamped);
                        setBrushStrengthText(String(Number(clamped.toFixed(2))));
                      }}
                      style={{ width: "44px" }}
                    />
                  </label>
                  <label className="viewport-comb-field" title="Percentage of strand vertices solved directly by brushes (in-between vertices interpolated)">
                    <span>Verts</span>
                    <select
                      value={brushVertexPct}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setBrushVertexPct(v === 25 ? 25 : v === 50 ? 50 : 100);
                      }}
                    >
                      <option value={100}>100%</option>
                      <option value={50}>50%</option>
                      <option value={25}>25%</option>
                    </select>
                  </label>
                  <label title="Draw Lock tip width (% of cursor radius)">
                    Tip%
                    <input
                      type="text"
                      inputMode="numeric"
                      value={drawTipPctText}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setDrawTipPctText(raw);
                        const v = Number(raw);
                        if (raw.trim() !== "" && Number.isFinite(v) && v >= 0 && v <= 100) {
                          setDrawTipPct(Math.round(v));
                        }
                      }}
                      onBlur={() => {
                        const v = Number(drawTipPctText);
                        const clamped = Number.isFinite(v) ? Math.max(0, Math.min(100, Math.round(v))) : drawTipPct;
                        setDrawTipPct(clamped);
                        setDrawTipPctText(String(clamped));
                      }}
                      style={{ width: "38px" }}
                    />
                  </label>
                  <label title="Draw Lock hair density (strands per lock)" style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
                    Den
                    <input
                      type="range"
                      min={16}
                      max={300}
                      step={4}
                      value={drawDensity}
                      onChange={(e) => setDrawDensity(Math.max(16, Math.min(300, Number(e.target.value) || 120)))}
                      style={{ width: "72px" }}
                    />
                    <span style={{ minWidth: "24px", fontSize: "11px" }}>{drawDensity}</span>
                  </label>
                  <button
                    type="button"
                    title="Smooth all unfrozen (unpinned) hair strands"
                    onClick={() => {
                      setBrushingActive(false);
                      hairGroomDirtyRef.current = true;
                      commitHairBrush({
                        nx: 0.5,
                        ny: 0.5,
                        prevNx: 0.5,
                        prevNy: 0.5,
                        radius: brushRadius,
                        strength: brushStrength,
                        tool: brushTool,
                        smoothAll: true,
                        seq: ++brushSeqRef.current,
                      });
                    }}
                  >
                    Smooth All
                  </button>
                  <button
                    type="button"
                    title="Undo last hair brush stroke"
                    onClick={() => {
                      setBrushingActive(false);
                      commitHairBrush({
                        nx: 0.5,
                        ny: 0.5,
                        prevNx: 0.5,
                        prevNy: 0.5,
                        radius: brushRadius,
                        strength: brushStrength,
                        tool: brushTool,
                        undoStroke: true,
                        seq: ++brushSeqRef.current,
                      });
                    }}
                  >
                    Undo
                  </button>
                  <button
                    type="button"
                    className={livePhysics ? "chosen" : ""}
                    onClick={() => {
                      const next = !livePhysics;
                      setLivePhysics(next);
                      if (!next && hairGroomDirtyRef.current) {
                        finishHairStroke();
                      }
                    }}
                    title="Continuously run ADMM hair physics in the viewport"
                  >
                    Live Physics
                  </button>
                  {renderer === "OmniverseRTX" && (
                    <button
                      type="button"
                      className={nativePopup ? "chosen" : ""}
                      onClick={() => setNativePopup((v) => !v)}
                      title="Present Omniverse RTX frames directly in a zero-copy native D3D11 CUDA pop-up window"
                    >
                      Native Pop-up
                    </button>
                  )}
                  <button
                    type="button"
                    className={showPins || brushTool === "pin" || brushTool === "unpin" ? "chosen" : ""}
                    onClick={() => setShowPins((v) => !v)}
                    title="Show or hide pinned strand markers (always shown while Pin or Unpin is selected)"
                  >
                    {pinnedCount > 0 ? `Pins (${pinnedCount})` : "Show Pins"}
                  </button>
                  {pinnedCount > 0 && (
                    <button
                      type="button"
                      title="Unpin all strands"
                      onClick={() => {
                        setBrushingActive(false);
                        setPinnedCount(0);
                        setHairBrush({
                          nx: 0.5,
                          ny: 0.5,
                          prevNx: 0.5,
                          prevNy: 0.5,
                          radius: brushRadius,
                          strength: brushStrength,
                          tool: brushTool,
                          clearPins: true,
                          seq: ++brushSeqRef.current,
                        });
                      }}
                    >
                      Clear Pins
                    </button>
                  )}
                </>
              )}
              <button
                type="button"
                disabled={!isTauri()}
                title="Reset interactive hair pose back to simulated rest state"
                onClick={async () => {
                  if (!isTauri()) return;
                  try {
                    await invoke("usd_request", { request: { operation: "reset_hair" } });
                  } catch {
                    // ignore
                  }
                  const resetNid = activeHairNodeIdRef.current || graphTargetNodeIdRef.current;
                  if (resetNid && onCommitHairGroomRef.current) {
                    onCommitHairGroomRef.current(resetNid, {});
                  }
                  setRevision((r) => r + 1);
                }}
              >
                Reset hair
              </button>
            </div>
          )}
          <div className="viewport-control-group">
            <button
              type="button"
              disabled={!path || !capabilities?.viewport}
              title="Jump to start frame"
              onClick={() => {
                setPlaying(false);
      setSimulating(false);
                setTime(playStart);
              }}
            >
              ⏮
            </button>
            <button
              type="button"
              disabled={!path || !capabilities?.viewport}
              title="Previous frame"
              onClick={() => {
                setPlaying(false);
      setSimulating(false);
                setTime((t) => t - 1);
              }}
            >
              ◀
            </button>
            <button
              type="button"
              disabled={!path || !capabilities?.viewport}
              className={playing ? "chosen" : ""}
              title={playing ? "Pause timeline preview" : "Play cached timeline preview (does not run simulation)"}
              onClick={() => {
                setSimulating(false);
                if (!playing && (time < playStart || time > playEnd)) {
                  setTime(playStart);
                }
                setPlaying((p) => !p);
              }}
            >
              {playing ? "⏸" : "▶"}
            </button>
            {hasCacheEditInGraph && (
              <button
                type="button"
                disabled={!path || !capabilities?.viewport}
                className={simulating ? "chosen" : ""}
                style={
                  simulating
                    ? {
                        background: "rgba(16,185,129,0.28)",
                        borderColor: "rgba(52,211,153,0.7)",
                        color: "#6ee7b7",
                      }
                    : undefined
                }
                title={
                  simulating
                    ? "Stop cloth simulation"
                    : "Simulate cloth forward from the current frame on the main viewport (caches each frame for Play)"
                }
                onClick={() => {
                  if (simulating) {
                    setSimulating(false);
                    setSimSingleStepFrame(null);
                    return;
                  }
                  setPlaying(false);
                  setClothLivePhysics(false);
                  setSimSingleStepFrame(null);
                  setSimSession((prev) => ({
                    id: (prev?.id ?? 0) + 1,
                    originFrame: time,
                  }));
                  setSimulating(true);
                }}
              >
                {simulating ? "⏹ Sim" : "Sim"}
              </button>
            )}
            <button
              type="button"
              disabled={!path || !capabilities?.viewport}
              title="Next frame"
              onClick={() => {
                setPlaying(false);
      setSimulating(false);
                setTime((t) => t + 1);
              }}
            >
              ▶|
            </button>
            <input
              type="range"
              aria-label="Timeline scrubber"
              title="Drag to preview a USD time code within the playback range."
              disabled={!path || !capabilities?.viewport}
              min={playStart}
              max={Math.max(playStart, playEnd)}
              step={1}
              value={Math.max(playStart, Math.min(playEnd, time))}
              onChange={(e) => {
                setPlaying(false);
      setSimulating(false);
                setTime(Number(e.target.value));
              }}
              style={{ width: "88px" }}
            />
            <label title="Current USD time code">
              Time
              <NumberInput
                aria-label="USD time code"
                step={1}
                value={time}
                onChange={(e) => {
                  const value = Number(e.target.value);
                  if (Number.isFinite(value)) {
                    setPlaying(false);
      setSimulating(false);
                    setTime(value);
                  }
                }}
              />
            </label>
            <NumberInput
              aria-label="Playback start frame"
              title="Playback start frame"
              step={1}
              value={playStart}
              onChange={(e) => {
                const v = Math.round(Number(e.target.value));
                if (Number.isFinite(v)) {
                  setPlayStart(v);
                  if (v > playEnd) setPlayEnd(v);
                }
              }}
              style={{ width: "44px" }}
            />
            <span style={{ opacity: 0.5, fontSize: "11px" }}>–</span>
            <NumberInput
              aria-label="Playback end frame"
              title="Playback end frame"
              step={1}
              value={playEnd}
              onChange={(e) => {
                const v = Math.round(Number(e.target.value));
                if (Number.isFinite(v) && v >= playStart) setPlayEnd(v);
              }}
              style={{ width: "44px" }}
            />
            <button
              type="button"
              className={playLoop ? "chosen" : ""}
              title={playLoop ? "Loop playback enabled" : "Loop playback disabled"}
              onClick={() => setPlayLoop((l) => !l)}
            >
              Loop
            </button>
          </div>
          <select
            aria-label="Renderer"
            title="Choose the renderer used for this viewport. Available options depend on the installed runtime."
            disabled={!capabilities?.viewport}
            value={renderer}
            onChange={(e) => {
              const next = e.target.value;
              if (next === renderer) return;
              if (next === "OmniverseRTX") {
                setDrawMode("shaded");
              }
              setRenderer(next);
              setRevision((r) => r + 1);
              onViewportSettingsChange?.({ renderer: next });
            }}
          >
            <option value="" disabled>
              {capabilities?.viewport
                ? "Select renderer"
                : "Imaging unavailable"}
            </option>
            {capabilities?.renderers.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
          {renderer === "OmniverseRTX" && (
            <select
              aria-label="NVIDIA render mode"
              title="Choose Real-Time Path Tracing for interactive navigation or Path Tracing for progressive rendering."
              value={ovrtxMode}
              onChange={(event) => {
                const next = event.target.value as OvrtxMode;
                if (next === ovrtxMode) return;
                setOvrtxMode(next);
                onViewportSettingsChange?.({ ovrtxMode: next });
              }}
            >
              <option value="realtime">Real-Time Path Tracing</option>
              <option value="pathTracing">Path Tracing</option>
            </select>
          )}
          <button
            disabled={!isTauri()}
            title="Re-probe OpenUSD/GPU capabilities, refresh available renderers, and reconnect if a render worker stopped"
            onClick={() => {
              setRetry((r) => r + 1);
              setRevision((r) => r + 1);
            }}
          >
            Refresh renderers
          </button>
        </div>
        <div className="render-options">
          {renderer !== "OmniverseRTX" && (
            <>
              <select
                aria-label="USD geometry purpose"
                value={purpose}
                onChange={(e) => setPurpose(e.target.value as "render" | "proxy" | "both")}
                title="USD purpose to display in Hydra viewport (Proxy is fastest for large scenes)"
              >
                <option value="render">Purpose: Render</option>
                <option value="proxy">Purpose: Proxy</option>
                <option value="both">Purpose: Both</option>
              </select>
              <select
                aria-label="Subdivision complexity"
                value={complexity}
                onChange={(e) => setComplexity(e.target.value as "low" | "medium" | "high")}
                title="Hydra subdivision refinement complexity"
              >
                <option value="low">Detail: Low</option>
                <option value="medium">Detail: Med</option>
                <option value="high">Detail: High</option>
              </select>
            </>
          )}
          <select
            aria-label="Viewport draw mode"
            value={renderer === "OmniverseRTX" ? "shaded" : drawMode}
            onChange={(e) => {
              const next = e.target.value as "shaded" | "solid" | "wireframe" | "points" | "bounds";
              if (next !== "shaded" && renderer === "OmniverseRTX") {
                const stormId =
                  capabilities?.renderers.find(
                    (r) => r.id === "HdStormRendererPlugin" || r.name === "Storm",
                  )?.id || "";
                if (!stormId) return;
                setDrawMode(next);
                setRenderer(stormId);
                setRevision((r) => r + 1);
                onViewportSettingsChange?.({ renderer: stormId });
                return;
              }
              setDrawMode(next);
            }}
            title="Viewport draw mode (Solid, Wireframe, Points, or Bounds use Storm without materials)"
          >
            <option value="shaded">Draw: Shaded</option>
            <option value="solid">Draw: Solid</option>
            <option value="wireframe">Draw: Wireframe</option>
            <option value="points">Draw: Points</option>
            <option value="bounds">Draw: Bounds</option>
          </select>
          <button
            type="button"
            className={hybrid.enabled ? "chosen" : ""}
            disabled={!frame}
            title="Hybrid demo view: blend Beauty, Clay (RTX path-traced or Storm), and antialiased Storm Wireframe"
            onClick={() => {
              const nextEnabled = !hybrid.enabled;
              setHybrid((h) => ({ ...h, enabled: nextEnabled, playing: false }));
              if (nextEnabled && !sceneMode) {
                switchToSceneMode();
              }
              if (!nextEnabled) {
                hybridCaptureGenRef.current += 1;
                setHybridBusy(false);
                setHybridRefineSpp(null);
                setHybridCapturedCamKey(null);
              }
            }}
          >
            {hybridBusy ? "Hybrid..." : "Hybrid"}
          </button>
          <button
            type="button"
            aria-label="Camera projection"
            className={camera.projection === "orthographic" ? "chosen" : ""}
            onClick={toggleProjection}
            title="Toggle Perspective / Orthographic projection (Shortcut: 5 in Scene mode)"
          >
            {camera.projection === "orthographic" ? "Ortho" : "Persp"}
          </button>
          <select
            aria-label="Viewport view preset"
            value={activePresetId}
            onChange={(e) => {
              const next = e.target.value;
              if (next !== "custom") {
                applyViewPreset(next as (typeof VIEW_PRESETS)[number]["id"]);
              }
            }}
            title="Switch to 3/4 Perspective or axis-aligned Orthographic view (Shortcuts in Scene mode: 1 Front, Ctrl+1 Back, 3 Right, Ctrl+3 Left, 7 Top, Ctrl+7 Bottom, 9 Opposite, 0 Persp)"
          >
            {activePresetId === "custom" && (
              <option value="custom" disabled>
                View: {camera.projection === "orthographic" ? "Custom (Ortho)" : "Custom"}
              </option>
            )}
            <option value="persp">View: 3/4 Persp</option>
            <option value="front">View: Front (Ortho)</option>
            <option value="back">View: Back (Ortho)</option>
            <option value="right">View: Right (Ortho)</option>
            <option value="left">View: Left (Ortho)</option>
            <option value="top">View: Top (Ortho)</option>
            <option value="bottom">View: Bottom (Ortho)</option>
          </select>
          <select
            aria-label="View up axis"
            value={upAxis}
            onChange={(e) => {
              const next = e.target.value as "Y" | "Z";
              setUpAxis(next);
              onViewportSettingsChange?.({ upAxis: next });
            }}
            title="Viewport display Up axis (does not modify source USD)"
          >
            <option value="Y">Up: Y</option>
            <option value="Z">Up: Z</option>
          </select>
        </div>
        {previewControls}
      </div>
      <div className="viewport-caption">
        <span>
          {sceneMode
            ? "Drag to orbit · Shift/right-drag to pan · 1/3/7/5 ortho views · Right-click for menu · Ctrl+right-drag or scroll to dolly · Ctrl-click to pick"
            : "Graph mode · Ctrl-click to pick"}
          {" · Hold Ctrl+Shift to switch modes"}
        </span>
        {showBusyStatus ? (
          <span className="viewport-status-active">
            ● {activeStatus || "Preparing scene…"}
          </span>
        ) : null}
        {frame && !gizmoDragging ? (
          <span>
            {frame.updateKind ? `${frame.renderer === "OmniverseRTX" ? "RTX" : frame.renderer} (${frame.updateKind}) · ` : ""}
            {frame.width}×{frame.height} · {frame.upAxis} up{camera.projection === "orthographic" ? " · ortho" : ""} ·{" "}
            {frame.renderMs.toFixed(0)} ms render · {frame.captureMs.toFixed(0)}{" "}
            ms capture · {frame.roundTripMs.toFixed(0)} ms round trip
            {combMode && lastHairFrame?.hairSolveStats ? ` · last groom: ${lastHairFrame.hairSolveStats.guideStrands} guides / ${lastHairFrame.hairSolveStats.totalStrands} strands${lastHairFrame.hairSolveStats.fullSolveStrands ? ` · full solve on ${lastHairFrame.hairSolveStats.fullSolveStrands}` : ""}` : ""}
            {combMode && typeof lastHairFrame?.hairSimMs === "number" ? ` · ${lastHairFrame.hairSimMs.toFixed(0)} ms groom solve and deformation` : ""}
            {combMode && typeof lastHairFrame?.hairUploadMs === "number" ? ` · ${lastHairFrame.hairUploadMs.toFixed(1)} ms RTX hair point upload` : ""}
            {combMode && typeof lastHairFrame?.hairSolveStats?.guideSolveGpuMs === "number" ? ` · ${lastHairFrame.hairSolveStats.guideSolveGpuMs.toFixed(1)} ms GPU guide solve` : ""}
            {combMode && typeof lastHairFrame?.hairSolveStats?.followerGpuMs === "number" ? ` · ${lastHairFrame.hairSolveStats.followerGpuMs.toFixed(1)} ms GPU follower reconstruction` : ""}
            {combMode && typeof lastHairFrame?.groomEncodeMs === "number" ? ` · ${lastHairFrame.groomEncodeMs.toFixed(0)} ms last groom encoding` : ""}
            {combMode && typeof lastHairFrame?.groomCommitMs === "number" ? ` · ${lastHairFrame.groomCommitMs.toFixed(0)} ms last groom commit round trip` : ""}
            {frame.raySamples?` · ${frame.raySamples.current}/${frame.raySamples.target} samples`:""}{!frame.converged ? " · refining" : ""}
            {frame.materialMode ? ` · ${frame.materialMode} shading` : ""}
            {frame.interactive ? " · interactive preview" : ""}
            {frame.graphStats
              ? ` · ${frame.graphStats.uniqueSourceAssets} source asset(s) · ${frame.graphStats.prototypes} USD prototype(s)`
              : ""}
          </span>
        ) : null}
        {frame && !gizmoDragging && frame.renderer === "OmniverseRTX" && frame.rtxFullCompileReason ? (
          <span
            role="status"
            title={`Full RTX populate count: ${frame.rtxFullCompileCount ?? 0}. Reason: ${frame.rtxFullCompileReason}`}
            style={{
              fontSize: 11,
              padding: "2px 8px",
              borderRadius: 6,
              background: frame.rtxFullCompile ? "rgba(245, 158, 11, 0.2)" : "rgba(148, 163, 184, 0.12)",
              border: frame.rtxFullCompile ? "1px solid rgba(245, 158, 11, 0.55)" : "1px solid rgba(148, 163, 184, 0.25)",
              color: frame.rtxFullCompile ? "#fcd34d" : "#9fb3b0",
              maxWidth: "100%",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            {frame.rtxFullCompile ? "⚠ Full RTX compile" : "Last full RTX"} #{frame.rtxFullCompileCount ?? 1}: {frame.rtxFullCompileReason}
          </span>
        ) : null}
        {!!frame?.selectionInfo?.materialCount && <span role="status">{frame.selectionInfo.meshCount ? `${frame.selectionInfo.meshCount} mesh${frame.selectionInfo.meshCount === 1 ? "" : "es"} highlighted for the selected material` : "No meshes use this material"}</span>}
        {frame?.warnings?.map((warning) => (
          <span className="viewport-warning" role="status" key={warning}>
            {warning}
          </span>
        ))}
        {!!frame?.missingAssets?.length && (
          <details className="asset-warnings">
            <summary>Missing assets ({frame.missingAssets.length})</summary>
            <ul>
              {frame.missingAssets.map((asset) => (
                <li key={asset.path}>{asset.path}</li>
              ))}
            </ul>
            <p>
              Restore the referenced files, then Reload. No paths were changed.
            </p>
          </details>
        )}
        {error && renderer === "OmniverseRTX" && !clothPopupOpen && !hairPopupOpen && (
          <div className="viewport-render-error">
            <span role="alert">
              {error.includes("NVIDIA RTX timed out") ? "RTX preview timed out." : "RTX preview failed."}
              {frame && " Showing the last completed frame."}
            </span>
            <button onClick={() => {
              setError("");
              setRevision((value) => value + 1);
            }}>Retry preview</button>
            <details>
              <summary>View details</summary>
              <span className="viewport-error">{error}</span>
            </details>
          </div>
        )}
        {error && renderer !== "OmniverseRTX" && (
          <span className="viewport-error" role="alert">
            {error}
          </span>
        )}
      </div>
    </>
  );
}
