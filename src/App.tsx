import { useFloatingWindow } from "./useFloatingWindow";
import { CanvasReferenceContext, PrimBrowserGraphContext, useCanvasReferencePicker } from "./CanvasReferencePicker";
import { MarvelousDesignerInspector } from "./MarvelousDesignerInspector";
import { ZBrushInspector } from "./ZBrushInspector";
import { SubstancePainterInspector } from "./SubstancePainterInspector";
import { FogInspector } from "./FogInspector";
import { OutputInspector, DEFAULT_OUTPUT_SETTINGS, type OutputSettings, type RenderOutputResult } from "./OutputInspector";
import {
  compositeHybridPasses,
  DEFAULT_HYBRID_SETTINGS,
  type HybridDot,
  type HybridSettings,
} from "./hybridCompositor";
import { MagiInspector, DEFAULT_MAGI_SETTINGS, type MagiJob, type MagiRun } from "./MagiInspector";
import { ComfyOutputPreview, ComfyUIInspector, DEFAULT_COMFY_API_URL, isComfyJobActive, type ComfyJob, type ComfyRun } from "./ComfyUIInspector";
import { FramingGateOverlay, findDownstreamOutputs } from "./FramingGateOverlay";
import { SceneCameraOverrides } from "./SceneCameraOverrides";
import { BackdropCameraAlignment, withBackdropGizmoPivot } from "./BackdropCameraAlignment";
import { BackdropProjectionShapes } from "./BackdropProjectionShapes";
import { defaultPoseRigUiState, type PoseEditing, type PoseRigUiState } from "./PoseViewportEditor";
import {InspectorHint} from "./InspectorHint";
import {HdriInspector} from "./HdriInspector";
import {PostFxInspector} from "./PostFxInspector";
import {NumberInput} from "./NumberInput";
import {OperationProgress} from "./OperationProgress";
import {
  createContext,
  lazy,
  memo,
  Suspense,
  useContext,
  useEffect,
  useCallback,
  useMemo,
  useRef,
  useState,
} from "react";
import {ProjectHistory,historyShortcut} from "./projectHistory";
import {SceneOverview} from "./SceneOverview";
import { ProjectVariablesPanel, SourceVariablesPanel, useLinkedProjectVariables } from "./ProjectVariables";
import { SourceReplaceInspector } from "./SourceReplaceInspector";
const DependencyTable = lazy(() => import("./DependencyTable").then((m) => ({ default: m.DependencyTable })));
import {
  recordHandoff,
  recordNativeCreation,
  recordManualBaseline,
  recordPublication,
  recordLiveAdjustment,
  mergeDiscoveredInputs,
  mergeUsdDiscovery,
  fileKey,
  graphPreview,
  defaultCacheEditSettings,
  defaultHairSettings,
  defaultCharacterSettings,
  defaultMaterialX,
  identityTransform,
  defaultScatter,
  defaultPostFx,
  defaultFog,
  registerFiles,
  referencedBy,
  editNodeData,
  expandProject,
  storeProject,
  type Data,
  type CacheEditLayer,
  type StageNode,
  type Dependency,
  isProjectSource,
  proceduralParameters,
  type ProceduralGraph,
  type ProjectVariable,
  type StoredProject,
  type Transform,
  type ViewportCamera,
  type ViewportSettings,
} from "./fileRegistry";
import type { FabDropOutcome, MegascansAssetSummary } from "./MegascansPanel";
const MegascansPanel = lazy(() => import("./MegascansPanel").then((m) => ({ default: m.MegascansPanel })));
import { appendLinkedSource, detachNodeFromEdges, extractBranch, groupOutputs, insertExistingNodeOnEdge, insertToolbarNode, isMediaNode, toolbarOperations, type DropTarget } from "./graphInsertion";
import { comfyCanvasOutput, previewTarget, sceneHierarchyKey } from "./previewTarget";
import { NativeViewport, type TransformEditScope } from "./NativeViewport";
import { snapJointAttachmentPivotToOrbit } from "./TransformGizmo";
import { AnimationInspector, MotionPluginSettings } from "./AnimationInspector";
import { ApplicationCatalogProvider, ApplicationSettings, useApplicationCatalog } from "./applicationProfiles";
import { defaultEditScope } from "./profilePolicy";
import { NativeProjectPanel } from "./NativeProjectPanel";
const ProceduralEditor = lazy(() => import("./ProceduralEditor").then((m) => ({ default: m.ProceduralEditor })));
const MaterialXPanel = lazy(() => import("./MaterialXPanel").then((m) => ({ default: m.MaterialXPanel })));
import { DeleteInspector } from "./DeleteInspector";
import { MaterialBindingInspector } from "./MaterialBindingInspector";
import { LightInspector } from "./LightInspector";
const HairInspector = lazy(() => import("./HairInspector").then((m) => ({ default: m.HairInspector })));
const FurInspector = lazy(() => import("./FurInspector").then((m) => ({ default: m.FurInspector })));
import type { FurPaintState } from "./FurInspector";
import { defaultEyebrowSettings, defaultEyelashSettings, defaultFurSettings } from "./fileRegistry";
import type { HairSplineTool } from "./HairInspector";
import { SplineGroomPopup, type SplineGroomTab } from "./SplineGroomPopup";
const CacheEditInspector = lazy(() => import("./CacheEditInspector").then((m) => ({ default: m.CacheEditInspector })));
const PoseInspector = lazy(() => import("./PoseInspector").then((m) => ({ default: m.PoseInspector })));
const MetahumanInspector = lazy(() => import("./MetahumanInspector").then(m => ({default:m.MetahumanInspector})));
const GlobalSkinInspector = lazy(() => import("./GlobalSkinInspector").then(m => ({default:m.GlobalSkinInspector})));
const CharacterInspector = lazy(() => import("./CharacterInspector").then((m) => ({ default: m.CharacterInspector })));
import { CharacterExplodedOverlay } from "./CharacterExplodedOverlay";
const BlenderInspector = lazy(() => import("./BlenderInspector").then((m) => ({ default: m.BlenderInspector })));
import { TransformInspector } from "./TransformInspector";
import { GroupInspector } from "./GroupInspector";
import { applyDownstreamPathRemap, planDownstreamPathRemap } from "./downstreamPathRemap";
import { RestructureInspector } from "./RestructureInspector";
import { InstancerInspector } from "./InstancerInspector";
import { defaultInstancer, type InstancerSettings } from "./fileRegistry";
import { ScatterInspector } from "./ScatterInspector";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  ReactFlow,
  Background,
  Controls,
  Handle,
  Position,
  addEdge,
  applyNodeChanges,
  applyEdgeChanges,
  useNodesState,
  useEdgesState,
  type NodeProps,
  type Edge,
  type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import "./App.css";
import "./Inspector.css";
const LAST_PROJECT_STORAGE_KEY = "sublayer.lastProjectPath";
const seed: StageNode[] = [
  {
    id: "source",
    type: "stage",
    position: { x: 80, y: 140 },
    data: {
      label: "Source stage",
      path: "",
      operation: "source",
      app: "",
      axis: "preserve",
      frontAxis: "preserve",
      scale: 1,
      nativeProject: "",
      publishedPath: "",
    },
  },
];
const THEME_STORAGE_KEY = "sublayer-theme";
const THEMES: Record<string, { label: string; vars: Record<string, string> }> = {
  forest: {
    label: "Forest Slate",
    vars: {
      "--bg-app": "#101719",
      "--bg-header": "#141e22",
      "--bg-sidebar": "#152025",
      "--bg-control": "#1b292e",
      "--bg-control-muted": "#162024",
      "--bg-card": "#19282deb",
      "--bg-canvas-center": "#263638",
      "--bg-canvas-mid": "#142024",
      "--bg-canvas-edge": "#10191d",
      "--border-subtle": "#2b383c",
      "--border-strong": "#34454b",
      "--accent": "#9fe2b6",
      "--accent-soft": "#213a34",
      "--accent-border": "#66a587",
      "--accent-text": "#ccf5d9",
    },
  },
  obsidian: {
    label: "Obsidian",
    vars: {
      "--bg-app": "#111214",
      "--bg-header": "#16181b",
      "--bg-sidebar": "#17191d",
      "--bg-control": "#1e2126",
      "--bg-control-muted": "#191b1f",
      "--bg-card": "#1c1f24eb",
      "--bg-canvas-center": "#282c34",
      "--bg-canvas-mid": "#17191e",
      "--bg-canvas-edge": "#111317",
      "--border-subtle": "#2a2e35",
      "--border-strong": "#373c45",
      "--accent": "#93c5fd",
      "--accent-soft": "#1e2c3f",
      "--accent-border": "#5b89c4",
      "--accent-text": "#dbeafe",
    },
  },
  indigo: {
    label: "Midnight Indigo",
    vars: {
      "--bg-app": "#0e121b",
      "--bg-header": "#131926",
      "--bg-sidebar": "#141b29",
      "--bg-control": "#1a2335",
      "--bg-control-muted": "#151d2b",
      "--bg-card": "#182133eb",
      "--bg-canvas-center": "#24304a",
      "--bg-canvas-mid": "#141b2b",
      "--bg-canvas-edge": "#0e131e",
      "--border-subtle": "#27324a",
      "--border-strong": "#334261",
      "--accent": "#7dd3fc",
      "--accent-soft": "#1b2f45",
      "--accent-border": "#4f8eb8",
      "--accent-text": "#d6f0ff",
    },
  },
  graphite: {
    label: "Warm Graphite",
    vars: {
      "--bg-app": "#141210",
      "--bg-header": "#1b1815",
      "--bg-sidebar": "#1d1916",
      "--bg-control": "#26211d",
      "--bg-control-muted": "#1f1b18",
      "--bg-card": "#241f1beb",
      "--bg-canvas-center": "#342c26",
      "--bg-canvas-mid": "#1d1815",
      "--bg-canvas-edge": "#14110f",
      "--border-subtle": "#362f29",
      "--border-strong": "#473e36",
      "--accent": "#f6c478",
      "--accent-soft": "#382c1d",
      "--accent-border": "#b5894b",
      "--accent-text": "#fde6bd",
    },
  },
  plum: {
    label: "Deep Plum",
    vars: {
      "--bg-app": "#131018",
      "--bg-header": "#191521",
      "--bg-sidebar": "#1b1624",
      "--bg-control": "#241d30",
      "--bg-control-muted": "#1d1826",
      "--bg-card": "#221b2eeb",
      "--bg-canvas-center": "#322742",
      "--bg-canvas-mid": "#1b1525",
      "--bg-canvas-edge": "#120e19",
      "--border-subtle": "#342a45",
      "--border-strong": "#433659",
      "--accent": "#c4b5fd",
      "--accent-soft": "#2d2345",
      "--accent-border": "#7f69b8",
      "--accent-text": "#e9e2ff",
    },
  },
  nordic: {
    label: "Nordic Teal",
    vars: {
      "--bg-app": "#0d1619",
      "--bg-header": "#111e23",
      "--bg-sidebar": "#122026",
      "--bg-control": "#172a31",
      "--bg-control-muted": "#132228",
      "--bg-card": "#15272eeb",
      "--bg-canvas-center": "#1d3840",
      "--bg-canvas-mid": "#112026",
      "--bg-canvas-edge": "#0c161a",
      "--border-subtle": "#243b42",
      "--border-strong": "#2f4d57",
      "--accent": "#6ee7d8",
      "--accent-soft": "#16383b",
      "--accent-border": "#469c97",
      "--accent-text": "#ccfbf4",
    },
  },
  coastal: {
    label: "Coastal Blue",
    vars: {
      "--bg-app": "#0c1721",
      "--bg-header": "#10212e",
      "--bg-sidebar": "#132532",
      "--bg-control": "#192f41",
      "--bg-control-muted": "#142635",
      "--bg-card": "#182c3aeb",
      "--bg-canvas-center": "#254967",
      "--bg-canvas-mid": "#132938",
      "--bg-canvas-edge": "#0b1721",
      "--border-subtle": "#2b4153",
      "--border-strong": "#395a71",
      "--accent": "#82c6ff",
      "--accent-soft": "#193b54",
      "--accent-border": "#538eb9",
      "--accent-text": "#d8efff",
    },
  },
  ember: {
    label: "Ember Copper",
    vars: {
      "--bg-app": "#191310",
      "--bg-header": "#241914",
      "--bg-sidebar": "#281d17",
      "--bg-control": "#36251d",
      "--bg-control-muted": "#2a1d17",
      "--bg-card": "#31221beb",
      "--bg-canvas-center": "#4b3023",
      "--bg-canvas-mid": "#281b15",
      "--bg-canvas-edge": "#17110e",
      "--border-subtle": "#483126",
      "--border-strong": "#674536",
      "--accent": "#ffaf83",
      "--accent-soft": "#482b21",
      "--accent-border": "#a46446",
      "--accent-text": "#ffe6d8",
    },
  },
  orchid: {
    label: "Orchid Night",
    vars: {
      "--bg-app": "#19111a",
      "--bg-header": "#221724",
      "--bg-sidebar": "#271a2a",
      "--bg-control": "#352338",
      "--bg-control-muted": "#2a1c2d",
      "--bg-card": "#302034eb",
      "--bg-canvas-center": "#482b48",
      "--bg-canvas-mid": "#291b2b",
      "--bg-canvas-edge": "#180f19",
      "--border-subtle": "#452d49",
      "--border-strong": "#604163",
      "--accent": "#f4a5de",
      "--accent-soft": "#462644",
      "--accent-border": "#a35d92",
      "--accent-text": "#ffe1f7",
    },
  },
  moss: {
    label: "Moss and Brass",
    vars: {
      "--bg-app": "#15170f",
      "--bg-header": "#1d2115",
      "--bg-sidebar": "#222619",
      "--bg-control": "#2b311e",
      "--bg-control-muted": "#242919",
      "--bg-card": "#292f1deb",
      "--bg-canvas-center": "#3c4729",
      "--bg-canvas-mid": "#222818",
      "--bg-canvas-edge": "#14170f",
      "--border-subtle": "#383f29",
      "--border-strong": "#505b37",
      "--accent": "#e1d083",
      "--accent-soft": "#39361e",
      "--accent-border": "#8e8145",
      "--accent-text": "#fcf3cf",
    },
  },
};

function applyTheme(id: string) {
  const theme = THEMES[id] || THEMES.indigo;
  const root = document.documentElement.style;
  for (const [k, v] of Object.entries(theme.vars)) {
    root.setProperty(k, v);
  }
}

function CameraNumberInput({
  value,
  step,
  min,
  max,
  onCommit,
  style,
}: {
  value: number;
  step: number;
  min?: number;
  max?: number;
  onCommit: (value: number) => void;
  style: React.CSSProperties;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = (raw: string) => {
    const parsed = Number(raw);
    if (raw.trim() !== "" && Number.isFinite(parsed)) {
      let next = parsed;
      if (min !== undefined) next = Math.max(min, next);
      if (max !== undefined) next = Math.min(max, next);
      onCommit(next);
    }
    setDraft(null);
  };
  return (
    <input
      type="number"
      step={step}
      value={draft !== null ? draft : Number.isFinite(value) ? String(value) : "0"}
      onFocus={() => setDraft(Number.isFinite(value) ? String(value) : "0")}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        const parsed = Number(raw);
        if (
          raw.trim() !== "" &&
          Number.isFinite(parsed) &&
          (min === undefined || parsed >= min) &&
          (max === undefined || parsed <= max)
        ) {
          onCommit(parsed);
        }
      }}
      onBlur={(e) => commit(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          commit(e.currentTarget.value);
          e.currentTarget.blur();
        } else if (e.key === "Escape") {
          setDraft(null);
          e.currentTarget.blur();
        }
      }}
      style={style}
    />
  );
}

type NodeCompileTiming = { ms: number; cached?: boolean; lastCompileMs?: number; diskCacheMissing?: boolean };

function formatCompileDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "";
  if (ms < 1) return "<1ms";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = ms / 1000;
  if (sec < 10) return `${sec.toFixed(1)}s`;
  const totalSec = Math.round(sec);
  if (totalSec < 60) return `${totalSec}s`;
  const mins = Math.floor(totalSec / 60);
  const rem = totalSec % 60;
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

const NodeTimingsContext = createContext<Record<string, NodeCompileTiming>>({});

const PinContext = createContext<{
  pinnedId: string | null;
  toggle: (id: string) => void;
}>({ pinnedId: null, toggle: () => {} });
const Card = memo(function Card({ id, data, selected }: NodeProps<StageNode>) {
  const pin = useContext(PinContext);
  const timing = useContext(NodeTimingsContext)[id];
  const pinned = pin.pinnedId === id;
  return (
    <div
      data-node-type={data.operation}
      data-pinned={pinned ? "true" : undefined}
      data-disk-cached={data.diskCachePath ? (timing?.diskCacheMissing ? "missing" : "true") : undefined}
      className={"card " + (selected ? "selected" : "")}
    >
      {!isMediaNode(data.operation) && data.operation !== "backgroundPlane" && <Handle type="target" position={Position.Left} />}
      <div className="card-header">
        <span className="card-kind">
          <span className="card-dot" aria-hidden="true" />
          {data.operation === "magi2" ? "MAGI-2" : data.operation === "comfyui" ? "ComfyUI" : `USD / ${data.operation.toUpperCase()}`}
        </span>
        {!isMediaNode(data.operation) && <button
          className="pin-toggle nodrag nopan"
          aria-label={`${pinned ? "Unpin" : "Pin"} ${data.label} output`}
          aria-pressed={pinned}
          title={pinned ? "Pinned to viewport (click to unpin)" : "Pin background preview to this node"}
          onClick={(e) => {
            e.stopPropagation();
            pin.toggle(id);
          }}
        >
          {pinned ? "●" : "○"}
        </button>}
      </div>
      <div className="card-body">
        <strong>{data.label}</strong>
        <p>
          {data.operation === "magi2"
            ? data.magiFirstFramePath?.split(/[\\/]/).pop() || "Text to video"
            : data.operation === "comfyui"
            ? data.comfyWorkflowPath?.split(/[\\/]/).pop() || "No workflow linked"
            : ["delete", "scatter", "instancer", "transform", "group", "output", "assetOverride", "materialx", "material_bind", "globalskin", "light", "hdri", "fog", "postfx", "hair", "fur", "cache_edit", "pose", "animation", "character"].includes(data.operation)
            ? "Combined USD inputs"
            : data.operation === "blender"
              ? (data.nativeProject?.split(/[\\/]/).pop() || "No .blend linked")
              : data.operation === "substance_painter"
              ? (data.nativeProject?.split(/[\\/]/).pop() || "No .spp linked")
              : data.operation === "marvelous_designer"
              ? (data.nativeProject?.split(/[\\/]/).pop() || "No .zprj linked")
              : ["application", "substance_painter", "marvelous_designer"].includes(data.operation)
              ? data.nativeProject?.split(/[\\/]/).pop() || data.app || "No profile selected"
              : data.path.split(/[\\/]/).pop() || (data.operation === "backgroundPlane" ? "No image linked" : "No stage assigned")}
        </p>
      </div>
      <footer className="card-footer">
        <span className="card-footer-text">
        {data.operation === "blender"
          ? (data.nativeProject
              ? (() => {
                  const selSet = new Set(data.blenderSelections || []);
                  const objs = data.blenderObjects || [];
                  const cols = new Set<string>();
                  for (const o of objs) {
                    if (selSet.has(o.name)) {
                      for (const c of o.collections && o.collections.length > 0 ? o.collections : ["Scene Collection"]) {
                        cols.add(c);
                      }
                    }
                  }
                  return data.blenderGeometryNodeObject
                    ? `GN · ${data.blenderGeometryNodeObject}`
                    : objs.length > 0
                    ? (selSet.size > 0
                        ? `${cols.size} collection(s) · ${selSet.size} obj`
                        : `Ready to import · ${objs.length} obj`)
                    : `${selSet.size} objects · in memory`;
                })()
              : "No .blend linked")
          : ["application", "substance_painter", "marvelous_designer"].includes(data.operation)
          ? data.liveAdjustment
            ? `Applied · ${Array.isArray(data.liveAdjustment.report?.applied) ? data.liveAdjustment.report.applied.length : 0} edit(s)`
            : data.manualBaseline || data.nativeImport
              ? "Baseline ready · awaiting export"
              : data.handoff
                ? "Handoff ready"
                : data.applicationProfileId
                  ? "Needs handoff"
                  : "Choose profile"
          : data.operation === "transform"
          ? `XYZ scale ${(data.transform || identityTransform).scale.join(", ")}`
          : data.operation === "group"
          ? `${data.groupMode === "merge" ? "Merge /Scene" : `/${(data.groupName || "Group").trim() || "Group"}`} · scale ${(data.transform || identityTransform).scale.join(", ")}`
          : data.operation === "instancer"
          ? `${data.instancer?.instances.length || 0} manual instances`
          : data.operation === "scatter"
          ? `${(data.scatter || defaultScatter).count} instances · ${(data.scatter || defaultScatter).distribution}`
          : data.operation === "pose"
          ? `${(data.pose?.mappings || []).filter(r => r.enabled !== false && r.entryId).length} skeleton mappings`
          : data.operation === "character"
          ? `${(data.character?.animationOverrides || []).filter((r) => r.enabled).length} anim · ${(data.character?.skeletonBindings || []).filter((r) => r.enabled).length} skel · ${(data.character?.jointAttachments || []).filter((r) => r.enabled).length} joint`
          : data.operation === "fog"
          ? ((data.fog?.enabled ?? true) ? "Atmosphere / VDB shading" : "Fog bypassed")
          : data.operation === "postfx"
          ? (() => {
              const fx = { ...defaultPostFx, ...(data.postFx || {}) };
              const active = [
                fx.gradeEnabled && "Grade",
                fx.autoExposureEnabled && "AutoExp",
                fx.bloomEnabled && "Bloom",
                fx.chromabEnabled && "ChromAb",
                fx.vignetteEnabled && "Vignette",
                fx.filmGrainEnabled && "Grain",
              ].filter(Boolean);
              return active.length > 0 ? `${fx.tonemapOperator} · ${active.join(", ")}` : `${fx.tonemapOperator} · RTX PostFX`;
            })()
          : data.operation === "magi2"
            ? `${data.magiSettings?.duration ?? DEFAULT_MAGI_SETTINGS.duration} s · 1080p`
          : data.operation === "comfyui"
            ? data.comfyApiUrl || DEFAULT_COMFY_API_URL
          : data.operation === "output"
            ? "In-memory USD output"
            : `${data.axis} up · scale ${data.scale}`}
        </span>
        {data.diskCachePath && (
          <span
            className={"card-compile-time " + (timing?.diskCacheMissing ? "is-slow" : "is-cached")}
            title={
              timing?.diskCacheMissing
                ? `Disk cache file missing (${data.diskCachePath}); evaluating upstream nodes. Right-click to recache or release.`
                : `Disk cached: ${data.diskCachePath}`
            }
          >
            {timing?.diskCacheMissing ? "cache missing" : "disk cache"}
          </span>
        )}
        {timing && (
          <span
            className={"card-compile-time" + (timing.cached ? " is-cached" : timing.ms >= 5000 ? " is-slow" : "")}
            title={
              timing.cached
                ? timing.lastCompileMs !== undefined
                  ? `Cached (${formatCompileDuration(timing.ms)}) · last compile: ${formatCompileDuration(timing.lastCompileMs)}`
                  : `Cached (${formatCompileDuration(timing.ms)})`
                : `Last compile: ${formatCompileDuration(timing.ms)}`
            }
          >
            {timing.cached && timing.ms < 10 ? "cached" : formatCompileDuration(timing.ms)}
          </span>
        )}
      </footer>
      {!isMediaNode(data.operation) && <Handle type="source" position={Position.Right} />}
    </div>
  );
});
const nodeTypes = { stage: Card };
function Workspace() {
  const { catalog } = useApplicationCatalog();
  const [settingsTarget,setSettingsTarget]=useState({id:"",visit:0});
  const [nodeContextMenu, setNodeContextMenu] = useState<{ nodeId: string; x: number; y: number } | null>(null);
  const [edgeContextMenu, setEdgeContextMenu] = useState<{ edgeId: string; x: number; y: number } | null>(null);
  const [activeTab,setActiveTab]=useState<"canvas"|"applications">("canvas");
  const [nodes, setNodes] = useNodesState<StageNode>(seed);
  const [edges, setEdges] = useEdgesState<Edge>([]);
  const [nodeTimings, setNodeTimings] = useState<Record<string, NodeCompileTiming>>({});
  const [selected, select] = useState("source"),
    [status, setStatus] = useState("Ready"),
    [runtime, setRuntime] = useState("Checking OpenUSD…"),
    [busy, setBusy] = useState(false),
    [inspection, setInspection] = useState<unknown>(null);
  const [sceneMode, setSceneMode] = useState(false);
  const [canvasModeHeld, setCanvasModeHeld] = useState(false);
  useEffect(() => {
    const reset = () => setCanvasModeHeld(false);
    reset();
    if (activeTab !== "canvas") return;
    const onDown = (event: KeyboardEvent) => {
      if (event.repeat || (event.key !== "Control" && event.key !== "Shift") ||
        !event.ctrlKey || !event.shiftKey || event.altKey || event.metaKey ||
        (event.target instanceof Element &&
          event.target.closest('input, textarea, select, [contenteditable], [role="dialog"]'))) return;
      setCanvasModeHeld(true);
    };
    const onUp = (event: KeyboardEvent) => {
      if (!event.ctrlKey || !event.shiftKey) reset();
    };
    window.addEventListener("keydown", onDown, true);
    window.addEventListener("keyup", onUp, true);
    window.addEventListener("blur", reset);
    document.addEventListener("visibilitychange", reset);
    return () => {
      window.removeEventListener("keydown", onDown, true);
      window.removeEventListener("keyup", onUp, true);
      window.removeEventListener("blur", reset);
      document.removeEventListener("visibilitychange", reset);
    };
  }, [activeTab]);
  const [graphModeRequest,setGraphModeRequest]=useState(0);
  const [cameraModeRequest, setCameraModeRequest] = useState(0);
  const [viewportReloadRequest, setViewportReloadRequest] = useState<{ seq: number; nodeId?: string }>({ seq: 0 });
  const [pinnedNodeId, setPinnedNodeId] = useState<string | null>(null);
  const [viewportPrefs, setViewportPrefs] = useState<Omit<ViewportSettings, "pinnedNodeId">>({});
  const [proceduralGraph, setProceduralGraph] = useState<ProceduralGraph | null>(null);
  const [globalVariables, setGlobalVariables] = useState<ProjectVariable[]>([]);
  const [variableRefresh, setVariableRefresh] = useState(0);
  const [backendOutdated, setBackendOutdated] = useState(false);
  const reportStatus = useCallback((message: string) => {
    if (/command .*not found/i.test(message)) {
      setBackendOutdated(true);
      setStatus(
        "Warning: the running Rust backend is outdated. Copy project JSON if needed, then close the old window and relaunch the updated app.",
      );
    } else setStatus(message);
  }, []);
  const [operationProgress,setOperationProgress]=useState("");
  const [projectName,setProjectName]=useState("Untitled");
  const projectPathRef = useRef<string | null>(null);
  const [initialDesktopProjectId] = useState(() => crypto.randomUUID());
  const desktopProjectId = useRef(initialDesktopProjectId);
  const [dependencies, setDependencies] = useState<Dependency[]>([]);
  const [materialXEditorId,setMaterialXEditorId]=useState<string|null>(null);
  const proceduralWindow = useFloatingWindow(() => ({ x: 16, y: 62 }));
  const [proceduralEditorOpen, setProceduralEditorOpen] = useState(false);
  const [proceduralTabRequest, setProceduralTabRequest] = useState(0);
  const emptyProceduralGraph = useRef<ProceduralGraph>({ nodes: [], edges: [] }).current;
  const [materialXPrimDrop,setMaterialXPrimDrop]=useState<{primPath:string;seq:number}|null>(null);
  const [megascansOpen, setMegascansOpen] = useState(false);
  const [pendingFabDrops, setPendingFabDrops] = useState<Record<string, { nodeId: string; url: string; title: string }>>({});
  const pendingFabDropsRef = useRef(pendingFabDrops);
  pendingFabDropsRef.current = pendingFabDrops;
  const [overrideNodeId, setOverrideNodeId] = useState<string | null>(null);
  const [inspectorWidth, setInspectorWidth] = useState(310);
  const [outlinerWidth, setOutlinerWidth] = useState(250);
  const [resizingOutliner, setResizingOutliner] = useState(false);
  const [resizingInspector, setResizingInspector] = useState(false);
  const [viewportFrame, setViewportFrame] = useState(0);
  const [motionPluginRevision, setMotionPluginRevision] = useState(0);
  const [animationRange, setAnimationRange] = useState<[number, number]>([1, 48]);
  const [animationSelection, setAnimationSelection] = useState<{
    id: string | null;
    region?: { centre: [number, number, number]; size: [number, number, number] };
  }>({ id: null });
  const selectAnimationObject = useCallback((id: string | null, region?: {
    centre: [number, number, number]; size: [number, number, number];
  }) => setAnimationSelection({ id, region }), []);
  const [poseEditing,setPoseEditing] = useState<PoseEditing|null>(null);
  const [poseRigState, setPoseRigState] = useState<PoseRigUiState>(defaultPoseRigUiState);
  const updatePoseRigState = useCallback((patch: Partial<PoseRigUiState>) => {
    setPoseRigState((prev) => ({ ...prev, ...patch }));
  }, []);
  const [seekFrameRequest, setSeekFrameRequest] = useState<{ frame: number; seq: number } | null>(null);
  const [furPaint, setFurPaint] = useState<FurPaintState | null>(null);
  const [warpMatcherOpen, setWarpMatcherOpen] = useState(false);
  const [hairSplineTool, setHairSplineTool] = useState<HairSplineTool>(null);
  const [splineGroomPopup, setSplineGroomPopup] = useState<{ nodeId: string; tab: SplineGroomTab } | null>(null);
  const [furRefreshSeq, setFurRefreshSeq] = useState(0);
  useEffect(() => {
    if (furPaint && selected !== furPaint.nodeId) {
      setFurPaint(null);
    }
  }, [selected, furPaint]);
  const viewportFrameRef = useRef(0);
  viewportFrameRef.current = viewportFrame;
  const viewportCameraTransformRef = useRef<{ translate: [number, number, number]; rotate: [number, number, number] } | null>(null);
  const renderCameraRef = useRef<unknown>(null);
  const hybridStateRef = useRef<{ settings: HybridSettings; dots: HybridDot[] } | null>(null);
  const captureFrameRef = useRef<(() => Promise<Blob>) | null>(null);
  const [lastScenePreviewId, setLastScenePreviewId] = useState("");
  const [framingGateMode, setFramingGateMode] = useState<string>("all");
  const [dofPickTarget, setDofPickTarget] = useState<{ nodeId: string; rowId: string } | null>(null);
  function startOutlinerResize(e: React.MouseEvent) {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = outlinerWidth;
    setResizingOutliner(true);
    document.body.style.cursor = "col-resize";
    function onMove(ev: MouseEvent) {
      const max = Math.max(320, Math.min(720, window.innerWidth * 0.55));
      setOutlinerWidth(Math.max(180, Math.min(max, startWidth + (ev.clientX - startX))));
    }
    function onUp() {
      setResizingOutliner(false);
      document.body.style.cursor = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }
  function startInspectorResize(e: React.MouseEvent) {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = inspectorWidth;
    setResizingInspector(true);
    document.body.style.cursor = "col-resize";
    function onMove(ev: MouseEvent) {
      const max = Math.max(320, Math.min(820, window.innerWidth * 0.65));
      setInspectorWidth(Math.max(240, Math.min(max, startWidth + (startX - ev.clientX))));
    }
    function onUp() {
      setResizingInspector(false);
      document.body.style.cursor = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }
  const projectModel = useMemo<StoredProject>(
    () => ({
      ...storeProject(nodes, edges, dependencies),
      ...(proceduralGraph ? { proceduralGraph } : {}),
      ...(globalVariables.length ? { globalVariables } : {}),
      viewport: {
        pinnedNodeId: nodes.some((n) => n.id === pinnedNodeId)
          ? pinnedNodeId
          : null,
        ...viewportPrefs,
      },
    }),
    [nodes, edges, dependencies, proceduralGraph, globalVariables, pinnedNodeId, viewportPrefs],
  );
  const linkedVariables = useLinkedProjectVariables(nodes.flatMap(({ data }) =>
    data.operation === "source" && isProjectSource(data.path) ? [data.path] : []), variableRefresh);
  const sourceVariables = useMemo(() => Object.fromEntries(nodes.flatMap(({ id, data }) =>
    data.operation === "source" && isProjectSource(data.path) && linkedVariables[data.path]
      ? [[id, linkedVariables[data.path].variables] as const] : [])), [nodes, linkedVariables]);
  const projectRef = useRef(projectModel);
  projectRef.current = projectModel;
  const scanPromise = useRef<Promise<void> | null>(null);
  const projectSession=useRef(0);
  const mediaSession = useRef(0);
  const [comfyRuns, setComfyRuns] = useState<Record<string, ComfyRun>>({});
  const [dismissedComfyImage, setDismissedComfyImage] = useState("");
  const [frameVersions, setFrameVersions] = useState<Record<string, number>>({});
  const comfyRequests = useRef(new Set<string>());
  const [magiRuns, setMagiRuns] = useState<Record<string, MagiRun>>({});
  const currentProjectSession=projectSession.current;
  useEffect(()=>setPoseEditing(null),[currentProjectSession]);
  const [clearScenePrompt,setClearScenePrompt]=useState(false);
  const [confirmPreviewFlatten, setConfirmPreviewFlatten] = useState(() => {
    try {
      return localStorage.getItem("sublayer.confirmPreviewFlatten") === "true";
    } catch {
      return false;
    }
  });
  const clearSceneDialog=useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    if(clearScenePrompt)clearSceneDialog.current?.showModal();
    else clearSceneDialog.current?.close();
  },[clearScenePrompt]);
  const [instancerEditing, setInstancerEditing] = useState<string | null>(null);
  const [instancerSelection, setInstancerSelection] = useState<{nodeId: string; id: string | null} | null>(null);
  const history=useRef(new ProjectHistory());
  const [,historyChanged]=useState(0);
  function commitQuickstart(nodeId: string, original: StoredProject, prepared: StoredProject) {
    if (projectRef.current !== original) {
      throw new Error("Quick start wrote the new files, but the project changed during preparation. Its current links were preserved.");
    }
    applyProject(prepared, "Prepare Blender round trip");
    setApplicationPreviews(previous => ({ ...previous, [nodeId]: "handoff" }));
    setViewportReloadRequest(previous => ({ seq: previous.seq + 1, nodeId }));
    return prepared;
  }

  function releaseStaleDiskCaches(prev: StoredProject, next: StoredProject): StoredProject {
    if (!next.nodes.some((n) => n.data.diskCachePath)) return next;
    const prevById = new Map(prev.nodes.map((n) => [n.id, n]));
    const staleRoots = new Set<string>();
    const stripMeta = (d: StoredProject["nodes"][number]["data"]) => {
      const { label: _l, diskCachePath: _c, ...rest } = d;
      return JSON.stringify(rest);
    };
    for (const n of next.nodes) {
      const old = prevById.get(n.id);
      if (!old) continue;
      if (old.data !== n.data && stripMeta(old.data) !== stripMeta(n.data)) {
        staleRoots.add(n.id);
      }
    }
    const edgeKey = (e: StoredProject["edges"][number]) => `${e.source}->${e.target}:${e.sourceHandle ?? ""}:${e.targetHandle ?? ""}`;
    const prevEdges = new Set(prev.edges.map(edgeKey));
    const nextEdges = new Set(next.edges.map(edgeKey));
    for (const e of prev.edges) {
      if (!nextEdges.has(edgeKey(e))) staleRoots.add(e.target);
    }
    for (const e of next.edges) {
      if (!prevEdges.has(edgeKey(e))) staleRoots.add(e.target);
    }
    if (staleRoots.size === 0) return next;
    const outgoing = new Map<string, string[]>();
    for (const e of next.edges) {
      const list = outgoing.get(e.source);
      if (list) list.push(e.target);
      else outgoing.set(e.source, [e.target]);
    }
    const staleIds = new Set<string>();
    const queue = Array.from(staleRoots);
    while (queue.length > 0) {
      const id = queue.pop()!;
      if (staleIds.has(id)) continue;
      staleIds.add(id);
      for (const dst of outgoing.get(id) ?? []) {
        if (!staleIds.has(dst)) queue.push(dst);
      }
    }
    const releasedPaths: string[] = [];
    let changed = false;
    const updatedNodes = next.nodes.map((n) => {
      if (!staleIds.has(n.id) || !n.data.diskCachePath) return n;
      releasedPaths.push(n.data.diskCachePath);
      changed = true;
      const { diskCachePath: _removed, ...restData } = n.data;
      return { ...n, data: restData };
    });
    if (!changed) return next;
    if (isTauri()) {
      for (const cachePath of releasedPaths) {
        void invoke("usd_request", { request: { operation: "release_node_cache", cachePath } }).catch(() => {});
      }
    }
    return { ...next, nodes: updatedNodes };
  }

  function applyProject(project: StoredProject,label="Edit project",group:string|null=null,record=true) {
    if(currentProjectSession!==projectSession.current)return;
    if (record) {
      project = releaseStaleDiskCaches(projectRef.current, project);
    }
    const nextViewport: ViewportSettings = {
      ...(project.viewport ?? { pinnedNodeId: null }),
      pinnedNodeId: project.nodes.some((n) => n.id === project.viewport?.pinnedNodeId)
        ? project.viewport!.pinnedNodeId
        : null,
    };
    const pg = project.proceduralGraph;
    if (pg) {
      const sceneNodes = new Map(project.nodes.map(({ id, data }) => [id, data]));
      const paths = new Map(project.dependencies.map(({ id, path }) => [id, path]));
      const variables = new Set(project.globalVariables?.map(({ id }) => id));
      const invalidInputs = new Set<string>();
      const nextNodes = pg.nodes.map((node) => {
        const { data } = node;
        if (data.kind === "global_input" && data.variableId && !variables.has(data.variableId)) {
          invalidInputs.add(node.id);
          return { ...node, data: { ...data, variableId: undefined } };
        }
        if (data.kind !== "parameter_output" || !data.targetNodeId) return node;
        const target = sceneNodes.get(data.targetNodeId);
        const valid = target?.operation === "source"
          ? data.parameter?.startsWith("global:") && isProjectSource(paths.get(target.sourceConversion?.originalDependencyId ?? target.inputDependencyId ?? "") ?? "")
          : proceduralParameters[target?.operation ?? ""]?.some((parameter) => parameter.value === data.parameter);
        return valid ? node : { ...node, data: { ...data, targetNodeId: undefined, parameter: undefined } };
      });
      if (nextNodes.some((node, index) => node !== pg.nodes[index])) {
        project = { ...project, proceduralGraph: {
          nodes: nextNodes,
          edges: pg.edges.filter((edge) => !invalidInputs.has(edge.source)),
        } };
      }
    }
    project = { ...project, viewport: nextViewport };
    if(record && history.current.record(projectRef.current,project,label,group))historyChanged(v=>v+1);
    projectRef.current = project;
    setPinnedNodeId(nextViewport.pinnedNodeId || null);
    setViewportPrefs({
      ...(nextViewport.renderer !== undefined ? { renderer: nextViewport.renderer } : {}),
      ...(nextViewport.ovrtxMode !== undefined ? { ovrtxMode: nextViewport.ovrtxMode } : {}),
      ...(nextViewport.upAxis !== undefined ? { upAxis: nextViewport.upAxis } : {}),
      ...(nextViewport.materials !== undefined ? { materials: nextViewport.materials } : {}),
      ...(nextViewport.camera !== undefined ? { camera: nextViewport.camera } : {}),
      ...(nextViewport.activeCameraViewId !== undefined ? { activeCameraViewId: nextViewport.activeCameraViewId } : {}),
    });
    const expanded = expandProject(project);
    setNodes(expanded.nodes);
    setEdges(expanded.edges);
    setDependencies(project.dependencies);
    setProceduralGraph(project.proceduralGraph ?? null);
    setGlobalVariables(project.globalVariables ?? []);
    setInspection(null);
  }
  function clearScene() {
    applyProject({...storeProject([],[],[]),viewport:{pinnedNodeId:null}},"New project",null,false);
    projectSession.current++;
    desktopProjectId.current = crypto.randomUUID();
    mediaSession.current++;
    setComfyRuns({});
    setMagiRuns({});
    setFrameVersions({});
    setCameraModeRequest(0);
    setLastScenePreviewId("");
    history.current.clear();historyChanged(v=>v+1);
    select("");setProjectName("Untitled");projectPathRef.current = null;
    setMaterialXEditorId(null);setProceduralEditorOpen(false);setOverrideNodeId(null);
    setApplicationPreviews({});setPrimSelection({key:"",path:""});
    setDropTarget(null);setSceneMode(false);setGraphModeRequest(v=>v+1);
    setActiveTab("canvas");setOperationProgress("");
    void flowInstance.current?.setViewport({x:0,y:0,zoom:1});
    setClearScenePrompt(false);
    setStatus("Scene cleared. Add a Source node to start a new project.");
  }
  function travel(direction:"undo"|"redo") {
    const entry=history.current[direction](projectRef.current);
    if(!entry)return;
    applyProject(entry.project,entry.label,null,false);historyChanged(v=>v+1);
    if(!entry.project.nodes.some(n=>n.id===selected))select(entry.project.nodes[0]?.id || "");
    setOverrideNodeId(null);setStatus(`${direction==="undo"?"Undid":"Redid"}: ${entry.label}. External files were not changed.`);
  }
  const keyHandlerRef = useRef<(event: KeyboardEvent) => void>(() => {});
  keyHandlerRef.current = (event: KeyboardEvent) => {
    if (
      (event.ctrlKey || event.metaKey) &&
      !event.altKey &&
      !event.shiftKey &&
      event.key.toLowerCase() === "s"
    ) {
      event.preventDefault();
      if (!busy) {
        const activePath = projectPathRef.current;
        if (activePath && /\.(sublayer|json)$/i.test(activePath)) {
          void run(() => saveProjectAtPath(activePath));
        } else {
          void run(() => project(true));
        }
      }
      return;
    }
    const editing = event
      .composedPath()
      .some(
        (target) =>
          target instanceof HTMLElement &&
          (target.matches("input,textarea,select") || target.isContentEditable),
      );
    const direction = historyShortcut(event, editing);
    if (direction && !busy && activeTab === "canvas") {
      event.preventDefault();
      travel(direction);
    }
  };
  useEffect(() => {
    const key = (event: KeyboardEvent) => keyHandlerRef.current(event);
    const blur = () => history.current.endGroup();
    window.addEventListener("keydown", key);
    window.addEventListener("focusout", blur);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("focusout", blur);
    };
  }, []);
  function pin(id:string|null){
    if (projectRef.current.nodes.some(node => node.id === id && isMediaNode(node.data.operation))) {
      throw new Error("This media node has no USD output to pin");
    }
    applyProject({...projectRef.current,viewport:{...projectRef.current.viewport,pinnedNodeId:id}},"Pin preview");
  }
  const node = nodes.find((n) => n.id === selected);
  const comfyCanvasJob = node?.data.operation === "comfyui" ? comfyRuns[node.id]?.job : undefined;
  const comfyCanvasImage = comfyCanvasOutput(comfyCanvasJob);
  const comfyImageKey = comfyCanvasJob && comfyCanvasImage ? `${selected}:${comfyCanvasJob.id}` : "";
  useEffect(() => { setDismissedComfyImage(""); }, [selected, currentProjectSession]);
  const drivenParameters = useMemo(() => {
    const connected = new Set(proceduralGraph?.edges.map(({ target }) => target));
    return new Set((proceduralGraph?.nodes ?? []).flatMap(({ id, data }) =>
      data.kind === "parameter_output" && data.targetNodeId === selected &&
      data.enabled !== false && data.parameter && connected.has(id) ? [data.parameter] : []));
  }, [proceduralGraph, selected]);
  useEffect(() => { setInstancerEditing(node?.data.operation === "instancer" ? node.id : null); setInstancerSelection(null); }, [node?.id, currentProjectSession]);
  const pinnedNode = nodes.find((n) => n.id === pinnedNodeId);
  const mediaSelected = node && isMediaNode(node.data.operation);
  const retainedScene = mediaSelected ? nodes.find(n => n.id === lastScenePreviewId) : undefined;
  const previewNode = pinnedNode || retainedScene || node;
  const previewId = previewNode?.id || "";
  const [applicationPreviews, setApplicationPreviews] = useState<Record<string,"handoff"|"published"|"input">>({});
  const mdPreview = previewNode?.data.operation === "marvelous_designer";
  const hasApplicationOutput = previewNode?.data.liveAdjustment || previewNode?.data.mdBridgePath || previewNode?.data.mdGarmentCachePath;
  const previewMode = applicationPreviews[previewId] || (hasApplicationOutput ? "published" : mdPreview ? "input" : "handoff");
  const activePreviewMode = pinnedNode && !mdPreview && previewMode === "input" ? "handoff" : previewMode;
  const target = useMemo(
    () => previewTarget(
      projectModel,
      previewId,
      activePreviewMode,
      projectPathRef.current ? projectPathRef.current.replace(/[\\/][^\\/]+$/, "") : null,
    ),
    [projectModel, previewId, activePreviewMode],
  );
  useEffect(() => {
    if (!mediaSelected && previewId && target.path) setLastScenePreviewId(previewId);
  }, [mediaSelected, previewId, target.path]);
  const comparisonHandoff=["application","substance_painter","marvelous_designer"].includes(previewNode?.data.operation ?? "") ? previewNode?.data.handoff : null;
  const comparisonPath=projectModel.dependencies.find(d=>d.id===comparisonHandoff?.dependencyId)?.path;
  const handoffRoundTrip = activePreviewMode === "handoff" && comparisonHandoff
    ? previewNode?.data.nativeImport?.report.roundTripId : undefined;
  const comparison = useMemo(
    () =>
      comparisonHandoff && comparisonPath
        ? JSON.stringify({
            key: previewId,
            path: comparisonPath,
            inverse: comparisonHandoff.conversion.inverse,
            handoff: activePreviewMode === "handoff",
          })
        : undefined,
    [comparisonHandoff, comparisonPath, previewId, activePreviewMode],
  );
  const sceneKey = useMemo(
    () => JSON.stringify([target.path, target.graph, handoffRoundTrip]),
    [target.path, target.graph, handoffRoundTrip],
  );
  const hierarchyKey = useMemo(() => sceneHierarchyKey(target.graph), [target.graph]);
  const hierarchyRequest = useMemo(() => ({ path: target.path, hierarchyKey, currentProjectSession, handoffRoundTrip }), [target.path, hierarchyKey, currentProjectSession, handoffRoundTrip]);
  const [readyHierarchy, setReadyHierarchy] = useState<typeof hierarchyRequest | null>(null);
  const hierarchyReady = viewportPrefs.renderer !== "OmniverseRTX" || readyHierarchy === hierarchyRequest;
  const [primSelection,setPrimSelection]=useState({key:"",path:""});
  const [isolatedPrim, setIsolatedPrim] = useState<string | null>(null);
  const [hiddenPrims, setHiddenPrims] = useState<string[]>([]);
  const [activeJointGizmo, setActiveJointGizmo] = useState<{ nodeId: string; ruleId: string } | null>(null);
  const [explodedCharacterNodeId, setExplodedCharacterNodeId] = useState<string | null>(null);
  const [frontOrthoRequest, setFrontOrthoRequest] = useState(0);
  const [orthoViewRequest, setOrthoViewRequest] = useState<{ preset: "front" | "right" | "back"; seq: number } | null>(null);
  const [perspRequest, setPerspRequest] = useState(0);
  useEffect(() => {
    if (!explodedCharacterNodeId) return;
    if (!nodes.some((n) => n.id === explodedCharacterNodeId && n.data.operation === "character")) {
      setExplodedCharacterNodeId(null);
    }
  }, [explodedCharacterNodeId, nodes]);
  useEffect(() => {
    if (!activeJointGizmo) return;
    const charNode = nodes.find((n) => n.id === activeJointGizmo.nodeId && n.data.operation === "character");
    const valid = charNode?.data.character?.jointAttachments?.some(
      (ja) => ja.id === activeJointGizmo.ruleId && ja.enabled && ja.jointName.trim(),
    );
    if (!valid) {
      setActiveJointGizmo(null);
    }
  }, [activeJointGizmo, nodes]);
  const [backdropGizmoId, setBackdropGizmoId] = useState<string | null>(null);
  const pendingJointPivotSnapRef = useRef<{ nodeId: string; ruleId: string } | null>(null);
  const applyJointPivotSnapToOrbit = useCallback((nodeId: string, ruleId: string, anchor: unknown): boolean => {
    const a = anchor as {
      transformTarget?: string | null;
      gizmoOffset?: [number, number, number] | null;
      gizmoParentBasis?: [[number, number, number], [number, number, number], [number, number, number]] | null;
    } | null | undefined;
    if (
      !a ||
      a.transformTarget !== `joint:${nodeId}:${ruleId}` ||
      !Array.isArray(a.gizmoOffset) || a.gizmoOffset.length !== 3 ||
      !Array.isArray(a.gizmoParentBasis) || a.gizmoParentBasis.length !== 3
    ) {
      return false;
    }
    const curChar = projectRef.current.nodes.find((n) => n.id === nodeId && n.data.operation === "character")?.data.character;
    const curRule = curChar?.jointAttachments?.find((ja) => ja.id === ruleId && ja.enabled);
    if (!curChar || !curRule) return false;
    const snapped = snapJointAttachmentPivotToOrbit(curRule, a.gizmoOffset, a.gizmoParentBasis);
    if (!snapped) return false;
    const nextJointAttachments = (curChar.jointAttachments || []).map((ja) =>
      ja.id === ruleId ? { ...ja, ...snapped } : ja,
    );
    applyProject(
      editNodeData(projectRef.current, nodeId, {
        character: { ...curChar, jointAttachments: nextJointAttachments },
      }),
      "Snap joint pivot to orbit",
    );
    reportStatus("Snapped joint gizmo pivot to orbit pivot");
    return true;
  }, [applyProject, reportStatus]);
  const referencePicker = useCanvasReferencePicker(JSON.stringify([currentProjectSession, activeTab, node?.id, hierarchyKey, target.path]));
  const activeReference = referencePicker.active;
  const surfaceScope = useMemo(() => ({}), [currentProjectSession, activeTab, node?.id, sceneKey, viewportPrefs.renderer]);
  const [transformSurfacePick, setTransformSurfacePick] = useState<{ scope: typeof surfaceScope } | null>(null);
  const [transformPlacementBusy, setTransformPlacementBusy] = useState(false);
  const surfacePickActive = !activeReference && transformSurfacePick?.scope === surfaceScope;
  const activeSurfacePick = useRef<typeof transformSurfacePick>(null);
  activeSurfacePick.current = surfacePickActive ? transformSurfacePick : null;
  const cancelSurfacePick = useCallback(() => {
    activeSurfacePick.current = null;
    setTransformSurfacePick(null);
  }, []);
  useEffect(() => {
    if (!surfacePickActive) {
      cancelSurfacePick();
      return;
    }
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") cancelSurfacePick();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [surfacePickActive, cancelSurfacePick]);

  async function placeTransform(nodeId: string, frame: number, point?: [number, number, number]) {
    const original = projectRef.current;
    const graph = graphPreview(original, nodeId);
    const session = projectSession.current;
    setTransformPlacementBusy(true);
    try {
      const { paths, ...placement } = await invoke<{ pivot: [number, number, number]; translation: [number, number, number]; paths?: string[] }>(
        "place_transform", { project: original, nodeId, frame, point: point ?? null, edit: transformEditScope ?? null },
      );
      const latest = projectRef.current;
      if (projectSession.current !== session || graphPreview(latest, nodeId) !== graph || activeTransformEditKey.current !== transformEditKey) return;
      if (transformEditScope) updateTransformFromGizmo({ ...scopedTransform, ...placement }, paths);
      else {
        const transform = latest.nodes.find(item => item.id === nodeId)?.data.transform ?? identityTransform;
        applyProject(editNodeData(latest, nodeId, { transform: { ...transform, ...placement } }),
          point ? "Place transform on surface" : "Snap transform origin to centre");
      }
      reportStatus(point ? "Moved Transform to the picked surface" : "Snapped Transform origin to the filtered input centre");
    } catch (error) {
      if (projectSession.current === session) reportStatus(String(error));
    } finally {
      setTransformPlacementBusy(false);
    }
  }
  const showComfyImage = Boolean(comfyImageKey && comfyImageKey !== dismissedComfyImage && !canvasModeHeld && !activeReference);
  useEffect(() => {
    if (activeReference?.kind === "node") setGraphModeRequest(value => value + 1);
  }, [activeReference]);
  const transformSelectionKey = JSON.stringify([currentProjectSession, node?.id, target.path]);
  const [transformSelection, setTransformSelection] = useState<{ key: string; prim?: string; rowIds?: string[] } | null>(null);
  const editSelection = transformSelection?.key === transformSelectionKey ? transformSelection : null;
  const transformRows = node?.data.transformTargets ?? [];
  const transformRowIds = (editSelection?.rowIds ?? []).filter(id => transformRows.some(row => row.id === id && row.enabled));
  const transformPrim = editSelection?.prim;
  const exactTransformRow = transformPrim ? transformRows.find(row =>
    row.paths ? row.paths.length === 1 && row.paths[0] === transformPrim : row.pattern.trim() === transformPrim) : undefined;
  const selectedRowSelectors = [...transformRowIds].sort().map(id => {
    const row = transformRows.find(item => item.id === id);
    return [id, row?.paths ?? row?.pattern];
  });
  const scopedRowId = transformPrim ? exactTransformRow?.id ?? `prim:${transformPrim}`
    : transformRowIds.length === 1 ? transformRowIds[0]
      : transformRowIds.length > 1 ? `selection:${JSON.stringify(selectedRowSelectors)}` : undefined;
  const transformRow = transformRows.find(row => row.id === scopedRowId);
  const legacyTransformFilter = transformRows.some(row => !row.independent);
  const sceneTransform = node?.data.sceneTransform ?? (legacyTransformFilter ? identityTransform : node?.data.transform ?? identityTransform);
  const editingTransform = node?.data.operation === "transform" && previewId === node.id;
  const scopedTransform = editingTransform && scopedRowId
    ? (transformRow?.enabled ? transformRow.transform : undefined) ?? identityTransform : sceneTransform;
  const drivenSceneTransform = !scopedRowId && !legacyTransformFilter && !node?.data.sceneTransform;
  const placementDisabled = !isTauri() ? "Open the desktop app to position a Transform"
    : !edges.some(edge => edge.target === node?.id) ? "Connect geometry to the Transform node"
      : drivenSceneTransform && ["translation", "rotation", "scale"].some(field => [0, 1, 2].some(axis => drivenParameters.has(`${field}.${axis}`)))
        ? "Disconnect procedural Transform drivers to position this node" : undefined;
  const transformEditKey = JSON.stringify([transformSelectionKey, transformPrim || null, transformRowIds]);
  const activeTransformEditKey = useRef(transformEditKey);
  activeTransformEditKey.current = transformEditKey;
  const transformEditScope = useMemo<TransformEditScope | undefined>(() => editingTransform ? {
    key: transformEditKey, prim: transformPrim, rowIds: transformRowIds, editRowId: scopedRowId,
  } : undefined, [editingTransform, transformEditKey, scopedRowId]);
  const selectedPrim = editingTransform ? transformPrim ?? "" : primSelection.key === sceneKey ? primSelection.path : "";

  function selectViewportPrim(path: string) {
    if (editingTransform) setTransformSelection({ key: transformSelectionKey, prim: path || undefined });
    else setPrimSelection({ key: sceneKey, path });
  }

  function updateTransformFromGizmo(next: Transform, paths?: string[], group?: string) {
    if (node?.data.operation !== "transform") return;
    const project = projectRef.current;
    const current = project.nodes.find(item => item.id === node.id)?.data;
    if (!current) return;
    let patch: Partial<Data>;
    if (editingTransform && scopedRowId) {
      const rows = current.transformTargets ?? [];
      const existing = rows.find(row => row.id === scopedRowId);
      const selectedPaths = transformPrim ? [transformPrim] : paths;
      if (!existing && !selectedPaths?.length) return;
      if (!existing && group?.startsWith("transform-gizmo:") && !next.pivot &&
        next.translation.every(value => value === 0) && next.rotation.every(value => value === 0) &&
        next.scale.every(value => value === 1)) return;
      patch = { transformTargets: existing
        ? rows.map(row => row.id === scopedRowId ? { ...row, enabled: true, transform: next } : row)
        : [...rows, { id: scopedRowId, enabled: true, independent: true, paths: selectedPaths,
            pattern: selectedPaths!.join(", "), transform: next }] };
    } else {
      patch = current.sceneTransform || current.transformTargets?.some(row => !row.independent)
        ? { sceneTransform: next } : { transform: next };
    }
    applyProject(editNodeData(project, node.id, patch), "Edit transform", group ?? null);
  }
  const flowInstance=useRef<ReactFlowInstance<StageNode,Edge>|null>(null);
  const [dropTarget,setDropTarget]=useState<DropTarget>(null);
  const altDragRef = useRef<{ nodeId: string; detached: boolean } | null>(null);
  const [lastProjectPath, setLastProjectPath] = useState<string | null>(() => {
    try {
      return localStorage.getItem(LAST_PROJECT_STORAGE_KEY);
    } catch {
      return null;
    }
  });
  function recordLastProject(path: string) {
    setLastProjectPath(path);
    try {
      localStorage.setItem(LAST_PROJECT_STORAGE_KEY, path);
    } catch {
      /* ignore storage errors */
    }
  }
  const startupLaunchHandledRef = useRef(false);
  useEffect(() => {
    if (!isTauri() || startupLaunchHandledRef.current) return;
    startupLaunchHandledRef.current = true;
    void invoke<{ openLastProject: boolean; projectPath: string | null }>("startup_launch_options")
      .then((opts) => {
        const targetPath = opts.projectPath || (opts.openLastProject ? lastProjectPath : null);
        if (targetPath) {
          void run(() => bridgeStateRef.current.openProjectAtPath(targetPath));
        }
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const [themeId, setThemeId] = useState<string>(() => {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      return saved && THEMES[saved] ? saved : "indigo";
    } catch {
      return "indigo";
    }
  });
  useEffect(() => {
    applyTheme(themeId);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, themeId);
    } catch {
      /* ignore storage errors */
    }
  }, [themeId]);
  function pointerCoords(event: MouseEvent | TouchEvent | React.MouseEvent | React.TouchEvent): { x: number; y: number } | null {
    if ("clientX" in event) return { x: event.clientX, y: event.clientY };
    const touch = event.touches[0] || event.changedTouches[0];
    return touch ? { x: touch.clientX, y: touch.clientY } : null;
  }
  function edgeUnderPointer(event: MouseEvent | TouchEvent | React.MouseEvent | React.TouchEvent, excludeNodeId: string): DropTarget {
    const pt = pointerCoords(event);
    if (!pt) return null;
    const els = document.elementsFromPoint(pt.x, pt.y);
    for (const el of els) {
      const edgeEl = el instanceof Element ? el.closest(".react-flow__edge") : null;
      const edgeId = edgeEl?.getAttribute("data-id");
      if (!edgeId) continue;
      const edge = projectRef.current.edges.find((e) => e.id === edgeId);
      if (edge && edge.source !== excludeNodeId && edge.target !== excludeNodeId) {
        return { kind: "edge", id: edgeId };
      }
    }
    return null;
  }
  function targetAt(element:EventTarget|null):DropTarget {
    if(!(element instanceof Element))return null;
    const node=element.closest(".react-flow__node");
    if(node) {
      const id = node.getAttribute("data-id")!;
      return projectRef.current.nodes.some(n => n.id === id && isMediaNode(n.data.operation)) ? null : {kind:"node",id};
    }
    const edge=element.closest(".react-flow__edge");
    return edge?{kind:"edge",id:edge.getAttribute("data-id")!}:null;
  }
  function defaultApplicationFields(): Partial<Data> {
    const chosen =
      catalog.applications.find((p) => p.app === "Blender" && p.adapterVersion === 2) ||
      catalog.applications.find((p) => p.app === "Blender") ||
      catalog.applications[0];
    if (!chosen) return {};
    return {
      app: chosen.app,
      applicationProfileId: chosen.id,
      editScope: defaultEditScope(chosen),
    };
  }
  function sanitizeUsdMaterialName(raw: string): string {
    const cleaned = raw.replace(/[^A-Za-z0-9_]+/g, "_").replace(/^_+/, "");
    const prefixed = /^[A-Za-z_]/.test(cleaned) ? cleaned : `M_${cleaned || "Megascans"}`;
    return prefixed.slice(0, 96);
  }

  function buildProjectWithMegascansAsset(
    base: StoredProject,
    asset: MegascansAssetSummary,
    position: { x: number; y: number },
    dropTargetArg: DropTarget,
    replaceNodeId?: string,
  ): { project: StoredProject; nodeId: string } {
    let deps = [...base.dependencies];
    const regOne = (filePath: string | undefined, kind: "usd" | "asset"): string | null => {
      if (!filePath || !filePath.trim()) return null;
      const res = registerFiles(deps, [filePath], kind);
      deps = res.dependencies;
      return res.ids[0] || null;
    };

    const nodeId = replaceNodeId || crypto.randomUUID();
    const isSurface = asset.assetType === "surface" || asset.assetType === "atlas";
    const isHdri = asset.assetType === "hdri";

    let storedNodeData: StoredProject["nodes"][number]["data"];
    let discoveredForSource: { sourceId: string; files: { path: string; kind: "usd" | "asset" }[] } | null = null;

    if (isSurface) {
      const baseColorId = regOne(asset.pbrMaps.albedo, "asset");
      const roughnessId = regOne(asset.pbrMaps.roughness || asset.pbrMaps.gloss, "asset");
      const metallicId = regOne(asset.pbrMaps.metalness, "asset");
      const normalId = regOne(asset.pbrMaps.normal || asset.pbrMaps.bump, "asset");
      const opacityId = regOne(asset.pbrMaps.opacity, "asset");
      const emissionId = regOne(asset.pbrMaps.emissive, "asset");
      const matSettings = {
        ...structuredClone(defaultMaterialX),
        name: sanitizeUsdMaterialName(asset.name),
        baseColor: [0.85, 0.85, 0.85] as [number, number, number],
        subsurface: asset.pbrMaps.translucency ? 0.42 : 0,
        baseColorTextureDependencyId: baseColorId,
        roughnessTextureDependencyId: roughnessId,
        metallicTextureDependencyId: metallicId,
        normalTextureDependencyId: normalId,
        opacityTextureDependencyId: opacityId,
        emissionTextureDependencyId: emissionId,
      };
      const baseSeed = storeProject([{ ...seed[0], id: nodeId, position }], [], deps).nodes[0].data;
      storedNodeData = {
        ...baseSeed,
        label: asset.name,
        operation: "materialx",
        transform: structuredClone(identityTransform),
        materialX: matSettings,
        materialXRules: [
          {
            id: crypto.randomUUID(),
            enabled: true,
            mode: "replace",
            searchType: "simple",
            query: "*",
            material: structuredClone(matSettings),
          },
        ],
      };
    } else if (isHdri) {
      const hdriId = regOne(asset.primaryPath, "asset");
      const baseSeed = storeProject([{ ...seed[0], id: nodeId, position }], [], deps).nodes[0].data;
      storedNodeData = {
        ...baseSeed,
        label: asset.name,
        operation: "hdri",
        transform: structuredClone(identityTransform),
        hdri: {
          textureDependencyId: hdriId,
          intensity: 1,
          exposure: 0,
          rotation: 0,
          color: [1, 1, 1],
          textureFormat: "latlong",
        },
      };
    } else {
      const srcId = regOne(asset.primaryPath, "usd");
      const baseSeed = storeProject([{ ...seed[0], id: nodeId, position }], [], deps).nodes[0].data;
      const isJson = /\.json$/i.test(asset.primaryPath);
      storedNodeData = {
        ...baseSeed,
        label: asset.name,
        operation: "source",
        inputDependencyId: srcId,
        instanced: asset.assetType !== "3dplant",
        transform: structuredClone(identityTransform),
        ...(isJson ? { megascansLod: 0, megascansResolution: "auto", megascansNormalConvention: "opengl" } : {}),
      };
      if (srcId) {
        const texFiles = Object.values(asset.pbrMaps).map((p) => ({ path: p, kind: "asset" as const }));
        if (texFiles.length > 0) {
          discoveredForSource = { sourceId: srcId, files: texFiles };
        }
      }
    }

    let nextProject: StoredProject;
    if (replaceNodeId && base.nodes.some((n) => n.id === replaceNodeId)) {
      nextProject = {
        ...base,
        dependencies: deps,
        nodes: base.nodes.map((n) => (n.id === replaceNodeId ? { ...n, data: storedNodeData } : n)),
      };
    } else {
      const newStoredNode: StoredProject["nodes"][number] = {
        id: nodeId,
        type: "stage",
        position,
        data: storedNodeData,
      };
      nextProject = insertToolbarNode({ ...base, dependencies: deps }, newStoredNode, dropTargetArg);
    }

    if (discoveredForSource) {
      nextProject = mergeUsdDiscovery(nextProject, discoveredForSource.sourceId, discoveredForSource.files);
    }
    return { project: nextProject, nodeId };
  }

  function addMegascansAsset(asset: MegascansAssetSummary, posOverride?: { x: number; y: number }, targetOverride: DropTarget = null) {
    const cur = projectRef.current;
    const position = posOverride || { x: 180 + cur.nodes.length * 70, y: 190 + cur.nodes.length * 55 };
    try {
      const { project: updated, nodeId } = buildProjectWithMegascansAsset(cur, asset, position, targetOverride);
      applyProject(updated, `Import ${asset.name}`);
      select(nodeId);
      setStatus(`Added "${asset.name}" (${asset.assetType.toUpperCase()}) linked from ${asset.folderPath}.`);
    } catch (error) {
      reportStatus(String(error));
    }
  }

  useEffect(() => {
    if (!isTauri()) return;
    let unlistenReady: (() => void) | null = null;
    let unlistenErr: (() => void) | null = null;
    let unlistenSocket: (() => void) | null = null;
    let disposed = false;

    void import("@tauri-apps/api/event").then(async ({ listen }) => {
      const u1 = await listen<{ dropId: string; asset: MegascansAssetSummary }>("fab-download-ready", (evt) => {
        const { dropId, asset } = evt.payload;
        const matches = Object.entries(pendingFabDropsRef.current).filter(([, pending]) =>
          (asset.listingUid && pending.url.includes(asset.listingUid)) || pending.title && asset.name.toLowerCase().replace(/[^a-z0-9]/g,"") === pending.title.toLowerCase().replace(/[^a-z0-9]/g,""));
        const matchedId = pendingFabDropsRef.current[dropId] ? dropId : matches.length === 1 ? matches[0][0] : dropId;
        const pending = pendingFabDropsRef.current[matchedId];
        if (pending) void invoke("cancel_fab_drop_watch", { dropId: matchedId });
        setPendingFabDrops((prev) => {
          const copy = { ...prev };
          delete copy[matchedId];
          return copy;
        });
        const cur = projectRef.current;
        const existingNode = pending ? cur.nodes.find((n) => n.id === pending.nodeId) : undefined;
        const pos = existingNode?.position || { x: 220, y: 200 };
        const { project: updated, nodeId } = buildProjectWithMegascansAsset(
          cur,
          asset,
          pos,
          null,
          existingNode?.id,
        );
        applyProject(updated, `Import Fab asset ${asset.name}`);
        select(nodeId);
        setStatus(`Fab download complete: "${asset.name}" unpacked into central library (${asset.folderPath}).`);
      });
      const u2 = await listen<{ dropId: string; error: string }>("fab-download-error", (evt) => {
        const { dropId, error } = evt.payload;
        setPendingFabDrops((prev) => {
          const copy = { ...prev };
          delete copy[dropId];
          return copy;
        });
        reportStatus(error);
      });
      const u3 = await listen<MegascansAssetSummary[]>("megascans-socket-import", (evt) => {
        const incomingAssets = evt.payload || [];
        if (!incomingAssets.length) return;
        let cur = projectRef.current;
        let lastId = "";
        incomingAssets.forEach((asset, idx) => {
          const pos = { x: 200 + (cur.nodes.length + idx) * 75, y: 190 + idx * 65 };
          const res = buildProjectWithMegascansAsset(cur, asset, pos, null);
          cur = res.project;
          lastId = res.nodeId;
        });
        applyProject(cur, `Socket import (${incomingAssets.length} asset${incomingAssets.length > 1 ? "s" : ""})`);
        if (lastId) select(lastId);
        setStatus(`Imported ${incomingAssets.length} asset(s) via Megascans / Fab socket.`);
      });
      if (disposed) {
        u1();
        u2();
        u3();
      } else {
        unlistenReady = u1;
        unlistenErr = u2;
        unlistenSocket = u3;
      }
    });

    return () => {
      disposed = true;
      unlistenReady?.();
      unlistenErr?.();
      unlistenSocket?.();
    };
  }, [reportStatus]);

  function extractDroppedWebUrl(dt: DataTransfer): { url: string; title: string } | null {
    const html = dt.getData("text/html");
    let parsedUrl = "";
    let parsedTitle = "";
    if (html) {
      try {
        const doc = new DOMParser().parseFromString(html, "text/html");
        const anchor = doc.querySelector("a[href]") as HTMLAnchorElement | null;
        if (anchor?.href && /^https?:\/\//i.test(anchor.href)) {
          parsedUrl = anchor.href.trim();
          parsedTitle = (anchor.textContent || anchor.getAttribute("aria-label") || anchor.title || "").trim();
        }
        if (!parsedTitle) {
          const img = doc.querySelector("img[alt]") as HTMLImageElement | null;
          if (img?.alt) parsedTitle = img.alt.trim();
        }
      } catch {
        /* ignore malformed html */
      }
    }
    if (!parsedUrl) {
      const uriList = dt.getData("text/uri-list") || dt.getData("text/plain");
      const firstLine = uriList
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l && !l.startsWith("#") && /^https?:\/\//i.test(l));
      if (firstLine) parsedUrl = firstLine;
    }
    if (!parsedUrl) return null;
    return { url: parsedUrl, title: parsedTitle };
  }

  function isExternalAssetDrag(dt: DataTransfer): boolean {
    const types = dt.types;
    return (
      types.includes("application/orchflow-node") ||
      types.includes("application/orchflow-megascans") ||
      types.includes("Files") ||
      types.includes("text/uri-list") ||
      types.includes("text/html")
    );
  }

  function dropNode(event:React.DragEvent) {
    const dt = event.dataTransfer;
    const operation = dt.getData("application/orchflow-node");
    if (toolbarOperations.includes(operation)) {
      event.preventDefault();setDropTarget(null);
      const position=flowInstance.current?.screenToFlowPosition({x:event.clientX,y:event.clientY});
      if(!position)return;
      const id=crypto.randomUUID();
      const label=operation === "backgroundPlane"?"Background Plane":operation === "magi2"?"MAGI-2":operation === "comfyui"?"ComfyUI":operation === "materialx"?"MaterialX":operation === "material_bind"?"Material Bind":operation === "globalskin"?"GlobalSkin":operation === "light"?"Light":operation === "hdri"?"HDRI":operation === "postfx"?"PostFX":operation === "hair"?"Hair":operation === "fur"?"Fur":operation === "cache_edit"?"Cache Sculptor":operation === "character"?"Character":operation === "camera"?"Camera":operation === "metahuman"?"MetaHuman":operation === "blender"?"Blender":operation === "substance_painter"?"Substance Painter":operation === "marvelous_designer"?"Marvelous Designer":operation === "zbrush"?"ZBrush":operation === "assetOverride"?"Asset Override":operation === "source"?"Source stage":operation[0].toUpperCase()+operation.slice(1);
      const defaultCamera = { yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0, fov: 45, dofEnabled: false, focusDistance: 5, fStop: 5.6 };
      const initialCamera = { ...defaultCamera, ...(projectRef.current.viewport?.camera ?? {}) };
      const added=storeProject([{...seed[0],id,position,data:{...seed[0].data,label,operation,transform:structuredClone(identityTransform),...(operation === "application" ? defaultApplicationFields() : {}),...(operation === "substance_painter" ? { app: "Substance Painter", applicationProfileId: "substance-painter" } : {}),...(operation === "marvelous_designer" ? { app: "Marvelous Designer", applicationProfileId: "marvelous-designer" } : {}),...(operation === "fog" ? { fog: structuredClone(defaultFog) } : {}),...(operation === "postfx" ? { postFx: structuredClone(defaultPostFx) } : {}),...(operation === "fur" ? { fur: structuredClone(defaultFurSettings) } : {}),...(operation === "cache_edit" ? { cacheEdit: structuredClone(defaultCacheEditSettings) } : {}),...(operation === "character" ? { character: structuredClone(defaultCharacterSettings) } : {}),...(operation === "camera" ? { cameraViews: [{ id: crypto.randomUUID(), name: "Camera 1", camera: initialCamera }] } : {})}}],[],[]).nodes[0];
      try {
        const target=isMediaNode(operation) || operation === "backgroundPlane" ? null : targetAt(event.target);
        applyProject(insertToolbarNode(projectRef.current,added,target),"Insert node");select(id);
        setStatus(target?.kind === "edge"?"Inserted node into edge and shifted downstream nodes.":target?"Connected node and made space for the new branch.":"Added node at drop location.");
      }catch(error){reportStatus(String(error));}
      return;
    }

    // 1. Card dragged from Megascans / Fab Library panel
    const msPayload = dt.getData("application/orchflow-megascans");
    if (msPayload) {
      event.preventDefault();
      setDropTarget(null);
      const position = flowInstance.current?.screenToFlowPosition({ x: event.clientX, y: event.clientY });
      if (!position) return;
      try {
        const asset = JSON.parse(msPayload) as MegascansAssetSummary;
        const target = targetAt(event.target);
        addMegascansAsset(asset, position, target);
      } catch (error) {
        reportStatus(String(error));
      }
      return;
    }

    // 2. Local file(s) dragged from browser Downloads bar or Explorer
    if (dt.files && dt.files.length > 0 && isTauri()) {
      event.preventDefault();
      setDropTarget(null);
      const basePos = flowInstance.current?.screenToFlowPosition({ x: event.clientX, y: event.clientY });
      if (!basePos) return;
      const target = targetAt(event.target);
      const droppedFiles = Array.from(dt.files).map((f) => ({ name: f.name, size: f.size }));
      const projDir = projectPathRef.current
        ? projectPathRef.current.replace(/[\\/][^\\/]+$/, "")
        : null;
      void run(async () => {
        for (let i = 0; i < droppedFiles.length; i++) {
          const item = droppedFiles[i];
          setOperationProgress(`Importing ${item.name}…`);
          const summary = await invoke<MegascansAssetSummary>("ingest_dropped_local_file", {
            fileName: item.name,
            fileSize: item.size,
            projectDir: projDir,
          });
          addMegascansAsset(
            summary,
            { x: basePos.x + i * 70, y: basePos.y + i * 55 },
            i === 0 ? target : null,
          );
        }
      });
      return;
    }

    // 3. Literal webpage drag (e.g. fab.com listing card or direct .glb/.usdz/.hdr URL)
    const webDrop = extractDroppedWebUrl(dt);
    if (webDrop && isTauri()) {
      event.preventDefault();
      setDropTarget(null);
      const position = flowInstance.current?.screenToFlowPosition({ x: event.clientX, y: event.clientY });
      if (!position) return;
      const target = targetAt(event.target);
      const dropId = crypto.randomUUID();
      void (async () => {
        try {
          setStatus(`Checking central library for "${webDrop.title || webDrop.url}"…`);
          const outcome = await invoke<FabDropOutcome>("resolve_or_watch_fab_drop", {
            url: webDrop.url,
            titleHint: webDrop.title,
            dropId,
          });
          if (outcome.status === "ready" && outcome.asset) {
            addMegascansAsset(outcome.asset, position, target);
            setStatus(outcome.message);
            return;
          }
          // Place pending node right at drop location and wait for browser download
          const placeholderId = crypto.randomUUID();
          const placeholderNode = storeProject(
            [
              {
                ...seed[0],
                id: placeholderId,
                position,
                data: {
                  ...seed[0].data,
                  label: `⏳ ${outcome.title} (Download in Fab)`,
                  operation: "source",
                  transform: structuredClone(identityTransform),
                },
              },
            ],
            [],
            [],
          ).nodes[0];
          applyProject(
            insertToolbarNode(projectRef.current, placeholderNode, target),
            `Wait for Fab asset ${outcome.title}`,
          );
          select(placeholderId);
          setPendingFabDrops((prev) => ({
            ...prev,
            [dropId]: { nodeId: placeholderId, url: outcome.url, title: outcome.title },
          }));
          setStatus(outcome.message);
        } catch (error) {
          reportStatus(String(error));
        }
      })();
    }
  }
  function addNode(operation: string) {
    const id = crypto.randomUUID();
    const ns=nodes;
    const added:StageNode[] = [
      ...ns,
      {
        ...seed[0],
        id,
        position: { x: 160 + ns.length * 80, y: 180 + ns.length * 60 },
        data: {
          ...seed[0].data,
          label:
            operation === "backgroundPlane" ? "Background Plane" : operation === "magi2" ? "MAGI-2" : operation === "comfyui" ? "ComfyUI" : operation === "materialx" ? "MaterialX" : operation === "material_bind" ? "Material Bind" : operation === "globalskin" ? "GlobalSkin" : operation === "light" ? "Light" : operation === "hdri" ? "HDRI" : operation === "postfx" ? "PostFX" : operation === "hair" ? "Hair" : operation === "fur" ? "Fur" : operation === "cache_edit" ? "Cache Sculptor" : operation === "character" ? "Character" : operation === "camera" ? "Camera" : operation === "metahuman" ? "MetaHuman" : operation === "blender" ? "Blender" : operation === "substance_painter" ? "Substance Painter" : operation === "marvelous_designer" ? "Marvelous Designer" : operation === "zbrush" ? "ZBrush" : operation === "source"
              ? "Source stage"
              : operation === "transform"
                ? "Transform"
                : operation === "assetOverride"
                  ? "Asset Override"
                  : operation === "output"
                  ? "Output"
                  : "Application",
          operation,
          transform: structuredClone(identityTransform),
          ...(operation === "application" ? defaultApplicationFields() : {}),...(operation === "substance_painter" ? { app: "Substance Painter", applicationProfileId: "substance-painter" } : {}),...(operation === "marvelous_designer" ? { app: "Marvelous Designer", applicationProfileId: "marvelous-designer" } : {}),
          ...(operation === "fog" ? { fog: structuredClone(defaultFog) } : {}),...(operation === "postfx" ? { postFx: structuredClone(defaultPostFx) } : {}),
          ...(operation === "fur" ? { fur: structuredClone(defaultFurSettings) } : {}),
          ...(operation === "cache_edit" ? { cacheEdit: structuredClone(defaultCacheEditSettings) } : {}),
          ...(operation === "camera"
            ? {
                cameraViews: [
                  {
                    id: crypto.randomUUID(),
                    name: "Camera 1",
                    camera: {
                      yaw: 35,
                      pitch: 20,
                      zoom: 1,
                      panX: 0,
                      panY: 0,
                      fov: 45,
                      dofEnabled: false,
                      focusDistance: 5,
                      fStop: 5.6,
                      ...(projectRef.current.viewport?.camera ?? {}),
                    },
                  },
                ],
              }
            : {}),
        },
      },
    ];
    applyProject({...projectRef.current,...storeProject(added,edges,dependencies)},"Add node");
    select(id);
  }

  function duplicateNodeById(targetId: string) {
    const current = projectRef.current;
    const expanded = expandProject(current);
    const sourceNode = expanded.nodes.find((n) => n.id === targetId);
    if (!sourceNode) return;
    const newId = crypto.randomUUID();
    const clonedData = structuredClone(sourceNode.data);
    clonedData.label = `${clonedData.label} (copy)`;
    const duplicated: StageNode = {
      ...structuredClone(sourceNode),
      id: newId,
      selected: false,
      position: {
        x: sourceNode.position.x + 40,
        y: sourceNode.position.y + 40,
      },
      data: clonedData,
    };
    const nextNodes = [...expanded.nodes, duplicated];
    applyProject(
      { ...current, ...storeProject(nextNodes, expanded.edges, current.dependencies) },
      "Duplicate node",
    );
    select(newId);
    setInspection(null);
  }
  function deleteNodeById(targetId: string) {
    const current = projectRef.current;
    const expanded = expandProject(current);
    const nextNodes = expanded.nodes.filter((n) => n.id !== targetId);
    const ids = new Set(nextNodes.map((n) => n.id));
    const nextEdges = expanded.edges.filter((e) => ids.has(e.source) && ids.has(e.target));
    const nextPinned =
      current.viewport?.pinnedNodeId === targetId
        ? null
        : current.viewport?.pinnedNodeId ?? null;
    applyProject(
      {
        ...current,
        ...storeProject(nextNodes, nextEdges, current.dependencies),
        viewport: current.viewport ? { ...current.viewport, pinnedNodeId: nextPinned } : current.viewport,
      },
      "Delete node",
    );
    if (selected === targetId) {
      select(nextNodes[0]?.id || "");
    }
    setInspection(null);
  }
  function changeNodeFunction(targetId: string, operation: string) {
    const current = projectRef.current;
    const targetNode = current.nodes.find((n) => n.id === targetId);
    if (!targetNode || targetNode.data.operation === operation) return;
    const patch: Partial<Data> = {
      operation,
      ...(operation !== "source" ? { sourceProjectFollowPin: undefined, sourceConversion: undefined } : {}),
      ...(operation === "application" && !targetNode.data.applicationProfileId
        ? defaultApplicationFields()
        : {}),
    };
    applyProject(editNodeData(current, targetId, patch), "Change node function");
  }
  function update(patch: Partial<Data>) {
    applyProject(editNodeData(projectRef.current, selected, patch),"Edit node",`field:${selected}:${Object.keys(patch).join()}`);
  }
  function drapeCacheToPose(nodeId: string, frame: number) {
    void run(async () => {
      const initial = projectRef.current;
      const session = mediaSession.current;
      const graph = graphPreview(initial, nodeId);
      if (!graph) throw new Error("Connect the skinned garment before running Drape to Pose");
      setOperationProgress("Draping cloth to the current pose…");
      const result = await invoke<{ layer: CacheEditLayer; frames: number }>("usd_request", {
        request: { operation: "cloth_drape_to_pose", graph: JSON.parse(graph), frame },
      });
      const current = projectRef.current;
      const target = current.nodes.find((item) => item.id === nodeId);
      if (session !== mediaSession.current || !target || graphPreview(current, nodeId) !== graph) {
        throw new Error("The input graph changed during Drape to Pose. Run it again on the current graph.");
      }
      const settings = target.data.cacheEdit || defaultCacheEditSettings;
      applyProject(editNodeData(current, nodeId, {
        cacheEdit: {
          ...settings,
          layers: [...settings.layers.filter((layer) => layer.id !== result.layer.id), result.layer],
          activeLayerId: result.layer.id,
          simEnabled: false,
        },
      }), "Drape cloth to pose");
      setStatus(`Drape to Pose completed ${result.frames} frames.`);
    });
  }
  function linkMediaFrame(session: number, nodeId: string, frame: "first" | "last", path: string) {
    const current = projectRef.current;
    const operation = current.nodes.find(n => n.id === nodeId)?.data.operation;
    if (session !== mediaSession.current || !operation || !isMediaNode(operation)) return;
    const field = operation === "comfyui"
      ? frame === "first" ? "comfyFirstFramePath" : "comfyLastFramePath"
      : frame === "first" ? "magiFirstFramePath" : "magiLastFramePath";
    applyProject(editNodeData(current, nodeId, { [field]: path }), `Link ${frame} frame`);
  }
  const frameRevision = (path: string) => frameVersions[fileKey(path)] ?? 0;
  async function captureMediaFrame(nodeId: string, frame: "first" | "last", linkedPath?: string) {
    const session = mediaSession.current;
    const capture = captureFrameRef.current;
    if (!capture) throw new Error("Open a rendered camera view to capture its frame.");
    const time = viewportFrameRef.current;
    const snapshot = await capture();
    const { save } = await import("@tauri-apps/plugin-dialog");
    const destination = await save({
      title: `Save ${frame} frame from active camera`,
      defaultPath: linkedPath && /\.png$/i.test(linkedPath) ? linkedPath : `${frame}-frame-${time}.png`,
      filters: [{ name: "PNG image", extensions: ["png"] }],
    });
    if (!destination || session !== mediaSession.current) return;
    const png = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read the captured camera frame."));
      reader.readAsDataURL(snapshot);
    });
    if (session !== mediaSession.current) return;
    await invoke("save_media_frame_capture", { destination, png });
    if (session !== mediaSession.current) return;
    const key = fileKey(destination);
    setFrameVersions(current => ({ ...current, [key]: (current[key] ?? 0) + 1 }));
    linkMediaFrame(session, nodeId, frame, destination);
  }
  const runComfy = useCallback(async (nodeId: string, job?: ComfyJob, checkFailures = 0) => {
    const session = mediaSession.current;
    const request = `${session}:${nodeId}`;
    if (comfyRequests.current.has(request) ||
        !projectRef.current.nodes.some(n => n.id === nodeId && n.data.operation === "comfyui")) return;
    comfyRequests.current.add(request);
    setComfyRuns(current => ({
      ...current, [nodeId]: { ...current[nodeId], busy: true, error: undefined },
    }));
    let result: ComfyRun;
    try {
      const updated = job
        ? await invoke<ComfyJob>("check_comfy_workflow", { job })
        : await invoke<ComfyJob>("queue_comfy_workflow", { project: projectRef.current, nodeId });
      result = { job: updated, checkFailures: 0 };
    } catch (error) {
      result = { error: String(error), checkFailures: job ? checkFailures + 1 : 0 };
    } finally {
      comfyRequests.current.delete(request);
    }
    if (session !== mediaSession.current) return;
    setComfyRuns(current => ({ ...current, [nodeId]: { ...current[nodeId], ...result, busy: false } }));
  }, []);
  useEffect(() => {
    const waiting = Object.entries(comfyRuns).filter(([, run]) =>
      !run.busy && (run.checkFailures ?? 0) < 3 && isComfyJobActive(run.job));
    if (!waiting.length) return;
    const timer = window.setTimeout(() => {
      for (const [nodeId, run] of waiting) void runComfy(nodeId, run.job, run.checkFailures);
    }, 3000);
    return () => window.clearTimeout(timer);
  }, [comfyRuns, runComfy]);
  async function runMagi(nodeId: string, action:
    { kind: "generate" } | { kind: "check"; jobId: string } | { kind: "save"; jobId: string; destination: string }) {
    const session = mediaSession.current;
    const busy = action.kind === "generate" ? "Generating" : action.kind === "check" ? "Checking" : "Saving";
    setMagiRuns(current => ({ ...current, [nodeId]: { ...current[nodeId], busy, error: undefined } }));
    let result: MagiRun;
    try {
      if (action.kind === "save") {
        await invoke("download_magi_video", { jobId: action.jobId, destination: action.destination });
        const current = projectRef.current;
        if (session === mediaSession.current && current.nodes.some(n => n.id === nodeId)) {
          applyProject(editNodeData(current, nodeId, { magiVideoPath: action.destination }), "Link saved MAGI-2 video");
        }
        result = {};
      } else {
        const job = action.kind === "generate"
          ? await invoke<MagiJob>("generate_magi_video", { project: projectRef.current, nodeId })
          : await invoke<MagiJob>("check_magi_video", { jobId: action.jobId });
        result = { job };
      }
    } catch (error) {
      result = { error: String(error) };
    }
    if (session !== mediaSession.current) return;
    setMagiRuns(current => ({ ...current, [nodeId]: { ...current[nodeId], ...result, busy: undefined } }));
  }
  async function run(task: () => Promise<void>) {
    setBusy(true);
    try {
      await task();
    } catch (e) {
      reportStatus(String(e));
    } finally {
      setOperationProgress("");
      setBusy(false);
    }
  }
  function rescanUsdDependencies(forceAll = true): Promise<void> {
    if (scanPromise.current) return scanPromise.current;
    const task = (async () => {
      const initial = projectRef.current;
      const rootIds = new Set<string>();
      const comfyWorkflowIds = new Set(initial.nodes.map(n => n.data.comfyWorkflowDependencyId));
      for (const n of initial.nodes) {
        if (n.data.inputDependencyId) rootIds.add(n.data.inputDependencyId);
        if (n.data.publishedDependencyId) rootIds.add(n.data.publishedDependencyId);
      }
      const cachedOriginalIds = new Set(initial.nodes.map(n => n.data.sourceConversion?.originalDependencyId));
      for (const dependency of initial.dependencies) {
        if (
          !cachedOriginalIds.has(dependency.id) && !dependency.usdReferences?.length && !comfyWorkflowIds.has(dependency.id) &&
          /\.(usd|usda|usdc|usdz|json|fbx|gltf|glb|obj|goz)$/i.test(dependency.path)
        )
          rootIds.add(dependency.id);
      }
      const sources = Array.from(rootIds)
        .map((id) => initial.dependencies.find((d) => d.id === id))
        .filter((d): d is Dependency => {
          if (!d || !/\.(usd|usda|usdc|usdz|json|fbx|gltf|glb|obj|goz)$/i.test(d.path)) return false;
          if (!forceAll && d.usdReferences && d.usdReferences.length > 0) return false;
          return true;
        });
      let scanned = 0;
      const failures: string[] = [];
      const discoveries: { sourceId: string; sourcePath: string; files: { path: string; kind: "usd" | "asset" }[] }[] = [];
      for (const source of sources) {
        try {
          const result = await invoke<{
            files: { path: string; kind: "usd" | "asset" }[];
          }>("usd_request", {
            request: { operation: "dependencies", path: source.path },
          });
          discoveries.push({ sourceId: source.id, sourcePath: source.path, files: result.files });
          scanned++;
        } catch (error) {
          failures.push(`${source.path}: ${error}`);
        }
      }
      if (discoveries.length > 0) {
        let updated = projectRef.current;
        let changed = false;
        for (const item of discoveries) {
          if (
            updated.dependencies.some(
              (d) => d.id === item.sourceId && fileKey(d.path) === fileKey(item.sourcePath),
            )
          ) {
            updated = mergeUsdDiscovery(updated, item.sourceId, item.files);
            changed = true;
          }
        }
        if (changed) {
          applyProject(updated, "Discover dependencies", null, false);
        }
      }
      reportStatus(
        failures.length
          ? `Warning: scanned ${scanned} USD source(s); ${failures.length} could not be scanned. ${failures.join("; ")}`
          : `Discovered dependencies from ${scanned} USD source(s), including missing references. No files were modified.`,
      );
    })();
    scanPromise.current = task;
    void task.finally(() => {
      if (scanPromise.current === task) scanPromise.current = null;
    });
    return task;
  }
  async function browse() {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const path = await open({
      multiple: false,
      filters: [
        {
          name: "Scene, motion and asset sources",
          extensions: ["usd", "usda", "usdc", "usdz", "bvh", "abc", "fbx", "glb", "gltf", "json", "obj", "vdb", "goz", "sublayer", "orchflow"],
        },
        { name: "USD stage", extensions: ["usd", "usda", "usdc", "usdz"] },
        { name: "BVH motion", extensions: ["bvh"] },
        { name: "Megascans / Fab (JSON / GLB / FBX)", extensions: ["json", "glb", "gltf", "fbx"] },
        { name: "Sublayer project", extensions: ["sublayer", "orchflow"] },
        { name: "Alembic", extensions: ["abc"] },
        { name: "Wavefront OBJ", extensions: ["obj"] },
        { name: "OpenVDB", extensions: ["vdb"] },
        { name: "ZBrush GoZ", extensions: ["goz"] },
      ],
    });
    if (path) {
      const id = await invoke<string | null>("find_dependency", {
        path,
        dependencies: projectModel.dependencies,
      });
      const existing = projectModel.dependencies.find((d) => d.id === id);
      update({ path: existing?.path || path });
      await rescanUsdDependencies();
      setStatus(
        existing
          ? `Warning: already registered as ${existing.id}. Reused the existing dependency; this node now uses that original file link.`
          : "Linked the original source file.",
      );
    }
  }

  async function convertSourceToUsd() {
    const initial = projectRef.current;
    const source = initial.nodes.find(item => item.id === selected);
    if (!source || source.data.operation !== "source") return;
    const existing = source.data.sourceConversion;
    const original = initial.dependencies.find(dep => dep.id === (existing?.originalDependencyId ?? source.data.inputDependencyId));
    const active = initial.dependencies.find(dep => dep.id === source.data.inputDependencyId);
    if (!original || !active) throw new Error("Source file link is missing");
    const { save } = await import("@tauri-apps/plugin-dialog");
    const destination = existing ? active.path : await save({
      defaultPath: original.path.replace(/\.(abc|obj|vdb|goz|fbx|gltf|glb|json|sublayer|orchflow)$/i, "") + ".usdc",
      filters: [{ name: "USD stage", extensions: ["usdc", "usda", "usd"] }],
    });
    if (!destination) return;
    if (!existing && initial.dependencies.some(dep => fileKey(dep.path) === fileKey(destination))) throw new Error("Choose a new destination for the Source USD cache.");
    const cache = existing ?? { originalDependencyId: original.id, cacheId: crypto.randomUUID(), revision: 0, followPin: !!source.data.sourceProjectFollowPin };
    const session = mediaSession.current;
    const result = await invoke<{ destination: string; primCount: number }>("usd_request", {
      request: { operation: "convert_source_to_usd", path: original.path, destination,
        cacheId: cache.cacheId, replace: !!existing, sourceProjectFollowPin: cache.followPin,
        sourceVariableOverrides: source.data.sourceVariableOverrides,
        megascansLod: source.data.megascansLod, megascansResolution: source.data.megascansResolution,
        megascansNormalConvention: source.data.megascansNormalConvention },
    });
    const current = projectRef.current;
    const target = current.nodes.find(item => item.id === source.id);
    if (session !== mediaSession.current || !target || target.data.inputDependencyId !== source.data.inputDependencyId || JSON.stringify(target.data.sourceConversion) !== JSON.stringify(existing)) {
      throw new Error("The Source changed during conversion. The exported USD is available at " + result.destination);
    }
    const registered = registerFiles(current.dependencies, [result.destination], "usd");
    applyProject({ ...current, dependencies: registered.dependencies, nodes: current.nodes.map(item => item.id === source.id
      ? { ...item, data: { ...item.data, inputDependencyId: registered.ids[0], sourceProjectFollowPin: false,
        sourceConversion: { ...cache, revision: cache.revision + 1 } } } : item) }, existing ? "Reconvert Source USD" : "Convert Source to USD cache");
    setViewportReloadRequest(prev => ({ seq: prev.seq + 1, nodeId: source.id }));
    await rescanUsdDependencies(false);
    setStatus(`${existing ? "Refreshed" : "Activated"} Source USD cache (${result.primCount} prims).`);
  }

  async function deleteSourceConversion() {
    const initial = projectRef.current;
    const source = initial.nodes.find(item => item.id === selected);
    const cache = source?.data.sourceConversion;
    if (!source || !cache) return;
    const active = initial.dependencies.find(dep => dep.id === source.data.inputDependencyId);
    const original = initial.dependencies.find(dep => dep.id === cache.originalDependencyId);
    if (!active || !original) throw new Error("Source conversion links are missing");
    const restored = { ...initial, nodes: initial.nodes.map(item => item.id === source.id ? { ...item,
      data: { ...item.data, inputDependencyId: original.id, sourceProjectFollowPin: cache.followPin, sourceConversion: null } } : item) };
    const shared = referencedBy(restored, active.id).length > 0;
    const session = mediaSession.current;
    const { confirm } = await import("@tauri-apps/plugin-dialog");
    if (!await confirm(shared ? "Restore the original Source? The USD cache is linked by another node and will be kept." : `Delete the generated USD cache and restore the original Source?\n${active.path}`, { title: "Delete Source cache", kind: "warning" })) return;
    if (session !== mediaSession.current || projectRef.current !== initial) throw new Error("The project changed while confirming cache deletion.");
    if (!shared) await invoke("usd_request", { request: { operation: "delete_source_conversion", destination: active.path, cacheId: cache.cacheId } });
    const current = projectRef.current;
    const target = current.nodes.find(item => item.id === source.id);
    if (session !== mediaSession.current || !target || target.data.sourceConversion?.cacheId !== cache.cacheId) throw new Error("The Source changed while deleting its cache.");
    const dependencies = shared ? current.dependencies : current.dependencies.filter(dep => dep.id !== active.id)
      .map(dep => dep.usdReferences ? { ...dep, usdReferences: dep.usdReferences.filter(ref => ref.sourceDependencyId !== active.id) } : dep);
    applyProject({ ...current, dependencies, nodes: current.nodes.map(item => item.id === source.id ? { ...item,
      data: { ...item.data, inputDependencyId: original.id, sourceProjectFollowPin: cache.followPin, sourceConversion: null } } : item)
    }, "Delete Source USD cache");
    setViewportReloadRequest(prev => ({ seq: prev.seq + 1, nodeId: source.id }));
    await rescanUsdDependencies(false);
    setStatus(shared ? "Restored the original Source. Shared USD cache kept." : "Deleted the USD cache and restored the original Source.");
  }
  async function openProjectAtPath(path: string, options?: { isBackup?: boolean }) {
    const isBackup = options?.isBackup ?? /\.bak$/i.test(path);
    setOperationProgress(isBackup ? "Recovering backup project..." : "Loading project...");
    const p = await invoke<StoredProject>("load_project", { path });
    desktopProjectId.current = crypto.randomUUID();
    mediaSession.current++;
    setComfyRuns({});
    setMagiRuns({});
    setFrameVersions({});
    setCameraModeRequest(0);
    setLastScenePreviewId("");
    history.current.clear();historyChanged(v=>v+1);setMaterialXEditorId(null);setProceduralEditorOpen(false);
    applyProject(p, isBackup ? "Recover backup" : "Open project", null, false);
    select(p.nodes[0]?.id || "");
    setInspection(null);
    setOperationProgress("Discovering USD dependencies...");
    await rescanUsdDependencies(false);
    if (isBackup) {
      projectPathRef.current = null;
      setProjectName(
        path
          .split(/[\\/]/)
          .pop()
          ?.replace(/(?:\.\d+)?\.sublayer\.bak$/i, "")
          .replace(/\.bak$/i, "") || "Recovered",
      );
      setStatus(`Recovered backup ${path}. Press Ctrl+S or Save project to save as a .sublayer file.`);
    } else {
      projectPathRef.current = path;
      recordLastProject(path);
      setProjectName(path.split(/[\\/]/).pop()?.replace(/\.(sublayer|orchflow|json)$/i,"") || "Untitled");
      setStatus(`Opened ${path}`);
    }
  }
  const bridgeStateRef = useRef({
    selected,
    activeTab,
    status,
    projectName,
    openProjectAtPath,
    applyProject,
    pin,
    select,
    setActiveTab,
  });
  bridgeStateRef.current = {
    selected,
    activeTab,
    status,
    projectName,
    openProjectAtPath,
    applyProject,
    pin,
    select,
    setActiveTab,
  };
  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void (async () => {
      const stop = await listen<{
        requestId: string;
        action: string;
        args?: Record<string, unknown>;
      }>("orchflow://mcp-command", async ({ payload }) => {
        const { requestId, action, args = {} } = payload;
        const reply = async (ok: boolean, result?: unknown, error?: string) => {
          try {
            await invoke("mcp_bridge_reply", {
              requestId,
              ok,
              result: ok ? (result ?? null) : null,
              error: ok ? null : (error ?? "Unknown error"),
            });
          } catch {}
        };
        try {
          const ctx = bridgeStateRef.current;
          const current = projectRef.current;
          if (action === "get_state") {
            await reply(true, {
              projectName: ctx.projectName,
              projectPath: projectPathRef.current,
              projectSessionId: desktopProjectId.current,
              activeTab: ctx.activeTab,
              selectedNodeId: ctx.selected,
              pinnedNodeId: current.viewport?.pinnedNodeId ?? null,
              viewport: current.viewport ?? null,
              status: ctx.status,
              error: (ctx as Record<string, unknown>).error ?? null,
              viewportError: (ctx as Record<string, unknown>).viewportError ?? null,
              nodes: current.nodes.map((n) => {
                const d = n.data;
                const op = d.operation;
                let settings: Record<string, unknown> | undefined;
                if (op === "light") settings = { lightOverrides: d.lightOverrides ?? [], scale: d.scale ?? 1, lightIntensityScale: d.lightIntensityScale ?? 1 };
                else if (op === "hdri") settings = { hdri: d.hdri ?? null };
                else if (op === "fog") settings = { fog: d.fog ?? defaultFog };
                else if (op === "postfx") settings = { postFx: d.postFx ?? null };
                else if (op === "materialx") settings = d.materialXRules ? { materialXRules: d.materialXRules } : { materialX: d.materialX ?? null };
                else if (op === "transform") settings = { transform: d.transform ?? null, sceneTransform: d.sceneTransform ?? null, transformTargets: d.transformTargets ?? null };
                else if (op === "pose") settings = { pose: d.pose ?? null };
                else if (op === "animation") settings = { animation: d.animation ?? null };
                else if (op === "instancer") settings = { instancer: d.instancer ?? defaultInstancer };
                else if (op === "delete") settings = { deletePaths: d.deletePaths ?? [] };
                else if (op === "camera") settings = { camera: d.camera ?? null, cameraViews: d.cameraViews ?? [], cameraOverrides: d.cameraOverrides ?? {} };
                else if (op === "blender") settings = { blenderScene: d.blenderScene ?? null, blenderSelections: d.blenderSelections ?? [], blenderMaterialMode: d.blenderMaterialMode ?? null, blenderExportSkeletons: d.blenderExportSkeletons ?? null, blenderGeometryNodeObject: d.blenderGeometryNodeObject ?? null, blenderGeometryNodeParams: d.blenderGeometryNodeParams ?? null, scale: d.scale ?? 1 };
                else if (op === "hair" && d.hair) {
                  const { groomDeltas: _g, ...hairSummary } = d.hair as Record<string, unknown>;
                  settings = { hair: hairSummary };
                }
                return {
                  id: n.id,
                  operation: op,
                  label: d.label,
                  ...(settings ? { settings } : {}),
                };
              }),
              edges: current.edges,
            });
          } else if (action === "close") {
            await reply(true, { closing: true });
            window.close();
          } else if (action === "open_project") {
            const path = String(args.path ?? "");
            if (!path) throw new Error("path is required");
            await ctx.openProjectAtPath(path);
            await reply(true, { opened: path, nodes: projectRef.current.nodes.length });
          } else if (action === "select_node") {
            const nodeId = String(args.nodeId ?? "");
            if (!current.nodes.some((n) => n.id === nodeId)) {
              throw new Error(`Node not found: ${nodeId}`);
            }
            ctx.select(nodeId);
            await reply(true, { selectedNodeId: nodeId });
          } else if (action === "pin_node") {
            const nodeId = args.nodeId == null ? null : String(args.nodeId);
            if (nodeId !== null && !current.nodes.some((n) => n.id === nodeId)) {
              throw new Error(`Node not found: ${nodeId}`);
            }
            ctx.pin(nodeId);
            await reply(true, { pinnedNodeId: nodeId });
          } else if (action === "set_viewport") {
            const nextViewport: ViewportSettings = {
              ...(current.viewport ?? { pinnedNodeId: null }),
            };
            if (typeof args.renderer === "string") nextViewport.renderer = args.renderer as ViewportSettings["renderer"];
            if (typeof args.ovrtxMode === "string") nextViewport.ovrtxMode = args.ovrtxMode as ViewportSettings["ovrtxMode"];
            if (typeof args.upAxis === "string") nextViewport.upAxis = args.upAxis as ViewportSettings["upAxis"];
            if (typeof args.materials === "string") nextViewport.materials = args.materials as ViewportSettings["materials"];
            ctx.applyProject({ ...current, viewport: nextViewport }, "MCP viewport update");
            if (args.activeTab === "canvas" || args.activeTab === "applications") {
              ctx.setActiveTab(args.activeTab);
            }
            await reply(true, { viewport: nextViewport });
          } else if (action === "get_project_snapshot") {
            if (args.projectSessionId !== desktopProjectId.current) {
              throw new Error("The active Sublayer project changed. Confirm the intended project and retry.");
            }
            await reply(true, { snapshot: JSON.stringify(current) });
          } else if (action === "add_source") {
            if (args.projectSessionId !== desktopProjectId.current) {
              throw new Error("The active Sublayer project changed. Confirm the intended project before adding the Source.");
            }
            const path = typeof args.path === "string" ? args.path.trim() : "";
            const name = typeof args.name === "string" ? args.name.trim() : "";
            if (!path || !name) throw new Error("A Source path and name are required");
            const added = appendLinkedSource(current, path, name);
            const next = args.preview === true ? {
              ...added.project,
              viewport: { ...added.project.viewport, pinnedNodeId: added.node.id },
            } : added.project;
            if (added.project !== current || next.viewport?.pinnedNodeId !== current.viewport?.pinnedNodeId) {
              ctx.applyProject(next, `Add Source ${added.node.data.label}`);
            }
            ctx.setActiveTab("canvas");
            ctx.select(added.node.id);
            setSceneMode(false);
            setGraphModeRequest(value => value + 1);
            requestAnimationFrame(() => {
              if (desktopProjectId.current !== args.projectSessionId) return;
              const { x, y } = added.node.position;
              void flowInstance.current?.setCenter(x + 125, y + 75, { zoom: 0.9 });
            });
            await reply(true, {
              nodeId: added.node.id, name: added.node.data.label, path,
              created: added.project !== current, pinnedNodeId: next.viewport?.pinnedNodeId ?? null,
            });
          } else if (action === "apply_project") {
            if (args.expectedSnapshot !== undefined && (
              args.projectSessionId !== desktopProjectId.current || args.expectedSnapshot !== JSON.stringify(current)
            )) {
              throw new Error("The live project changed during the edit. Read its current state and retry.");
            }
            const nextProject = args.project as StoredProject | undefined;
            if (!nextProject || !Array.isArray(nextProject.nodes)) {
              throw new Error("Invalid project payload");
            }
            const label = typeof args.label === "string" ? args.label : "MCP apply project";
            ctx.applyProject(nextProject, label, null, true);
            const selectId = typeof args.selectNodeId === "string" ? args.selectNodeId : "";
            if (selectId && nextProject.nodes.some((n) => n.id === selectId)) {
              ctx.select(selectId);
            } else if (!nextProject.nodes.some((n) => n.id === ctx.selected)) {
              ctx.select(nextProject.nodes[0]?.id || "");
            }
            await reply(true, { applied: true, nodes: nextProject.nodes.length });
          } else if (action === "tutorial_action") {
            const { runTutorialAction } = await import("./components/TutorialPointer");
            const result = await runTutorialAction(args as Record<string, unknown>, {
              getProject: () => projectRef.current,
              applyProject: ctx.applyProject,
              select: ctx.select,
            });
            await reply(true, result);
          } else {
            await reply(false, undefined, `Unknown desktop action: ${action}`);
          }
        } catch (err) {
          await reply(false, undefined, err instanceof Error ? err.message : String(err));
        }
      });
      if (disposed) stop();
      else unlisten = stop;
    })();
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);
  async function saveProjectAtPath(path: string) {
    setOperationProgress("Saving project and live adjustments...");
    const latestProject = projectRef.current;
    try {
      await invoke("save_project", { path, project: latestProject });
    } catch (error) {
      const { message } = await import("@tauri-apps/plugin-dialog");
      await message(String(error), { title: "Project could not be saved", kind: "error" });
      throw error;
    }
    setDependencies(latestProject.dependencies);
    projectPathRef.current = path;
    recordLastProject(path);
    setProjectName(path.split(/[\\/]/).pop()?.replace(/\.(sublayer|orchflow|json)$/i, "") || "Untitled");
    setStatus(`Saved ${path}`);
  }
  async function recoverBackupProject() {
    const { open } = await import("@tauri-apps/plugin-dialog");
    const defaultDir = projectPathRef.current?.replace(/[\\/][^\\/]+$/, "") || undefined;
    const path = await open({
      title: "Recover Sublayer backup",
      defaultPath: defaultDir,
      filters: [{ name: "Sublayer backup (.sublayer.bak)", extensions: ["bak"] }],
      multiple: false,
    });
    if (!path || Array.isArray(path)) return;
    await openProjectAtPath(path, { isBackup: true });
  }
  async function project(saveProject: boolean) {
    const { open, save } = await import("@tauri-apps/plugin-dialog");
    const path = saveProject
      ? await save({ filters: [{ name: "Sublayer", extensions: ["sublayer"] }] })
      : await open({
          filters: [
            { name: "Sublayer", extensions: ["sublayer", "orchflow"] },
            { name: "Legacy project (.orchflow)", extensions: ["orchflow"] },
          ],
          multiple: false,
        });
    if (!path || Array.isArray(path)) return;
    if (saveProject) {
      await saveProjectAtPath(path);
    } else {
      await openProjectAtPath(path);
    }
  }
  async function cacheNodeStage(nodeId: string) {
    const projectPath = projectPathRef.current;
    if (!projectPath) {
      throw new Error("Save the project first so a project folder is set for disk caching.");
    }
    const current = projectRef.current;
    const targetNode = current.nodes.find((n) => n.id === nodeId);
    if (!targetNode) return;
    const projectDir = projectPath.replace(/[\\/][^\\/]+$/, "");
    const graphJson = graphPreview(current, nodeId, false, projectDir);
    const result = await invoke<{ cachePath: string; nodeId: string; bytes: number }>("usd_request", {
      request: {
        operation: "cache_node_stage",
        graph: JSON.parse(graphJson),
        nodeId,
        projectPath,
        frame: seekFrameRequest?.frame ?? 0,
      },
    });
    const outgoing = new Map<string, string[]>();
    for (const e of projectRef.current.edges) {
      const list = outgoing.get(e.source);
      if (list) list.push(e.target);
      else outgoing.set(e.source, [e.target]);
    }
    const downstreamIds = new Set<string>();
    const queue = [...(outgoing.get(nodeId) ?? [])];
    while (queue.length > 0) {
      const id = queue.pop()!;
      if (downstreamIds.has(id)) continue;
      downstreamIds.add(id);
      for (const dst of outgoing.get(id) ?? []) {
        if (!downstreamIds.has(dst)) queue.push(dst);
      }
    }
    const downstreamCachePaths: string[] = [];
    const next: StoredProject = {
      ...projectRef.current,
      nodes: projectRef.current.nodes.map((n) => {
        if (n.id === nodeId) {
          return { ...n, data: { ...n.data, diskCachePath: result.cachePath } };
        }
        if (downstreamIds.has(n.id) && n.data.diskCachePath) {
          downstreamCachePaths.push(n.data.diskCachePath);
          const { diskCachePath: _removed, ...restData } = n.data;
          return { ...n, data: restData };
        }
        return n;
      }),
    };
    if (isTauri()) {
      for (const cachePath of downstreamCachePaths) {
        void invoke("usd_request", { request: { operation: "release_node_cache", cachePath } }).catch(() => {});
      }
    }
    applyProject(next, targetNode.data.diskCachePath ? `Recache ${targetNode.data.label}` : `Cache ${targetNode.data.label}`);
    setStatus(`Cached ${targetNode.data.label} to ${result.cachePath}`);
  }
  async function releaseNodeCache(nodeId: string) {
    const current = projectRef.current;
    const targetNode = current.nodes.find((n) => n.id === nodeId);
    if (!targetNode?.data.diskCachePath) return;
    const cachePath = targetNode.data.diskCachePath;
    await invoke("usd_request", {
      request: {
        operation: "release_node_cache",
        cachePath,
      },
    });
    const next: StoredProject = {
      ...projectRef.current,
      nodes: projectRef.current.nodes.map((n) => {
        if (n.id !== nodeId) return n;
        const { diskCachePath: _removed, ...restData } = n.data;
        return { ...n, data: restData };
      }),
    };
    applyProject(next, `Release cache on ${targetNode.data.label}`);
    setStatus(`Released disk cache for ${targetNode.data.label}`);
  }
  async function extractFromNode(nodeId: string) {
    const original = projectRef.current;
    const root = original.nodes.find(node => node.id === nodeId);
    if (!root) return;
    const needsParent = original.edges.some(edge => edge.target === nodeId);
    const { save } = await import("@tauri-apps/plugin-dialog");
    const filters = [{ name: "Sublayer project", extensions: ["sublayer"] }];
    const destination = await save({
      title: "Name the extracted project",
      defaultPath: `${root.data.label.replace(/[<>:"/\\|?*]/g, "_") || "Extracted branch"}.sublayer`,
      filters,
    });
    if (!destination) return;

    const currentPath = projectPathRef.current;
    const writableParentPath = currentPath && /\.(sublayer|json)$/i.test(currentPath) ? currentPath : null;
    const parentPath = needsParent
      ? writableParentPath || await save({ title: "Save the original project for the Source link", defaultPath: "Original.sublayer", filters })
      : null;
    if (needsParent && !parentPath) return;
    if ([currentPath, parentPath].some(path => path && fileKey(path) === fileKey(destination))) {
      throw new Error("Choose a different filename for the extracted project.");
    }
    if (projectRef.current !== original) throw new Error("The graph changed. Run Extract from here again.");
    const branch = extractBranch(original, nodeId, parentPath);
    if (branch.predecessor && parentPath) {
      const upstream = { ...original, viewport: { ...original.viewport, pinnedNodeId: branch.predecessor } };
      await invoke("save_project", { path: parentPath, project: upstream, createOnly: !writableParentPath });
      projectPathRef.current = parentPath;
      recordLastProject(parentPath);
      setProjectName(parentPath.split(/[\\/]/).pop()?.replace(/\.(sublayer|orchflow|json)$/i, "") || "Untitled");
      applyProject(upstream, "Pin extracted branch input");
    }
    await invoke("save_project", { path: destination, project: branch.project, createOnly: true });
    setStatus(`Extracted branch to ${destination}`);
  }
  return (
    <main>
      <dialog ref={clearSceneDialog} className="clear-scene-dialog"
        aria-labelledby="clear-scene-title" aria-describedby="clear-scene-description"
        onCancel={()=>setClearScenePrompt(false)}>
        <h2 id="clear-scene-title">Clear scene?</h2>
        <p id="clear-scene-description">All nodes and connections will be removed and unsaved changes discarded. This cannot be undone.</p>
        <p className="hint">Your saved project and linked files stay on disk.</p>
        <div className="clear-scene-actions">
          <button autoFocus onClick={()=>setClearScenePrompt(false)}>Cancel</button>
          <button className="clear-scene-confirm" disabled={busy} onClick={clearScene}>Clear scene</button>
        </div>
      </dialog>
      <header>
        <div className="header-row header-top">
        <div className="brand">
          ◈{" "}
          <div>
            Sublayer<small>USD WORKSPACE</small>
          </div>
        </div>
        <nav>
          <button className="nav-action" disabled={!history.current.past.length || busy || activeTab!=="canvas"} title="Undo project edit (Ctrl+Z)" onClick={()=>travel("undo")}>Undo</button>
          <button className="nav-action" disabled={!history.current.future.length || busy || activeTab!=="canvas"} title="Redo project edit (Ctrl+Shift+Z / Ctrl+Y)" onClick={()=>travel("redo")}>Redo</button>
          <span className="nav-divider" aria-hidden="true" />
          <button className={"nav-tab" + (activeTab==="canvas"?" chosen":"")} onClick={()=>setActiveTab("canvas")}>Canvas</button>
          <button className={"nav-tab" + (activeTab==="applications"?" chosen":"")} onClick={()=>setActiveTab("applications")}>Applications</button>
          <button
            className={"nav-action" + (megascansOpen ? " chosen" : "")}
            title="Browse I:\EpicGames\Megascans or import Fab assets"
            onClick={() => {
              setActiveTab("canvas");
              setMegascansOpen((v) => !v);
            }}
          >
            ◈ Megascans / Fab
          </button>
          <button
            type="button"
            className="nav-action"
            aria-label="Confirm flatten"
            aria-pressed={confirmPreviewFlatten}
            title={confirmPreviewFlatten
              ? "RTX will ask the next time the viewport needs to flatten USD. Reload stage to request a fresh preview."
              : "Enable confirmation before RTX flattens USD for a preview."}
            onClick={() => {
              const next = !confirmPreviewFlatten;
              setConfirmPreviewFlatten(next);
              try {
                localStorage.setItem("sublayer.confirmPreviewFlatten", String(next));
              } catch {
                // Keep the setting active for this session if storage is unavailable.
              }
            }}
          >
            Confirm flatten {confirmPreviewFlatten ? "on" : "off"}
          </button>
          <button className="nav-action" type="button" onClick={() => {
            setActiveTab("canvas");
            setVariableRefresh((revision) => revision + 1);
            if (materialXEditorId && projectModel.nodes.some((node) =>
              node.id === materialXEditorId && node.data.operation === "materialx")) {
              setProceduralTabRequest((request) => request + 1);
            } else {
              setProceduralEditorOpen(true);
            }
          }}>Procedural Editor</button>
          <button className="nav-action" disabled={!isTauri()} onClick={() => void invoke("open_fab_browser").catch(e => reportStatus(String(e)))}>Fab Browser</button>
          {backendOutdated && (
            <button
              className="nav-action"
              onClick={() =>
                run(async () => {
                  await navigator.clipboard.writeText(
                    JSON.stringify(projectModel, null, 2),
                  );
                  setStatus(
                    "Project JSON copied. Paste it into a .sublayer file before restarting.",
                  );
                })
              }
            >
              Copy project JSON
            </button>
          )}
          <span className="nav-divider" aria-hidden="true" />
          <button className="nav-action nav-action-danger" disabled={busy || (!nodes.length && !dependencies.length)}
            title="Clear the scene and start a new project" onClick={()=>setClearScenePrompt(true)}>
            Clear scene
          </button>
          <button className="nav-action" disabled={busy} onClick={() => run(() => project(false))}>
            Open project
          </button>
          <button
            className="nav-action"
            disabled={busy || !lastProjectPath}
            title={lastProjectPath ? `Reopen ${lastProjectPath}` : "No recent project"}
            onClick={() => lastProjectPath && run(() => openProjectAtPath(lastProjectPath))}
          >
            Last project
          </button>
          <button
            className="nav-action"
            disabled={busy}
            title="Browse and recover a .sublayer.bak backup file"
            onClick={() => run(() => recoverBackupProject())}
          >
            Recover backup
          </button>
          <button
            className="nav-action"
            disabled={busy}
            title="Save project (Ctrl+S saves the active project)"
            onClick={() => run(() => project(true))}
          >
            Save project
          </button>
        </nav>
        <div className="header-right">
          <select
            className="theme-select"
            aria-label="Workspace theme"
            title="Workspace theme"
            value={themeId}
            onChange={(e) => setThemeId(e.target.value)}
          >
            {Object.entries(THEMES).map(([id, t]) => (
              <option key={id} value={id}>
                {t.label}
              </option>
            ))}
          </select>
          <small className="badge">HYDRA / 02</small>
        </div>
        </div>
        <div className="header-row header-nodes" role="toolbar" aria-label="Add nodes" onWheel={e => { if (e.currentTarget.scrollWidth > e.currentTarget.clientWidth && Math.abs(e.deltaY) > Math.abs(e.deltaX)) { e.preventDefault(); e.currentTarget.scrollLeft += e.deltaY; } }}>
          {toolbarOperations.map(operation=><button key={operation} className="nav-draggable" draggable title={isMediaNode(operation) ? "Add a standalone media node" : "Click to add, or drag onto an edge or node to connect and make space"}
            onDragStart={e=>{setGraphModeRequest(n=>n+1);e.dataTransfer.setData("application/orchflow-node",operation);e.dataTransfer.effectAllowed="copy";}}
            onDragEnd={()=>setDropTarget(null)} onClick={()=>addNode(operation)}>
            <span className="drag-grip" aria-hidden="true" />
            ＋ {operation === "backgroundPlane"?"Background Plane":operation === "magi2"?"MAGI-2":operation === "comfyui"?"ComfyUI":operation === "materialx"?"MaterialX":operation === "material_bind"?"Material Bind":operation === "globalskin"?"GlobalSkin":operation === "light"?"Light":operation === "hdri"?"HDRI":operation === "postfx"?"PostFX":operation === "hair"?"Hair":operation === "fur"?"Fur":operation === "cache_edit"?"Cache Sculptor":operation === "character"?"Character":operation === "camera"?"Camera":operation === "metahuman"?"MetaHuman":operation === "blender"?"Blender":operation === "substance_painter"?"Substance Painter":operation === "marvelous_designer"?"Marvelous Designer":operation === "zbrush"?"ZBrush":operation === "assetOverride"?"Asset Override":operation[0].toUpperCase()+operation.slice(1)}
          </button>)}
        </div>
      </header>
      {operationProgress&&<div className="project-progress"><OperationProgress label={operationProgress}/></div>}
      {status.includes("Warning:") && (
        <div className="project-warning" role="alert">
          <span>{status}</span>
          <button onClick={() => setStatus("Ready")}>Dismiss</button>
        </div>
      )}
      {megascansOpen && activeTab === "canvas" && (
        <Suspense fallback={null}>
          <MegascansPanel
            onAddAsset={(asset) => addMegascansAsset(asset)}
            onDragStartCanvasMode={() => setGraphModeRequest((n) => n + 1)}
            onDragEndCanvas={() => setDropTarget(null)}
            onStatus={reportStatus}
            onSettings={() => { setMegascansOpen(false); setSettingsTarget(v => ({ id: "megascans-library", visit: v.visit + 1 })); setActiveTab("applications"); }}
            onClose={() => setMegascansOpen(false)}
          />
        </Suspense>
      )}
      <CanvasReferenceContext.Provider value={referencePicker}>
      {proceduralEditorOpen && (
        <section ref={proceduralWindow.windowRef} style={proceduralWindow.style}
          className="materialx-window procedural-window" role="dialog" aria-label="Procedural Editor">
          <header {...proceduralWindow.headerDrag}>
            <strong>Procedural Editor</strong>
            <button type="button" onClick={() => setProceduralEditorOpen(false)}>Close</button>
          </header>
          <Suspense fallback={null}>
            <ProceduralEditor project={projectModel} sourceVariables={sourceVariables} graph={proceduralGraph ?? emptyProceduralGraph}
              onGraphChange={(graph, dependencies) => applyProject({
                ...projectRef.current,
                dependencies: dependencies ?? projectRef.current.dependencies,
                proceduralGraph: graph.nodes.length ? graph : undefined,
              }, "Edit procedural graph")} />
          </Suspense>
        </section>
      )}
      {materialXEditorId && projectModel.nodes.some(n=>n.id===materialXEditorId && n.data.operation==="materialx") && <Suspense fallback={null}><MaterialXPanel key={materialXEditorId} project={projectModel} nodeId={materialXEditorId} frame={viewportFrame} sourceVariables={sourceVariables} proceduralTabRequest={proceduralTabRequest} pendingPrimDrop={materialXPrimDrop} onProjectChange={applyProject} onClose={()=>setMaterialXEditorId(null)}/></Suspense>}
      </CanvasReferenceContext.Provider>
      {overrideNodeId && projectModel.nodes.some(n => n.id === overrideNodeId) && (
        <div className="override-backdrop" onKeyDown={e => {
          if(e.key === "Escape") setOverrideNodeId(null);
          if(e.key === "Tab") {
            const controls = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled),input:not(:disabled),select:not(:disabled),[tabindex="0"]'));
            const first = controls[0], last = controls[controls.length-1];
            if(e.shiftKey && document.activeElement === first) {e.preventDefault(); last?.focus();}
            else if(!e.shiftKey && document.activeElement === last) {e.preventDefault(); first?.focus();}
          }
        }}>
          <div className="override-modal" role="dialog" aria-modal="true" aria-label="Asset overrides">
            <button autoFocus onClick={() => setOverrideNodeId(null)}>Done</button>
            <Suspense fallback={<p className="hint">Loading dependencies...</p>}><DependencyTable key={overrideNodeId} nodeId={overrideNodeId} project={projectModel} onChange={applyProject} onStatus={reportStatus} onRescan={rescanUsdDependencies} onDiscoverFiles={(files) => applyProject(mergeDiscoveredInputs(projectRef.current, files), "Discover dependencies", null, false)}/></Suspense>
          </div>
        </div>
      )}
        <div className="application-tab-host" hidden={activeTab!=="applications"}>
          {activeTab==="applications" && <Suspense fallback={null}>
            <ApplicationSettings focusProfileId={settingsTarget.id} focusVisit={settingsTarget.visit}/>
            <MotionPluginSettings onChange={() => setMotionPluginRevision(value => value + 1)} />
          </Suspense>}
        </div>
        <section className="workspace" style={activeTab==="applications"?{display:"none"}:undefined}>
          <SceneOverview footer={<ProjectVariablesPanel variables={globalVariables}
            onChange={(variables, editingId) => applyProject({ ...projectRef.current, globalVariables: variables },
              "Edit project variables", editingId ? `variable:${editingId}` : null)}
            onCommit={() => history.current.endGroup()} />}
            frame={viewportFrame} path={target.path} graph={target.graph} ready={hierarchyReady} selected={selectedPrim} onSelect={(path,type)=>{
            if (activeReference?.kind === "prim" || (activeReference?.kind === "material" && type === "Material")) referencePicker.complete(activeReference, path);
            else selectViewportPrim(path);
          }} onAddToMaterialX={materialXEditorId && projectModel.nodes.some(n=>n.id===materialXEditorId && n.data.operation==="materialx") ? (primPath)=>setMaterialXPrimDrop(c=>({primPath,seq:(c?.seq ?? 0)+1})) : undefined} isolatedPrim={isolatedPrim} hiddenPrims={hiddenPrims} onHidePrim={p=>setHiddenPrims(prev=>prev.includes(p)?prev:[...prev,p])} onShowPrim={p=>setHiddenPrims(prev=>prev.filter(x=>x!==p))} onIsolatePrim={p=>setIsolatedPrim(cur=>cur===p?null:p)} onShowAll={()=>{setHiddenPrims([]);setIsolatedPrim(null);}} onStatus={reportStatus} width={outlinerWidth} resizing={resizingOutliner} onStartResize={startOutlinerResize}/>
          <div className={"canvas " + (sceneMode ? "scene-mode" : "")} data-reference-pick={surfacePickActive ? "surface" : activeReference?.kind} onDrop={dropNode} onDragOver={e=>{
            if(isExternalAssetDrag(e.dataTransfer)){e.preventDefault();e.dataTransfer.dropEffect="copy";const target=targetAt(e.target);setDropTarget(previous=>JSON.stringify(previous)===JSON.stringify(target)?previous:target);}
          }} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))setDropTarget(null);}}>
            <NativeViewport key={currentProjectSession}
              frontOrthoRequest={frontOrthoRequest}
              orthoViewRequest={orthoViewRequest}
              perspRequest={perspRequest}
              lockOrbit={!!explodedCharacterNodeId}
              characterExplodedOverlay={explodedCharacterNodeId ? ({ viewProjection, explodedAnchors, explodedJoints }) => {
                const charNode = nodes.find((n) => n.id === explodedCharacterNodeId && n.data.operation === "character");
                if (!charNode) return null;
                const attachments = charNode.data.character?.jointAttachments || [];
                return (
                  <CharacterExplodedOverlay
                    nodeLabel={charNode.data.label}
                    attachments={attachments}
                    headGrooms={charNode.data.character?.headGrooms || []}
                    skinnedClothing={charNode.data.character?.skinnedClothing || []}
                    clothCaches={charNode.data.character?.clothCaches || []}
                    activeJointGizmoId={activeJointGizmo?.nodeId === charNode.id ? activeJointGizmo.ruleId : null}
                    viewProjection={viewProjection}
                    explodedAnchors={explodedAnchors}
                    explodedJoints={explodedJoints}
                    onToggleHeadGroom={(groomId, enabled) => {
                      const currentChar = charNode.data.character || defaultCharacterSettings;
                      const nextGrooms = (currentChar.headGrooms || []).map((g) =>
                        g.id === groomId ? { ...g, enabled } : g,
                      );
                      applyProject(
                        {
                          ...projectModel,
                          nodes: projectModel.nodes.map((n) =>
                            n.id !== charNode.id
                              ? n
                              : { ...n, data: { ...n.data, character: { ...currentChar, headGrooms: nextGrooms } } },
                          ),
                        },
                        "Toggle Character groom",
                      );
                    }}
                    onToggleClothCache={(cacheId, enabled) => {
                      const currentChar = charNode.data.character || defaultCharacterSettings;
                      const nextCaches = (currentChar.clothCaches || []).map((c) =>
                        c.id === cacheId ? { ...c, enabled } : c,
                      );
                      applyProject(
                        {
                          ...projectModel,
                          nodes: projectModel.nodes.map((n) =>
                            n.id !== charNode.id
                              ? n
                              : { ...n, data: { ...n.data, character: { ...currentChar, clothCaches: nextCaches } } },
                          ),
                        },
                        "Toggle Character cloth cache",
                      );
                    }}
                    onUpdateAttachment={(ruleId, patch) => {
                      const currentChar = charNode.data.character || defaultCharacterSettings;
                      const nextAttachments = (currentChar.jointAttachments || []).map((r) =>
                        r.id === ruleId ? { ...r, ...patch } : r,
                      );
                      applyProject(
                        {
                          ...projectModel,
                          nodes: projectModel.nodes.map((n) =>
                            n.id !== charNode.id
                              ? n
                              : { ...n, data: { ...n.data, character: { ...currentChar, jointAttachments: nextAttachments } } },
                          ),
                        },
                        "Update Character attachment",
                      );
                    }}
                    onToggleJointGizmo={(ruleId) => {
                      setActiveJointGizmo((cur) => {
                        const turningOn = !(cur?.nodeId === charNode.id && cur.ruleId === ruleId);
                        if (turningOn) setSceneMode(true);
                        return turningOn ? { nodeId: charNode.id, ruleId } : null;
                      });
                    }}
                    onReframeView={(preset) => {
                      setSceneMode(true);
                      setCameraModeRequest((n) => n + 1);
                      setOrthoViewRequest((cur) => ({ preset, seq: (cur?.seq ?? 0) + 1 }));
                    }}
                    onClose={() => {
                      setExplodedCharacterNodeId(null);
                      setPerspRequest((n) => n + 1);
                    }}
                  />
                );
              } : undefined}
              confirmPreviewFlatten={confirmPreviewFlatten}
              onViewportError={(err) => { (bridgeStateRef.current as Record<string, unknown>).viewportError = err || null; }}
              onSceneReady={() => setReadyHierarchy(hierarchyRequest)}
              onNodeTimings={(incoming) => {
                const autoCached: Array<[string, string]> = [];
                for (const [nid, entry] of Object.entries(incoming)) {
                  const autoPath = (entry as { autoDiskCachePath?: string } | null)?.autoDiskCachePath;
                  if (autoPath) autoCached.push([nid, autoPath]);
                }
                if (autoCached.length > 0) {
                  const autoMap = new Map(autoCached);
                  const cur = projectRef.current;
                  if (cur.nodes.some((n) => autoMap.has(n.id) && n.data.diskCachePath !== autoMap.get(n.id))) {
                    const nextProj: StoredProject = {
                      ...cur,
                      nodes: cur.nodes.map((n) => {
                        const ap = autoMap.get(n.id);
                        return ap && n.data.diskCachePath !== ap
                          ? { ...n, data: { ...n.data, diskCachePath: ap } }
                          : n;
                      }),
                    };
                    applyProject(nextProj, "Auto-cache slow node", null, false);
                  }
                }
                setNodeTimings((prev) => {
                  let changed = false;
                  const next = { ...prev };
                  for (const [nid, entry] of Object.entries(incoming)) {
                    if (!entry || typeof entry.ms !== "number") continue;
                    const old = prev[nid];
                    const lastCompileMs = entry.cached ? old?.lastCompileMs : entry.ms;
                    const diskCacheMissing = Boolean((entry as { diskCacheMissing?: boolean }).diskCacheMissing);
                    if (
                      !old
                      || old.ms !== entry.ms
                      || Boolean(old.cached) !== Boolean(entry.cached)
                      || old.lastCompileMs !== lastCompileMs
                      || Boolean(old.diskCacheMissing) !== diskCacheMissing
                    ) {
                      next[nid] = {
                        ms: entry.ms,
                        cached: Boolean(entry.cached),
                        lastCompileMs,
                        ...(diskCacheMissing ? { diskCacheMissing: true } : {}),
                      };
                      changed = true;
                    }
                  }
                  return changed ? next : prev;
                });
              }}
              cameraKey={comparison ? previewId : undefined}
              comparison={comparison}
              selectedPrim={selectedPrim}
              selectedNodeId={node?.id ?? null}
              path={target.path}
              graph={(() => {
                const defaultEcorche = catalog.defaultEcorchePath?.trim() || "";
                if (!target.graph || (!explodedCharacterNodeId && !defaultEcorche)) return target.graph;
                try {
                  const parsed = JSON.parse(target.graph) as { nodes?: Array<Record<string, unknown>> };
                  if (!Array.isArray(parsed.nodes)) return target.graph;
                  let touched = false;
                  const nodes = parsed.nodes.map((n) => {
                    if (n && n.id === explodedCharacterNodeId && n.character && typeof n.character === "object") {
                      touched = true;
                      return {
                        ...n,
                        character: {
                          ...(n.character as Record<string, unknown>),
                          explodedPreview: true,
                        },
                      };
                    }
                    if (n && n.operation === "cache_edit" && n.cacheEdit && typeof n.cacheEdit === "object") {
                      const ce = n.cacheEdit as Record<string, unknown>;
                      if (ce.ecorchePath === "__procedural__") {
                        touched = true;
                        const { ecorchePath: _drop, ...rest } = ce;
                        return { ...n, cacheEdit: rest };
                      }
                      if (!ce.ecorchePath && defaultEcorche) {
                        touched = true;
                        return { ...n, cacheEdit: { ...ce, ecorchePath: defaultEcorche } };
                      }
                    }
                    return n;
                  });
                  return touched ? JSON.stringify({ ...parsed, nodes }) : target.graph;
                } catch {
                  return target.graph;
                }
              })()}
              emptyTitle={target.title}
              emptyMessage={target.message}
              previewControls={["application", "substance_painter", "marvelous_designer"].includes(previewNode?.data.operation ?? "") ? (
                <div className="application-preview-controls" role="group" aria-label="Application preview mode">
                  {mdPreview && <button
                    type="button"
                    className={activePreviewMode === "input" ? "active" : undefined}
                    aria-pressed={activePreviewMode === "input"}
                    onClick={() => setApplicationPreviews(p => ({ ...p, [previewId]: "input" }))}
                  >
                    Incoming scene
                  </button>}
                  <button
                    type="button"
                    className={activePreviewMode === "handoff" ? "active" : undefined}
                    aria-pressed={activePreviewMode === "handoff"}
                    onClick={() => setApplicationPreviews(p => ({ ...p, [previewId]: "handoff" }))}
                  >
                    Handoff USD
                  </button>
                  <button
                    type="button"
                    className={activePreviewMode === "published" ? "active" : undefined}
                    aria-pressed={activePreviewMode === "published"}
                    onClick={() => setApplicationPreviews(p => ({ ...p, [previewId]: "published" }))}
                  >
                    Published USD
                  </button>
                </div>
              ) : (node?.data.operation === "character" || explodedCharacterNodeId) ? (
                <div className="application-preview-controls" role="group" aria-label="Character exploded view">
                  <button
                    type="button"
                    className={explodedCharacterNodeId ? "active" : undefined}
                    aria-pressed={!!explodedCharacterNodeId}
                    title="Toggle flat orthographic exploded view for this Character node"
                    onClick={() => {
                      const targetCharId = explodedCharacterNodeId || (node?.data.operation === "character" ? node.id : null);
                      if (!targetCharId) return;
                      setExplodedCharacterNodeId((cur) => {
                        const turningOn = cur !== targetCharId;
                        if (turningOn) {
                          setSceneMode(true);
                          setCameraModeRequest((n) => n + 1);
                          setFrontOrthoRequest((n) => n + 1);
                        } else {
                          setPerspRequest((n) => n + 1);
                        }
                        return turningOn ? targetCharId : null;
                      });
                    }}
                  >
                    {explodedCharacterNodeId ? "Exit Exploded View" : "Exploded View"}
                  </button>
                </div>
              ) : undefined}
              onRuntime={setRuntime}
              onMode={setSceneMode}
              canvasModeHeld={canvasModeHeld}
              graphModeRequest={graphModeRequest}
              cameraModeRequest={cameraModeRequest}
              reloadRequest={viewportReloadRequest}
              viewportSettings={projectModel.viewport}
              onViewportSettingsChange={(patch) =>
                applyProject(
                  {
                    ...projectRef.current,
                    viewport: {
                      pinnedNodeId: projectRef.current.viewport?.pinnedNodeId ?? null,
                      ...projectRef.current.viewport,
                      ...patch,
                    },
                  },
                  "Viewport settings",
                  "viewport",
                  false,
                )
              }
              onTimeChange={setViewportFrame}
              onPlaybackRangeChange={setAnimationRange}
              motionPluginRevision={motionPluginRevision}
              animationRegion={(() => {
                const obj = node?.data.animation?.objects.find(o => o.id === animationSelection.id);
                if (activeTab !== "canvas" || node?.data.operation !== "animation" || obj?.algorithmId !== "sublayer.flock") return undefined;
                return {
                  centre: obj.parameters.centrePrim ? animationSelection.region?.centre : obj.parameters.centre as [number, number, number],
                  size: obj.parameters.size as [number, number, number],
                  guide: obj.parameters.guide as [number, number, number][] | undefined,
                };
              })()}
              onCameraTransformChange={(t) => {
                viewportCameraTransformRef.current = t;
              }}
              onRenderCameraChange={(c) => {
                renderCameraRef.current = c;
                const pending = pendingJointPivotSnapRef.current;
                if (pending) {
                  const anchor = (c as { cameraAnchor?: unknown } | null)?.cameraAnchor;
                  if (applyJointPivotSnapToOrbit(pending.nodeId, pending.ruleId, anchor)) {
                    pendingJointPivotSnapRef.current = null;
                  }
                }
              }}
              captureFrameRef={captureFrameRef}
              hybridStateRef={hybridStateRef}
              framingOverlay={
                node?.data.operation === "camera" ? (
                  <FramingGateOverlay
                    gates={findDownstreamOutputs(projectModel.nodes, projectModel.edges, node.id)}
                    mode={framingGateMode}
                  />
                ) : null
              }
              dofPickActive={Boolean(dofPickTarget && node?.id === dofPickTarget.nodeId && node.data.operation === "camera")}
              onCancelDofPick={() => {
                setDofPickTarget(null);
                reportStatus("Cancelled focus distance pick");
              }}
              onPickFocusDistance={(distance) => {
                if (!dofPickTarget) return;
                if (distance === null || !Number.isFinite(distance) || distance <= 0) {
                  reportStatus("No surface hit — click on a mesh to set focus distance (Esc to cancel)");
                  return;
                }
                const rounded = Math.max(0.01, Math.round(distance * 100) / 100);
                const curProject = projectRef.current;
                const targetNode = curProject.nodes.find((n) => n.id === dofPickTarget.nodeId);
                if (!targetNode || targetNode.data.operation !== "camera") {
                  setDofPickTarget(null);
                  return;
                }
                const baseCam: ViewportCamera = {
                  yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0,
                  projection: "perspective", fov: 45, dofEnabled: false, focusDistance: 5, fStop: 5.6,
                };
                const existingViews = targetNode.data.cameraViews ?? (targetNode.data.camera ? [{ id: "default", name: "Camera 1", camera: { ...baseCam, ...targetNode.data.camera } }] : []);
                let pickedCam: ViewportCamera | null = null;
                let pickedName = "Camera";
                const nextViews = existingViews.map((v) => {
                  if (v.id !== dofPickTarget.rowId) return v;
                  pickedName = v.name;
                  pickedCam = { ...baseCam, ...v.camera, dofEnabled: true, focusDistance: rounded };
                  return { ...v, camera: pickedCam };
                });
                if (pickedCam) {
                  const nextProj = editNodeData(curProject, targetNode.id, { cameraViews: nextViews, camera: undefined });
                  applyProject(
                    {
                      ...nextProj,
                      viewport: {
                        pinnedNodeId: nextProj.viewport?.pinnedNodeId ?? null,
                        ...nextProj.viewport,
                        activeCameraViewId: dofPickTarget.rowId,
                        camera: pickedCam,
                      },
                    },
                    `Pick focus distance for ${pickedName}`,
                  );
                  reportStatus(`Focus distance for ${pickedName} set to ${rounded} m`);
                }
                setDofPickTarget(null);
              }}
              seekFrameRequest={seekFrameRequest}
              furPaint={furPaint}
              furRefreshSeq={furRefreshSeq}
              onCommitHairFx={(nodeId, postEffect) => {
                const node = projectRef.current.nodes.find(n => n.id === nodeId);
                if (node?.data.operation !== "hair") return;
                applyProject(editNodeData(projectRef.current, nodeId, {
                  hair: { ...(node.data.hair ?? defaultHairSettings), postEffect },
                }), "Hair post FX");
              }}
              onCommitHairGroom={(nodeId, groomDeltas) => {
                const targetNode = projectRef.current.nodes.find((n) => n.id === nodeId);
                if (!targetNode || targetNode.data.operation !== "hair") return;
                const currentHair = targetNode.data.hair ?? defaultHairSettings;
                const nextHair = { ...currentHair };
                if (Object.keys(groomDeltas).length > 0) {
                  nextHair.groomDeltas = groomDeltas;
                } else {
                  delete nextHair.groomDeltas;
                }
                applyProject(
                  editNodeData(projectRef.current, nodeId, { hair: nextHair }),
                  Object.keys(groomDeltas).length > 0 ? "Hair groom" : "Reset hair groom",
                );
              }}
              onCommitAnatomyFit={(nodeId, fits) => {
                const target = projectRef.current.nodes.find((n) => n.id === nodeId);
                if (!target || target.data.operation !== "cache_edit") return;
                const current = target.data.cacheEdit ?? structuredClone(defaultCacheEditSettings);
                const existing = current.anatomyFits ?? {};
                if (Object.entries(fits).every(([path, fit]) => existing[path]?.fingerprint === fit.fingerprint &&
                    existing[path]?.payload === fit.payload)) return;
                applyProject(
                  editNodeData(projectRef.current, nodeId, {
                    cacheEdit: { ...current, anatomyFits: { ...existing, ...fits } },
                  }),
                  "Fit anatomy",
                );
              }}
              onCommitCacheEdit={(nodeId, layerId, deltas, masks) => {
                const targetNode = projectRef.current.nodes.find((n) => n.id === nodeId);
                if (!targetNode || targetNode.data.operation !== "cache_edit") return;
                const current = targetNode.data.cacheEdit ?? structuredClone(defaultCacheEditSettings);
                const curLayers = current.layers?.length ? current.layers : structuredClone(defaultCacheEditSettings.layers);
                const curFrame = Math.round(viewportFrameRef.current);
                const active = curLayers.find((l) => l.id === layerId) || curLayers[0];
                const hasExistingDeltas = Boolean(active?.deltas && Object.keys(active.deltas).length > 0);
                const needsNewFrameLayer =
                  Boolean(active) &&
                  active.mode !== "allFrames" &&
                  Math.round(active.centerFrame) !== curFrame &&
                  hasExistingDeltas &&
                  Object.keys(deltas).length > 0;

                let nextActiveId = layerId || current.activeLayerId;
                let layers = curLayers;

                if (needsNewFrameLayer) {
                  const existingAtFrame = curLayers.find(
                    (l) => l.mode !== "allFrames" && Math.round(l.centerFrame) === curFrame,
                  );
                  if (existingAtFrame) {
                    nextActiveId = existingAtFrame.id;
                    layers = curLayers.map((l) =>
                      l.id === existingAtFrame.id ? { ...l, deltas } : l,
                    );
                  } else {
                    const newLayer = {
                      ...active,
                      id: `layer-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
                      name: `Frame ${curFrame}`,
                      centerFrame: curFrame,
                      deltas,
                    };
                    nextActiveId = newLayer.id;
                    layers = [...curLayers, newLayer];
                  }
                } else {
                  layers = curLayers.map((l) => {
                    if (l.id !== (active?.id ?? layerId)) return l;
                    const nextLayer = { ...l };
                    if (nextLayer.mode !== "allFrames" && !hasExistingDeltas) {
                      nextLayer.centerFrame = curFrame;
                    }
                    if (Object.keys(deltas).length > 0) {
                      nextLayer.deltas = deltas;
                    } else {
                      delete nextLayer.deltas;
                    }
                    return nextLayer;
                  });
                }

                const nextCacheEdit = {
                  ...current,
                  activeLayerId: nextActiveId,
                  layers,
                };
                if (Object.keys(masks).length > 0) {
                  nextCacheEdit.maskWeights = masks;
                } else {
                  delete nextCacheEdit.maskWeights;
                }
                applyProject(
                  editNodeData(projectRef.current, nodeId, { cacheEdit: nextCacheEdit }),
                  "Cache sculpt stroke",
                );
              }}
              poseEditor={poseEditing && node?.id===poseEditing.nodeId && node.data.pose?.entries.find(e=>e.id===poseEditing.entryId)?.joints ? {
                ...poseEditing,
                joints:node.data.pose.entries.find(e=>e.id===poseEditing.entryId)!.joints!,
                rigState: poseRigState,
                onChangeRigState: updatePoseRigState,
                onSelectJoint:jointIndex=>setPoseEditing({...poseEditing,jointIndex}),
                onRotateJoint:(jointIndex,axis,value)=>{
                  const current=projectRef.current.nodes.find(n=>n.id===poseEditing.nodeId)?.data.pose;
                  if(!current)return;
                  const pose={...current,entries:current.entries.map(entry=>entry.id===poseEditing.entryId?{...entry,joints:entry.joints?.map((joint,index)=>{
                    if(index!==jointIndex)return joint;const rotationOffset=[...joint.rotationOffset] as [number,number,number];rotationOffset[axis]=value;return {...joint,rotationOffset};
                  })}:entry)};
                  applyProject(editNodeData(projectRef.current,poseEditing.nodeId,{pose}),"Rotate pose joint",`pose-drag:${poseEditing.nodeId}:${poseEditing.entryId}:${jointIndex}`);
                },
                onUpdateJoints:(nextJoints, label)=>{
                  const current=projectRef.current.nodes.find(n=>n.id===poseEditing.nodeId)?.data.pose;
                  if(!current)return;
                  const pose={...current,entries:current.entries.map(entry=>entry.id===poseEditing.entryId?{...entry,joints:nextJoints}:entry)};
                  applyProject(editNodeData(projectRef.current,poseEditing.nodeId,{pose}),label || "Update pose rig",`pose-rig:${poseEditing.nodeId}:${poseEditing.entryId}`);
                },
                onCommit:()=>history.current.endGroup(),
              }:null}
              instancerEditor={node?.data.operation === "instancer" ? {
                nodeId: node.id,
                settings: node.data.instancer || defaultInstancer,
                onPreviewNode: () => pin(node.id),
                enabled: instancerEditing === node.id,
                selectedId: instancerSelection?.nodeId === node.id ? instancerSelection.id : null,
                onSelect: id => setInstancerSelection({nodeId: node.id, id}),
                onChange: (instancer: InstancerSettings, group?: string) => applyProject(editNodeData(projectRef.current, node.id, {instancer}), "Edit instances", group || null),
                onCommit: () => history.current.endGroup(),
              } : null}
              lightOverlay={node?.data.operation === "light" ? {
                nodeId: node.id,
                lights: node.data.lightOverrides ?? [],
                globalScale: typeof node.data.scale === "number" && Number.isFinite(node.data.scale) && node.data.scale > 0 ? node.data.scale : 1,
                onUpdateLight: (lightId, patch) => {
                  const curNode = projectRef.current.nodes.find((n) => n.id === node.id);
                  const curOverrides = curNode?.data.lightOverrides ?? [];
                  const nextOverrides = curOverrides.map((ov) => ov.id === lightId ? { ...ov, ...patch } : ov);
                  applyProject(editNodeData(projectRef.current, node.id, { lightOverrides: nextOverrides }), "Light gizmo", `light-gizmo:${lightId}`);
                },
                onCommit: () => history.current.endGroup(),
              } : null}
              warpOverlay={
                warpMatcherOpen &&
                node?.data.operation === "metahuman" &&
                (node.data.metahumanWarp?.pairs?.length ?? 0) > 0
                  ? {
                      settings: node.data.metahumanWarp!,
                      onChange: (next) => update({ metahumanWarp: next }),
                    }
                  : null
              }
              eyebrowOverlay={(() => {
                if (node?.data.operation !== "hair" || !hairSplineTool) return null;
                const hair = { ...defaultHairSettings, ...(node.data.hair || {}) };
                const isBrow = hairSplineTool === "eyebrow";
                const isUpper = hairSplineTool === "eyelash_upper";
                const isLock = typeof hairSplineTool === "string" && hairSplineTool.startsWith("hair_lock:");
                const lockId = isLock ? hairSplineTool.slice("hair_lock:".length) : "";
                const brow = { ...defaultEyebrowSettings, ...(hair.eyebrow || {}) };
                const lash = { ...defaultEyelashSettings, ...(hair.eyelash || {}) };
                const locks = hair.hairLocks || [];
                const activeLock = isLock ? locks.find((l) => l.id === lockId) || null : null;
                if (isLock && !activeLock) return null;
                const points = isBrow ? brow.points : isLock ? activeLock!.points : isUpper ? lash.upperPoints : lash.lowerPoints;
                const updatePoints = (nextPts: typeof points, prim?: string | null, group?: string) => {
                  const curNode = projectRef.current.nodes.find((n) => n.id === node.id);
                  if (!curNode || curNode.data.operation !== "hair") return;
                  const curHair = (curNode?.data.hair ? { ...curNode.data.hair } : {}) as typeof defaultHairSettings;
                  if (isBrow) {
                    const curBrow = { ...defaultEyebrowSettings, ...(curHair.eyebrow || {}) };
                    const nextBrow = {
                      ...curBrow,
                      targetPrim: curBrow.targetPrim || prim || "",
                      points: nextPts,
                    };
                    applyProject(editNodeData(projectRef.current, node.id, { hair: { ...curHair, eyebrow: nextBrow } }), "Edit eyebrow spline", group || null);
                  } else if (isLock) {
                    const curLocks = curHair.hairLocks || [];
                    const nextLocks = curLocks.map((l) => (l.id === lockId ? {
                      ...l, points: nextPts, targetPrim: l.targetPrim || prim || undefined,
                    } : l));
                    applyProject(editNodeData(projectRef.current, node.id, { hair: { ...curHair, hairLocks: nextLocks } }), "Edit hair lock spline", group || null);
                  } else {
                    const curLash = { ...defaultEyelashSettings, ...(curHair.eyelash || {}) };
                    const nextLash = {
                      ...curLash,
                      targetPrim: curLash.targetPrim || prim || "",
                      ...(isUpper ? { upperPoints: nextPts } : { lowerPoints: nextPts }),
                    };
                    applyProject(editNodeData(projectRef.current, node.id, { hair: { ...curHair, eyelash: nextLash } }), "Edit eyelash spline", group || null);
                  }
                };
                return {
                  nodeId: node.id,
                  toolKey: `${node.id}:${hairSplineTool}`,
                  label: isBrow ? "Eyebrow Spline" : isLock ? `${activeLock!.name} Spline` : isUpper ? "Upper Eyelash Spline" : "Lower Eyelash Spline",
                  targetPrim: isBrow ? brow.targetPrim : isLock ? undefined : lash.targetPrim,
                  allowAirDrag: isLock,
                  points,
                  mirrorEnabled: isBrow ? brow.mirrorEnabled : isLock ? activeLock!.mirrorEnabled : lash.mirrorEnabled,
                  mirrorAxis: isBrow ? brow.mirrorAxis : isLock ? activeLock!.mirrorAxis : lash.mirrorAxis,
                  editing: true,
                  onCommitPoints: (nextPts, prim) => updatePoints(nextPts, prim),
                };
              })()}
              transformGizmo={(() => {
                if (node?.data.operation === "backgroundPlane" && node.id === backdropGizmoId) {
                  return {
                    nodeId: node.id,
                    transform: node.data.transform ?? identityTransform,
                    onChange: (transform) => applyProject(
                      editNodeData(projectRef.current, node.id, { transform }),
                      "Move backdrop", `backdrop-gizmo:${node.id}`,
                    ),
                    onCommit: () => history.current.endGroup(),
                  };
                }
                if (node?.data.operation === "transform") {
                  return {
                    nodeId: node.id,
                    transform: scopedTransform,
                    scope: transformEditScope,
                    onChange: (nextTransform, paths) => updateTransformFromGizmo(nextTransform, paths, `transform-gizmo:${node.id}:${transformEditKey}`),
                    onCommit: () => history.current.endGroup(),
                  };
                }
                if (activeJointGizmo) {
                  const charNode = projectModel.nodes.find(
                    (n) => n.id === activeJointGizmo.nodeId && n.data.operation === "character",
                  );
                  const jointRule = charNode?.data.character?.jointAttachments?.find(
                    (ja) =>
                      ja.id === activeJointGizmo.ruleId &&
                      ja.enabled &&
                      ja.jointName.trim(),
                  );
                  if (charNode && jointRule) {
                    const pivot = jointRule.offsetPivot ?? [0, 0, 0];
                    return {
                      nodeId: `joint:${charNode.id}:${jointRule.id}`,
                      transform: {
                        translation: [
                          jointRule.offsetTranslation[0] + pivot[0],
                          jointRule.offsetTranslation[1] + pivot[1],
                          jointRule.offsetTranslation[2] + pivot[2],
                        ] as [number, number, number],
                        rotation: jointRule.offsetRotation,
                        scale: jointRule.offsetScale,
                      },
                      onChange: (nextTransform) => {
                        const curChar = projectRef.current.nodes.find((n) => n.id === charNode.id)?.data.character;
                        if (!curChar) return;
                        const curRule = (curChar.jointAttachments || []).find((ja) => ja.id === jointRule.id);
                        const curPivot = curRule?.offsetPivot ?? [0, 0, 0];
                        const r5 = (n: number) => Math.round(n * 100000) / 100000;
                        const nextOffsetTranslation: [number, number, number] = [
                          r5(nextTransform.translation[0] - curPivot[0]),
                          r5(nextTransform.translation[1] - curPivot[1]),
                          r5(nextTransform.translation[2] - curPivot[2]),
                        ];
                        const clampNonZero = (v: number) =>
                          Math.abs(v) < 0.0001 ? (v < 0 ? -0.0001 : 0.0001) : v;
                        const safeScale: [number, number, number] = [
                          clampNonZero(nextTransform.scale[0]),
                          clampNonZero(nextTransform.scale[1]),
                          clampNonZero(nextTransform.scale[2]),
                        ];
                        const nextJointAttachments = (curChar.jointAttachments || []).map((ja) =>
                          ja.id === jointRule.id
                            ? {
                                ...ja,
                                offsetTranslation: nextOffsetTranslation,
                                offsetRotation: nextTransform.rotation,
                                offsetScale: safeScale,
                              }
                            : ja,
                        );
                        applyProject(
                          editNodeData(projectRef.current, charNode.id, {
                            character: { ...curChar, jointAttachments: nextJointAttachments },
                          }),
                          "Move joint attachment",
                          `joint-gizmo:${charNode.id}:${jointRule.id}`,
                        );
                      },
                      onCommit: () => history.current.endGroup(),
                    };
                  }
                }
                return null;
              })()}
              isolatedPrim={isolatedPrim}
              onIsolatedPrimChange={setIsolatedPrim}
              hiddenPrims={hiddenPrims}
              onHiddenPrimsChange={setHiddenPrims}
              referencePickId={activeReference?.kind !== "node" ? activeReference?.id : undefined}
              onSurfacePick={surfacePickActive && node ? point => {
                if (activeSurfacePick.current !== transformSurfacePick || viewportFrameRef.current !== viewportFrame) return;
                if (!point) {
                  reportStatus("No surface hit. Click a visible surface or press Esc to cancel.");
                  return;
                }
                cancelSurfacePick();
                void placeTransform(node.id, viewportFrame, point);
              } : undefined}
              onCanvasReferencePick={activeReference && activeReference.kind !== "node" ? (hit => {
                referencePicker.complete(activeReference, activeReference.kind === "material" ? hit.material ?? "" : hit.prim);
              }) : undefined}
              onSelectPrim={selectViewportPrim}
              onAddToMaterialX={materialXEditorId && projectModel.nodes.some(n=>n.id===materialXEditorId && n.data.operation==="materialx") ? (primPath)=>setMaterialXPrimDrop(c=>({primPath,seq:(c?.seq ?? 0)+1})) : undefined}
            />
            {showComfyImage && comfyCanvasJob && comfyCanvasImage && (
              <section className="comfy-canvas-preview" aria-label="Generated ComfyUI image">
                <div className="comfy-canvas-actions">
                  <button type="button" onClick={() => {
                    setDismissedComfyImage(comfyImageKey);
                    setGraphModeRequest(value => value + 1);
                  }}>Graph</button>
                  <button type="button" onClick={() => {
                    setDismissedComfyImage(comfyImageKey);
                    setCameraModeRequest(value => value + 1);
                  }}>Camera view</button>
                </div>
                <ComfyOutputPreview key={comfyImageKey} apiUrl={comfyCanvasJob.apiUrl} output={comfyCanvasImage} />
              </section>
            )}
            {activeReference && <div className="reference-pick-banner" role="status">
              <span aria-hidden="true">⌖</span>
              {activeReference.kind === "node" ? "Pick a graph node" : activeReference.kind === "material" ? "Pick a material" : "Pick a prim"}
              <kbd>Esc</kbd> to cancel
            </div>}
            {surfacePickActive && <div className="reference-pick-banner" role="status">
              Click a surface to place the Transform <kbd>Esc</kbd> to cancel
            </div>}
            {pinnedNode && (
              <div className="viewport-pin-badge">
                Pinned: {pinnedNode.data.label}
                <button onClick={() => pin(null)}>Unpin</button>
              </div>
            )}
            <NodeTimingsContext.Provider value={nodeTimings}>
            <PinContext.Provider
              value={{
                pinnedId: pinnedNode?.id || null,
                toggle: (id) =>
                  pin(pinnedNodeId === id ? null : id),
              }}
            >
              <ReactFlow
                onInit={instance=>{flowInstance.current=instance;}}
                zoomOnDoubleClick={false}
                nodes={dropTarget?.kind === "node" ? nodes.map(n => dropTarget.id === n.id ? { ...n, className: [n.className, "toolbar-drop-target"].filter(Boolean).join(" ") } : n) : nodes}
                edges={dropTarget?.kind === "edge" ? edges.map(e => dropTarget.id === e.id ? { ...e, style: { ...e.style, stroke: "#a4e4bd", strokeWidth: 4 } } : e) : edges}
                defaultEdgeOptions={{interactionWidth:32}}
                nodeTypes={nodeTypes}
                onNodesChange={changes=>{
                  if (changes.every(c => c.type === "select" || c.type === "dimensions" || (c.type === "position" && c.dragging))) {
                    setNodes(ns => applyNodeChanges(activeReference?.kind === "node" ? changes.filter(change => change.type !== "select") : changes, ns));
                    return;
                  }
                  const current=projectRef.current,expanded=expandProject(current);
                  const next=applyNodeChanges(changes,expanded.nodes);
                  const ids=new Set(next.map(n=>n.id));
                  applyProject({...current,...storeProject(next,expanded.edges.filter(e=>ids.has(e.source)&&ids.has(e.target)),current.dependencies)},changes.some(c=>c.type==="remove")?"Delete nodes":"Move nodes",changes.some(c=>c.type==="remove")?"delete":"drag");
                  if(changes.some(c=>c.type==="position" && !c.dragging))history.current.endGroup();
                  if(changes.some(c=>c.type==="remove"))queueMicrotask(()=>history.current.endGroup());
                }}
                onEdgesChange={changes=>{
                  if(changes.every(c=>c.type==="select")){setEdges(es=>applyEdgeChanges(changes,es));return;}
                  applyProject({...projectRef.current,edges:applyEdgeChanges(changes,projectRef.current.edges)},"Delete edges","delete");
                  queueMicrotask(()=>history.current.endGroup());
                }}
                onNodeClick={(_, n) => {
                  setNodeContextMenu(null);
                  setEdgeContextMenu(null);
                  if (activeReference?.kind === "node") {
                    referencePicker.complete(activeReference, n.id);
                    return;
                  }
                  select(n.id);
                  setInspection(null);
                }}
                onNodeDragStart={(event, n) => {
                  altDragRef.current = event.altKey && !isMediaNode(n.data.operation) ? { nodeId: n.id, detached: false } : null;
                }}
                onNodeDrag={(event, n) => {
                  if (isMediaNode(n.data.operation)) return;
                  const activeAlt = event.altKey || altDragRef.current?.nodeId === n.id;
                  if (!activeAlt) {
                    if (dropTarget) setDropTarget(null);
                    return;
                  }
                  if (event.altKey && (!altDragRef.current || (altDragRef.current.nodeId === n.id && !altDragRef.current.detached))) {
                    const detached = detachNodeFromEdges(projectRef.current, n.id);
                    if (detached !== projectRef.current) {
                      applyProject(detached, "Detach node", `alt-drag:${n.id}`);
                      setStatus("Detached node and reconnected upstream/downstream links.");
                    }
                    altDragRef.current = { nodeId: n.id, detached: true };
                  }
                  if (event.altKey) {
                    const nextTarget = edgeUnderPointer(event, n.id);
                    setDropTarget((prev) =>
                      JSON.stringify(prev) === JSON.stringify(nextTarget) ? prev : nextTarget,
                    );
                  } else if (dropTarget) {
                    setDropTarget(null);
                  }
                }}
                onNodeDragStop={(event, n) => {
                  if (isMediaNode(n.data.operation)) return;
                  const targetEdge = event.altKey
                    ? edgeUnderPointer(event, n.id) || (dropTarget?.kind === "edge" ? dropTarget : null)
                    : dropTarget?.kind === "edge" && altDragRef.current?.nodeId === n.id
                      ? dropTarget
                      : null;
                  setDropTarget(null);
                  if (targetEdge?.kind === "edge" && (event.altKey || altDragRef.current?.nodeId === n.id)) {
                    const inserted = insertExistingNodeOnEdge(projectRef.current, n.id, targetEdge.id);
                    if (inserted !== projectRef.current) {
                      applyProject(inserted, "Insert node into edge");
                      setStatus("Inserted node into edge.");
                    }
                  }
                  altDragRef.current = null;
                }}
                onNodeContextMenu={(event, n) => {
                  event.preventDefault();
                  setEdgeContextMenu(null);
                  select(n.id);
                  setInspection(null);
                  setNodeContextMenu({ nodeId: n.id, x: event.clientX, y: event.clientY });
                }}
                onEdgeContextMenu={(event, edge) => {
                  event.preventDefault();
                  setNodeContextMenu(null);
                  setEdgeContextMenu({ edgeId: edge.id, x: event.clientX, y: event.clientY });
                }}
                onEdgeClick={() => {
                  setNodeContextMenu(null);
                  setEdgeContextMenu(null);
                }}
                onPaneClick={() => {
                  setNodeContextMenu(null);
                  setEdgeContextMenu(null);
                }}
                onConnect={(c) => {
                  if (nodes.some(n => n.id === c.target && n.data.operation === "animation") &&
                      edges.some(e => e.target === c.target)) {
                    setStatus("Animation accepts one incoming scene");
                    return;
                  }
                  const reaches = (
                    id: string,
                    seen = new Set<string>(),
                  ): boolean => {
                    if (id === c.source) return true;
                    if (seen.has(id)) return false;
                    seen.add(id);
                    return edges
                      .filter((e) => e.source === id)
                      .some((e) => reaches(e.target, seen));
                  };
                  if (reaches(c.target)) {
                    setStatus("Connection rejected: cycle detected");
                    return;
                  }
                  applyProject({...projectRef.current,edges:addEdge(c,projectRef.current.edges)},"Connect nodes");
                }}
                onConnectEnd={(event, connection) => {
                  if (connection.isValid || connection.fromHandle?.type !== "source") return;
                  const point = "changedTouches" in event ? event.changedTouches[0] : event;
                  if (!point) return;
                  const handle = document.elementFromPoint(point.clientX, point.clientY);
                  if (!handle?.matches(".react-flow__handle.source.connectable")) return;
                  const otherId = handle.getAttribute("data-nodeid");
                  if (!otherId || otherId === connection.fromHandle.nodeId) return;

                  const id = crypto.randomUUID();
                  const group = storeProject([{
                    ...seed[0], id,
                    data: { ...seed[0].data, label: "Group", operation: "group", transform: structuredClone(identityTransform) },
                  }], [], []).nodes[0];
                  const current = projectRef.current;
                  const next = groupOutputs(current, group, connection.fromHandle.nodeId, otherId);
                  if (next === current) return;
                  applyProject(next, "Group node outputs");
                  select(id);
                }}
                fitView
                fitViewOptions={{ maxZoom: 1 }}
                colorMode="dark"
                deleteKeyCode={["Backspace", "Delete"]}
              >
                <Background gap={28} color="#34483f" />
                <Controls />
              </ReactFlow>
            </PinContext.Provider>
            </NodeTimingsContext.Provider>
            {edgeContextMenu && (() => {
              const targetEdge = edges.find((e) => e.id === edgeContextMenu.edgeId);
              if (!targetEdge) return null;
              const srcLabel = nodes.find((n) => n.id === targetEdge.source)?.data.label || targetEdge.source;
              const dstLabel = nodes.find((n) => n.id === targetEdge.target)?.data.label || targetEdge.target;
              return (
                <div
                  className="node-context-backdrop"
                  onClick={() => setEdgeContextMenu(null)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setEdgeContextMenu(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setEdgeContextMenu(null);
                  }}
                >
                  <div
                    className="node-context-menu"
                    role="menu"
                    aria-label={`Link actions for ${srcLabel} to ${dstLabel}`}
                    style={{
                      left: Math.min(edgeContextMenu.x, window.innerWidth - 220),
                      top: Math.min(edgeContextMenu.y, window.innerHeight - 120),
                    }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <div className="node-context-header">{srcLabel} → {dstLabel}</div>
                    <button
                      type="button"
                      className="node-context-item danger"
                      role="menuitem"
                      onClick={() => {
                        const current = projectRef.current;
                        applyProject(
                          {
                            ...current,
                            edges: current.edges.filter((e) => e.id !== targetEdge.id),
                          },
                          "Remove link",
                          "delete",
                        );
                        setEdgeContextMenu(null);
                        setStatus(`Removed link (${srcLabel} → ${dstLabel}).`);
                      }}
                    >
                      Remove link
                    </button>
                  </div>
                </div>
              );
            })()}
            {nodeContextMenu && (() => {
              const targetNode = nodes.find((n) => n.id === nodeContextMenu.nodeId);
              if (!targetNode) return null;
              const functionOptions: [string, string][] = [
                ["source", "Source stage"],
                ["backgroundPlane", "Background Plane"],
                ["blender", "Blender"],
                ["application", "Application"],
                ["transform", "Transform"],
                ["group", "Group"],
                ["assetOverride", "Asset Override"],
                ["materialx", "MaterialX"],
                ["material_bind", "Material Bind"],
                ["globalskin", "GlobalSkin"],
                ["light", "Light"],
                ["hdri", "HDRI"],
                ["fog", "Fog"],
                ["postfx", "PostFX"],
                ["hair", "Hair"],
                ["fur", "Fur"],
                ["cache_edit", "Cache Sculptor"],
                ["character", "Character"],
                ["metahuman", "MetaHuman"],
                ["pose", "Pose"],
                ["animation", "Animation"],
                ["camera", "Camera"],
                ["delete", "Delete prims"],
                ["scatter", "Scatter"],
                ["instancer", "Instancer"],
                ["output", "Output"],
              ];
              return (
                <div
                  className="node-context-backdrop"
                  onClick={() => setNodeContextMenu(null)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setNodeContextMenu(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setNodeContextMenu(null);
                  }}
                >
                  <div
                    className="node-context-menu"
                    role="menu"
                    aria-label={`Actions for ${targetNode.data.label}`}
                    style={{
                      left: Math.min(nodeContextMenu.x, window.innerWidth - 220),
                      top: Math.min(nodeContextMenu.y, window.innerHeight - 280),
                    }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <div className="node-context-header">{targetNode.data.label}</div>
                    {!isMediaNode(targetNode.data.operation) && <div className="node-context-submenu-wrap">
                      <button type="button" className="node-context-item" role="menuitem" aria-haspopup="menu">
                        <span>Change function</span>
                        <span className="node-context-arrow">▸</span>
                      </button>
                      <div className="node-context-submenu" role="menu" aria-label="Node function">
                        {functionOptions.map(([op, label]) => (
                          <button
                            key={op}
                            type="button"
                            role="menuitemradio"
                            aria-checked={targetNode.data.operation === op}
                            className={"node-context-item" + (targetNode.data.operation === op ? " active" : "")}
                            onClick={() => {
                              changeNodeFunction(targetNode.id, op);
                              setNodeContextMenu(null);
                            }}
                          >
                            <span>{label}</span>
                            {targetNode.data.operation === op && <span>✓</span>}
                          </button>
                        ))}
                      </div>
                    </div>}
                    <button
                      type="button"
                      className="node-context-item"
                      role="menuitem"
                      onClick={() => {
                        duplicateNodeById(targetNode.id);
                        setNodeContextMenu(null);
                      }}
                    >
                      Duplicate node
                    </button>
                    {!isMediaNode(targetNode.data.operation) && (
                      <>
                        <button
                          type="button"
                          className="node-context-item"
                          role="menuitem"
                          disabled={busy || !isTauri() || !projectPathRef.current}
                          title={
                            projectPathRef.current
                              ? targetNode.data.diskCachePath
                                ? `Overwrite ${targetNode.data.diskCachePath}`
                                : "Write this node's composed stage to a .usdc file in the project's cache folder"
                              : "Save the project first to set a project folder for disk caching"
                          }
                          onClick={() => {
                            setNodeContextMenu(null);
                            void run(() => cacheNodeStage(targetNode.id));
                          }}
                        >
                          {targetNode.data.diskCachePath ? "Recache stage to disk" : "Cache stage to disk"}
                        </button>
                        {targetNode.data.diskCachePath && (
                          <button
                            type="button"
                            className="node-context-item"
                            role="menuitem"
                            disabled={busy || !isTauri()}
                            title={`Detach ${targetNode.data.diskCachePath} and evaluate upstream nodes again (keeps file on disk for undo)`}
                            onClick={() => {
                              setNodeContextMenu(null);
                              void run(() => releaseNodeCache(targetNode.id));
                            }}
                          >
                            Release cache
                          </button>
                        )}
                        <button
                          type="button" className="node-context-item" role="menuitem" disabled={busy || !isTauri()}
                          onClick={() => {
                            setNodeContextMenu(null);
                            void run(() => extractFromNode(targetNode.id));
                          }}
                        >Extract from here</button>
                      </>
                    )}
                    <button
                      type="button"
                      className="node-context-item danger"
                      role="menuitem"
                      onClick={() => {
                        deleteNodeById(targetNode.id);
                        setNodeContextMenu(null);
                      }}
                    >
                      Delete node
                    </button>
                  </div>
                </div>
              );
            })()}
          </div>
          <div
            className={"inspector-resizer" + (resizingInspector ? " dragging" : "")}
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize node inspector"
            onMouseDown={startInspectorResize}
          />
          <CanvasReferenceContext.Provider key={node?.id} value={referencePicker}>
          <PrimBrowserGraphContext.Provider value={node ? () => graphPreview(projectRef.current, node.id) : null}>
          <aside className="node-inspector" style={{ width: inspectorWidth }}>
            <small className="eyebrow">NODE INSPECTOR</small>
            {activeReference && <p className="hint" role="status">
              {activeReference.kind === "node" ? "Click a compatible node on the graph." : activeReference.kind === "material" ? "Click a surface in the viewport or a material in the scene tree." : "Click a prim in the viewport or scene tree."}
              {" "}Press Esc to cancel.
            </p>}
            {node ? (
              <>
                <h2>{node.data.label}</h2>
                {!isMediaNode(node.data.operation) && <button
                  aria-pressed={pinnedNodeId === node.id}
                  onClick={() =>
                    pin(pinnedNodeId === node.id ? null : node.id)
                  }
                >
                  {pinnedNodeId === node.id
                    ? "Unpin preview"
                    : "Pin preview"}
                </button>}
                <label>
                  Name
                  <input
                    value={node.data.label}
                    onChange={(e) => update({ label: e.target.value })}
                  />
                </label>
                {node.data.operation === "assetOverride" && <button onClick={() => setOverrideNodeId(node.id)}>Edit Asset Overrides… ({node.data.assetOverrides?.length || 0})</button>}
                {node.data.operation === "delete" && (
                  <DeleteInspector
                    key={node.id}
                    project={projectModel}
                    nodeId={node.id}
                    targets={node.data.deletePaths ?? []}
                    onChange={(deletePaths) => update({ deletePaths })}
                  />
                )}
                {node.data.operation === "instancer" && <InstancerInspector
                  value={node.data.instancer || defaultInstancer}
                  selectedId={instancerSelection?.nodeId === node.id ? instancerSelection.id : null}
                  editing={instancerEditing === node.id}
                  onEditingChange={active => setInstancerEditing(active ? node.id : null)}
                  onSelect={id => setInstancerSelection({nodeId: node.id, id})}
                  onChange={instancer => update({instancer})}
                />}
                {node.data.operation === "scatter" && (
                  <ScatterInspector
                    project={projectModel}
                    nodeId={node.id}
                    value={node.data.scatter}
                    drivenParameters={drivenParameters}
                    onChange={(scatter) => update({ scatter })}
                  />
                )}
                {node.data.operation === "backgroundPlane" && (
                  <>
                    <label>
                      Background image
                      <input value={node.data.path} readOnly placeholder="Link a PNG or JPEG image" />
                    </label>
                    <button onClick={() => void run(async () => {
                      const { open } = await import("@tauri-apps/plugin-dialog");
                      const path = await open({ filters: [{ name: "Background image", extensions: ["png", "jpg", "jpeg"] }] });
                      if (path) update({ path });
                    })}>Browse image…</button>
                    <label>
                      Mode
                      <select value={node.data.backgroundParallax && node.data.backgroundParallax.enabled !== false ? "parallax" : "flat"}
                        onChange={(event) => update({
                          backgroundParallax: {
                            ...(node.data.backgroundParallax ?? { verticalFov: 40, cameraHeight: 1.6, groundBreak: 0.38, depthSpacing: 20 }),
                            enabled: event.target.value === "parallax",
                          },
                        })}>
                        <option value="flat">Flat</option>
                        <option value="parallax">Parallax</option>
                      </select>
                    </label>
                    {node.data.backgroundParallax && node.data.backgroundParallax.enabled !== false && (
                      <>
                        <h3>Reference camera</h3>
                        <small className="hint">The projection stays fixed to ReferenceCamera. Use Transform below to place the backdrop and its camera together.</small>
                        <BackdropCameraAlignment
                          key={node.id}
                          project={projectModel}
                          previewId={previewId}
                          frame={viewportFrame}
                          settings={node.data.backgroundParallax}
                          onAlign={(transform, backgroundParallax) => {
                            history.current.endGroup();
                            applyProject(editNodeData(projectRef.current, node.id, {
                              transform, backgroundParallax,
                            }), "Align backdrop to camera");
                          }}
                        />
                        {([
                          ["verticalFov", "Vertical field of view · °", 15, 100, 1],
                          ["cameraHeight", "Height above ground · m", 0.1, 100, 0.1],
                          ["groundBreak", "Ground break · from bottom", 0.05, 0.45, 0.01],
                          ["depthSpacing", "Skyline depth spacing · m", 0.1, 1000, 0.1],
                        ] as const).map(([key, label, min, max, step]) => {
                          const settings = node.data.backgroundParallax!;
                          return (
                            <label key={key}>
                              {label}
                              <NumberInput value={settings[key]} min={min} max={max} step={step}
                                onChange={(event) => {
                                  const value = event.currentTarget.valueAsNumber;
                                  if (Number.isFinite(value) && value >= min && value <= max) {
                                    update({ backgroundParallax: { ...settings, [key]: value } });
                                  }
                                }} />
                            </label>
                          );
                        })}
                        <BackdropProjectionShapes
                          key={node.id}
                          settings={node.data.backgroundParallax}
                          onChange={(projectionShapes) => {
                            const settings = projectRef.current.nodes.find((item) => item.id === node.id)?.data.backgroundParallax;
                            if (settings) update({ backgroundParallax: { ...settings, projectionShapes } });
                          }}
                        />
                      </>
                    )}
                    <button type="button" aria-pressed={backdropGizmoId === node.id}
                      disabled={!node.data.path}
                      onClick={() => {
                        if (backdropGizmoId === node.id) {
                          setBackdropGizmoId(null);
                          return;
                        }
                        if (node.data.backgroundParallax && node.data.backgroundParallax.enabled !== false && !node.data.transform?.pivot) {
                          const transform = withBackdropGizmoPivot(
                            node.data.transform ?? identityTransform, node.data.backgroundParallax,
                          );
                          applyProject(editNodeData(projectRef.current, node.id, { transform }), "Set backdrop gizmo pivot");
                        }
                        setBackdropGizmoId(node.id);
                        setCameraModeRequest(value => value + 1);
                      }}>
                      {backdropGizmoId === node.id ? "Hide transform gizmo" : "Show transform gizmo"}
                    </button>
                    <GroupInspector
                      transform={node.data.transform}
                      onTransformChange={(transform) => update({ transform })}
                    />
                  </>
                )}
                {node.data.operation === "transform" && (
                  <TransformInspector
                    value={scopedTransform}
                    drivenParameters={drivenSceneTransform ? drivenParameters : undefined}
                    targets={node.data.transformTargets}
                    selectedPrim={selectedPrim}
                    selectedRows={transformPrim && exactTransformRow ? [exactTransformRow.id] : transformRowIds}
                    multipleRows={transformRowIds.length > 1}
                    rowSelectionEnabled={editingTransform}
                    onPreviewNode={() => { pin(null); setCameraModeRequest(value => value + 1); }}
                    sharedTransform={legacyTransformFilter ? node.data.transform ?? identityTransform : undefined}
                    sharedDrivers={drivenParameters}
                    onSharedTransformChange={transform => update({ transform })}
                    onSelectRows={rowIds => {
                      cancelSurfacePick();
                      setTransformSelection({ key: transformSelectionKey, rowIds });
                      if (rowIds.length) setCameraModeRequest(value => value + 1);
                    }}
                    onTransformChange={transform => updateTransformFromGizmo(transform, undefined, `field:${node.id}:${transformEditKey}`)}
                    onTargetsChange={(transformTargets) => update({ transformTargets })}
                    placementBusy={transformPlacementBusy}
                    placementDisabled={placementDisabled}
                    surfacePickDisabled={previewId !== node.id ? "Preview this Transform node to pick a surface" : undefined}
                    pickingSurface={surfacePickActive}
                    onSnapCentre={() => {
                      cancelSurfacePick();
                      referencePicker.cancel();
                      void placeTransform(node.id, viewportFrame);
                    }}
                    onPickSurface={() => {
                      if (surfacePickActive) cancelSurfacePick();
                      else {
                        referencePicker.cancel();
                        setTransformSurfacePick({ scope: surfaceScope });
                        setCameraModeRequest(value => value + 1);
                      }
                    }}
                  />
                )}
                {node.data.operation === "group" && (
                  <GroupInspector
                    nodeId={node.id}
                    groupName={node.data.groupName}
                    groupMode={node.data.groupMode}
                    transform={node.data.transform}
                    onGroupNameChange={(groupName) => update({ groupName })}
                    onGroupModeChange={(groupMode) => update({ groupMode })}
                    onTransformChange={(transform) => update({ transform })}
                    previewRemap={(fromPrefix, toPrefix) =>
                      planDownstreamPathRemap(projectRef.current, node.id, fromPrefix, toPrefix)
                    }
                    onRemapDownstream={(fromPrefix, toPrefix) => {
                      const result = applyDownstreamPathRemap(projectRef.current, node.id, fromPrefix, toPrefix);
                      if (result.plan.totalUpdatedPaths > 0) {
                        applyProject(result.project, "Remap downstream paths");
                        setStatus(
                          `Remapped ${result.plan.totalUpdatedPaths} downstream path${result.plan.totalUpdatedPaths === 1 ? "" : "s"} across ${result.plan.updatedNodes.length} node${result.plan.updatedNodes.length === 1 ? "" : "s"}.`,
                        );
                      }
                      return result.plan;
                    }}
                  />
                )}
                {node.data.operation === "restructure" && (
                  <RestructureInspector
                    rules={node.data.restructureRules ?? []}
                    onChange={(restructureRules) => update({ restructureRules })}
                  />
                )}
                {node.data.operation === "materialx" && <button onClick={()=>{setProceduralEditorOpen(false);setMaterialXEditorId(node.id);}}>Edit MaterialX shading rules...</button>}
                {node.data.operation === "comfyui" && (() => {
                  const session = mediaSession.current;
                  const run = comfyRuns[node.id] ?? {};
                  return <ComfyUIInspector
                    key={`${session}:${node.id}`}
                    apiUrl={node.data.comfyApiUrl ?? DEFAULT_COMFY_API_URL}
                    workflowPath={node.data.comfyWorkflowPath ?? ""}
                    prompt={node.data.comfyPrompt ?? ""}
                    promptTarget={node.data.comfyPromptTarget}
                    onPromptChange={(comfyPrompt) => update({ comfyPrompt })}
                    onPromptTargetChange={(comfyPromptTarget) => update({ comfyPromptTarget })}
                    firstFrame={node.data.comfyFirstFramePath ?? ""}
                    lastFrame={node.data.comfyLastFramePath ?? ""}
                    frameRevision={frameRevision}
                    firstTarget={node.data.comfyFirstFrameTarget}
                    lastTarget={node.data.comfyLastFrameTarget}
                    onTargetChange={(frame, target) => update(frame === "first"
                      ? { comfyFirstFrameTarget: target } : { comfyLastFrameTarget: target })}
                    onFrameChange={(frame, path) => linkMediaFrame(session, node.id, frame, path)}
                    onCapture={(frame) => captureMediaFrame(node.id, frame,
                      frame === "first" ? node.data.comfyFirstFramePath : node.data.comfyLastFramePath)}
                    run={run}
                    onUrlChange={(comfyApiUrl) => update({ comfyApiUrl })}
                    onWorkflowChange={(comfyWorkflowPath) => {
                      const current = projectRef.current;
                      if (session === mediaSession.current && current.nodes.some(n => n.id === node.id)) {
                        const changed = fileKey(comfyWorkflowPath) !== fileKey(node.data.comfyWorkflowPath ?? "");
                        applyProject(editNodeData(current, node.id, {
                          comfyWorkflowPath,
                          ...(changed ? { comfyFirstFrameTarget: null, comfyLastFrameTarget: null, comfyPromptTarget: null } : {}),
                        }), "Link ComfyUI workflow");
                      }
                    }}
                    onQueue={() => void runComfy(node.id)}
                    onCheck={() => run.job && void runComfy(node.id, run.job)}
                    onViewCanvas={comfyImageKey && !showComfyImage ? () => setDismissedComfyImage("") : undefined}
                  />;
                })()}
                {node.data.operation === "magi2" && (() => {
                  const session = mediaSession.current;
                  return <MagiInspector
                    key={`${session}:${node.id}`}
                    settings={{ ...DEFAULT_MAGI_SETTINGS, ...node.data.magiSettings }}
                    firstFrame={node.data.magiFirstFramePath ?? ""}
                    lastFrame={node.data.magiLastFramePath ?? ""}
                    frameRevision={frameRevision}
                    savedVideo={node.data.magiVideoPath ?? ""}
                    run={magiRuns[node.id] ?? {}}
                    onChange={(magiSettings) => update({ magiSettings })}
                    onFrameChange={(frame, path) => linkMediaFrame(session, node.id, frame, path)}
                    onCapture={(frame) => captureMediaFrame(node.id, frame,
                      frame === "first" ? node.data.magiFirstFramePath : node.data.magiLastFramePath)}
                    onGenerate={() => void runMagi(node.id, { kind: "generate" })}
                    onCheck={(jobId) => void runMagi(node.id, { kind: "check", jobId })}
                    onSave={(jobId, destination) => void runMagi(node.id, { kind: "save", jobId, destination })}
                  />;
                })()}
                {node.data.operation === "output" && (
                  <>
                    <p className="field-label">Combined output<InspectorHint text="Combines incoming stages in memory. Configure image or sequence rendering below."/></p>
                    <OutputInspector
                      settings={(node.data as { outputSettings?: OutputSettings }).outputSettings ?? DEFAULT_OUTPUT_SETTINGS}
                      activeRenderer={projectRef.current.viewport?.renderer ?? "HdStormRendererPlugin"}
                      cameraNodes={projectRef.current.nodes
                        .filter((n) => n.data.operation === "camera")
                        .flatMap((n) => {
                          const views = n.data.cameraViews ?? (n.data.camera ? [{ id: "default", name: "Camera 1", camera: n.data.camera }] : []);
                          if (views.length === 0) return [{ id: n.id, label: n.data.label || n.id }];
                          return views.map((v) => ({
                            id: `${n.id}::${v.id}`,
                            label: views.length === 1 ? (n.data.label || v.name) : `${n.data.label || "Camera"} — ${v.name}`,
                          }));
                        })}
                      onChange={(outputSettings) => update({ outputSettings } as Partial<typeof node.data>)}
                      onRender={async (overrideSettings) => {
                        const s = overrideSettings ?? ((node.data as { outputSettings?: OutputSettings }).outputSettings ?? DEFAULT_OUTPUT_SETTINGS);
                        const activeRenderer = projectRef.current.viewport?.renderer ?? "HdStormRendererPlugin";
                        const targetRenderer = !s.renderer || s.renderer === "active" ? activeRenderer : s.renderer;
                        const liveCam = (renderCameraRef.current && typeof renderCameraRef.current === "object")
                          ? (renderCameraRef.current as Record<string, unknown>)
                          : (projectRef.current.viewport?.camera ? { ...projectRef.current.viewport.camera } : null);
                        let cameraArg: Record<string, unknown> | null = liveCam;
                        if (s.cameraNodeId) {
                          const [camNodeId, viewId] = s.cameraNodeId.split("::");
                          const camNode = projectRef.current.nodes.find((n) => n.id === camNodeId);
                          if (camNode) {
                            const views = camNode.data.cameraViews ?? (camNode.data.camera ? [{ id: "default", name: "Camera 1", camera: camNode.data.camera }] : []);
                            const chosen = (viewId ? views.find((v) => v.id === viewId) : views[0]) ?? views[0];
                            if (chosen?.camera) {
                              cameraArg = {
                                ...(liveCam ?? {}),
                                ...chosen.camera,
                              };
                            }
                          }
                        }
                        if (s.hybridEnabled) {
                          const evalGraph = await invoke<Record<string, unknown>>("build_output_evaluation_graph", {
                            project: projectRef.current,
                            nodeId: node.id,
                          });
                          const hyb = hybridStateRef.current ?? {
                            settings: DEFAULT_HYBRID_SETTINGS,
                            dots: [],
                          };
                          const frames: number[] = [];
                          if (s.mode === "sequence") {
                            const step = Math.max(1, s.frameStep || 1);
                            for (let f = s.frameStart; f <= s.frameEnd; f += step) frames.push(f);
                          } else {
                            frames.push(viewportFrame);
                          }
                          const decodeBuf = async (buf: ArrayBuffer) => {
                            const view = new DataView(buf);
                            const metaLen = view.getUint32(0, true);
                            const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, metaLen))) as {
                              width: number;
                              height: number;
                              encoding?: string;
                              viewProjection?: number[] | number[][];
                              cameraAnchor?: { center: [number, number, number]; radius: number };
                            };
                            let bitmap: ImageBitmap | null = null;
                            if (buf.byteLength > 4 + metaLen) {
                              if (meta.encoding === "rgba" && buf.byteLength >= 4 + metaLen + meta.width * meta.height * 4) {
                                const rgba = new Uint8ClampedArray(buf, 4 + metaLen, meta.width * meta.height * 4);
                                bitmap = await createImageBitmap(new ImageData(rgba, meta.width, meta.height));
                              } else {
                                const mime = meta.encoding === "jpeg" ? "image/jpeg" : "image/png";
                                bitmap = await createImageBitmap(new Blob([new Uint8Array(buf, 4 + metaLen)], { type: mime }));
                              }
                            }
                            return { meta, bitmap };
                          };
                          const filesWritten: string[] = [];
                          const framesCreated: number[] = [];
                          const fmtExt = s.format === "jpg" ? "jpg" : "png";
                          const outCanvas = document.createElement("canvas");
                          outCanvas.width = s.width;
                          outCanvas.height = s.height;
                          for (const f of frames) {
                            const baseReq = {
                              operation: "render",
                              ...(cameraArg ?? {}),
                              graph: evalGraph,
                              width: s.width,
                              height: s.height,
                              samples: Math.max(1, s.samples || 64),
                              frame: f,
                              upAxis: projectRef.current.viewport?.upAxis ?? "Y",
                              interactive: false,
                              preparedPreview: false,
                              keepHydraAlive: true,
                              confirmPreviewFlatten: false,
                            };
                            const beautyReq =
                              targetRenderer === "OmniverseRTX"
                                ? { ...baseReq, renderer: "OmniverseRTX", ovrtxMode: s.rtxMode, materials: "auto" }
                                : { ...baseReq, renderer: targetRenderer, drawMode: "shaded", materials: "auto" };
                            const bBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: beautyReq });
                            const bDec = await decodeBuf(bBuf);
                            const bAnchor = bDec.meta.cameraAnchor;
                            const clayReq =
                              targetRenderer === "OmniverseRTX"
                                ? { ...baseReq, cameraAnchor: bAnchor, renderer: "OmniverseRTX", ovrtxMode: s.rtxMode, materials: "solid" }
                                : { ...baseReq, cameraAnchor: bAnchor, renderer: targetRenderer, drawMode: "solid", materials: "solid" };
                            const wfScale = Math.min(2, 4096 / Math.max(s.width, s.height));
                            const wfReq = {
                              ...baseReq,
                              cameraAnchor: bAnchor,
                              ...(bAnchor ? { anchorCenter: bAnchor.center, anchorRadius: bAnchor.radius, forceAnchor: true } : {}),
                              width: Math.max(64, Math.round(s.width * wfScale)),
                              height: Math.max(64, Math.round(s.height * wfScale)),
                              renderer: "HdStormRendererPlugin",
                              drawMode: "wireframe",
                              materials: "solid",
                              wireframeOverlay: true,
                              ...(hyb.settings.wireframeFadeEnd < 5.95
                                ? {
                                    wireframeFadeStart: hyb.settings.wireframeFadeStart,
                                    wireframeFadeEnd: hyb.settings.wireframeFadeEnd,
                                  }
                                : {}),
                            };
                            const cBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: clayReq });
                            const wBuf = await invoke<ArrayBuffer>("render_viewport_frame", { request: wfReq });
                            const [cDec, wDec] = await Promise.all([
                              decodeBuf(cBuf),
                              decodeBuf(wBuf),
                            ]);
                            compositeHybridPasses(
                              outCanvas,
                              { beauty: bDec.bitmap, clay: cDec.bitmap, wireframe: wDec.bitmap },
                              hyb.settings,
                              hyb.dots,
                              bDec.meta.viewProjection ?? wDec.meta.viewProjection,
                            );
                            const blob = await new Promise<Blob>((resolve, reject) =>
                              outCanvas.toBlob(
                                (b) => (b ? resolve(b) : reject(new Error("Failed to encode hybrid output frame"))),
                                fmtExt === "jpg" ? "image/jpeg" : "image/png",
                                fmtExt === "jpg" ? Math.max(0.01, Math.min(1, (s.jpgQuality || 92) / 100)) : undefined,
                              ),
                            );
                            const bytes = Array.from(new Uint8Array(await blob.arrayBuffer()));
                            const pad = Math.max(1, s.framePadding || 4);
                            const filename =
                              s.mode === "sequence"
                                ? `${s.name}.${String(f).padStart(pad, "0")}.${fmtExt}`
                                : `${s.name}.${fmtExt}`;
                            const written = await invoke<string>("write_output_image", {
                              directory: s.directory,
                              filename,
                              bytes,
                            });
                            filesWritten.push(written);
                            framesCreated.push(f);
                          }
                          const res: RenderOutputResult = {
                            filesWritten,
                            framesCreated,
                            framesUpdated: [],
                            framesPreserved: [],
                            format: fmtExt,
                            passes: ["hybrid"],
                          };
                          setStatus(`Rendered ${res.filesWritten.length} Hybrid ${fmtExt.toUpperCase()} file(s)`);
                          return res;
                        }
                        const res = await invoke<RenderOutputResult>("render_output", {
                          project: projectRef.current,
                          nodeId: node.id,
                          renderer: targetRenderer,
                          camera: cameraArg,
                          frame: viewportFrame,
                          outputSettings: s,
                        });
                        setStatus(`Rendered ${res.filesWritten.length} ${res.format.toUpperCase()} file(s) (${res.framesCreated.length} created, ${res.framesUpdated.length} updated)`);
                        return res;
                      }}
                    />
                  </>
                )}
                {["source", "application", "substance_painter", "marvelous_designer", "zbrush"].includes(node.data.operation) && (
                  <>
                    {node.data.operation==="source"&&<>
                      {(() => {
                        const pendingEntry = Object.entries(pendingFabDrops).find(([, v]) => v.nodeId === node.id);
                        if (!pendingEntry) return null;
                        const [dropId, info] = pendingEntry;
                        return (
                          <div className="fab-pending-banner">
                            <strong>Waiting for Fab browser download…</strong>
                            <p className="hint">
                              Click <b>Download</b> on <code>{info.title}</code> in your browser. Sublayer is watching your Downloads folder and will unpack it into your central Megascans/Fab library automatically.
                            </p>
                            <button
                              type="button"
                              onClick={() => {
                                void invoke("cancel_fab_drop_watch", { dropId });
                                setPendingFabDrops((prev) => {
                                  const next = { ...prev };
                                  delete next[dropId];
                                  return next;
                                });
                                setStatus(`Cancelled Fab download watch for "${info.title}".`);
                              }}
                            >
                              Cancel watch
                            </button>
                          </div>
                        );
                      })()}
                      <label>Source file (USD / BVH / FBX / GLB / ABC / OBJ / Megascans JSON / VDB / GoZ)<input placeholder="I:\\EpicGames\\Megascans\\...\\asset.json" value={node.data.path} readOnly={!!node.data.sourceConversion} onChange={e=>update({path:e.target.value})}/></label>
                      <div style={{ display: "flex", gap: "6px" }}>
                        <button style={{ flex: 1 }} disabled={busy || !isTauri() || !!node.data.sourceConversion} onClick={()=>run(browse)}>Browse source...</button>
                        <button type="button" disabled={!!node.data.sourceConversion} onClick={() => setMegascansOpen(true)}>Megascans / Fab...</button>
                      </div>
                      {node.data.sourceConversion ? <>
                        <p className="hint">Using USD cache. Original: {projectModel.dependencies.find(dep => dep.id === node.data.sourceConversion?.originalDependencyId)?.path}</p>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button disabled={busy || !isTauri()} onClick={()=>run(convertSourceToUsd)}>Reconvert to USD</button>
                          <button disabled={busy || !isTauri()} className="danger" onClick={()=>run(deleteSourceConversion)}>Delete cache</button>
                        </div>
                      </> : /\.(abc|obj|vdb|goz|fbx|gltf|glb|json|sublayer|orchflow)$/i.test(node.data.path.trim()) && (
                        <button disabled={busy || !isTauri()} onClick={()=>run(convertSourceToUsd)}>Convert to USD...</button>
                      )}
                      {/\.bvh$/i.test(node.data.path.trim())
                        ? <p className="hint">Connect this motion source and the character rig to a Pose node, then scan inputs.</p>
                        : <table className="source-options-table">
                        <tbody>
                          {/\.json$/i.test(node.data.path.trim()) && (
                            <>
                              <tr>
                                <td>Megascans LOD</td>
                                <td>
                                  <select
                                    aria-label="Megascans LOD"
                                    value={node.data.megascansLod ?? 0}
                                    onChange={(e) => update({ megascansLod: Number(e.target.value) })}
                                  >
                                    {[0, 1, 2, 3, 4, 5].map((lod) => (
                                      <option key={lod} value={lod}>
                                        {lod === 0 ? "LOD 0 (Highest)" : `LOD ${lod}`}
                                      </option>
                                    ))}
                                  </select>
                                </td>
                              </tr>
                              <tr>
                                <td>Texture resolution</td>
                                <td>
                                  <select
                                    aria-label="Texture resolution"
                                    value={node.data.megascansResolution || "auto"}
                                    onChange={(e) => update({ megascansResolution: e.target.value })}
                                  >
                                    <option value="auto">Auto (Highest)</option>
                                    <option value="8K">8K</option>
                                    <option value="4K">4K</option>
                                    <option value="2K">2K</option>
                                    <option value="1K">1K</option>
                                  </select>
                                </td>
                              </tr>
                              <tr>
                                <td>Normal convention</td>
                                <td>
                                  <select
                                    aria-label="Normal convention"
                                    value={node.data.megascansNormalConvention || "opengl"}
                                    onChange={(e) => update({ megascansNormalConvention: e.target.value })}
                                  >
                                    <option value="opengl">OpenGL (+Y)</option>
                                    <option value="directx">DirectX (-Y flip)</option>
                                  </select>
                                </td>
                              </tr>
                            </>
                          )}
                          <tr>
                            <td>
                              <span className="field-label">
                                Native instancing
                                <InspectorHint text="When enabled, OpenUSD treats this asset as a sealed prototype to save memory on heavy duplication, but child meshes become read-only proxies. Leave unchecked to allow component styling on sub-meshes (Dress, Kimono, etc.)."/>
                              </span>
                            </td>
                            <td>
                              <input
                                type="checkbox"
                                aria-label="Native instancing"
                                checked={Boolean(node.data.instanced)}
                                onChange={e=>update({instanced: e.target.checked})}
                              />
                            </td>
                          </tr>
                          <tr>
                            <td>Load USD payloads</td>
                            <td>
                              <input
                                type="checkbox"
                                aria-label="Load USD payloads"
                                checked={node.data.loadPayloads !== false}
                                onChange={(e) => update({ loadPayloads: e.target.checked })}
                              />
                            </td>
                          </tr>
                          <tr>
                            <td>
                              <span className="field-label">
                                Mount as payload
                                <InspectorHint text="Attaches this source file using a USD Payload arc instead of a Reference, allowing Load USD payloads to defer loading even if the file has no internal payloads."/>
                              </span>
                            </td>
                            <td>
                              <input
                                type="checkbox"
                                aria-label="Mount as payload"
                                checked={Boolean(node.data.useAsPayload)}
                                onChange={(e) => update({ useAsPayload: e.target.checked })}
                              />
                            </td>
                          </tr>
                          <tr>
                            <td>Up axis</td>
                            <td>
                              <select
                                aria-label="Up axis"
                                value={node.data.axis}
                                onChange={(e) => update({ axis: e.target.value })}
                              >
                                <option value="preserve">Preserve source</option>
                                <option value="Y">+Y</option>
                                <option value="-Y">-Y</option>
                                <option value="Z">+Z</option>
                                <option value="-Z">-Z</option>
                                <option value="X">+X</option>
                                <option value="-X">-X</option>
                              </select>
                            </td>
                          </tr>
                          <tr>
                            <td>Front axis</td>
                            <td>
                              <select
                                aria-label="Front axis"
                                value={node.data.frontAxis || "preserve"}
                                onChange={(e) => update({ frontAxis: e.target.value })}
                              >
                                <option value="preserve">Preserve source</option>
                                <option value="Z">+Z</option>
                                <option value="-Z">-Z</option>
                                <option value="Y">+Y</option>
                                <option value="-Y">-Y</option>
                                <option value="X">+X</option>
                                <option value="-X">-X</option>
                              </select>
                            </td>
                          </tr>
                          <tr>
                            <td>Scale</td>
                            <td>
                              <NumberInput
                                min="0.000001"
                                step="0.1"
                                value={node.data.scale}
                                onChange={(e) => {
                                  const scale = Number(e.target.value);
                                  if (Number.isFinite(scale) && scale > 0)
                                    update({ scale });
                                }}
                              />
                            </td>
                          </tr>
                        </tbody>
                      </table>}
                    </>}
                    {node.data.operation === "zbrush" && <ZBrushInspector
                      key={node.id}
                      project={projectModel}
                      projectName={projectName}
                      projectDir={projectPathRef.current ? projectPathRef.current.replace(/[\\/][^\\/]+$/, "") : ""}
                      nodeId={node.id}
                      data={node.data}
                      onChange={patch => applyProject(editNodeData(projectRef.current, node.id, patch),"Edit node",`field:${node.id}:${Object.keys(patch).join()}`)}
                      onSculptPreview={reload => {
                        if (reload) setViewportReloadRequest((prev) => ({ seq: prev.seq + 1, nodeId: node.id }));
                      }}
                      onStatus={reportStatus}
                    />}
                    {node.data.operation === "marvelous_designer" && <MarvelousDesignerInspector
                      key={node.id}
                      project={projectModel}
                      projectName={projectName}
                      projectDir={projectPathRef.current ? projectPathRef.current.replace(/[\\/][^\\/]+$/, "") : ""}
                      nodeId={node.id}
                      data={node.data}
                      onConfigure={()=>{setSettingsTarget(v=>({id:node.data.applicationProfileId || "marvelous-designer",visit:v.visit+1}));setActiveTab("applications");}}
                      onGarmentPreview={reload=>{
                        setApplicationPreviews(p=>({...p,[node.id]:"published"}));
                        if (reload) setViewportReloadRequest((prev) => ({ seq: prev.seq + 1, nodeId: node.id }));
                      }}
                      onChange={patch => applyProject(editNodeData(projectRef.current, node.id, patch),"Edit node",`field:${node.id}:${Object.keys(patch).join()}`)}
                      onStatus={reportStatus}
                    />}
                    {node.data.operation === "substance_painter" && <SubstancePainterInspector key={node.id} project={projectModel} projectName={projectName} nodeId={node.id} data={node.data} onConfigure={()=>{setSettingsTarget(v=>({id:node.data.applicationProfileId || "substance-painter",visit:v.visit+1}));setActiveTab("applications");}} onChange={patch => applyProject(editNodeData(projectRef.current, node.id, patch),"Edit node",`field:${node.id}:${Object.keys(patch).join()}`)} onHandoff={created=>{const next=recordHandoff(projectRef.current,node.id,created);applyProject(next);setApplicationPreviews(p=>({...p,[node.id]:"handoff"}));return next;}} onNativeCreated={created=>{const next=recordNativeCreation(projectRef.current,node.id,created);applyProject(next);return next;}} onLive={(edited,result)=>{applyProject(recordLiveAdjustment(projectRef.current,node.id,edited,result));setApplicationPreviews(p=>({...p,[node.id]:"published"}));setViewportReloadRequest((prev)=>({ seq: prev.seq + 1, nodeId: node.id }));}} onStatus={reportStatus}/>}
                    {node.data.operation === "application" && <NativeProjectPanel projectName={projectName} onConfigure={()=>{setSettingsTarget(v=>({id:node.data.applicationProfileId || "",visit:v.visit+1}));setActiveTab("applications");}} key={node.id} project={projectModel} nodeId={node.id} data={node.data}

                      onChange={patch => applyProject(editNodeData(projectRef.current, node.id, patch),"Edit node",`field:${node.id}:${Object.keys(patch).join()}`)} onLive={(edited,result)=>{applyProject(recordLiveAdjustment(projectRef.current,node.id,edited,result));setApplicationPreviews(p=>({...p,[node.id]:"published"}));}} onPublished={(edited,result)=>{applyProject(recordPublication(projectRef.current,node.id,edited,result));setApplicationPreviews(p=>({...p,[node.id]:"published"}));}} onBaseline={result=>applyProject(recordManualBaseline(projectRef.current,node.id,result))} onQuickstartCreated={(original,prepared)=>commitQuickstart(node.id,original,prepared)} onNativeCreated={created=>{const next=recordNativeCreation(projectRef.current,node.id,created);applyProject(next);return next;}} onHandoff={created=>{const next=recordHandoff(projectRef.current,node.id,created);applyProject(next);setApplicationPreviews(p=>({...p,[node.id]:"handoff"}));return next;}} onStatus={reportStatus}/>}

                    {node.data.operation === "source" && <>
                    <SourceReplaceInspector key={node.id + ":replacements"} project={projectModel} nodeId={node.id}
                      rules={node.data.sourceReplacements ?? []} onChange={sourceReplacements => update({ sourceReplacements })}
                      passThrough={node.data.sourcePassThrough !== false}
                      onPassThroughChange={enabled => update({ sourcePassThrough: enabled ? undefined : false })} />
                    {isProjectSource(node.data.path) && <SourceVariablesPanel key={node.id}
                      loaded={linkedVariables[node.data.path]} overrides={node.data.sourceVariableOverrides ?? {}}
                      driven={new Set([...drivenParameters].filter((parameter) => parameter.startsWith("global:"))
                        .map((parameter) => parameter.slice(7)))}
                      onChange={(sourceVariableOverrides) => update({ sourceVariableOverrides })}
                      onCommit={() => history.current.endGroup()}
                      onRefresh={() => setVariableRefresh((revision) => revision + 1)} />}
                    <hr />
                    <button
                      className="primary"
                      disabled={busy || !node.data.path || !isTauri()}
                      onClick={() =>
                        run(async () => {
                          setInspection(null);
                          setInspection(
                            await invoke("usd_request", {
                              request: {
                                operation: "inspect",
                                path: node.data.path,
                              },
                            }),
                          );
                          setStatus("Stage inspected using upstream OpenUSD");
                        })
                      }
                    >
                      {busy ? "Working…" : "Inspect USD stage"}
                    </button>
                    {inspection !== null && (
                      <pre>{JSON.stringify(inspection, null, 2)}</pre>
                    )}
                    </>}
                  </>
                )}

                {node.data.operation === "material_bind" && (
                  <MaterialBindingInspector
                    project={projectModel}
                    nodeId={node.id}
                    bindings={node.data.materialBindings}
                    onChange={(materialBindings) => update({ materialBindings })}
                  />
                )}

                {node.data.operation === "light" && (
                  <LightInspector
                    project={projectModel}
                    nodeId={node.id}
                    overrides={node.data.lightOverrides}
                    globalScale={node.data.scale}
                    intensityScale={node.data.lightIntensityScale}
                    intensityDriven={drivenParameters.has("lightIntensityScale")}
                    onScalesChange={(patch) => update(patch)}
                    getViewportCameraTransform={() => viewportCameraTransformRef.current}
                    onStatus={reportStatus}
                    onChange={(lightOverrides) => update({ lightOverrides })}
                  />
                )}

                {node.data.operation === "hdri" && (
                  <HdriInspector project={projectModel} nodeId={node.id}
                    value={node.data.hdri}
                    dependencies={dependencies}
                    onChange={(hdri, nextDeps) => {
                      if (nextDeps) {
                        applyProject(
                          {
                            ...projectModel,
                            dependencies: nextDeps,
                            nodes: projectModel.nodes.map((n) =>
                              n.id !== node.id ? n : { ...n, data: { ...n.data, hdri } },
                            ),
                          },
                          "Update HDRI",
                        );
                      } else {
                        update({ hdri });
                      }
                    }}
                    onStatus={reportStatus}
                  />
                )}

                {node.data.operation === "fog" && <FogInspector value={node.data.fog} onChange={fog => update({ fog })} />}

                {node.data.operation === "postfx" && (
                  <PostFxInspector
                    value={node.data.postFx}
                    onChange={(postFx) => update({ postFx })}
                  />
                )}

                {node.data.operation === "camera" && <SceneCameraOverrides
                  key={node.id}
                  project={projectModel}
                  nodeId={node.id}
                  frame={viewportFrame}
                  overrides={node.data.cameraOverrides}
                  onChange={(cameraOverrides) => update({
                    cameraOverrides: Object.keys(cameraOverrides).length ? cameraOverrides : undefined,
                  })}
                />}

                {node.data.operation === "camera" && (() => {
                  const defaultCam: ViewportCamera = {
                    yaw: 35,
                    pitch: 20,
                    zoom: 1,
                    panX: 0,
                    panY: 0,
                    projection: "perspective",
                    fov: 45,
                    dofEnabled: false,
                    focusDistance: 5,
                    fStop: 5.6,
                  };
                  const views = node.data.cameraViews ?? (node.data.camera ? [{ id: "default", name: "Camera 1", camera: { ...defaultCam, ...node.data.camera } }] : []);
                  const activeViewId = projectModel.viewport?.activeCameraViewId ?? (views.length === 1 ? views[0].id : null);
                  const setViews = (nextViews: typeof views, nextViewportPatch?: { camera?: typeof defaultCam; activeCameraViewId?: string | null }) => {
                    const nextProject = editNodeData(projectRef.current, node.id, { cameraViews: nextViews, camera: undefined });
                    if (nextViewportPatch) {
                      applyProject(
                        {
                          ...nextProject,
                          viewport: {
                            pinnedNodeId: nextProject.viewport?.pinnedNodeId ?? null,
                            ...nextProject.viewport,
                            ...nextViewportPatch,
                          },
                        },
                        "Update camera view",
                        `field:${node.id}:cameraViews`,
                      );
                    } else {
                      applyProject(nextProject, "Update camera view", `field:${node.id}:cameraViews`);
                    }
                  };
                  const patchRow = (rowId: string, camPatch: Partial<typeof defaultCam>) => {
                    let updatedCam: typeof defaultCam | null = null;
                    const nextViews = views.map((v) => {
                      if (v.id !== rowId) return v;
                      updatedCam = { ...defaultCam, ...v.camera, ...camPatch };
                      return { ...v, camera: updatedCam };
                    });
                    const isRowActive = rowId === activeViewId;
                    setViews(
                      nextViews,
                      isRowActive && updatedCam
                        ? { camera: updatedCam, activeCameraViewId: rowId }
                        : undefined,
                    );
                  };
                  const cellInputStyle = {
                    width: 58,
                    boxSizing: "border-box" as const,
                    padding: "2px 4px",
                    fontSize: 11,
                    background: "rgba(255,255,255,0.05)",
                    color: "inherit",
                    border: "1px solid rgba(255,255,255,0.12)",
                    borderRadius: 4,
                  };
                  const numCell = (
                    value: number,
                    step: number,
                    onCommit: (v: number) => void,
                    min?: number,
                    max?: number,
                  ) => (
                    <CameraNumberInput
                      value={value}
                      step={step}
                      min={min}
                      max={max}
                      onCommit={onCommit}
                      style={cellInputStyle}
                    />
                  );
                  const downstreamGates = findDownstreamOutputs(projectModel.nodes, projectModel.edges, node.id);
                  return (
                    <div className="field" style={{ display: "grid", gap: 8 }}>
                      <label style={{ display: "grid", gap: 4 }}>
                        <span className="field-label">Framing Gate</span>
                        {downstreamGates.length > 0 ? (
                          <select
                            value={
                              framingGateMode === "off"
                                ? "off"
                                : downstreamGates.some((g) => g.id === framingGateMode)
                                  ? framingGateMode
                                  : downstreamGates.length > 1
                                    ? "all"
                                    : downstreamGates[0].id
                            }
                            onChange={(e) => setFramingGateMode(e.target.value)}
                          >
                            {downstreamGates.length > 1 && (
                              <option value="all">All downstream ({downstreamGates.length})</option>
                            )}
                            {downstreamGates.map((g) => (
                              <option key={g.id} value={g.id}>
                                {g.label} ({g.width}×{g.height})
                              </option>
                            ))}
                            <option value="off">Off</option>
                          </select>
                        ) : (
                          <span className="hint" style={{ margin: 0 }}>
                            Connect a downstream Output node to preview its resolution gate.
                          </span>
                        )}
                      </label>
                      <div style={{ display: "flex", gap: 6, alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          onClick={() => {
                            const vpCam = projectRef.current.viewport?.camera;
                            const liveAnchor = (renderCameraRef.current as { cameraAnchor?: { center?: [number, number, number]; radius?: number } } | null)?.cameraAnchor;
                            const anchorPatch =
                              Array.isArray(liveAnchor?.center) && liveAnchor.center.length === 3 && typeof liveAnchor.radius === "number" && liveAnchor.radius > 0
                                ? { anchorCenter: [...liveAnchor.center] as [number, number, number], anchorRadius: liveAnchor.radius }
                                : {};
                            const next = {
                              id: crypto.randomUUID(),
                              name: `Camera ${views.length + 1}`,
                              camera: { ...defaultCam, ...(vpCam ?? {}), ...anchorPatch },
                            };
                            setViews([...views, next], { activeCameraViewId: next.id, camera: next.camera });
                            reportStatus(`Created ${next.name} from current viewport`);
                          }}
                        >
                          + New from current view
                        </button>
                        <small style={{ opacity: 0.7 }}>{views.length} view{views.length === 1 ? "" : "s"}</small>
                      </div>
                      <div className="inspector-table-scroll">
                        <table className="inspector-table">
                          <thead>
                            <tr>
                              <th scope="col">Name</th>
                              <th scope="col">Proj</th>
                              <th scope="col">FoV</th>
                              <th scope="col">DoF</th>
                              <th scope="col">Focus</th>
                              <th scope="col">f-Stop</th>
                              <th scope="col">Yaw</th>
                              <th scope="col">Pitch</th>
                              <th scope="col">Zoom</th>
                              <th scope="col">Pan X</th>
                              <th scope="col">Pan Y</th>
                              <th scope="col">Actions</th>
                            </tr>
                          </thead>
                          <tbody>
                            {views.length === 0 ? (
                              <tr>
                                <td colSpan={12} style={{ padding: "8px 6px", opacity: 0.7 }}>
                                  No camera views yet. Click "+ New from current view" to add one.
                                </td>
                              </tr>
                            ) : (
                              views.map((row) => {
                                const cam = { ...defaultCam, ...row.camera };
                                const isOrthoCam = cam.projection === "orthographic";
                                const isActive = row.id === activeViewId;
                                const activateRow = () => {
                                  applyProject(
                                    {
                                      ...projectRef.current,
                                      viewport: {
                                        pinnedNodeId: projectRef.current.viewport?.pinnedNodeId ?? null,
                                        ...projectRef.current.viewport,
                                        activeCameraViewId: row.id,
                                        camera: cam,
                                      },
                                    },
                                    `Apply ${row.name} to viewport`,
                                  );
                                  reportStatus(`Applied ${row.name} to viewport`);
                                };
                                return (
                                  <tr
                                    key={row.id}
                                    title={isActive ? "Active viewport camera (double-click to reapply)" : "Double-click to make this camera active"}
                                    onDoubleClick={(e) => {
                                      const target = e.target as HTMLElement | null;
                                      if (target?.closest("button, select, input[type='checkbox']")) return;
                                      activateRow();
                                    }}
                                    style={{
                                      cursor: isActive ? undefined : "pointer",
                                      ...(isActive ? { background: "rgba(90, 170, 255, 0.1)" } : {}),
                                    }}
                                  >
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      <input
                                        type="text"
                                        value={row.name}
                                        onChange={(e) =>
                                          setViews(views.map((v) => (v.id === row.id ? { ...v, name: e.target.value } : v)))
                                        }
                                        style={{ ...cellInputStyle, width: 96 }}
                                      />
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      <select
                                        value={isOrthoCam ? "orthographic" : "perspective"}
                                        onChange={(e) =>
                                          patchRow(row.id, {
                                            projection: e.target.value === "orthographic" ? "orthographic" : "perspective",
                                          })
                                        }
                                        style={{ ...cellInputStyle, width: 64 }}
                                      >
                                        <option value="perspective">Persp</option>
                                        <option value="orthographic">Ortho</option>
                                      </select>
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)", opacity: isOrthoCam ? 0.45 : 1 }}>
                                      {numCell(cam.fov ?? 45, 1, (fov) => patchRow(row.id, { fov }), 5, 170)}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)", textAlign: "center", opacity: isOrthoCam ? 0.45 : 1 }}>
                                      <input
                                        type="checkbox"
                                        disabled={isOrthoCam}
                                        checked={Boolean(cam.dofEnabled) && !isOrthoCam}
                                        onChange={(e) => patchRow(row.id, { dofEnabled: e.target.checked })}
                                      />
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)", opacity: isOrthoCam ? 0.45 : 1 }}>
                                      <div style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                                        {numCell(cam.focusDistance ?? 5, 0.1, (focusDistance) => patchRow(row.id, { focusDistance }), 0.01)}
                                        <button
                                          type="button"
                                          disabled={isOrthoCam}
                                          title={
                                            dofPickTarget?.nodeId === node.id && dofPickTarget.rowId === row.id
                                              ? "Cancel focus distance pick (Esc)"
                                              : "Pick focus distance from viewport surface"
                                          }
                                          onClick={() => {
                                            if (dofPickTarget?.nodeId === node.id && dofPickTarget.rowId === row.id) {
                                              setDofPickTarget(null);
                                              return;
                                            }
                                            if (!isActive) activateRow();
                                            setDofPickTarget({ nodeId: node.id, rowId: row.id });
                                            reportStatus(`Click a surface in the viewport to set focus distance for ${row.name} (Esc to cancel)`);
                                          }}
                                          style={{
                                            padding: "1px 5px",
                                            fontSize: 11,
                                            lineHeight: "16px",
                                            borderRadius: 4,
                                            border:
                                              dofPickTarget?.nodeId === node.id && dofPickTarget.rowId === row.id
                                                ? "1px solid #60a5fa"
                                                : "1px solid rgba(255,255,255,0.16)",
                                            background:
                                              dofPickTarget?.nodeId === node.id && dofPickTarget.rowId === row.id
                                                ? "rgba(59, 130, 246, 0.3)"
                                                : "rgba(255,255,255,0.06)",
                                            color: "inherit",
                                            cursor: isOrthoCam ? "default" : "pointer",
                                          }}
                                        >
                                          ◎
                                        </button>
                                      </div>
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)", opacity: isOrthoCam ? 0.45 : 1 }}>
                                      {numCell(cam.fStop ?? 5.6, 0.1, (fStop) => patchRow(row.id, { fStop }), 0.1)}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      {numCell(cam.yaw, 1, (yaw) => patchRow(row.id, { yaw }))}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      {numCell(cam.pitch, 1, (pitch) => patchRow(row.id, { pitch }), -90, 90)}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      {numCell(cam.zoom, 0.05, (zoom) => patchRow(row.id, { zoom }), 0.05)}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      {numCell(cam.panX, 0.05, (panX) => patchRow(row.id, { panX }))}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      {numCell(cam.panY, 0.05, (panY) => patchRow(row.id, { panY }))}
                                    </td>
                                    <td style={{ padding: "4px 6px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                                      <div style={{ display: "inline-flex", gap: 4 }}>
                                        <button
                                          type="button"
                                          title={isActive ? "Active viewport camera (edits apply live)" : "Apply this camera view to the viewport"}
                                          disabled={isActive}
                                          onClick={activateRow}
                                        >
                                          {isActive ? "Active" : "Apply"}
                                        </button>
                                        <button
                                          type="button"
                                          title="Update this camera view from the current viewport"
                                          onClick={() => {
                                            const vpCam = projectRef.current.viewport?.camera;
                                            if (!vpCam) {
                                              reportStatus("No active viewport camera to capture");
                                              return;
                                            }
                                            if (!window.confirm(`Update "${row.name}" from the current viewport camera?`)) {
                                              return;
                                            }
                                            const liveAnchor = (renderCameraRef.current as { cameraAnchor?: { center?: [number, number, number]; radius?: number } } | null)?.cameraAnchor;
                                            const anchorPatch =
                                              Array.isArray(liveAnchor?.center) && liveAnchor.center.length === 3 && typeof liveAnchor.radius === "number" && liveAnchor.radius > 0
                                                ? { anchorCenter: [...liveAnchor.center] as [number, number, number], anchorRadius: liveAnchor.radius }
                                                : {};
                                            setViews(
                                              views.map((v) => (v.id !== row.id ? v : { ...v, camera: { ...defaultCam, ...v.camera, ...vpCam, ...anchorPatch } })),
                                              { activeCameraViewId: row.id },
                                            );
                                            reportStatus(`Updated ${row.name} from viewport`);
                                          }}
                                        >
                                          Update
                                        </button>
                                        <button
                                          type="button"
                                          title="Delete this camera view"
                                          onClick={() =>
                                            setViews(
                                              views.filter((v) => v.id !== row.id),
                                              isActive ? { activeCameraViewId: null } : undefined,
                                            )
                                          }
                                        >
                                          ×
                                        </button>
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })()}

                {node.data.operation === "hair" && (
                  <Suspense fallback={<p className="hint">Loading hair inspector...</p>}>
                    <HairInspector
                      value={node.data.hair}
                      graph={edges.some((e) => e.target === node.id) ? graphPreview(projectModel, node.id) : undefined}
                      onChange={(hair) => update({ hair })}
                      activeSplineTool={hairSplineTool}
                      onOpenSplineGroom={(tab) => setSplineGroomPopup({ nodeId: node.id, tab })}
                    />
                  </Suspense>
                )}

                {splineGroomPopup && (() => {
                  const sNode = projectModel.nodes.find((n) => n.id === splineGroomPopup.nodeId && n.data.operation === "hair");
                  if (!sNode) return null;
                  return (
                    <SplineGroomPopup
                      initialTab={splineGroomPopup.tab}
                      value={sNode.data.hair}
                      activeSplineTool={hairSplineTool}
                      onSetActiveSplineTool={setHairSplineTool}
                      onChange={(hair) => applyProject(editNodeData(projectRef.current, sNode.id, { hair }), "Edit spline groom")}
                      onClose={() => setSplineGroomPopup(null)}
                    />
                  );
                })()}

                {node.data.operation === "fur" && (
                  <Suspense fallback={<p className="hint">Loading fur inspector...</p>}>
                    <FurInspector
                      nodeId={node.id}
                      value={node.data.fur}
                      graph={edges.some((e) => e.target === node.id) ? graphPreview(projectModel, node.id) : undefined}
                      dependencies={dependencies}
                      activePaint={furPaint}
                      onSetActivePaint={setFurPaint}
                      onRegisterTexturePath={(filePath) => {
                        const existing = projectRef.current.dependencies.find(
                          (d) => d.path.toLowerCase() === filePath.toLowerCase(),
                        );
                        if (existing) return existing.id;
                        const depId = crypto.randomUUID();
                        const nextDeps = [
                          ...projectRef.current.dependencies,
                          { id: depId, path: filePath, kind: "asset" as const },
                        ];
                        applyProject({ ...projectRef.current, dependencies: nextDeps }, "Link fur mask texture");
                        return depId;
                      }}
                      onChange={(fur) => update({ fur })}
                      onRefreshViewport={() => setFurRefreshSeq((n) => n + 1)}
                    />
                  </Suspense>
                )}

                {node.data.operation === "cache_edit" && (
                  <Suspense fallback={<p className="hint">Loading cache sculptor...</p>}>
                    <CacheEditInspector
                      value={node.data.cacheEdit}
                      project={projectModel}
                      nodeId={node.id}
                      currentFrame={viewportFrame}
                      drapeBusy={busy}
                      onDrapeToPose={() => drapeCacheToPose(node.id, viewportFrame)}
                      onJumpToFrame={(f) => setSeekFrameRequest((prev) => ({ frame: f, seq: (prev?.seq ?? 0) + 1 }))}
                      onChange={(cacheEdit) => update({ cacheEdit })}
                    />
                  </Suspense>
                )}

                {node.data.operation === "animation" && (
                  <AnimationInspector key={node.id} value={node.data.animation} range={animationRange}
                    graph={edges.some(e => e.target === node.id) ? graphPreview(projectModel, node.id) : null}
                    onChange={animation => update({ animation })} onSelection={selectAnimationObject} />
                )}
                {node.data.operation === "pose" && (
                  <Suspense fallback={<p>Loading Pose...</p>}>
                    <PoseInspector key={node.id} value={node.data.pose} graph={graphPreview(projectModel,node.id)} dependencies={dependencies}
                      currentFrame={viewportFrame} editing={poseEditing?.nodeId===node.id?poseEditing:null}
                      rigState={poseRigState} onChangeRigState={updatePoseRigState}
                      onEdit={edit=>{setPoseEditing(edit?{...edit,nodeId:node.id}:null);if(edit)pin(node.id);}}
                      onStatus={reportStatus} onChange={(pose,nextDeps) => applyProject({...projectModel, dependencies:nextDeps || dependencies,
                        nodes:projectModel.nodes.map(n => n.id===node.id?{...n,data:{...n.data,pose}}:n)}, "Update Pose",document.activeElement?.tagName==="INPUT"?`pose-field:${node.id}`:null)} />
                  </Suspense>
                )}
                {node.data.operation === "character" && (
                  <Suspense fallback={<p className="hint">Loading character inspector...</p>}>
                    <CharacterInspector
                      key={node.id}
                      value={node.data.character}
                      inputLabels={new Map(projectModel.nodes.map(input => [input.id, input.data.label]))}
                      currentFrame={viewportFrame}
                      graph={edges.some((e) => e.target === node.id) ? graphPreview(projectModel, node.id) : null}
                      dependencies={dependencies}
                      onChange={(character, nextDeps) => {
                        if (nextDeps) {
                          applyProject(
                            {
                              ...projectModel,
                              dependencies: nextDeps,
                              nodes: projectModel.nodes.map((n) =>
                                n.id !== node.id ? n : { ...n, data: { ...n.data, character } },
                              ),
                            },
                            "Update Character",
                          );
                        } else {
                          update({ character });
                        }
                      }}
                      onStatus={reportStatus}
                      activeJointGizmoId={
                        activeJointGizmo?.nodeId === node.id ? activeJointGizmo.ruleId : null
                      }
                      explodedViewActive={explodedCharacterNodeId === node.id}
                      onToggleJointGizmo={(ruleId) => {
                        setActiveJointGizmo((cur) => {
                          const turningOn = !(cur?.nodeId === node.id && cur.ruleId === ruleId);
                          if (turningOn) {
                            setSceneMode(true);
                          }
                          return turningOn ? { nodeId: node.id, ruleId } : null;
                        });
                      }}
                      onSnapJointPivotToOrbit={(ruleId) => {
                        const liveAnchor = (renderCameraRef.current as { cameraAnchor?: unknown } | null)?.cameraAnchor;
                        if (!applyJointPivotSnapToOrbit(node.id, ruleId, liveAnchor)) {
                          setActiveJointGizmo({ nodeId: node.id, ruleId });
                          setSceneMode(true);
                          pendingJointPivotSnapRef.current = { nodeId: node.id, ruleId };
                        }
                      }}
                    />
                  </Suspense>
                )}

                {node.data.operation === "globalskin" && (
                  <Suspense fallback={<p className="hint">Loading GlobalSkin inspector...</p>}>
                    <GlobalSkinInspector
                      key={node.id}
                      project={projectModel}
                      nodeId={node.id}
                      frame={viewportFrame}
                      value={node.data.globalSkin}
                      onChange={update}
                      onStatus={reportStatus}
                    />
                  </Suspense>
                )}
                {node.data.operation === "metahuman" && (
                  <Suspense fallback={<p>Loading MetaHuman inspector...</p>}>
                    <MetahumanInspector
                      key={node.id}
                      path={node.data.path}
                      bodyPath={node.data.metahumanBodyPath || ""}
                      headBasecolorPath={node.data.metahumanHeadBasecolorPath || ""}
                      warpPortraitPath={node.data.metahumanWarpPortraitPath || ""}
                      warpSettings={node.data.metahumanWarp}
                      warpMatcherOpen={warpMatcherOpen}
                      onWarpMatcherOpenChange={setWarpMatcherOpen}
                      lod={node.data.metahumanLod ?? 0}
                      materials={node.data.metahumanMaterials !== false}
                      eyelashes={node.data.metahumanEyelashes !== false}
                      onChange={update}
                      onStatus={reportStatus}
                    />
                  </Suspense>
                )}
                {node.data.operation === "blender" && (
                  <Suspense fallback={<p className="hint">Loading Blender inspector...</p>}>
                    <BlenderInspector
                      project={projectModel}
                      nodeId={node.id}
                      onProjectChange={(p) => applyProject(p, "Update Blender node")}
                      onRequestReload={() => setViewportReloadRequest((prev) => ({ seq: prev.seq + 1, nodeId: node.id }))}
                      onStatus={reportStatus}
                    />
                  </Suspense>
                )}
                <button
                  className="danger"
                  onClick={() => {
                    const current=projectRef.current;
                    applyProject({...current,nodes:current.nodes.filter(n=>n.id!==selected),edges:current.edges.filter(e=>e.source!==selected && e.target!==selected)},"Delete node");
                    setInspection(null);
                  }}
                >
                  Delete node
                </button>
              </>
            ) : (
              <p className="hint">Select or add a node to begin.</p>
            )}
          </aside>
          </PrimBrowserGraphContext.Provider>
          </CanvasReferenceContext.Provider>
        </section>
      <footer className="status">
        <span>{status}</span>
        <span>{runtime}</span>
      </footer>
    </main>
  );
}

import { TutorialPointer } from "./components/TutorialPointer";
export default function App(){return <ApplicationCatalogProvider><Workspace/><TutorialPointer/></ApplicationCatalogProvider>;}
