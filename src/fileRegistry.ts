import type {PolicySnapshot} from "./applicationProfiles";
import type { Node, Edge } from "@xyflow/react";
export type DependencyKind = "usd" | "nativeProject" | "asset" | "executable";
export type UsdReference = { sourceDependencyId: string; path: string };
export type Dependency = {
  id: string;
  kind: DependencyKind;
  path: string;
  usdReferences?: UsdReference[];
};
export type Transform = {
  translation: [number, number, number];
  rotation: [number, number, number];
  scale: [number, number, number];
  pivot?: [number, number, number];
};
export const identityTransform: Transform = {
  translation: [0, 0, 0],
  rotation: [0, 0, 0],
  scale: [1, 1, 1],
};
export type AssetOverride = { originalPath: string; replacementDependencyId: string };
export type CoordinateDraft = {version: number; app: string; upAxis: string; metersPerUnit: number; scale: number; factor: number; forward: number[][]; inverse: number[][]; inputRevision: string; graphRevision: string; usdVersion: string;};
export type HandoffResult = {fileSizeBytes?:number;selection?:string[]|null;selectionRules?:string[];inputEdges?:Record<string,string>;policy:PolicySnapshot;path:string; layerPaths:string[]; draft:CoordinateDraft};
export type Handoff = {selection?:string[]|null;selectionRules?:string[];inputEdges?:Record<string,string>;policy:PolicySnapshot;dependencyId:string; layerDependencyIds:string[]; conversion:CoordinateDraft};
export type NativeCreationResult = {baselinePath?:string|null;policy:PolicySnapshot;path:string;handoffDependencyId:string;conversion:CoordinateDraft;report:Record<string,unknown>};
export type ManualBaselineResult = {baselinePath:string;nativeDependencyId:string|null;handoffDependencyId:string;policy:PolicySnapshot;conversion:CoordinateDraft;report:Record<string,unknown>};
export type NativeImport = {baselineDependencyId:string;policy:PolicySnapshot;nativeDependencyId:string|null;handoffDependencyId:string;conversion:CoordinateDraft;report:Record<string,unknown>};
export type Correspondence={baselinePath:string;inputPath:string;editedPath:string;pointTransform?:number[][]};
export type Reconciliation={inputDependencyId:string;layerDependencyIds:string[];graphRevision:string};
export type LiveAdjustmentResult={correspondence?:Correspondence[];revision:string;layer:string;guards:Record<string,unknown>;fileRevisions:Record<string,unknown>[];report:Record<string,unknown>;policy:PolicySnapshot;conversion?:CoordinateDraft|null;baselineDependencyId:string;handoffDependencyId:string};
export type LiveAdjustment=LiveAdjustmentResult&{editedDependencyId:string};
export type PublicationResult={publicationRevision?:string;replacesPublicationDependencyId?:string;reconciliation?:{inputPath:string;layerPaths:string[];graphRevision:string};baselineDependencyId:string;handoffDependencyId:string;policy:PolicySnapshot;conversion?:CoordinateDraft|null;path:string;editLayerPath:string;report:Record<string,unknown>;sourceRevisions:Record<string,unknown>[];correspondence:Correspondence[]};
export type Publication={revision?:string;reconciliation?:Reconciliation;dependencyId:string;editLayerDependencyId:string;editedDependencyId:string;baselineDependencyId:string;handoffDependencyId:string;policy:PolicySnapshot;conversion?:CoordinateDraft|null;report:Record<string,unknown>;sourceRevisions:Record<string,unknown>[];correspondence:Correspondence[]};
export type ProceduralNodeKind =
  | "uv"
  | "place2d"
  | "position"
  | "place3d"
  | "triplanar"
  | "image2d"
  | "noise2d"
  | "noise3d"
  | "fractal3d"
  | "worley2d"
  | "worley3d"
  | "cell2d"
  | "cell3d"
  | "unified2d"
  | "unified3d"
  | "checkerboard"
  | "grid"
  | "tiledcircles"
  | "tiledhexagons"
  | "ramplr"
  | "ramptb"
  | "mix"
  | "multiply"
  | "add"
  | "combine3"
  | "split3"
  | "remap"
  | "clamp"
  | "contrast"
  | "saturate"
  | "hsvadjust"
  | "bump"
  | "colorramp"
  | "constant"
  | "global_input"
  | "frame_input"
  | "parameter_output"
  | "output";

export type ProjectVariable = { id: string; name: string; value: number };
export type SourceVariables = Record<string, ProjectVariable[]>;

export function isProjectSource(path: string) {
  return /\.(sublayer|orchflow)$/i.test(path);
}

export type ProceduralMappingType = "replace" | "multiply" | "add" | "mix" | "bump_normal";

export type ProceduralGraphNodeData = {
  kind: ProceduralNodeKind;
  label?: string;
  params?: Record<string, unknown>;
  // Output node fields
  targetNodeId?: string;
  variableId?: string;
  materialXNodeId?: string;
  ruleId?: string;
  parameter?: string;
  mappingType?: ProceduralMappingType;
  strength?: number;
  enabled?: boolean;
};

export type ProceduralGraphNode = {
  id: string;
  type: string;
  position: { x: number; y: number };
  data: ProceduralGraphNodeData;
};

export type ProceduralGraphEdge = {
  id: string;
  source: string;
  sourceHandle?: string | null;
  target: string;
  targetHandle?: string | null;
};

export const proceduralParameters: Partial<Record<string, { value: string; label: string }[]>> = {
  transform: [
    ...["translation", "rotation", "scale"].flatMap((field) =>
      ["X", "Y", "Z"].map((axis, index) => ({
        value: `${field}.${index}`,
        label: `${field[0].toUpperCase()}${field.slice(1)} ${axis}`,
      })),
    ),
  ],
  light: [{ value: "lightIntensityScale", label: "Intensity Scale" }],
  scatter: [
    { value: "count", label: "Count" },
    { value: "seed", label: "Seed" },
  ],
};

export type ProceduralGraph = {
  nodes: ProceduralGraphNode[];
  edges: ProceduralGraphEdge[];
};

export function proceduralTextures(graph?: { nodes: Pick<ProceduralGraphNode, "data">[] } | null) {
  return (graph?.nodes ?? []).flatMap(({ data }) => data.kind === "image2d" &&
    typeof data.params?.textureDependencyId === "string" ? [data.params.textureDependencyId] : []);
}

export type ProceduralConfig = {
  type: "none" | "noise2d" | "noise3d" | "fractal3d" | "worley2d" | "ramp";
  space: "uv" | "object";
  scale: [number, number];
  amplitude: number;
  octaves?: number;
  color1?: [number, number, number];
  color2?: [number, number, number];
};
export type MaterialXSettings = {
  name: string;
  baseColor: [number, number, number];
  metalness: number;
  roughness: number;
  specular: number;
  opacity: number;
  baseWeight?: number;
  specularColor?: [number, number, number];
  specularIor?: number;
  transmission?: number;
  transmissionColor?: [number, number, number];
  emission?: number;
  emissionColor?: [number, number, number];
  coat?: number;
  coatRoughness?: number;
  coatColor?: [number, number, number];
  sheen?: number;
  sheenRoughness?: number;
  sheenColor?: [number, number, number];
  subsurface?: number;
  subsurfaceColor?: [number, number, number];
  subsurfaceScale?: number;
  subsurfaceRadius?: [number, number, number];
  subsurfaceAnisotropy?: number;
  bindingTargets: string[];
  baseColorTextureDependencyId: string | null;
  roughnessTextureDependencyId: string | null;
  metallicTextureDependencyId?: string | null;
  emissionTextureDependencyId?: string | null;
  normalTextureDependencyId?: string | null;
  opacityTextureDependencyId?: string | null;
  transmissionTextureDependencyId?: string | null;
  proceduralBaseColor?: ProceduralConfig | null;
  proceduralRoughness?: ProceduralConfig | null;
  uvMode?: "auto" | "root" | "strand" | null;
};
export type MaterialBindingRule = {
  id: string;
  enabled: boolean;
  targetQuery: string;
  materialPath: string;
  strength: "strongerThanDescendants" | "weakerThanDescendants";
  shaderInputs?: Record<string, number | boolean>;
};

export type TransformTargetRule = {
  id: string;
  enabled: boolean;
  pattern: string;
  independent?: boolean;
  paths?: string[];
  transform?: Transform;
};

export type CameraWorldTransform = {
  translate: [number, number, number];
  rotate: [number, number, number];
};

export type LightOverride = {
  id: string;
  lightPath: string;
  lightType?: string;
  mode?: "override" | "create";
  enabled: boolean;
  intensity?: number | null;
  exposure?: number | null;
  color?: [number, number, number] | null;
  enableColorTemperature?: boolean | null;
  colorTemperature?: number | null;
  translate?: [number, number, number] | null;
  rotate?: [number, number, number] | null;
  scale?: [number, number, number] | null;
  width?: number | null;
  height?: number | null;
  radius?: number | null;
  angle?: number | null;
};

export type MaterialXRule={id:string;enabled:boolean;mode?:"replace"|"override";overrideParams?:string[];baseColorCorrection?:{tint:[number,number,number];exposure:number};searchType:"simple"|"regex";query:string;material:MaterialXSettings};
export function materialTextures(m?: MaterialXSettings | null): string[] {
  if (!m) return [];
  return [
    m.baseColorTextureDependencyId,
    m.roughnessTextureDependencyId,
    m.metallicTextureDependencyId,
    m.emissionTextureDependencyId,
    m.normalTextureDependencyId,
    m.opacityTextureDependencyId,
    m.transmissionTextureDependencyId,
  ].filter((v): v is string => Boolean(v));
}
export function relinkMaterialTextures(m?: MaterialXSettings | null, id?: string, target?: string): MaterialXSettings | undefined {
  if (!m) return undefined;
  const relink = (v?: string | null) => (v === id ? (target || null) : v);
  return {
    ...m,
    baseColorTextureDependencyId: relink(m.baseColorTextureDependencyId) ?? null,
    roughnessTextureDependencyId: relink(m.roughnessTextureDependencyId) ?? null,
    metallicTextureDependencyId: relink(m.metallicTextureDependencyId),
    emissionTextureDependencyId: relink(m.emissionTextureDependencyId),
    normalTextureDependencyId: relink(m.normalTextureDependencyId),
    opacityTextureDependencyId: relink(m.opacityTextureDependencyId),
    transmissionTextureDependencyId: relink(m.transmissionTextureDependencyId),
  };
}

export const defaultMaterialX: MaterialXSettings = {
  name: "OrchFlowMaterial",
  baseColor: [0.7, 0.35, 0.15],
  metalness: 0,
  roughness: 0.4,
  specular: 0.5,
  opacity: 1,
  baseWeight: 1,
  specularColor: [1, 1, 1],
  specularIor: 1.5,
  transmission: 0,
  transmissionColor: [1, 1, 1],
  emission: 0,
  emissionColor: [1, 1, 1],
  coat: 0,
  coatRoughness: 0.1,
  coatColor: [1, 1, 1],
  sheen: 0,
  sheenRoughness: 0.3,
  sheenColor: [1, 1, 1],
  subsurface: 0,
  subsurfaceColor: [1, 1, 1],
  subsurfaceScale: 1,
  subsurfaceRadius: [1, 1, 1],
  subsurfaceAnisotropy: 0,
  bindingTargets: ["*"],
  baseColorTextureDependencyId: null,
  roughnessTextureDependencyId: null,
  metallicTextureDependencyId: null,
  emissionTextureDependencyId: null,
  normalTextureDependencyId: null,
  opacityTextureDependencyId: null,
  transmissionTextureDependencyId: null,
  proceduralBaseColor: null,
  proceduralRoughness: null,
  uvMode: null,
};
export type BlenderGeometryNodeInput = {
  identifier: string;
  name: string;
  socketType: string;
  subtype?: string;
  value?: unknown;
  defaultValue?: unknown;
  min?: number;
  max?: number;
  description?: string;
};

export type BlenderGeometryNodeModifier = {
  name: string;
  nodeGroup: string;
  hasGeometryInput?: boolean;
  inputs?: BlenderGeometryNodeInput[];
};

export type BlenderObjectInfo = {
  name: string;
  type?: string;
  vertices?: number;
  polygons?: number;
  collections?: string[];
  scene?: string;
  sceneVisible?: boolean;
  activeScene?: boolean;
  geometryNodes?: BlenderGeometryNodeModifier[];
};

export type HdriDomeItem = {
  id: string;
  primPath: string;
  mode: "override" | "create";
  enabled: boolean;
  textureDependencyId?: string | null;
  intensity?: number;
  exposure?: number;
  rotation?: number;
  blur?: number;
  color?: [number, number, number];
  textureFormat?: "latlong" | "automatic" | "angular" | "mirroredBall";
};

export type HdriSettings = {
  enabled?: boolean;
  textureDependencyId?: string | null;
  intensity: number;
  exposure: number;
  rotation: number;
  blur?: number;
  color: [number, number, number];
  textureFormat: "latlong" | "automatic" | "angular" | "mirroredBall";
  domes?: HdriDomeItem[];
};

export type GarmentSolidifySettings = {
  thicknessMm: number;
  offset: number;
  edgeMode: "closed" | "open" | "rimOnly";
  rimSegments: number;
};

export type HairGroomDelta = {
  pointCount: number;
  curveCount: number;
  deltasZB64: string;
  pointIndicesZB64?: string;
  countsZB64?: string;
  pointsZB64?: string;
  widthsZB64?: string;
};

export type HairSurfaceBinding = {
  id: string;
  groomQuery: string;
  targetMeshPath: string;
};

export type HairPostEffect = {
  preset: "dreads" | "waves" | "curls" | "fill";
  strandsPerGuide: number;
  guideStep: number;
  radius: number;
  width: number;
  turns: number;
  seed: number;
};

export const strandPresets: Record<HairPostEffect["preset"], HairPostEffect> = {
  dreads: { preset: "dreads", strandsPerGuide: 16, guideStep: 1, radius: .004, width: .0015, turns: 3, seed: 0 },
  curls: { preset: "curls", strandsPerGuide: 6, guideStep: 1, radius: .003, width: .00025, turns: 5, seed: 0 },
  waves: { preset: "waves", strandsPerGuide: 6, guideStep: 1, radius: .002, width: .00025, turns: 2, seed: 0 },
  fill: { preset: "fill", strandsPerGuide: 8, guideStep: 1, radius: .001, width: .00015, turns: 0, seed: 0 },
};

export type HairSettings = {
  targetQuery: string;
  widthMode: "multiply" | "set";
  width: number;
  taper: number;
  rootScale: number;
  simEnabled: boolean;
  simMode: "static" | "animated" | "groom_only";
  settleSteps: number;
  colliderQuery: string;
  startFrame: number;
  endFrame: number;
  substeps: number;
  iterations: number;
  stiffness: number;
  bendStiffness: number;
  damping: number;
  gravity: number;
  wind: [number, number, number];
  collisionMargin: number;
  friction: number;
  simScale?: number;
  surfaceMeshPath?: string;
  surfaceBindings?: HairSurfaceBinding[];
  groomDeltas?: Record<string, HairGroomDelta>;
  postEffect?: HairPostEffect;
  eyebrow?: EyebrowSettings;
  eyelash?: EyelashSettings;
  hairLocks?: HairLockEntry[];
};

export const defaultHairSettings: HairSettings = {
  targetQuery: "",
  widthMode: "multiply",
  width: 1.0,
  taper: 0.0,
  rootScale: 1.0,
  simEnabled: false,
  simMode: "static",
  settleSteps: 24,
  colliderQuery: "__none__",
  startFrame: 1,
  endFrame: 48,
  substeps: 4,
  iterations: 8,
  stiffness: 0.95,
  bendStiffness: 0.4,
  damping: 0.04,
  gravity: 9.81,
  wind: [0, 0, 0],
  collisionMargin: 0.005,
  friction: 0.25,
  simScale: 1.0,
  surfaceMeshPath: "",
};

export type FurParameterName = "density" | "length" | "width" | "clump" | "frizz" | "bend";
export type FurMaskChannel = "luma" | "r" | "g" | "b" | "a";

export type FurGroomEntry = {
  id: string;
  name: string;
  enabled: boolean;
  mode: "generate" | "existing";
  groomQuery: string;
  surfaceMeshPath: string;
  outputPrimPath: string;
  density: number;
  length: number;
  lengthJitter: number;
  segments: number;
  width: number;
  taper: number;
  rootScale: number;
  clumpStrength: number;
  clumpCount: number;
  frizz: number;
  frizzFreq: number;
  bend: number;
  seed: number;
  guideQuery?: string;
  hideGuides?: boolean;
};

export type FurTextureAssignment = {
  id: string;
  enabled: boolean;
  groomId: string;
  parameter: FurParameterName;
  textureDependencyId: string;
  channel: FurMaskChannel;
  invert: boolean;
  strength: number;
  resolution: number;
  inlineMaskPng?: string;
};

export type FurSettings = {
  grooms: FurGroomEntry[];
  textureAssignments: FurTextureAssignment[];
  hideFurWhilePainting: boolean;
};

export function createDefaultFurGroomEntry(index = 1): FurGroomEntry {
  return {
    id: crypto.randomUUID(),
    name: `Fur ${index}`,
    enabled: true,
    mode: "generate",
    groomQuery: "",
    surfaceMeshPath: "",
    outputPrimPath: `/Scene/Fur_${index}`,
    density: 2000,
    length: 0.03,
    lengthJitter: 0.2,
    segments: 6,
    width: 0.0008,
    taper: 0.75,
    rootScale: 1.0,
    clumpStrength: 0.35,
    clumpCount: 64,
    frizz: 0.1,
    frizzFreq: 2.5,
    bend: 0.25,
    seed: index,
    guideQuery: "",
    hideGuides: false,
  };
}

export function createDefaultFurTextureAssignment(parameter: FurParameterName = "density"): FurTextureAssignment {
  return {
    id: crypto.randomUUID(),
    enabled: true,
    groomId: "",
    parameter,
    textureDependencyId: "",
    channel: "luma",
    invert: false,
    strength: 1.0,
    resolution: 1024,
  };
}

export const defaultFurSettings: FurSettings = {
  grooms: [],
  textureAssignments: [],
  hideFurWhilePainting: false,
};

export type EyebrowSplinePoint = {
  worldPos: [number, number, number];
  triIndex?: number | null;
  barycentric?: [number, number] | null;
  widthScale: number;
};

export type EyebrowPresetId = "natural" | "bushy" | "sculpted" | "sparse" | "custom";

export type EyebrowSettings = {
  targetPrim: string;
  points: EyebrowSplinePoint[];
  preset: EyebrowPresetId;
  mirrorEnabled: boolean;
  mirrorAxis: "x" | "y" | "z";
  mirrorBeforeRandom: boolean;
  width: number;
  headWidth: number;
  archWidth: number;
  tailWidth: number;
  archPosition: number;
  edgeFeather: number;
  profileHeight: number;
  hairFocus: number;
  headUpAngle: number;
  layFlat: number;
  curvature: number;
  density: number;
  length: number;
  lengthRandom: number;
  rootRadius: number;
  tipRadius: number;
  widthScale: number;
  clump: number;
  curlAmplitude: number;
  curlFrequency: number;
  seed: number;
  strayEnabled: boolean;
  strayRatio: number;
  straySpread: number;
  strayClump: number;
  strayLengthScale: number;
  collisionPushOut: boolean;
  collisionOffset: number;
  colorRoot: [number, number, number];
  colorTip: [number, number, number];
  colorVariation: number;
  roughness: number;
};

export const defaultEyebrowSettings: EyebrowSettings = {
  targetPrim: "",
  points: [],
  preset: "natural",
  mirrorEnabled: true,
  mirrorAxis: "x",
  mirrorBeforeRandom: true,
  width: 0.006,
  headWidth: 1.0,
  archWidth: 0.9,
  tailWidth: 0.22,
  archPosition: 0.65,
  edgeFeather: 0.35,
  profileHeight: 0.72,
  hairFocus: 0.88,
  headUpAngle: 0.78,
  layFlat: 0.82,
  curvature: 0.45,
  density: 550,
  length: 0.009,
  lengthRandom: 0.22,
  rootRadius: 0.00018,
  tipRadius: 0.00005,
  widthScale: 1.0,
  clump: 0.45,
  curlAmplitude: 0.00035,
  curlFrequency: 1.8,
  seed: 1,
  strayEnabled: true,
  strayRatio: 0.16,
  straySpread: 1.45,
  strayClump: 0.15,
  strayLengthScale: 0.72,
  collisionPushOut: true,
  collisionOffset: 0.00015,
  colorRoot: [0.08, 0.055, 0.04],
  colorTip: [0.14, 0.1, 0.075],
  colorVariation: 0.15,
  roughness: 0.38,
};

export const EYEBROW_PRESETS: Record<Exclude<EyebrowPresetId, "custom">, Partial<EyebrowSettings>> = {
  natural: {
    preset: "natural",
    width: 0.006,
    headWidth: 1.0,
    archWidth: 0.9,
    tailWidth: 0.22,
    archPosition: 0.65,
    edgeFeather: 0.35,
    profileHeight: 0.72,
    hairFocus: 0.88,
    headUpAngle: 0.78,
    layFlat: 0.82,
    curvature: 0.45,
    density: 550,
    length: 0.009,
    lengthRandom: 0.22,
    rootRadius: 0.00018,
    tipRadius: 0.00005,
    clump: 0.45,
    curlAmplitude: 0.00035,
    strayEnabled: true,
    strayRatio: 0.16,
    straySpread: 1.45,
    strayClump: 0.15,
    strayLengthScale: 0.72,
  },
  bushy: {
    preset: "bushy",
    width: 0.011,
    headWidth: 1.25,
    archWidth: 1.15,
    tailWidth: 0.45,
    archPosition: 0.6,
    edgeFeather: 0.45,
    profileHeight: 0.62,
    hairFocus: 0.65,
    headUpAngle: 0.9,
    layFlat: 0.68,
    curvature: 0.65,
    density: 1100,
    length: 0.014,
    lengthRandom: 0.32,
    rootRadius: 0.00028,
    tipRadius: 0.00008,
    clump: 0.3,
    curlAmplitude: 0.00055,
    strayEnabled: true,
    strayRatio: 0.3,
    straySpread: 1.8,
    strayClump: 0.1,
    strayLengthScale: 0.85,
  },
  sculpted: {
    preset: "sculpted",
    width: 0.004,
    headWidth: 0.9,
    archWidth: 0.78,
    tailWidth: 0.12,
    archPosition: 0.7,
    edgeFeather: 0.15,
    profileHeight: 0.82,
    hairFocus: 0.98,
    headUpAngle: 0.55,
    layFlat: 0.92,
    curvature: 0.3,
    density: 750,
    length: 0.0075,
    lengthRandom: 0.1,
    rootRadius: 0.0002,
    tipRadius: 0.00004,
    clump: 0.68,
    curlAmplitude: 0.00015,
    strayEnabled: false,
    strayRatio: 0.0,
    straySpread: 1.1,
    strayClump: 0.3,
    strayLengthScale: 0.6,
  },
  sparse: {
    preset: "sparse",
    width: 0.0045,
    headWidth: 0.85,
    archWidth: 0.8,
    tailWidth: 0.15,
    archPosition: 0.64,
    edgeFeather: 0.55,
    profileHeight: 0.7,
    hairFocus: 0.78,
    headUpAngle: 0.75,
    layFlat: 0.85,
    curvature: 0.38,
    density: 220,
    length: 0.007,
    lengthRandom: 0.28,
    rootRadius: 0.00013,
    tipRadius: 0.000035,
    clump: 0.2,
    curlAmplitude: 0.0003,
    strayEnabled: true,
    strayRatio: 0.2,
    straySpread: 1.4,
    strayClump: 0.1,
    strayLengthScale: 0.68,
  },
};

export type EyelashSettings = {
  targetPrim: string;
  upperPoints: EyebrowSplinePoint[];
  lowerPoints: EyebrowSplinePoint[];
  upperEnabled: boolean;
  lowerEnabled: boolean;
  mirrorEnabled: boolean;
  mirrorAxis: "x" | "y" | "z";
  mirrorBeforeRandom: boolean;
  upperCount: number;
  lowerCount: number;
  upperLength: number;
  lowerLength: number;
  upperCurl: number;
  lowerCurl: number;
  flare?: number;
  tiltNoise: number;
  lengthPeak: number;
  lengthVariation: number;
  clumpCount: number;
  childrenCount: number;
  clump: number;
  rootRadius: number;
  tipRadius: number;
  widthScale: number;
  seed: number;
  color: [number, number, number];
  roughness: number;
};

export const defaultEyelashSettings: EyelashSettings = {
  targetPrim: "",
  upperPoints: [],
  lowerPoints: [],
  upperEnabled: true,
  lowerEnabled: true,
  mirrorEnabled: true,
  mirrorAxis: "x",
  mirrorBeforeRandom: true,
  upperCount: 120,
  lowerCount: 75,
  upperLength: 0.0085,
  lowerLength: 0.0045,
  upperCurl: 0.65,
  lowerCurl: 0.4,
  flare: 1.0,
  tiltNoise: 0.22,
  lengthPeak: 0.66,
  lengthVariation: 0.55,
  clumpCount: 14,
  childrenCount: 2,
  clump: 0.55,
  rootRadius: 0.0001,
  tipRadius: 0.000016,
  widthScale: 1.0,
  seed: 1,
  color: [0.03, 0.025, 0.02],
  roughness: 0.3,
};

export type HairLockEntry = {
  id: string;
  targetPrim?: string;
  name: string;
  enabled: boolean;
  points: EyebrowSplinePoint[];
  mirrorEnabled: boolean;
  mirrorAxis: "x" | "y" | "z";
  strandCount: number;
  lockRadius: number;
  tipTaper: number;
  clump: number;
  curlAmplitude: number;
  curlFrequency: number;
  rootJitter: number;
  braidEnabled: boolean;
  braidTwists: number;
  rootRadius: number;
  tipRadius: number;
  widthScale: number;
  seed: number;
  colorRoot: [number, number, number];
  colorTip: [number, number, number];
  roughness: number;
};

export function createHairLockEntry(index: number): HairLockEntry {
  return {
    id: `lock_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name: `Lock ${index}`,
    enabled: true,
    points: [],
    mirrorEnabled: false,
    mirrorAxis: "x",
    strandCount: 80,
    lockRadius: 0.012,
    tipTaper: 0.25,
    clump: 0.55,
    curlAmplitude: 0.0025,
    curlFrequency: 2.0,
    rootJitter: 0.35,
    braidEnabled: false,
    braidTwists: 6.0,
    rootRadius: 0.00022,
    tipRadius: 0.00006,
    widthScale: 1.0,
    seed: index,
    colorRoot: [0.08, 0.055, 0.04],
    colorTip: [0.14, 0.1, 0.075],
    roughness: 0.38,
  };
}

export type CacheEditDelta = {
  count: number;
  indicesZB64?: string;
  deltasZB64: string;
};

export type CacheEditMask = {
  count: number;
  weightsZB64: string;
};

export type CacheEditLayerMode = "allFrames" | "frameRange" | "singleFrame";
export type CacheEditFalloff = "smoothstep" | "gaussian" | "linear" | "constant";

export type CacheEditLayer = {
  id: string;
  name: string;
  enabled: boolean;
  weight: number;
  mode: CacheEditLayerMode;
  centerFrame: number;
  fadeIn: number;
  fadeOut: number;
  falloff: CacheEditFalloff;
  bakeSkinning?: boolean;
  deltas?: Record<string, CacheEditDelta>;
};

export type CacheEditSimMode = "animated" | "static";
export type CacheEditFabricPreset = "custom" | "silk" | "cotton" | "denim" | "wool" | "leather";
export type CacheEditClothSolver = "style3d" | "newton" | "xpbd";
export type CacheEditClothProxyTarget = 4000 | 8000 | 16000;

export type AnatomyFitRecord = { version: number; fingerprint: string; payload: string };

export type CacheEditSettings = {
  targetQuery: string;
  colliderQuery: string;
  activeLayerId: string;
  temporalSmoothFrames: number;
  temporalSmoothStrength: number;
  clothSubsteps: number;
  clothIterations: number;
  clothStretchStiffness: number;
  clothBendStiffness: number;
  clothDamping: number;
  clothGravity: number;
  clothCollisionMargin: number;
  clothFriction: number;
  clothDragPinFalloff: number;
  anatomyGravity?: number;
  anatomyIntensity?: number;
  anatomyColliderQuery?: string;
  ecorchePath?: string;
  ecorcheOffset?: [number, number, number];
  ecorcheScale?: [number, number, number];
  anatomyFits?: Record<string, AnatomyFitRecord>;
  clothSimScale?: number;
  clothSolver?: CacheEditClothSolver;
  clothProxyTarget?: CacheEditClothProxyTarget;
  simEnabled?: boolean;
  simMode?: CacheEditSimMode;
  simStartFrame?: number;
  simEndFrame?: number;
  simFps?: number;
  simSettleSteps?: number;
  simFabricPreset?: CacheEditFabricPreset;
  simAirDrag?: number;
  simWind?: [number, number, number];
  simSelfCollision?: boolean;
  simSelfThickness?: number;
  simPinToCollider?: boolean;
  simCacheVersion?: number;
  drapeTransitionFrames?: number;
  maskWeights?: Record<string, CacheEditMask>;
  layers: CacheEditLayer[];
};

export function createCacheEditLayer(index: number, centerFrame = 0): CacheEditLayer {
  return {
    id: `layer-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    name: `Sculpt Layer ${index}`,
    enabled: true,
    weight: 1.0,
    mode: "frameRange",
    centerFrame,
    fadeIn: 8,
    fadeOut: 8,
    falloff: "smoothstep",
  };
}

export const defaultCacheEditSettings: CacheEditSettings = {
  targetQuery: "",
  colliderQuery: "__none__",
  activeLayerId: "layer-1",
  temporalSmoothFrames: 0,
  temporalSmoothStrength: 0.0,
  clothSubsteps: 4,
  clothIterations: 8,
  clothStretchStiffness: 0.95,
  clothBendStiffness: 0.35,
  clothDamping: 0.08,
  clothGravity: 9.81,
  clothCollisionMargin: 0.004,
  clothFriction: 0.35,
  clothDragPinFalloff: 1.4,
  anatomyGravity: 0.65,
  anatomyIntensity: 1.0,
  anatomyColliderQuery: "__auto__",
  clothSimScale: 1.0,
  clothSolver: "style3d",
  clothProxyTarget: 4000,
  simEnabled: true,
  simMode: "animated",
  simStartFrame: 0,
  simEndFrame: 48,
  simFps: 24,
  simSettleSteps: 12,
  simFabricPreset: "custom",
  simAirDrag: 0.05,
  simWind: [0, 0, 0],
  simSelfCollision: true,
  simSelfThickness: 0.004,
  simPinToCollider: true,
  simCacheVersion: 0,
  drapeTransitionFrames: 30,
  layers: [
    {
      id: "layer-1",
      name: "Sculpt Layer 1",
      enabled: true,
      weight: 1.0,
      mode: "frameRange",
      centerFrame: 0,
      fadeIn: 8,
      fadeOut: 8,
      falloff: "smoothstep",
    },
  ],
};

export type AttachmentAxis = "X" | "-X" | "Y" | "-Y" | "Z" | "-Z";

export type CharacterJointAttachment = {
  id: string;
  enabled: boolean;
  targetQuery: string;
  skeletonPath: string;
  jointName: string;
  mirror?: boolean;
  forwardAxis?: AttachmentAxis;
  upAxis?: AttachmentAxis;
  offsetTranslation: [number, number, number];
  offsetRotation: [number, number, number];
  offsetScale: [number, number, number];
  offsetPivot?: [number, number, number];
  centerOrigin?: boolean;
};

/** Move an attachment's origin to its current gizmo pivot in joint space. */
export function moveAttachmentPrimToGizmo(
  rule: Pick<CharacterJointAttachment, "offsetTranslation" | "offsetPivot">,
): Pick<CharacterJointAttachment, "offsetTranslation" | "offsetPivot" | "centerOrigin"> {
  const [tx, ty, tz] = rule.offsetTranslation;
  const [px, py, pz] = rule.offsetPivot ?? [0, 0, 0];
  const hasPivot = Math.abs(px) > 1e-6 || Math.abs(py) > 1e-6 || Math.abs(pz) > 1e-6;
  return hasPivot
    ? { offsetTranslation: [tx + px, ty + py, tz + pz], offsetPivot: undefined, centerOrigin: true }
    : { offsetTranslation: [0, 0, 0], offsetPivot: undefined, centerOrigin: true };
}

export type CharacterSkeletonMerge = {
  id: string;
  enabled: boolean;
  baseSkeletonPath: string;
  attachedSkeletonPath: string;
  alignToAnchor: boolean;
};

export type CharacterSkeletonBinding = {
  id: string;
  enabled: boolean;
  targetQuery: string;
  skeletonPath: string;
  deactivateSourceSkeletons: boolean;
};

export type CharacterAnimationOverride = {
  id: string;
  enabled: boolean;
  skeletonPath: string;
  animationPath: string;
  mode: "pose" | "clip";
  poseTime: number;
};

export type CharacterClothCache = {
  id: string;
  enabled: boolean;
  dependencyId: string | null;
  attachToRoot: boolean;
  axis: string;
  frontAxis: string;
  scale: number;
  timeOffset: number;
};

export type CharacterHeadGroom = {
  id: string;
  enabled: boolean;
  sourceMode: "file" | "upstream";
  dependencyId: string | null;
  targetQuery: string;
  attachMode: "joint" | "surface";
  skeletonPath: string;
  headJointName: string;
  headMeshPath: string;
  // Legacy placement data is retained in project saves.
  preserveRestPosition?: boolean;
  axis?: string;
  frontAxis?: string;
  scale?: number;
  offsetTranslation?: [number, number, number];
  offsetRotation?: [number, number, number];
  offsetScale?: [number, number, number];
};

export type GlobalSkinSettings = {
  pluginFolder: string;
  slot: "auto" | "head" | "body";
  targetQuery: string;
  headTargetQuery: string;
  bodyTargetQuery: string;
  useUpstreamBaseColor: boolean;
  skinTone: number;
  skinTint: [number, number, number];
  aoStrength: number;
  porePreset: number;
  poreStrength: number;
  microPoreStrength: number;
  microPoreScale: number;
  frecklesStrength: number;
  acneStrength: number;
  blemishStrength: number;
  veinsStrength: number;
  vitiligoStrength: number;
  makeupStrength: number;
  makeupColor: [number, number, number];
  lipStrength: number;
  lipColor: [number, number, number];
  eyelinerStyle: number;
  eyelinerStrength: number;
  roughness: number;
  specular: number;
  specularIor: number;
  coat: number;
  coatRoughness: number;
  subsurface: number;
  subsurfaceScale: number;
  subsurfaceRadius: [number, number, number];
};

export const defaultGlobalSkinSettings: GlobalSkinSettings = {
  pluginFolder: "",
  slot: "auto",
  targetQuery: "",
  headTargetQuery: "",
  bodyTargetQuery: "",
  useUpstreamBaseColor: false,
  skinTone: 1,
  skinTint: [1.0, 1.0, 1.0],
  aoStrength: 0.35,
  porePreset: 1,
  poreStrength: 0.65,
  microPoreStrength: 0.25,
  microPoreScale: 12.0,
  frecklesStrength: 0.0,
  acneStrength: 0.0,
  blemishStrength: 0.0,
  veinsStrength: 0.0,
  vitiligoStrength: 0.0,
  makeupStrength: 0.0,
  makeupColor: [0.55, 0.22, 0.28],
  lipStrength: 0.0,
  lipColor: [0.52, 0.16, 0.18],
  eyelinerStyle: 0,
  eyelinerStrength: 0.85,
  roughness: 0.45,
  specular: 0.55,
  specularIor: 1.44,
  coat: 0.15,
  coatRoughness: 0.22,
  subsurface: 0.45,
  subsurfaceScale: 0.01,
  subsurfaceRadius: [1.0, 0.25, 0.2],
};

export type PoseJoint = { name:string; translation:[number,number,number]; rotation:[number,number,number,number]; scale:[number,number,number]; rotationOffset:[number,number,number]; translationOffset:[number,number,number] };
export type BvhAxis = "X" | "-X" | "Y" | "-Y" | "Z" | "-Z";
export type BvhSource = { metersPerUnit: number; upAxis: BvhAxis; forwardAxis: BvhAxis; referenceFrame: number | null };
export type PoseRetargetJoint = { role: string; source: string; target: string };
export type PoseRetarget = {
  joints: PoseRetargetJoint[];
  rootMotion: "inPlace" | "preserveDistance" | "scaleToCharacter";
  horizontalScale: number;
  verticalScale: number;
};
export type PoseEntry = { id: string; name: string; dependencyId?: string | null; animationPath: string; mode: "pose" | "clip"; poseTime: number; bvh?: BvhSource; joints?: PoseJoint[]; blendShapes?:string[]; blendShapeWeights?:number[]; facialControls?: Record<string, number> };
export type PoseMapping = { id: string; enabled?: boolean; skeletonPath: string; entryId: string | null; retarget?: PoseRetarget };
export type PoseSettings = { mappings: PoseMapping[]; entries: PoseEntry[] };
export type CharacterSettings = {
  clothingBodyPath?: string;
  skinnedClothing?: { id: string; primPath: string; meshPattern?: string; transferWeights: boolean; transferFrame?: number; transferMode?: "voxelHeat" | "surface" }[];
  baseSkeletonPath: string;
  skeletonMerges?: CharacterSkeletonMerge[];
  animationOverrides: CharacterAnimationOverride[];
  jointAttachments: CharacterJointAttachment[];
  skeletonBindings: CharacterSkeletonBinding[];
  clothCaches: CharacterClothCache[];
  headGrooms: CharacterHeadGroom[];
};

export const defaultCharacterSettings: CharacterSettings = {
  clothingBodyPath: "",
  skinnedClothing: [],
  baseSkeletonPath: "",
  skeletonMerges: [],
  animationOverrides: [],
  jointAttachments: [],
  skeletonBindings: [],
  clothCaches: [],
  headGrooms: [],
};

export type ScatterPrototypeRule = {
  id: string;
  enabled: boolean;
  primPath: string;
  weight?: number;
};

export type ScatterSettings = {
  count: number;
  seed: number;
  distribution: "random" | "grid" | "circle" | "surface";
  areaSize: [number, number, number];
  areaOffset?: [number, number, number];
  gridJitter?: number;
  innerRadiusRatio?: number;
  circleAlign?: "none" | "outward" | "inward" | "tangent";
  circleEvenSpacing?: boolean;
  scaleUniform?: boolean;
  scaleMin: number;
  scaleMax: number;
  scaleMinVec?: [number, number, number];
  scaleMaxVec?: [number, number, number];
  randomYaw: boolean;
  rotationOffset?: [number, number, number];
  rotationMin?: [number, number, number] | null;
  rotationMax?: [number, number, number] | null;
  passThrough?: boolean;
  surfacePrimPath?: string;
  surfaceOffset?: number;
  alignToNormal?: boolean;
  alignStrength?: number;
  minSlopeDeg?: number;
  maxSlopeDeg?: number;
  heightMin?: number | null;
  heightMax?: number | null;
  minSpacing?: number;
  colorVariationEnabled?: boolean;
  colorVariationMode?: "hsv" | "ramp";
  colorTintBase?: [number, number, number];
  colorHueJitter?: number;
  colorSatJitter?: number;
  colorValJitter?: number;
  colorRampA?: [number, number, number];
  colorRampB?: [number, number, number];
  colorApplyToMaterials?: boolean;
  prototypes?: ScatterPrototypeRule[];
};
export const defaultScatter: ScatterSettings = {
  count: 100,
  seed: 42,
  distribution: "random",
  areaSize: [20, 0, 20],
  areaOffset: [0, 0, 0],
  gridJitter: 0,
  innerRadiusRatio: 0,
  circleAlign: "none",
  circleEvenSpacing: false,
  scaleUniform: true,
  scaleMin: 0.8,
  scaleMax: 1.2,
  scaleMinVec: [0.8, 0.8, 0.8],
  scaleMaxVec: [1.2, 1.2, 1.2],
  randomYaw: true,
  rotationOffset: [0, 0, 0],
  rotationMin: [0, 0, 0],
  rotationMax: [0, 360, 0],
  passThrough: false,
  surfacePrimPath: "",
  surfaceOffset: 0,
  alignToNormal: false,
  alignStrength: 1,
  minSlopeDeg: 0,
  maxSlopeDeg: 90,
  heightMin: null,
  heightMax: null,
  minSpacing: 0,
  colorVariationEnabled: false,
  colorVariationMode: "hsv",
  colorTintBase: [1, 1, 1],
  colorHueJitter: 15,
  colorSatJitter: 0.15,
  colorValJitter: 0.15,
  colorRampA: [0.85, 0.95, 0.75],
  colorRampB: [0.95, 0.75, 0.55],
  colorApplyToMaterials: true,
  prototypes: [],
};

export type PostFxSettings = {
  tonemapOperator: "raw" | "none" | "reinhard" | "modifiedReinhard" | "hejiHableAlu" | "hableUc2" | "acesApproximation" | "iray";
  tonemapColorMode: "sRGBLinear" | "ACEScg";
  exposureKey: number;
  whiteScale: number;
  maxWhiteLuminance: number;
  whitepoint: [number, number, number];
  dither: number;
  irayBurnHighlights: number;
  irayCrushBlacks: number;
  iraySaturation: number;

  gradeEnabled: boolean;
  gradeBlackPoint: [number, number, number];
  gradeWhitePoint: [number, number, number];
  gradeLift: [number, number, number];
  gradeGain: [number, number, number];
  gradeMultiply: [number, number, number];
  gradeOffset: [number, number, number];
  gradeGamma: [number, number, number];
  gradeContrast: [number, number, number];
  gradeSaturation: [number, number, number];

  autoExposureEnabled: boolean;
  autoExposureWhitePointScale: number;
  autoExposureAdaptationSpeed: number;
  autoExposureHistogramFilter: "median" | "average";
  autoExposureMinLuminance: number;
  autoExposureMaxLuminance: number;

  bloomEnabled: boolean;
  bloomScale: number;
  bloomCutoff: number;
  bloomCutoffFuzziness: number;
  bloomEnergyConservingBlend: boolean;
  bloomFStop: number;
  bloomFocalLength: number;
  bloomBlades: number;
  bloomApertureCircular: boolean;
  bloomApertureRotation: number;
  bloomAnisoFlareWeight: number;
  bloomHaloFlareWeight: number;
  bloomIsotropicFlareWeight: number;

  chromabEnabled: boolean;
  chromabStrengthR: number;
  chromabStrengthG: number;
  chromabStrengthB: number;
  chromabUseLanczos: boolean;

  vignetteEnabled: boolean;
  vignetteStrength: number;
  vignetteSize: number;
  filmGrainEnabled: boolean;
  filmGrainAmount: number;
  filmGrainSize: number;

  sharpness: number;
};

export const defaultPostFx: PostFxSettings = {
  tonemapOperator: "acesApproximation",
  tonemapColorMode: "sRGBLinear",
  exposureKey: 0.25,
  whiteScale: 40.2,
  maxWhiteLuminance: 10.0,
  whitepoint: [1.0, 1.0, 1.0],
  dither: 0.0,
  irayBurnHighlights: 0.7,
  irayCrushBlacks: 0.5,
  iraySaturation: 1.0,

  gradeEnabled: false,
  gradeBlackPoint: [0.0, 0.0, 0.0],
  gradeWhitePoint: [1.0, 1.0, 1.0],
  gradeLift: [0.0, 0.0, 0.0],
  gradeGain: [1.0, 1.0, 1.0],
  gradeMultiply: [1.0, 1.0, 1.0],
  gradeOffset: [0.0, 0.0, 0.0],
  gradeGamma: [1.0, 1.0, 1.0],
  gradeContrast: [1.0, 1.0, 1.0],
  gradeSaturation: [1.0, 1.0, 1.0],

  autoExposureEnabled: false,
  autoExposureWhitePointScale: 10.0,
  autoExposureAdaptationSpeed: 3.5,
  autoExposureHistogramFilter: "median",
  autoExposureMinLuminance: 50.0,
  autoExposureMaxLuminance: 100000.0,

  bloomEnabled: false,
  bloomScale: 1.0,
  bloomCutoff: 0.0,
  bloomCutoffFuzziness: 0.5,
  bloomEnergyConservingBlend: false,
  bloomFStop: 5.0,
  bloomFocalLength: 35.0,
  bloomBlades: 5,
  bloomApertureCircular: false,
  bloomApertureRotation: 5.0,
  bloomAnisoFlareWeight: 0.6,
  bloomHaloFlareWeight: 0.01,
  bloomIsotropicFlareWeight: 0.4,

  chromabEnabled: false,
  chromabStrengthR: -0.055,
  chromabStrengthG: -0.075,
  chromabStrengthB: 0.015,
  chromabUseLanczos: false,

  vignetteEnabled: false,
  vignetteStrength: 0.7,
  vignetteSize: 107.0,
  filmGrainEnabled: false,
  filmGrainAmount: 0.05,
  filmGrainSize: 1.6,

  sharpness: 0.5,
};

export type InstancerInstance = {
  id: string;
  sourcePath: string;
  visible: boolean;
  transform: Transform;
};
export type InstancerSettings = {
  movement: "ground" | "free" | "x" | "y" | "z" | "custom";
  lockedAxes: [boolean, boolean, boolean];
  instances: InstancerInstance[];
};
export const defaultInstancer: InstancerSettings = { movement: "ground", lockedAxes: [false, false, false], instances: [] };

export type FogSettings = {
  enabled: boolean; atmosphereEnabled: boolean; volumesEnabled: boolean;
  color: [number, number, number]; intensity: number; distanceDensity: number;
  startDistance: number; endDistance: number; height: number; heightDensity: number; heightFalloff: number;
  volumePaths: string[]; volumeAutoBounds: boolean; volumeCenter: [number, number, number]; volumeSize: [number, number, number]; densityScale: number; volumeColor: [number, number, number]; anisotropy: number;
  volumetricEnabled?: boolean; volumetricMode?: "uniform" | "perlin" | "worley" | "wisps" | "tendrils" | "silk"; volumetricDensity?: number;
  volumetricColor?: [number, number, number]; volumetricAnisotropy?: number;
  volumetricNoiseScale?: number; volumetricNoiseOctaves?: number; volumetricNoiseContrast?: number;
  volumetricNoisePhase?: number; volumetricBillowing?: boolean;
  smokeTendrilCount?: number; smokeFilaments?: number; smokeResolution?: number; smokeSeed?: number; smokeSwirl?: number; smokeThickness?: number; smokeTurbulence?: number;
  silkRibbonWidth?: number; silkTwist?: number; silkFeather?: number; silkSecondaryColor?: [number, number, number]; silkSecondaryDensity?: number;
  volumetricAutoBounds?: boolean; volumetricCenter?: [number, number, number]; volumetricSize?: [number, number, number];
};
export const defaultFog: FogSettings = {
  enabled: true, atmosphereEnabled: true, volumesEnabled: true,
  color: [0.75, 0.75, 0.75], intensity: 1, distanceDensity: 0.1,
  startDistance: 0, endDistance: 100, height: 0, heightDensity: 0.1, heightFalloff: 1,
  volumePaths: [], volumeAutoBounds: true, volumeCenter: [0, 0, 0], volumeSize: [2, 2, 2], densityScale: 1, volumeColor: [0.9, 0.9, 0.9], anisotropy: 0,
  volumetricEnabled: false, volumetricMode: "perlin", volumetricDensity: 0.25,
  volumetricColor: [0.85, 0.88, 0.92], volumetricAnisotropy: 0.5,
  volumetricNoiseScale: 4, volumetricNoiseOctaves: 3, volumetricNoiseContrast: 0.7,
  volumetricNoisePhase: 0, volumetricBillowing: false,
  smokeTendrilCount: 3, smokeFilaments: 4, smokeResolution: 256, smokeSeed: 0, smokeSwirl: 0.65, smokeThickness: 0.018, smokeTurbulence: 0.65,
  silkRibbonWidth: 0.13, silkTwist: 0.8, silkFeather: 0.28, silkSecondaryColor: [0.24, 0.78, 0.82], silkSecondaryDensity: 0.7,
  volumetricAutoBounds: true, volumetricCenter: [0, 2, 0], volumetricSize: [20, 10, 20],
};

export type AnimationValue = number | boolean | string | [number, number, number] | [number, number, number][];
export type AnimationObject = {
  id: string;
  name: string;
  algorithmId: string;
  version: string;
  parameters: Record<string, AnimationValue>;
  startFrame: number;
  endFrame: number;
  playback: "once" | "loop" | "pingpong";
  repeatUntil?: number;
  variation: "sync" | "stagger" | "vary";
  seed: number;
};
export type AnimationSettings = {
  assignments: { id: string; enabled: boolean; searchType: "simple" | "regex"; query: string; objectId: string }[];
  objects: AnimationObject[];
};

export type MagiSettings = { prompt: string; duration: number; ratio: string; generateAudio: boolean };
export type ComfyInputTarget = { nodeId: string; input: string };

export type BackgroundParallax = {
  verticalFov: number;
  cameraHeight: number;
  groundBreak: number;
  depthSpacing: number;
  enabled?: boolean;
  projectionShapes?: BackgroundProjectionItem[];
};

export type BackgroundProjectionItem = {
  id: string;
  name: string;
  enabled: boolean;
  shape?: "box" | "card";
  transform: Transform;
};

export type MetahumanWarpPair = {
  id: string;
  mhX: number;
  mhY: number;
  ptX: number;
  ptY: number;
  worldPos?: [number, number, number];
};

export type MetahumanWarpSettings = {
  pairs: MetahumanWarpPair[];
  mirrorPairs: boolean;
  flipPortrait: boolean;
  portraitCenterX: number;
  feather: number;
};

export type Data = {
  backgroundParallax?: BackgroundParallax;
  magiSettings?: MagiSettings;
  magiFirstFramePath?: string;
  magiLastFramePath?: string;
  magiVideoPath?: string;
  comfyApiUrl?: string;
  comfyWorkflowPath?: string;
  comfyFirstFramePath?: string;
  comfyLastFramePath?: string;
  comfyFirstFrameTarget?: ComfyInputTarget | null;
  comfyLastFrameTarget?: ComfyInputTarget | null;
  comfyPrompt?: string;
  comfyPromptTarget?: ComfyInputTarget | null;
  animation?: AnimationSettings;
  blenderSelections?: string[];
  blenderScene?: string | null;
  blenderObjects?: BlenderObjectInfo[];
  blenderMaterialMode?: "off" | "auto" | "octane" | "cycles";
  blenderConvertProcedurals?: boolean;
  blenderExportSkeletons?: boolean;
  blenderGeometryNodeObject?: string | null;
  blenderGeometryNodeParams?: Record<string, Record<string, unknown>>;
  materialX?:MaterialXSettings;
  materialXRules?:MaterialXRule[];
  materialBindings?: MaterialBindingRule[];
  transformTargets?: TransformTargetRule[];
  sceneTransform?: Transform;
  lightOverrides?: LightOverride[];
  lightIntensityScale?: number;
  hdri?: HdriSettings;
  postFx?: PostFxSettings;
  fog?: FogSettings;
  hair?: HairSettings;
  fur?: FurSettings;
  cacheEdit?: CacheEditSettings;
  metahumanLod?: number;
  metahumanBodyPath?: string;
  metahumanHeadBasecolorPath?: string;
  metahumanWarpPortraitPath?: string;
  metahumanWarp?: MetahumanWarpSettings;
  metahumanMaterials?: boolean;
  metahumanEyelashes?: boolean;
  globalSkin?: GlobalSkinSettings;
  megascansLod?: number;
  megascansResolution?: string;
  megascansNormalConvention?: string;
  character?: CharacterSettings | null;
  pose?: PoseSettings | null;
  camera?: ViewportCamera | null;
  cameraViews?: CameraView[];
  cameraOverrides?: Record<string, SceneCameraOverride>;
  publicationPolicy?:PolicySnapshot | null;
 publication?:Publication | null;
  applicationProfileId?:string | null;
  editScope?:string[];
  liveAdjustment?:LiveAdjustment|null;
  nativeImport?: NativeImport | null;
  manualBaseline?: NativeImport | null;
  nativePreparation?:Omit<NativeImport,"baselineDependencyId">|null;
  deletePaths?:string[];
  scatter?: ScatterSettings | null;
  instancer?: InstancerSettings | null;
  groupName?: string;
  groupMode?: "reparent" | "merge";
  restructureRules?: RestructureRule[];
  sourceReplacements?: SourceReplacementRule[];
  sourcePassThrough?: boolean;
  diskCachePath?: string;
  loadPayloads?: boolean;
  useAsPayload?: boolean;
  handoff?: Handoff | null;
  handoffSelection?:string[]|null;
  applicationMetersPerUnit?: number | null;
  coordinateDraft?: CoordinateDraft | null;
  assetOverrides?: AssetOverride[];
  label: string;
  path: string;
  operation: string;
  app: string;
  axis: string;
  frontAxis?: string;
  scale: number;
  appExecutable?: string;
  nativeProject: string;
  mdBridgePath?: string;
  mdHandoffAbcPath?: string;
  mdHandoffObjPath?: string;
  zbrushGozPath?: string;
  zbrushPrimMap?: Record<string, string>;
  zbrushImportUvs?: boolean;
  zbrushImportMask?: boolean;
  mdGarmentCachePath?: string;
  mdGarmentCache?: GarmentCacheSettings;
  mdUnifyMaterial?: boolean;
  mdSolidify?: GarmentSolidifySettings;
  publishedPath: string;
  assetDependencyIds?: string[];
  transform?: Transform;
  sourceVariableOverrides?: Record<string, number>;
  sourceProjectFollowPin?: boolean;
  sourceConversion?: { originalDependencyId: string; cacheId: string; revision: number; followPin: boolean } | null;
  instanced?: boolean;
};
export type StageNode = Node<Data, "stage">;
export type StoredData = Omit<
  Data,
  "path" | "metahumanBodyPath" | "metahumanHeadBasecolorPath" | "metahumanWarpPortraitPath" | "nativeProject" | "mdBridgePath" | "mdHandoffAbcPath" | "mdHandoffObjPath" | "zbrushGozPath" | "mdGarmentCachePath" | "publishedPath" | "appExecutable" | "comfyWorkflowPath" | "comfyFirstFramePath" | "comfyLastFramePath" | "magiFirstFramePath" | "magiLastFramePath" | "magiVideoPath"
> & {
  comfyWorkflowDependencyId?: string | null;
  comfyFirstFrameDependencyId?: string | null;
  comfyLastFrameDependencyId?: string | null;
  magiFirstFrameDependencyId?: string | null;
  magiLastFrameDependencyId?: string | null;
  magiVideoDependencyId?: string | null;
  appExecutableDependencyId?: string | null;
  inputDependencyId: string | null;
  metahumanBodyDependencyId?: string | null;
  metahumanHeadBasecolorDependencyId?: string | null;
  metahumanWarpPortraitDependencyId?: string | null;
  nativeProjectDependencyId: string | null;
  mdBridgeDependencyId?: string | null;
  mdHandoffAbcDependencyId?: string | null;
  mdHandoffObjDependencyId?: string | null;
  zbrushGozDependencyId?: string | null;
  mdGarmentCacheDependencyId?: string | null;
  publishedDependencyId: string | null;
};
export type GarmentCacheSettings = (
  | { targetMeshPath: string; targetMeshPaths?: never; materialPath?: never }
  | {
      targetMeshPaths: string[];
      targetMeshPath?: never;
      materialPath?: string;
      transferMode?: "replace" | "wrap";
      subdivide?: boolean;
      smoothNormals?: boolean;
    }
) & { startFrame: number };
export type CameraProjection = "perspective" | "orthographic";

export type ViewportCamera = {
  yaw: number;
  pitch: number;
  zoom: number;
  panX: number;
  panY: number;
  projection?: CameraProjection;
  fov?: number;
  dofEnabled?: boolean;
  focusDistance?: number;
  fStop?: number;
  anchorCenter?: [number, number, number];
  anchorRadius?: number;
};

export type SceneCameraOverride = {
  projection?: "perspective" | "orthographic";
  focalLength?: number;
  horizontalAperture?: number;
  verticalAperture?: number;
  horizontalApertureOffset?: number;
  verticalApertureOffset?: number;
  focusDistance?: number;
  fStop?: number;
  clippingRange?: [number, number];
};

export type CameraView = {
  id: string;
  name: string;
  camera: ViewportCamera;
};

export type ViewportSettings = {
  pinnedNodeId: string | null;
  renderer?: string | null;
  ovrtxMode?: "realtime" | "pathTracing" | null;
  upAxis?: "Y" | "Z" | null;
  materials?: "auto" | "scene" | "solid" | null;
  camera?: ViewportCamera | null;
  activeCameraViewId?: string | null;
  hybrid?: { settings: Record<string, unknown>; dots: unknown[] } | null;
};
export type SourceReplacementSelector = { mode: "prim" | "pattern"; value: string };
export type SourceReplacementRule = {
  id: string;
  enabled: boolean;
  source: SourceReplacementSelector;
  target: SourceReplacementSelector;
};

export type RestructureRule = {
  id: string;
  enabled: boolean;
  sourceQuery: string;
  targetParent: string;
  containerType: "Scope" | "Xform";
  newName?: string | null;
};

export type StoredProject = {
  version: 2;
  nodes: (Omit<StageNode, "data"> & { data: StoredData })[];
  edges: Edge[];
  dependencies: Dependency[];
  viewport?: ViewportSettings;
  proceduralGraph?: ProceduralGraph | null;
  globalVariables?: ProjectVariable[];
};

/** Windows paths are case-insensitive; canonical filesystem matching happens in Rust. */
export function fileLink(path:string){
 const value=path.replace(/\\/g,"/");
 return value.startsWith("//?/UNC/")?"//"+value.slice(8):value.startsWith("//?/")?value.slice(4):path;
}
export function fileKey(path: string) {
  const normalized = fileLink(path).replace(/\\/g, "/");
  const windows = /^[a-z]:\//i.test(normalized) || normalized.startsWith("//");
  const parts: string[] = [];
  for (const part of normalized.split("/")) {
    if (part === "." || part === "") continue;
    if (
      part === ".." &&
      parts.length &&
      parts[parts.length - 1] !== ".." &&
      !parts[parts.length - 1]?.endsWith(":")
    )
      parts.pop();
    else parts.push(part);
  }
  const key =
    (normalized.startsWith("//")
      ? "//"
      : normalized.startsWith("/")
        ? "/"
        : "") + parts.join("/");
  return windows ? key.toLowerCase() : key;
}
export function registerFiles(
  existing: Dependency[],
  paths: string[],
  kind: DependencyKind,
  makeId = () => crypto.randomUUID(),
): { dependencies: Dependency[]; ids: string[]; reused: string[] } {
  const dependencies = existing.map(d=>({...d,path:fileLink(d.path)}));
  const ids: string[] = [],
    reused: string[] = [];
  for (const rawPath of paths) {
    const path=fileLink(rawPath);
    if (!path.trim()) continue;
    let dependency = dependencies.find(
      (d) => fileKey(d.path) === fileKey(path),
    );
    if (dependency) reused.push(dependency.id);
    else {
      dependency = { id: makeId(), kind, path };
      dependencies.push(dependency);
    }
    ids.push(dependency.id);
  }
  return { dependencies, ids: [...new Set(ids)], reused: [...new Set(reused)] };
}
export function storeProject(
  nodes: StageNode[],
  edges: Edge[],
  existing: Dependency[],
  makeId = () => crypto.randomUUID(),
): StoredProject {
  let dependencies = [...existing];
  function register(path: string, kind: DependencyKind) {
    const result = registerFiles(dependencies, [path], kind, makeId);
    dependencies = result.dependencies;
    return result.ids[0] || null;
  }
  const stored = nodes.map((node) => {
    const { path, metahumanBodyPath, metahumanHeadBasecolorPath, metahumanWarpPortraitPath, nativeProject, mdBridgePath, mdHandoffAbcPath, mdHandoffObjPath, zbrushGozPath, mdGarmentCachePath, publishedPath, appExecutable, comfyWorkflowPath, comfyFirstFramePath, comfyLastFramePath, magiFirstFramePath, magiLastFramePath, magiVideoPath, ...data } = node.data;
    return {
      ...node,
      data: {
        ...data,
        assetDependencyIds: data.assetDependencyIds || [],
        inputDependencyId: register(path, ["metahuman", "backgroundPlane"].includes(data.operation) ? "asset" : "usd"),
        ...(data.operation === "metahuman" && metahumanBodyPath
          ? { metahumanBodyDependencyId: register(metahumanBodyPath, "asset") }
          : {}),
        ...(data.operation === "metahuman" && metahumanHeadBasecolorPath
          ? { metahumanHeadBasecolorDependencyId: register(metahumanHeadBasecolorPath, "asset") }
          : {}),
        ...(data.operation === "metahuman" && metahumanWarpPortraitPath
          ? { metahumanWarpPortraitDependencyId: register(metahumanWarpPortraitPath, "asset") }
          : {}),
        appExecutableDependencyId: register(appExecutable || "", "executable"),
        nativeProjectDependencyId: register(nativeProject, "nativeProject"),
        mdBridgeDependencyId: register(mdBridgePath || "", "asset"),
        ...(mdHandoffAbcPath ? { mdHandoffAbcDependencyId: register(mdHandoffAbcPath, "asset") } : {}),
        ...(mdHandoffObjPath ? { mdHandoffObjDependencyId: register(mdHandoffObjPath, "asset") } : {}),
        zbrushGozDependencyId: register(zbrushGozPath || "", "asset"),
        ...(mdGarmentCachePath ? { mdGarmentCacheDependencyId: register(mdGarmentCachePath, "asset") } : {}),
        publishedDependencyId: register(publishedPath, "usd"),
        ...(comfyWorkflowPath ? { comfyWorkflowDependencyId: register(comfyWorkflowPath, "asset") } : {}),
        ...(comfyFirstFramePath ? { comfyFirstFrameDependencyId: register(comfyFirstFramePath, "asset") } : {}),
        ...(comfyLastFramePath ? { comfyLastFrameDependencyId: register(comfyLastFramePath, "asset") } : {}),
        ...(magiFirstFramePath ? { magiFirstFrameDependencyId: register(magiFirstFramePath, "asset") } : {}),
        ...(magiLastFramePath ? { magiLastFrameDependencyId: register(magiLastFramePath, "asset") } : {}),
        ...(magiVideoPath ? { magiVideoDependencyId: register(magiVideoPath, "asset") } : {}),
      },
    };
  });
  return { version: 2, nodes: stored, edges, dependencies };
}
export function expandProject(project: StoredProject): {
  nodes: StageNode[];
  edges: Edge[];
} {
  const path = (id: string | null | undefined) =>
    project.dependencies.find((d) => d.id === id)?.path || "";
  return {
    nodes: project.nodes.map((node) => {
      const {
        inputDependencyId,
        metahumanBodyDependencyId,
        metahumanHeadBasecolorDependencyId,
        metahumanWarpPortraitDependencyId,
        appExecutableDependencyId,
        nativeProjectDependencyId,
        mdBridgeDependencyId,
        mdHandoffAbcDependencyId,
        mdHandoffObjDependencyId,
        zbrushGozDependencyId,
        mdGarmentCacheDependencyId,
        publishedDependencyId,
        comfyWorkflowDependencyId,
        comfyFirstFrameDependencyId,
        comfyLastFrameDependencyId,
        magiFirstFrameDependencyId,
        magiLastFrameDependencyId,
        magiVideoDependencyId,
        ...data
      } = node.data;
      return {
        ...node,
        data: {
          ...data,
          path: path(inputDependencyId),
          metahumanBodyPath: path(metahumanBodyDependencyId),
          metahumanHeadBasecolorPath: path(metahumanHeadBasecolorDependencyId),
          metahumanWarpPortraitPath: path(metahumanWarpPortraitDependencyId),
          appExecutable: path(appExecutableDependencyId),
          nativeProject: path(nativeProjectDependencyId),
          mdBridgePath: path(mdBridgeDependencyId),
          ...(mdHandoffAbcDependencyId ? { mdHandoffAbcPath: path(mdHandoffAbcDependencyId) } : {}),
          ...(mdHandoffObjDependencyId ? { mdHandoffObjPath: path(mdHandoffObjDependencyId) } : {}),
          zbrushGozPath: path(zbrushGozDependencyId),
          mdGarmentCachePath: path(mdGarmentCacheDependencyId),
          publishedPath: path(publishedDependencyId),
          ...(comfyWorkflowDependencyId ? { comfyWorkflowPath: path(comfyWorkflowDependencyId) } : {}),
          ...(comfyFirstFrameDependencyId ? { comfyFirstFramePath: path(comfyFirstFrameDependencyId) } : {}),
          ...(comfyLastFrameDependencyId ? { comfyLastFramePath: path(comfyLastFrameDependencyId) } : {}),
          ...(magiFirstFrameDependencyId ? { magiFirstFramePath: path(magiFirstFrameDependencyId) } : {}),
          ...(magiLastFrameDependencyId ? { magiLastFramePath: path(magiLastFrameDependencyId) } : {}),
          ...(magiVideoDependencyId ? { magiVideoPath: path(magiVideoDependencyId) } : {}),
        },
      };
    }),
    edges: project.edges,
  };
}
export function referencedBy(project: StoredProject, dependencyId: string) {
  const dependency = project.dependencies.find((d) => d.id === dependencyId);
  const origins = new Set([
    dependencyId,
    ...(dependency?.usdReferences || []).map((ref) => ref.sourceDependencyId),
  ]);
  const referenced = new Set(
    project.nodes
      .filter((n) =>
        [
          ...(n.data.pose?.entries || []).map(e => e.dependencyId),
          ...(n.data.character?.clothCaches || []).map(c => c.dependencyId),
          ...(n.data.character?.headGrooms || []).filter(g => g.sourceMode === "file").map(g => g.dependencyId),
          ...materialTextures(n.data.materialX),
          ...(n.data.materialXRules || []).flatMap(r => materialTextures(r.material)),
              n.data.inputDependencyId,
              n.data.sourceConversion?.originalDependencyId,
              n.data.metahumanBodyDependencyId,
              n.data.metahumanHeadBasecolorDependencyId,
              n.data.metahumanWarpPortraitDependencyId,
          n.data.mdBridgeDependencyId,
          n.data.mdHandoffAbcDependencyId,
          n.data.mdHandoffObjDependencyId,
          n.data.zbrushGozDependencyId,
          n.data.mdGarmentCacheDependencyId,
          n.data.nativeProjectDependencyId,
          n.data.appExecutableDependencyId,
          n.data.publishedDependencyId,
          n.data.comfyWorkflowDependencyId,
          n.data.comfyFirstFrameDependencyId,
          n.data.comfyLastFrameDependencyId,
          n.data.magiFirstFrameDependencyId,
          n.data.magiLastFrameDependencyId,
          n.data.magiVideoDependencyId,
          ...(n.data.assetDependencyIds || []),
          ...(n.data.assetOverrides || []).map(o => o.replacementDependencyId),
          n.data.handoff?.dependencyId, ...(n.data.handoff?.layerDependencyIds || []),
          n.data.liveAdjustment?.editedDependencyId,n.data.liveAdjustment?.baselineDependencyId,n.data.liveAdjustment?.handoffDependencyId,
          n.data.nativePreparation?.nativeDependencyId,n.data.nativePreparation?.handoffDependencyId,
          n.data.manualBaseline?.baselineDependencyId,n.data.manualBaseline?.handoffDependencyId,n.data.manualBaseline?.nativeDependencyId,
          n.data.nativeImport?.baselineDependencyId,n.data.nativeImport?.handoffDependencyId,n.data.nativeImport?.nativeDependencyId,
          n.data.publication?.dependencyId,n.data.publication?.editLayerDependencyId,n.data.publication?.editedDependencyId,n.data.publication?.baselineDependencyId,n.data.publication?.handoffDependencyId,n.data.publication?.reconciliation?.inputDependencyId,...(n.data.publication?.reconciliation?.layerDependencyIds || []),
        ].some((id) => id != null && origins.has(id)),
      )
      .map((n) => n.id),
  );
  for (const node of project.nodes) {
    if (node.data.operation === "materialx" && proceduralTextures(proceduralPreview(project, new Set([node.id])))
      .some((id) => origins.has(id))) referenced.add(node.id);
  }
  const outgoing = new Map<string, string[]>();
  for (const edge of project.edges)
    outgoing.set(edge.source, [
      ...(outgoing.get(edge.source) || []),
      edge.target,
    ]);
  const queue = [...referenced];
  while (queue.length) {
    const id = queue.pop()!;
    for (const target of outgoing.get(id) || [])
      if (!referenced.has(target)) {
        referenced.add(target);
        queue.push(target);
      }
  }
  return project.nodes.filter((n) => referenced.has(n.id));
}
export function relinkDependency(
  project: StoredProject,
  id: string,
  replacement: string,
): StoredProject {
  const dependency = project.dependencies.find((d) => d.id === id);
  if (!dependency) throw new Error("Dependency no longer exists");
  const existing = project.dependencies.find(
    (d) => d.id !== id && fileKey(d.path) === fileKey(replacement),
  );
  const target = existing?.id || id;
  return {
    ...project,
    proceduralGraph: target !== id && project.proceduralGraph ? {
      ...project.proceduralGraph,
      nodes: project.proceduralGraph.nodes.map((node) => node.data.kind === "image2d" &&
        node.data.params?.textureDependencyId === id ? {
          ...node, data: { ...node.data, params: { ...node.data.params, textureDependencyId: target } },
        } : node),
    } : project.proceduralGraph,
    dependencies: (existing
      ? project.dependencies
          .filter((d) => d.id !== id)
          .map((d) =>
            d.id === existing.id
              ? {
                  ...d,
                  usdReferences: uniqueReferences([
                    ...(d.usdReferences || []),
                    ...(dependency.usdReferences || []),
                  ]),
                }
              : d,
          )
      : project.dependencies.map((d) =>
          d.id === id ? { ...d, path: replacement } : d,
        )
    ).map((d) => ({
      ...d,
      usdReferences: uniqueReferences(
        (d.usdReferences || []).map((ref) =>
          ref.sourceDependencyId === id
            ? { ...ref, sourceDependencyId: target }
            : ref,
        ),
      ),
    })),
    nodes: project.nodes.map((n) => ({
      ...n,
      data: {
        ...n.data,
        pose: n.data.pose ? {...n.data.pose, entries:n.data.pose.entries.map(e => ({...e,dependencyId:e.dependencyId===id?target:e.dependencyId}))} : n.data.pose,
        materialXRules: n.data.materialXRules?.map((r) => ({
          ...r,
          material: relinkMaterialTextures(r.material, id, target)!,
        })),
        manualBaseline: n.data.manualBaseline
          ? {
              ...n.data.manualBaseline,
              baselineDependencyId:
                n.data.manualBaseline.baselineDependencyId === id
                  ? target
                  : n.data.manualBaseline.baselineDependencyId,
              nativeDependencyId:
                n.data.manualBaseline.nativeDependencyId === id
                  ? target
                  : n.data.manualBaseline.nativeDependencyId,
              handoffDependencyId:
                n.data.manualBaseline.handoffDependencyId === id
                  ? target
                  : n.data.manualBaseline.handoffDependencyId,
            }
          : n.data.manualBaseline,
        ...(n.data.character
          ? {
              character: {
                ...n.data.character,
                clothCaches: (n.data.character.clothCaches || []).map((cc) =>
                  cc.dependencyId === id ? { ...cc, dependencyId: target } : cc,
                ),
                headGrooms: (n.data.character.headGrooms || []).map((hg) =>
                  hg.dependencyId === id ? { ...hg, dependencyId: target } : hg,
                ),
              },
            }
          : {}),
        materialX: relinkMaterialTextures(n.data.materialX, id, target),
        inputDependencyId:
          n.data.inputDependencyId === id ? target : n.data.inputDependencyId,
        ...(n.data.sourceConversion?.originalDependencyId === id ? { sourceConversion: { ...n.data.sourceConversion, originalDependencyId: target } } : {}),
        ...(n.data.comfyWorkflowDependencyId === id ? {
          comfyWorkflowDependencyId: target,
          ...(fileKey(dependency.path) !== fileKey(replacement)
            ? { comfyFirstFrameTarget: null, comfyLastFrameTarget: null, comfyPromptTarget: null }
            : {}),
        } : {}),
        ...(n.data.comfyFirstFrameDependencyId === id ? { comfyFirstFrameDependencyId: target } : {}),
        ...(n.data.comfyLastFrameDependencyId === id ? { comfyLastFrameDependencyId: target } : {}),
        ...(n.data.magiFirstFrameDependencyId === id ? { magiFirstFrameDependencyId: target } : {}),
        ...(n.data.magiLastFrameDependencyId === id ? { magiLastFrameDependencyId: target } : {}),
        ...(n.data.magiVideoDependencyId === id ? { magiVideoDependencyId: target } : {}),
        ...(n.data.mdBridgeDependencyId === id ? { mdBridgeDependencyId: target } : {}),
        ...(n.data.mdHandoffAbcDependencyId === id ? { mdHandoffAbcDependencyId: target } : {}),
        ...(n.data.mdHandoffObjDependencyId === id ? { mdHandoffObjDependencyId: target } : {}),
        ...(n.data.zbrushGozDependencyId === id ? { zbrushGozDependencyId: target } : {}),
        ...(n.data.mdGarmentCacheDependencyId === id ? { mdGarmentCacheDependencyId: target } : {}),
        ...(n.data.metahumanBodyDependencyId !== undefined
          ? {
              metahumanBodyDependencyId:
                n.data.metahumanBodyDependencyId === id
                  ? target
                  : n.data.metahumanBodyDependencyId,
            }
          : {}),
        ...(n.data.metahumanHeadBasecolorDependencyId !== undefined
          ? {
              metahumanHeadBasecolorDependencyId:
                n.data.metahumanHeadBasecolorDependencyId === id
                  ? target
                  : n.data.metahumanHeadBasecolorDependencyId,
            }
          : {}),
        ...(n.data.metahumanWarpPortraitDependencyId !== undefined
          ? {
              metahumanWarpPortraitDependencyId:
                n.data.metahumanWarpPortraitDependencyId === id
                  ? target
                  : n.data.metahumanWarpPortraitDependencyId,
            }
          : {}),
        appExecutableDependencyId: n.data.appExecutableDependencyId === id ? target : n.data.appExecutableDependencyId,
        nativeProjectDependencyId:
          n.data.nativeProjectDependencyId === id
            ? target
            : n.data.nativeProjectDependencyId,
        publishedDependencyId:
          n.data.publishedDependencyId === id
            ? target
            : n.data.publishedDependencyId,
        assetDependencyIds: [
          ...new Set(
            (n.data.assetDependencyIds || []).map((asset) =>
              asset === id ? target : asset,
            ),
          ),
        ],
      },
    })),
  };
}

function uniqueReferences(references: UsdReference[]) {
  return [
    ...new Map(
      references.map((ref) => [
        `${ref.sourceDependencyId}\0${fileKey(ref.path)}`,
        ref,
      ]),
    ).values(),
  ];
}
export function mergeUsdDiscovery(
  project: StoredProject,
  sourceId: string,
  files: { path: string; kind: DependencyKind }[],
  makeId = () => crypto.randomUUID(),
): StoredProject {
  if (!project.dependencies.some((d) => d.id === sourceId)) return project;
  const dependencies = project.dependencies.map((d) => ({
    ...d,
    usdReferences: [...(d.usdReferences || [])],
  }));
  const previous = dependencies.map((d) => ({
    ...d,
    usdReferences: [...d.usdReferences],
  }));
  for (const dependency of dependencies)
    dependency.usdReferences = dependency.usdReferences.filter(
      (ref) => ref.sourceDependencyId !== sourceId,
    );
  for (const file of files) {
    if (!file.path.trim()) continue;
    const key = fileKey(file.path);
    // Provenance wins over the old authored path, preserving explicit Relink.
    const old = previous.find((d) =>
      d.usdReferences.some(
        (ref) =>
          ref.sourceDependencyId === sourceId && fileKey(ref.path) === key,
      ),
    );
    let dependency =
      dependencies.find((d) => d.id === old?.id) ||
      dependencies.find((d) => fileKey(d.path) === key);
    if (!dependency) {
      dependency = {
        id: makeId(),
        kind: file.kind,
        path: file.path,
        usdReferences: [],
      };
      dependencies.push(dependency);
    }
    if (dependency.id !== sourceId)
      dependency.usdReferences = uniqueReferences([
        ...dependency.usdReferences,
        { sourceDependencyId: sourceId, path: file.path },
      ]);
  }
  return { ...project, dependencies };
}

/** Inspector edits bind this node; global Relink is the explicit shared edit. */
export function editNodeData(
  project: StoredProject,
  nodeId: string,
  patch: Partial<Data>,
): StoredProject {
  let next = project;
  for (const [view, field, kind] of [
    ["path", "inputDependencyId", ["metahuman", "backgroundPlane"].includes(patch.operation ?? project.nodes.find(n => n.id === nodeId)?.data.operation ?? "") ? "asset" : "usd"],
    ["metahumanBodyPath", "metahumanBodyDependencyId", "asset"],
    ["metahumanHeadBasecolorPath", "metahumanHeadBasecolorDependencyId", "asset"],
    ["metahumanWarpPortraitPath", "metahumanWarpPortraitDependencyId", "asset"],
    ["appExecutable", "appExecutableDependencyId", "executable"],
    ["nativeProject", "nativeProjectDependencyId", "nativeProject"],
    ["mdBridgePath", "mdBridgeDependencyId", "asset"],
    ["mdHandoffAbcPath", "mdHandoffAbcDependencyId", "asset"],
    ["mdHandoffObjPath", "mdHandoffObjDependencyId", "asset"],
    ["zbrushGozPath", "zbrushGozDependencyId", "asset"],
    ["mdGarmentCachePath", "mdGarmentCacheDependencyId", "asset"],
    ["publishedPath", "publishedDependencyId", "usd"],
    ["comfyWorkflowPath", "comfyWorkflowDependencyId", "asset"],
    ["comfyFirstFramePath", "comfyFirstFrameDependencyId", "asset"],
    ["comfyLastFramePath", "comfyLastFrameDependencyId", "asset"],
    ["magiFirstFramePath", "magiFirstFrameDependencyId", "asset"],
    ["magiLastFramePath", "magiLastFrameDependencyId", "asset"],
    ["magiVideoPath", "magiVideoDependencyId", "asset"],
  ] as const) {
    if (!(view in patch)) continue;
    const path = patch[view] || "";
    const node = next.nodes.find((n) => n.id === nodeId);
    if (!node) continue;
    const oldId = node.data[field];
    const oldPath = next.dependencies.find(d => d.id === oldId)?.path ?? "";
    let id: string | null = null;
    if (path.trim()) {
      const match = next.dependencies.find(
        (d) => fileKey(d.path) === fileKey(path),
      );
      if (match) id = match.id;
      else {
        const references = next.nodes.reduce(
          (count, n) =>
            count +
            [
              ...(n.data.pose?.entries || []).map(e => e.dependencyId),
          ...materialTextures(n.data.materialX),
          ...(n.data.materialXRules || []).flatMap(r => materialTextures(r.material)),
              n.data.inputDependencyId,
              n.data.sourceConversion?.originalDependencyId,
              n.data.metahumanBodyDependencyId,
              n.data.metahumanHeadBasecolorDependencyId,
              n.data.metahumanWarpPortraitDependencyId,
              n.data.nativeProjectDependencyId,
              n.data.mdBridgeDependencyId,
              n.data.mdHandoffAbcDependencyId,
              n.data.mdHandoffObjDependencyId,
          n.data.zbrushGozDependencyId,
              n.data.mdGarmentCacheDependencyId,
          n.data.appExecutableDependencyId,
              n.data.publishedDependencyId,
              n.data.comfyWorkflowDependencyId,
              n.data.comfyFirstFrameDependencyId,
              n.data.comfyLastFrameDependencyId,
              n.data.magiFirstFrameDependencyId,
              n.data.magiLastFrameDependencyId,
              n.data.magiVideoDependencyId,
              ...(n.data.assetDependencyIds || []),
              n.data.handoff?.dependencyId, ...(n.data.handoff?.layerDependencyIds || []),
          n.data.liveAdjustment?.editedDependencyId,n.data.liveAdjustment?.baselineDependencyId,n.data.liveAdjustment?.handoffDependencyId,
          n.data.nativePreparation?.nativeDependencyId,n.data.nativePreparation?.handoffDependencyId,
          n.data.manualBaseline?.baselineDependencyId,n.data.manualBaseline?.handoffDependencyId,n.data.manualBaseline?.nativeDependencyId,
          n.data.nativeImport?.baselineDependencyId,n.data.nativeImport?.handoffDependencyId,n.data.nativeImport?.nativeDependencyId,
          n.data.publication?.dependencyId,n.data.publication?.editLayerDependencyId,n.data.publication?.editedDependencyId,n.data.publication?.baselineDependencyId,n.data.publication?.handoffDependencyId,n.data.publication?.reconciliation?.inputDependencyId,...(n.data.publication?.reconciliation?.layerDependencyIds || []),
            ].filter((ref) => ref === oldId && ref !== null).length,
          0,
        );
        if (oldId && references === 1) {
          id = oldId;
          next = {
            ...next,
            dependencies: next.dependencies.map((d) =>
              d.id === oldId ? { ...d, path, kind } : d,
            ),
          };
        } else {
          const added = registerFiles(next.dependencies, [path], kind);
          id = added.ids[0];
          next = { ...next, dependencies: added.dependencies };
        }
      }
    }
    next = {
      ...next,
      nodes: next.nodes.map((n) =>
        n.id === nodeId ? { ...n, data: {
          ...n.data, [field]: id,
          ...(view === "path" && fileKey(oldPath) !== fileKey(path) ? { sourceProjectFollowPin: undefined, sourceConversion: undefined } : {}),
        } } : n,
      ),
    };
  }
  const {
    appExecutable: _executable,
    path: _path,
    metahumanBodyPath: _bodyPath,
    metahumanHeadBasecolorPath: _headBasecolorPath,
    metahumanWarpPortraitPath: _warpPortraitPath,
    nativeProject: _native,
    mdBridgePath: _mdBridge,
    mdHandoffAbcPath: _mdHandoffAbc,
    mdHandoffObjPath: _mdHandoffObj,
    zbrushGozPath: _zbrushGoz,
    mdGarmentCachePath: _mdGarmentCache,
    publishedPath: _published,
    comfyWorkflowPath: _comfyWorkflow,
    comfyFirstFramePath: _comfyFirstFrame,
    comfyLastFramePath: _comfyLastFrame,
    magiFirstFramePath: _magiFirstFrame,
    magiLastFramePath: _magiLastFrame,
    magiVideoPath: _magiVideo,
    ...settings
  } = patch;
  return {
    ...next,
    nodes: next.nodes.map((n) =>
      n.id === nodeId ? { ...n, data: { ...n.data, ...settings } } : n,
    ),
  };
}

export function usedProceduralNodes(
  graph: { nodes: Pick<ProceduralGraphNode, "id" | "data">[]; edges: ProceduralGraphEdge[] },
  isOutput: (data: ProceduralGraphNodeData) => boolean,
) {
  const incoming = new Map<string, string[]>();
  for (const edge of graph.edges) {
    const sources = incoming.get(edge.target) ?? [];
    sources.push(edge.source);
    incoming.set(edge.target, sources);
  }
  const pending = graph.nodes.filter(({ id, data }) =>
    data.enabled !== false && incoming.has(id) && isOutput(data)).map(({ id }) => id);
  const used = new Set<string>();
  while (pending.length) {
    const id = pending.pop()!;
    if (used.has(id)) continue;
    used.add(id);
    pending.push(...(incoming.get(id) ?? []));
  }
  return used;
}

function proceduralPreview(project: StoredProject, needed: Set<string>) {
  const graph = project.proceduralGraph;
  if (!graph) return undefined;
  const used = usedProceduralNodes(graph, (data) => {
    if (data.kind === "parameter_output") {
      return !!data.targetNodeId && !!data.parameter && needed.has(data.targetNodeId);
    }
    if (data.kind !== "output" || !data.materialXNodeId || !needed.has(data.materialXNodeId)) return false;
    const node = project.nodes.find((item) => item.id === data.materialXNodeId);
    if (node?.data.operation !== "materialx") return false;
    const rules = node.data.materialXRules;
    return !rules || rules.some((rule) =>
      rule.enabled !== false && rule.mode !== "override" &&
      (!data.ruleId || data.ruleId === "*" || data.ruleId === rule.id));
  });
  if (!used.size) return undefined;
  return {
    nodes: graph.nodes.filter(({ id }) => used.has(id)).map(({ id, data }) => {
      const { label: _label, ...settings } = data;
      return { id, data: settings };
    }),
    edges: graph.edges.filter((edge) => used.has(edge.source) && used.has(edge.target)),
  };
}

/** Preview specification excludes canvas/UI state so dragging a node does not
 * reconstruct the USD scene. Original paths are references, never output files.
 */
export function graphPreview(
  project: StoredProject,
  targetNodeId: string,
  applicationInput = false,
  projectDir?: string | null,
): string {
  const needed = new Set<string>();
  const queue = [targetNodeId];
  const incoming = new Map<string, string[]>();
  for (const edge of project.edges)
    incoming.set(edge.target, [
      ...(incoming.get(edge.target) || []),
      edge.source,
    ]);
  while (queue.length) {
    const id = queue.pop()!;
    if (needed.has(id)) continue;
    needed.add(id);
    const node = project.nodes.find(n => n.id === id);
    if (!["application", "substance_painter", "marvelous_designer"].includes(node?.data.operation ?? "") || node?.data.liveAdjustment || node?.data.mdBridgeDependencyId || node?.data.mdGarmentCacheDependencyId || (id === targetNodeId && applicationInput))
      queue.push(...(incoming.get(id) || []));
  }
  const nodes = project.nodes
    .filter((n) => needed.has(n.id))
    .map((n) => ({
      id: n.id,
      operation: applicationInput && n.id === targetNodeId ? (n.data.inputDependencyId ? "source" : "output") : n.data.operation,
      inputDependencyId: n.data.inputDependencyId,
      ...(n.data.operation === "source" && n.data.sourceConversion ? { sourceConversionRevision: n.data.sourceConversion.revision, sourceConversionPreserveRoot: n.data.sourceConversion.followPin } : {}),
      ...(n.data.backgroundParallax ? { backgroundParallax: n.data.backgroundParallax } : {}),
      ...(n.data.operation === "source" && Object.keys(n.data.sourceVariableOverrides ?? {}).length
        ? { sourceVariableOverrides: n.data.sourceVariableOverrides } : {}),
      ...(n.data.operation === "source" && n.data.sourceProjectFollowPin
        ? { sourceProjectFollowPin: n.data.sourceProjectFollowPin } : {}),
      ...(n.data.operation === "source"
        ? {
            ...(typeof n.data.megascansLod === "number" ? { megascansLod: n.data.megascansLod } : {}),
            ...(n.data.megascansResolution ? { megascansResolution: n.data.megascansResolution } : {}),
            ...(n.data.megascansNormalConvention
              ? { megascansNormalConvention: n.data.megascansNormalConvention }
              : {}),
          }
        : {}),
      ...(n.data.operation === "globalskin"
        ? { globalSkin: { ...defaultGlobalSkinSettings, ...(n.data.globalSkin || {}) } }
        : {}),
      ...(n.data.operation === "metahuman"
        ? {
            metahumanLod: n.data.metahumanLod ?? 0,
            metahumanMaterials: n.data.metahumanMaterials !== false,
            metahumanEyelashes: n.data.metahumanEyelashes !== false,
            ...(n.data.metahumanBodyDependencyId
              ? { metahumanBodyDependencyId: n.data.metahumanBodyDependencyId }
              : {}),
            ...(n.data.metahumanHeadBasecolorDependencyId
              ? { metahumanHeadBasecolorDependencyId: n.data.metahumanHeadBasecolorDependencyId }
              : {}),
          }
        : {}),
      publishedDependencyId: applicationInput && n.id === targetNodeId ? null : n.data.publishedDependencyId,
      nativeProjectDependencyId: n.data.nativeProjectDependencyId,
      mdBridgeDependencyId: applicationInput && n.id === targetNodeId ? null : n.data.mdBridgeDependencyId,
      ...(n.data.operation === "zbrush" && n.data.zbrushGozDependencyId && !(applicationInput && n.id === targetNodeId)
        ? {
            zbrushGozDependencyId: n.data.zbrushGozDependencyId,
            ...(n.data.zbrushPrimMap ? { zbrushPrimMap: n.data.zbrushPrimMap } : {}),
            ...(n.data.zbrushImportUvs ? { zbrushImportUvs: true } : {}),
            ...(n.data.zbrushImportMask ? { zbrushImportMask: true } : {}),
          } : {}),
      ...(n.data.operation === "marvelous_designer" && n.data.mdGarmentCacheDependencyId && !(applicationInput && n.id === targetNodeId)
        ? { mdGarmentCacheDependencyId: n.data.mdGarmentCacheDependencyId, mdGarmentCache: n.data.mdGarmentCache } : {}),
      ...(n.data.operation === "marvelous_designer" && n.data.mdBridgeDependencyId && n.data.mdUnifyMaterial === true && !(applicationInput && n.id === targetNodeId)
        ? { mdUnifyMaterial: true } : {}),
      ...(n.data.operation === "marvelous_designer" && (n.data.mdBridgeDependencyId || n.data.mdGarmentCacheDependencyId) && n.data.mdSolidify && n.data.mdSolidify.thicknessMm > 0 && !(applicationInput && n.id === targetNodeId)
        ? { mdSolidify: n.data.mdSolidify } : {}),
      applicationMetersPerUnit: n.data.applicationMetersPerUnit,
      blenderSelections: n.data.blenderSelections,
      blenderScene: n.data.blenderScene,
      blenderMaterialMode: n.data.blenderMaterialMode,
      blenderConvertProcedurals: Boolean(n.data.blenderConvertProcedurals),
      blenderExportSkeletons: Boolean(n.data.blenderExportSkeletons),
      ...(n.data.blenderGeometryNodeObject ? { blenderGeometryNodeObject: n.data.blenderGeometryNodeObject } : {}),
      ...(n.data.blenderGeometryNodeParams && Object.keys(n.data.blenderGeometryNodeParams).length > 0
        ? { blenderGeometryNodeParams: n.data.blenderGeometryNodeParams }
        : {}),
      instanced: Boolean(n.data.instanced),
      loadPayloads: n.data.loadPayloads !== false,
      useAsPayload: Boolean(n.data.useAsPayload),
      axis: n.data.axis || "preserve",
      frontAxis: n.data.frontAxis || "preserve",
      scale: typeof n.data.scale === "number" && n.data.scale > 0 ? n.data.scale : 1,
      transform: n.data.transform || identityTransform,
      ...(n.data.operation==="transform" && n.data.transformTargets?.length ? {transformTargets: n.data.transformTargets} : {}),
      ...(n.data.operation==="transform" && n.data.sceneTransform ? {sceneTransform: n.data.sceneTransform} : {}),
      ...(n.data.operation==="delete" ? {deletePaths:n.data.deletePaths || []}:{}),
      ...(n.data.operation==="scatter" ? {scatter: n.data.scatter || defaultScatter}:{}),
      ...(n.data.operation==="instancer" ? {instancer: n.data.instancer || defaultInstancer}:{}),
      ...(n.data.operation==="group" && n.data.groupName ? {groupName: n.data.groupName}:{}),
      ...(n.data.operation==="group" && n.data.groupMode ? {groupMode: n.data.groupMode}:{}),
      ...(n.data.operation==="restructure" && n.data.restructureRules ? {restructureRules: n.data.restructureRules}:{}),
      ...(n.data.operation === "source" && n.data.sourceReplacements?.length
        ? { sourceReplacements: n.data.sourceReplacements } : {}),
      ...(n.data.operation === "source" && n.data.sourcePassThrough === false
        ? { sourcePassThrough: false } : {}),
      ...(n.data.diskCachePath ? { diskCachePath: n.data.diskCachePath } : {}),
      ...(n.data.operation==="material_bind" ? {materialBindings:n.data.materialBindings || []}:{}),
      ...(n.data.operation==="light" ? {lightOverrides:n.data.lightOverrides || [], ...(typeof n.data.lightIntensityScale === "number" && n.data.lightIntensityScale > 0 ? {lightIntensityScale: n.data.lightIntensityScale} : {})}:{}),
      ...(n.data.operation === "camera" && n.data.cameraOverrides && Object.keys(n.data.cameraOverrides).length
        ? { cameraOverrides: n.data.cameraOverrides } : {}),
      ...(n.data.operation==="hdri" && n.data.hdri ? {hdri: n.data.hdri}:{}),
      ...(n.data.operation==="fog" ? {fog: n.data.fog || defaultFog}:{}),
      ...(n.data.operation==="postfx" ? {postFx: n.data.postFx || defaultPostFx}:{}),
      ...(n.data.operation==="hair" && n.data.hair ? {hair: n.data.hair}:{}),
      ...(n.data.operation==="fur" ? {fur: n.data.fur || defaultFurSettings}:{}),
      ...(n.data.operation==="cache_edit" ? {cacheEdit: n.data.cacheEdit || defaultCacheEditSettings}:{}),
      ...(n.data.operation==="pose" ? {pose: n.data.pose || {mappings:[],entries:[]}}:{}),
      ...(n.data.operation==="animation" ? {animation: n.data.animation || {assignments:[],objects:[]}}:{}),
      ...(n.data.operation==="character" ? {character: n.data.character || defaultCharacterSettings}:{}),
      assetOverrides: n.data.assetOverrides || [],
      ...(n.data.operation === "materialx"
        ? {
            materialX: { ...defaultMaterialX, ...(n.data.materialX || {}) },
            ...(n.data.materialXRules
              ? {
                  materialXRules: n.data.materialXRules.map((r) => ({
                    ...r,
                    material: { ...defaultMaterialX, ...r.material },
                  })),
                }
              : {}),
          }
        : {}),
      ...(n.data.liveAdjustment && !(applicationInput && n.id===targetNodeId) ? {liveAdjustment:n.data.liveAdjustment,publishedDependencyId:null}:{}),
      publication:(applicationInput && n.id===targetNodeId) || n.data.liveAdjustment ? null : n.data.publication ? {sourceRevisions:n.data.publication.sourceRevisions,...(n.data.publication.revision?{revision:n.data.publication.revision}:{})}:null,
    }));
  const used = new Set(
    nodes
      .flatMap((n) => [
        n.inputDependencyId,
        n.metahumanBodyDependencyId,
        n.metahumanHeadBasecolorDependencyId,
        n.publishedDependencyId,
        n.nativeProjectDependencyId,
        n.mdBridgeDependencyId,
        n.zbrushGozDependencyId,
        n.mdGarmentCacheDependencyId,
        ...n.assetOverrides.map(o => o.replacementDependencyId),
        ...materialTextures(n.materialX),
        n.liveAdjustment?.editedDependencyId,
        n.liveAdjustment?.baselineDependencyId,
        n.liveAdjustment?.handoffDependencyId,
        n.hdri?.textureDependencyId,
        ...(n.hdri?.domes || []).map(d => d.textureDependencyId),
        ...(n.pose?.entries || []).map(e => e.dependencyId),
        ...(n.character?.clothCaches || []).map(c => c.dependencyId),
        ...(n.character?.headGrooms || []).filter(g => g.sourceMode === "file").map(g => g.dependencyId),
        ...(n.fur?.textureAssignments || []).filter(a => a.enabled).map(a => a.textureDependencyId),
        ...(n.materialXRules || []).flatMap(r => materialTextures(r.material)),
      ])
      .filter(Boolean),
  );
  const proceduralGraph = proceduralPreview(project, needed);
  for (const id of proceduralTextures(proceduralGraph)) used.add(id);
  const variableIds = new Set(proceduralGraph?.nodes
    .filter(({ data }) => data.kind === "global_input").map(({ data }) => data.variableId));
  const globalValues = Object.fromEntries((project.globalVariables ?? [])
    .filter(({ id }) => variableIds.has(id)).map(({ id, value }) => [id, value]));
  return JSON.stringify({
    namespaceVersion:2,
    targetNodeId,
    nodes,
    edges: project.edges
      .filter((e) => needed.has(e.source) && needed.has(e.target))
      .map((e) => ({
        id: project.nodes.find(n=>n.id===e.target)?.data.handoff?.inputEdges?.[e.source] || e.id,
        source: e.source,
        target: e.target,
      })),
    dependencies: project.dependencies
      .filter((d) => used.has(d.id))
      .map((d) => ({ id: d.id, path: d.path })),
    proceduralGraph,
    ...(projectDir ? { projectDir } : {}),
    ...(Object.keys(globalValues).length ? { globalValues } : {}),
  });
}

export function garmentCacheTargetGraph(project: StoredProject, nodeId: string): string {
  const node = project.nodes.find(({ id }) => id === nodeId);
  const restPath = project.dependencies.find(({ id }) => id === node?.data.mdBridgeDependencyId)?.path;
  const legacyAlembic = /\.abc$/i.test(restPath ?? "");
  const base = editNodeData(project, nodeId, {
    mdGarmentCachePath: "",
    mdGarmentCache: undefined,
    ...(legacyAlembic ? { mdBridgePath: "" } : {}),
  });
  // Before a rest garment is pulled, the cache target lives in the connected input.
  return graphPreview(base, nodeId, !node?.data.liveAdjustment && (!restPath || legacyAlembic));
}

/** A replacement belongs to one graph branch; the original registry is immutable. */
export function overrideDependency(project: StoredProject, nodeId: string, id: string, replacement: string): StoredProject {
  const original = project.dependencies.find(d => d.id === id);
  if (!original) throw new Error("Original dependency no longer exists");
  const registered = registerFiles(project.dependencies, [replacement], original.kind);
  return {...project, dependencies: registered.dependencies, nodes: project.nodes.map(n => n.id !== nodeId ? n : ({...n, data: {...n.data, assetOverrides: [
    ...(n.data.assetOverrides || []).filter(o => fileKey(o.originalPath) !== fileKey(original.path)),
    {originalPath: original.path, replacementDependencyId: registered.ids[0]}
  ]}}))};
}
export function mergeDiscoveredInputs(
  project: StoredProject,
  files: { path: string; kind: DependencyKind }[],
  makeId = () => crypto.randomUUID(),
): StoredProject {
  let dependencies = project.dependencies;
  let changed = false;
  for (const file of files) {
    if (!file.path.trim()) continue;
    if (!dependencies.some((d) => fileKey(d.path) === fileKey(file.path))) {
      dependencies = registerFiles(dependencies, [file.path], file.kind, makeId).dependencies;
      changed = true;
    }
  }
  return changed ? { ...project, dependencies } : project;
}

export function overrideInputs(project: StoredProject, nodeId: string) {
  const spec = JSON.parse(graphPreview(project, nodeId));
  const roots = new Set<string>(
    spec.nodes.flatMap((n: {
      inputDependencyId: string;
      publishedDependencyId: string;
      materialX?: MaterialXSettings;
      materialXRules?: MaterialXRule[];
      hdri?: { textureDependencyId?: string | null; domes?: { textureDependencyId?: string | null }[] };
      liveAdjustment?: { editedDependencyId?: string | null };
    }) => [
      n.inputDependencyId,
      n.publishedDependencyId,
      ...materialTextures(n.materialX),
      ...(n.materialXRules || []).flatMap(r => materialTextures(r.material)),
      n.hdri?.textureDependencyId || "",
      ...(n.hdri?.domes || []).map(d => d.textureDependencyId || ""),
      n.liveAdjustment?.editedDependencyId || "",
    ]).filter(Boolean)
  );
  for (const id of proceduralTextures(spec.proceduralGraph)) roots.add(id);
  return project.dependencies.filter(d => (d.kind==="asset" && roots.has(d.id)) || (d.usdReferences || []).some(r => roots.has(r.sourceDependencyId)));
}

export function recordHandoff(project:StoredProject,nodeId:string,result:HandoffResult):StoredProject {
  const root=registerFiles(project.dependencies,[result.path],"usd");
  const layers=registerFiles(root.dependencies,result.layerPaths,"usd");
  return {...project,dependencies:layers.dependencies.map(d=>layers.ids.includes(d.id) ? {...d,usdReferences:uniqueReferences([...(d.usdReferences || []),{sourceDependencyId:root.ids[0],path:d.path}])} : d),nodes:project.nodes.map(n=>n.id !== nodeId ? n : {...n,data:{...n.data,handoffSelection:result.selectionRules ?? result.selection ?? null,handoff:{selection:result.selection ?? null,selectionRules:result.selectionRules,inputEdges:result.inputEdges,dependencyId:root.ids[0],layerDependencyIds:layers.ids,conversion:result.draft,policy:result.policy}}})};
}

export function prepareQuickstart(project: StoredProject, nodeId: string, handoff: HandoffResult): StoredProject {
  const staged = recordHandoff(project, nodeId, handoff);
  return {
    ...staged,
    nodes: staged.nodes.map(node => node.id !== nodeId ? node : {
      ...node,
      data: {
        ...node.data,
        nativeProjectDependencyId: null,
        nativePreparation: null,
        nativeImport: null,
        manualBaseline: null,
        publicationPolicy: null,
        publication: null,
        publishedDependencyId: null,
        liveAdjustment: null,
      },
    }),
  };
}

export function recordNativeCreation(project:StoredProject,nodeId:string,result:NativeCreationResult):StoredProject {
  const node=project.nodes.find(n=>n.id===nodeId);
  if(!node)throw new Error(`Created ${result.path}, but the node was deleted. Link the file to a new Application node.`);
  if(node.data.nativeProjectDependencyId)throw new Error(`Created ${result.path}, but the node acquired a native-project link during import. The current link was preserved.`);
  const files=registerFiles(project.dependencies,[result.path],"nativeProject");
  const nativeId=files.ids[0];
  if(!result.baselinePath)return {...project,dependencies:files.dependencies,nodes:project.nodes.map(n=>n.id!==nodeId?n:{...n,data:{...n.data,nativeProjectDependencyId:nativeId,nativePreparation:{nativeDependencyId:nativeId,handoffDependencyId:result.handoffDependencyId,conversion:result.conversion,policy:result.policy,report:result.report}}})};
  const baseline=registerFiles(files.dependencies,[result.baselinePath],"usd");
  return {...project,dependencies:baseline.dependencies,nodes:project.nodes.map(n=>n.id!==nodeId?n:{...n,data:{...n.data,nativeProjectDependencyId:nativeId,nativeImport:{baselineDependencyId:baseline.ids[0],nativeDependencyId:nativeId,handoffDependencyId:result.handoffDependencyId,conversion:result.conversion,policy:result.policy,report:result.report}}})};
}

/** JSON object field order is not policy state; array order and values still matter. */
function sameJsonValue(a:unknown,b:unknown):boolean {
 if(a===b)return true;
 if(a===null||b===null||typeof a!=="object"||typeof b!=="object")return false;
 if(Array.isArray(a)||Array.isArray(b))return Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((v,i)=>sameJsonValue(v,b[i]));
 const left=a as Record<string,unknown>,right=b as Record<string,unknown>;
 const keys=Object.keys(left);
 return keys.length===Object.keys(right).length&&keys.every(key=>Object.prototype.hasOwnProperty.call(right,key)&&sameJsonValue(left[key],right[key]));
}

export function recordPublication(project:StoredProject,nodeId:string,editedPath:string,result:PublicationResult):StoredProject {
 const node=project.nodes.find(n=>n.id===nodeId),native=node?.data.manualBaseline || node?.data.nativeImport;
 if(!node || !native)throw new Error("Publication created, but its native node no longer exists");
 if(result.reconciliation && result.replacesPublicationDependencyId!==node.data.publication?.dependencyId)throw new Error(`Created ${result.path}, but the previous publication changed. Current output was preserved.`);
 const policy=result.reconciliation ? node.data.publication?.policy : (node.data.publicationPolicy || native.policy);
 if(result.baselineDependencyId!==native.baselineDependencyId || result.handoffDependencyId!==native.handoffDependencyId || !sameJsonValue(result.policy,policy))throw new Error(`Created ${result.path}, but preparation or publishing permissions changed. The files were written; the node output link was not updated.`);
 const outputLinks=registerFiles(project.dependencies,[result.path,result.editLayerPath],"usd");
 const links=registerFiles(outputLinks.dependencies,[editedPath],/\.(obj|abc)$/i.test(editedPath)?"asset":"usd");
 const [root,layer]=outputLinks.ids;
 const edited=links.ids[0];
 let dependencies=links.dependencies,reconciliation:Reconciliation|undefined;
 if(result.reconciliation){
  const input=registerFiles(dependencies,[result.reconciliation.inputPath],"usd");
  const layers=registerFiles(input.dependencies,result.reconciliation.layerPaths,"usd");
  dependencies=layers.dependencies.map(d=>layers.ids.includes(d.id)?{...d,usdReferences:uniqueReferences([...(d.usdReferences || []),{sourceDependencyId:input.ids[0],path:d.path}])}:d);
  reconciliation={inputDependencyId:input.ids[0],layerDependencyIds:layers.ids,graphRevision:result.reconciliation.graphRevision};
 }
 return {...project,dependencies,nodes:project.nodes.map(n=>n.id!==nodeId?n:{...n,data:{...n.data,publishedDependencyId:root,publication:{revision:result.publicationRevision,reconciliation,dependencyId:root,editLayerDependencyId:layer,editedDependencyId:edited,baselineDependencyId:result.baselineDependencyId,handoffDependencyId:result.handoffDependencyId,policy:result.policy,conversion:result.conversion,report:result.report,sourceRevisions:result.sourceRevisions,correspondence:result.correspondence}}})};
}

export function recordManualBaseline(project:StoredProject,nodeId:string,result:ManualBaselineResult):StoredProject {
 const node=project.nodes.find(n=>n.id===nodeId);
 if(!node || node.data.handoff?.dependencyId!==result.handoffDependencyId)throw new Error("Node preparation changed during baseline validation. Select baseline again.");
 const files=registerFiles(project.dependencies,[result.baselinePath],/\.(obj|abc)$/i.test(result.baselinePath)?"asset":"usd");
 return {...project,dependencies:files.dependencies,nodes:project.nodes.map(n=>n.id!==nodeId?n:{...n,data:{...n.data,publicationPolicy:null,manualBaseline:{baselineDependencyId:files.ids[0],nativeDependencyId:result.nativeDependencyId,handoffDependencyId:result.handoffDependencyId,policy:result.policy,conversion:result.conversion,report:result.report}}})};
}

export function recordLiveAdjustment(project:StoredProject,nodeId:string,edited:string,result:LiveAdjustmentResult):StoredProject {
 const node=project.nodes.find(n=>n.id===nodeId),baseline=node?.data.manualBaseline || node?.data.nativeImport;
 const isSpMaterialSync = typeof result.revision === "string" && result.revision.startsWith("sp-");
 if(!node || (!isSpMaterialSync && (!baseline || baseline.baselineDependencyId!==result.baselineDependencyId || baseline.handoffDependencyId!==result.handoffDependencyId || !sameJsonValue(node.data.publicationPolicy || baseline.policy,result.policy))))throw new Error("Preparation or edit permissions changed; analyze again");
 const files=registerFiles(project.dependencies,[edited],/\.(obj|abc|json)$/i.test(edited)?"asset":"usd");
 return {...project,dependencies:files.dependencies,nodes:project.nodes.map(n=>n.id!==nodeId?n:{...n,data:{...n.data,publishedDependencyId:null,publication:null,liveAdjustment:{correspondence:result.correspondence,revision:result.revision,layer:result.layer,guards:result.guards,fileRevisions:result.fileRevisions,report:result.report,policy:result.policy,conversion:result.conversion,baselineDependencyId:result.baselineDependencyId,handoffDependencyId:result.handoffDependencyId,editedDependencyId:files.ids[0]}}})};
}
