import { projectPosePoint } from "./poseProjection";
import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { PoseJoint } from "./fileRegistry";
import { detectMetaHumanRig, type LimbId } from "./poseRigMetaHuman";
import {
  clampPrimaryBoneConstraints,
  cloneJoints,
  computeDefaultPolePos,
  computeSkeletonFK,
  detectSkeletonBasis,
  enforceRigPins,
  invertAffineRowMajor,
  solveFullBodyHandleDrag,
  transformPointRowMajor,
  vAdd,
  type ControlHandleId,
  type Mat4,
  type RestJoint,
  type RigPins,
  type Vec3,
} from "./poseRigSolver";

export type PoseEditing = { nodeId: string; entryId: string; skeletonPath: string; jointIndex: number };
export type PoseRigMode = "rig" | "fk";
export type PoseRigUiState = {
  mode: PoseRigMode;
  followThrough: boolean;
  followStrength: number;
  pins: RigPins;
  showPoles: boolean;
  constraints: boolean;
};
export const defaultPoseRigUiState: PoseRigUiState = {
  mode: "rig",
  followThrough: true,
  followStrength: 0.75,
  pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false, head: false, pelvis: false },
  showPoles: true,
  constraints: true,
};
export type LivePoseJointUpdate = {
  jointIndex: number;
  baseRotation: [number, number, number, number];
  rotationOffset: [number, number, number];
  baseTranslation?: [number, number, number];
  translationOffset?: [number, number, number];
};
export type LivePoseOverride = {
  nodeId: string;
  entryId: string;
  skeletonPath: string;
  jointIndex?: number;
  baseRotation?: [number, number, number, number];
  rotationOffset?: [number, number, number];
  joints?: LivePoseJointUpdate[];
};
export type PoseViewportProps = PoseEditing & {
  joints: PoseJoint[];
  rigState: PoseRigUiState;
  onChangeRigState: (patch: Partial<PoseRigUiState>) => void;
  onSelectJoint: (index: number) => void;
  onRotateJoint: (index: number, axis: number, value: number) => void;
  onUpdateJoints: (joints: PoseJoint[], label?: string) => void;
  onCommit: () => void;
};
type Bones = {
  path: string;
  worldPoints: number[][];
  worldAxes?: number[][][];
  parents: number[];
  joints: string[];
  restJoints?: RestJoint[];
  skelToWorld?: Mat4 | null;
};
type BoneVisMode = "primary" | "chain" | "all";

const GIZMO_AXES: { idx: 0 | 1 | 2; label: "X" | "Y" | "Z"; color: string }[] = [
  { idx: 0, label: "X", color: "#ef4444" },
  { idx: 1, label: "Y", color: "#22c55e" },
  { idx: 2, label: "Z", color: "#3b82f6" },
];
const ARC_STEPS = 18;
const ARC_START = (12 * Math.PI) / 180;
const ARC_END = (78 * Math.PI) / 180;
const GUIDE_STEPS = 36;

const HELPER_JOINT_RE =
  /(?:^|\/)(?:FACIAL_|.*(?:corrective|twist|bulge|_half|_side_|_inn_|_out_|_fwd_|_bck_|_pec_|latissimus|_scap_|_dip_|_pip_|_mcp_|_palm|eyeEdge|eyeshell|cartilage|saliva))/i;

function isHelperJoint(jointPath: string): boolean {
  return HELPER_JOINT_RE.test(jointPath);
}

function jointSideColor(jointPath: string): { stroke: string; fill: string } {
  const leaf = (jointPath.split("/").pop() || jointPath).toLowerCase();
  if (leaf.endsWith("_l") || leaf.endsWith(".l") || leaf.includes("_left") || leaf.startsWith("l_")) {
    return { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.28)" };
  }
  if (leaf.endsWith("_r") || leaf.endsWith(".r") || leaf.includes("_right") || leaf.startsWith("r_")) {
    return { stroke: "#fb7185", fill: "rgba(251, 113, 133, 0.28)" };
  }
  return { stroke: "#e2e8f0", fill: "rgba(226, 232, 240, 0.25)" };
}

function kitePolygon(x0: number, y0: number, x1: number, y1: number): string | null {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 3) return null;
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;
  const w = Math.min(7.5, Math.max(2, len * 0.11));
  const bx = x0 + ux * (len * 0.2);
  const by = y0 + uy * (len * 0.2);
  return `${x0.toFixed(1)},${y0.toFixed(1)} ${(bx + px * w).toFixed(1)},${(by + py * w).toFixed(1)} ${x1.toFixed(1)},${y1.toFixed(1)} ${(bx - px * w).toFixed(1)},${(by - py * w).toFixed(1)}`;
}

function add3(a: Vec3, b: Vec3, scale = 1): Vec3 {
  return [a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function norm3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function screenDeltaToWorldPlane(
  originWorld: Vec3,
  dsx: number,
  dsy: number,
  projectFn: (p: number[]) => [number, number] | null,
): Vec3 | null {
  const p0 = projectFn(originWorld);
  if (!p0) return null;
  const h = 0.05;
  const px = projectFn([originWorld[0] + h, originWorld[1], originWorld[2]]);
  const py = projectFn([originWorld[0], originWorld[1] + h, originWorld[2]]);
  const pz = projectFn([originWorld[0], originWorld[1], originWorld[2] + h]);
  if (!px || !py || !pz) return null;
  const r0: Vec3 = [(px[0] - p0[0]) / h, (py[0] - p0[0]) / h, (pz[0] - p0[0]) / h];
  const r1: Vec3 = [(px[1] - p0[1]) / h, (py[1] - p0[1]) / h, (pz[1] - p0[1]) / h];
  const a00 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2];
  const a01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
  const a11 = r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2];
  const det = a00 * a11 - a01 * a01;
  if (Math.abs(det) < 1e-10) return null;
  const invDet = 1 / det;
  const u = (a11 * dsx - a01 * dsy) * invDet;
  const v = (-a01 * dsx + a00 * dsy) * invDet;
  return [u * r0[0] + v * r1[0], u * r0[1] + v * r1[1], u * r0[2] + v * r1[2]];
}

export function PoseViewportEditor({
  editor,
  graph,
  frame,
  matrix,
  width,
  height,
  interactive,
  onInteractingChange,
  onLiveRotateJoint,
  liveBones,
}: {
  editor: PoseViewportProps;
  graph: string;
  frame: number;
  matrix?: number[][];
  width: number;
  height: number;
  interactive: boolean;
  onInteractingChange?: (interacting: boolean) => void;
  onLiveRotateJoint?: (override: LivePoseOverride | null) => void;
  liveBones?: { worldPoints: number[][]; worldAxes: number[][][] } | null;
}) {
  const [bones, setBones] = useState<Bones | null>(null);
  const [error, setError] = useState("");
  const [visMode, setVisMode] = useState<BoneVisMode>("primary");
  const [hoverAxis, setHoverAxis] = useState<number | null>(null);
  const [activeAxis, setActiveAxis] = useState<number | null>(null);
  const [liveDeg, setLiveDeg] = useState<number | null>(null);
  const [activeRigHandle, setActiveRigHandle] = useState<ControlHandleId | null>(null);
  const [hoverRigHandle, setHoverRigHandle] = useState<ControlHandleId | null>(null);
  const [dragJointsPreview, setDragJointsPreview] = useState<PoseJoint[] | null>(null);
  const [poleOverrides, setPoleOverrides] = useState<Partial<Record<LimbId, Vec3>>>({});
  const drag = useRef<{
    index: number;
    pivotX: number;
    pivotY: number;
    startAngle: number;
    prevAngle: number;
    accumRad: number;
    sign: number;
    value: number;
    latestValue: number;
    axis: number;
    baseRotation: [number, number, number, number];
    startOffset: [number, number, number];
  } | null>(null);
  const rigDrag = useRef<{
    handle: ControlHandleId;
    startX: number;
    startY: number;
    startWorldPos: Vec3;
    startJoints: PoseJoint[];
    latestJoints: PoseJoint[];
    latestPole?: { limbId: LimbId; pos: Vec3 };
    shoulderPole?: { limbId: LimbId; pos: Vec3 };
  } | null>(null);
  const callbacks = useRef(editor);
  callbacks.current = editor;
  const interactingCb = useRef(onInteractingChange);
  interactingCb.current = onInteractingChange;
  const liveRotateCb = useRef(onLiveRotateJoint);
  liveRotateCb.current = onLiveRotateJoint;

  const skelInFlight = useRef(false);
  const skelQueued = useRef<{ graph: string; frame: number; skeletonPath: string } | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (drag.current) {
        const d = drag.current;
        drag.current = null;
        liveRotateCb.current?.(null);
        interactingCb.current?.(false);
        callbacks.current.onRotateJoint(d.index, d.axis, d.latestValue);
        callbacks.current.onCommit();
      }
      if (rigDrag.current) {
        const rd = rigDrag.current;
        rigDrag.current = null;
        liveRotateCb.current?.(null);
        interactingCb.current?.(false);
        callbacks.current.onUpdateJoints(rd.latestJoints, `Pose ${rd.handle}`);
        callbacks.current.onCommit();
      }
    };
  }, []);

  useEffect(() => {
    const req = { graph, frame, skeletonPath: editor.skeletonPath };
    if (skelInFlight.current) {
      skelQueued.current = req;
      return;
    }
    const run = (current: { graph: string; frame: number; skeletonPath: string }) => {
      skelInFlight.current = true;
      invoke<{ skeletons: Bones[] }>("usd_request", {
        request: { operation: "inspect_stage_skeletons", graph: JSON.parse(current.graph), frame: current.frame },
      })
        .then((result) => {
          if (mounted.current) {
            setBones(result.skeletons.find((s) => s.path === current.skeletonPath) || null);
            setError("");
          }
        })
        .catch((e) => {
          if (mounted.current) setError(String(e));
        })
        .finally(() => {
          skelInFlight.current = false;
          const next = skelQueued.current;
          skelQueued.current = null;
          if (next && mounted.current) run(next);
        });
    };
    run(req);
  }, [graph, frame, editor.skeletonPath]);

  const rig = useMemo(() => (bones ? detectMetaHumanRig(bones.joints, bones.parents) : null), [bones]);
  const rigActive = Boolean(rig && editor.rigState.mode === "rig");

  function project(p: number[]) {
    return matrix ? projectPosePoint(p, matrix, width, height) : null;
  }

  function pointDepth(p: number[] | undefined): number {
    if (!p || !matrix) return 1;
    return p[0] * matrix[0][3] + p[1] * matrix[1][3] + p[2] * matrix[2][3] + matrix[3][3];
  }

  const isDraggingAny = activeAxis !== null || activeRigHandle !== null;
  const localDragWorldPoints = useMemo(() => {
    if (!dragJointsPreview || !bones) return null;
    const fk = computeSkeletonFK(dragJointsPreview, bones.parents);
    const m = bones.skelToWorld;
    return fk.pos.map((p) => (m ? transformPointRowMajor(p, m) : p));
  }, [dragJointsPreview, bones]);

  const activeWorldPoints =
    localDragWorldPoints
      ? localDragWorldPoints
      : isDraggingAny && liveBones?.worldPoints
        ? liveBones.worldPoints
        : bones?.worldPoints;
  const activeWorldAxes = isDraggingAny && liveBones?.worldAxes ? liveBones.worldAxes : bones?.worldAxes;

  const points = activeWorldPoints?.map(project) || [];
  const depths = activeWorldPoints?.map(pointDepth) || [];
  const selected = editor.jointIndex;
  const chain = new Set<number>([selected]);
  let parent = bones?.parents[selected] ?? -1;
  while (parent >= 0 && !chain.has(parent)) {
    chain.add(parent);
    parent = bones?.parents[parent] ?? -1;
  }
  bones?.parents.forEach((p, i) => {
    if (p === selected && !isHelperJoint(bones?.joints[i] || "")) chain.add(i);
  });

  const effectiveMode: BoneVisMode = activeAxis !== null ? "chain" : visMode;
  const isJointVisible = (i: number): boolean => {
    if (i === selected) return true;
    const jPath = bones?.joints[i] || "";
    if (effectiveMode === "chain") return chain.has(i);
    if (effectiveMode === "primary") return !isHelperJoint(jPath);
    return true;
  };

  let minDepth = Infinity;
  let maxDepth = -Infinity;
  for (let i = 0; i < depths.length; i++) {
    if (!points[i] || !isJointVisible(i)) continue;
    const d = depths[i];
    if (d < minDepth) minDepth = d;
    if (d > maxDepth) maxDepth = d;
  }
  const depthSpan = Math.max(1e-4, maxDepth - minDepth);
  const depthOpacity = (i: number): number => {
    if (!Number.isFinite(minDepth) || i === selected) return 0.96;
    const t = Math.max(0, Math.min(1, (depths[i] - minDepth) / depthSpan));
    return 0.92 - t * 0.48;
  };

  // Exact constant-screen-radius 3D arc handles at the selected joint.
  const selWorld = activeWorldPoints?.[selected] as Vec3 | undefined;
  const selScreen = points[selected];
  const selAxes: [Vec3, Vec3, Vec3] = (activeWorldAxes?.[selected] as [Vec3, Vec3, Vec3] | undefined) ?? [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  let worldRingRadius = 0.12;
  if (selWorld && selScreen && matrix) {
    const p11 = Math.hypot(matrix[0][1], matrix[1][1], matrix[2][1]);
    const clipW = pointDepth(selWorld);
    if (p11 > 1e-6 && clipW > 1e-6 && height > 0) {
      worldRingRadius = (44 * clipW) / (p11 * height * 0.5);
    }
  }

  const buildPath = (pts: ([number, number] | null)[]) => {
    const segments: string[] = [];
    let current = "";
    for (const pt of pts) {
      if (!pt) {
        if (current) {
          segments.push(current);
          current = "";
        }
      } else {
        current += (current ? " L " : "M ") + `${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`;
      }
    }
    if (current) segments.push(current);
    return segments.join(" ");
  };

  const arcHandles =
    selWorld && selScreen && matrix
      ? GIZMO_AXES.map(({ idx, label, color }) => {
          const u = selAxes[(idx + 1) % 3];
          const v = selAxes[(idx + 2) % 3];
          const axisNormal = selAxes[idx];
          const arc3D: Vec3[] = [];
          const arc2D: ([number, number] | null)[] = [];
          for (let k = 0; k <= ARC_STEPS; k++) {
            const a = ARC_START + (k / ARC_STEPS) * (ARC_END - ARC_START);
            const pt = add3(add3(selWorld, u, Math.cos(a) * worldRingRadius), v, Math.sin(a) * worldRingRadius);
            arc3D.push(pt);
            arc2D.push(project(pt));
          }
          const midK = Math.floor(ARC_STEPS / 2);
          const midPt2D = arc2D[midK];
          const midPt3D = arc3D[midK];
          let guideD = "";
          let sweepD = "";
          let wedgeD = "";
          let startPt2D: [number, number] | null = null;
          let endPt2D: [number, number] | null = null;
          let deltaDeg = 0;
          if (activeAxis === idx) {
            const guide2D: ([number, number] | null)[] = [];
            for (let k = 0; k <= GUIDE_STEPS; k++) {
              const a = (k / GUIDE_STEPS) * Math.PI * 2;
              const pt = add3(add3(selWorld, u, Math.cos(a) * worldRingRadius), v, Math.sin(a) * worldRingRadius);
              guide2D.push(project(pt));
            }
            guideD = buildPath(guide2D);

            const midA = (ARC_START + ARC_END) * 0.5;
            const startVal = drag.current?.value ?? liveDeg ?? 0;
            deltaDeg = (liveDeg ?? startVal) - startVal;
            const deltaRad = (deltaDeg * Math.PI) / 180;
            startPt2D = project(add3(add3(selWorld, u, Math.cos(midA) * worldRingRadius), v, Math.sin(midA) * worldRingRadius));
            endPt2D = project(
              add3(
                add3(selWorld, u, Math.cos(midA + deltaRad) * worldRingRadius),
                v,
                Math.sin(midA + deltaRad) * worldRingRadius,
              ),
            );
            const sweepSteps = Math.max(4, Math.min(48, Math.ceil((Math.abs(deltaRad) / (Math.PI * 2)) * 48)));
            const sweep2D: ([number, number] | null)[] = [];
            for (let k = 0; k <= sweepSteps; k++) {
              const a = midA + (k / sweepSteps) * deltaRad;
              const pt = add3(add3(selWorld, u, Math.cos(a) * worldRingRadius), v, Math.sin(a) * worldRingRadius);
              sweep2D.push(project(pt));
            }
            sweepD = buildPath(sweep2D);
            const validSweep = sweep2D.filter((p): p is [number, number] => p !== null);
            if (validSweep.length >= 2) {
              wedgeD =
                `M ${selScreen[0].toFixed(1)} ${selScreen[1].toFixed(1)} ` +
                validSweep.map((p) => `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ") +
                " Z";
            }
          }
          return {
            idx,
            label,
            color,
            axisNormal,
            arc3D,
            arc2D,
            midPt2D,
            midPt3D,
            d: buildPath(arc2D),
            guideD,
            sweepD,
            wedgeD,
            startPt2D,
            endPt2D,
            deltaDeg,
          };
        })
      : [];

  const controlHandles = useMemo(() => {
    if (!rigActive || !rig || !bones || !activeWorldPoints?.length) return [];
    const currentJoints = dragJointsPreview ?? editor.joints;
    const fk = computeSkeletonFK(currentJoints, bones.parents);
    const basis = detectSkeletonBasis(currentJoints, bones.parents, rig, bones.restJoints);
    const toWorld = (skelPos: Vec3): Vec3 =>
      bones.skelToWorld ? transformPointRowMajor(skelPos, bones.skelToWorld) : skelPos;

    type HandleDef = {
      id: ControlHandleId;
      label: string;
      jointIndex: number;
      worldPos: Vec3;
      color: string;
      shape: "pelvis" | "effector" | "torso" | "pole" | "shoulder";
      pinned?: boolean;
      pinKey?: keyof RigPins;
      tetherWorld?: Vec3;
      limbId?: LimbId;
    };
    const list: HandleDef[] = [];
    const worldOf = (idx: number): Vec3 => (activeWorldPoints[idx] as Vec3 | undefined) ?? toWorld(fk.pos[idx]);

    list.push({
      id: "pelvis",
      label: "Pelvis (drag to move, double-click to pin)",
      jointIndex: rig.pelvis,
      worldPos: worldOf(rig.pelvis),
      color: "#facc15",
      shape: "pelvis",
      pinned: Boolean(editor.rigState.pins.pelvis),
      pinKey: "pelvis",
    });
    if (rig.spine.length > 0) {
      const chestIdx = rig.spine[rig.spine.length - 1];
      list.push({
        id: "chest",
        label: "Chest / Spine",
        jointIndex: chestIdx,
        worldPos: worldOf(chestIdx),
        color: "#e2e8f0",
        shape: "torso",
      });
    }
    if (rig.head !== null) {
      list.push({
        id: "head",
        label: "Head (drag to aim, double-click to pin)",
        jointIndex: rig.head,
        worldPos: worldOf(rig.head),
        color: "#e2e8f0",
        shape: "torso",
        pinned: Boolean(editor.rigState.pins.head),
        pinKey: "head",
      });
    }

    const limbSpecs: Array<{
      limbId: LimbId;
      endHandle: ControlHandleId;
      poleHandle: ControlHandleId;
      label: string;
      poleLabel: string;
      color: string;
      pinned: boolean;
      pinKey: keyof RigPins;
    }> = [
      {
        limbId: "leftArm",
        endHandle: "leftHand",
        poleHandle: "leftElbowPole",
        label: "Left Hand IK",
        poleLabel: "Left Elbow Pole",
        color: "#38bdf8",
        pinned: editor.rigState.pins.leftHand,
        pinKey: "leftHand",
      },
      {
        limbId: "rightArm",
        endHandle: "rightHand",
        poleHandle: "rightElbowPole",
        label: "Right Hand IK",
        poleLabel: "Right Elbow Pole",
        color: "#fb7185",
        pinned: editor.rigState.pins.rightHand,
        pinKey: "rightHand",
      },
      {
        limbId: "leftLeg",
        endHandle: "leftFoot",
        poleHandle: "leftKneePole",
        label: "Left Foot IK",
        poleLabel: "Left Knee Pole",
        color: "#38bdf8",
        pinned: editor.rigState.pins.leftFoot,
        pinKey: "leftFoot",
      },
      {
        limbId: "rightLeg",
        endHandle: "rightFoot",
        poleHandle: "rightKneePole",
        label: "Right Foot IK",
        poleLabel: "Right Knee Pole",
        color: "#fb7185",
        pinned: editor.rigState.pins.rightFoot,
        pinKey: "rightFoot",
      },
    ];

    for (const spec of limbSpecs) {
      const limb = rig.limbs[spec.limbId];
      if (!limb) continue;
      if (limb.kind === "arm" && limb.clavicle !== null) {
        list.push({
          id: limb.side === "L" ? "leftShoulder" : "rightShoulder",
          label: limb.side === "L" ? "Left Shoulder IK" : "Right Shoulder IK",
          jointIndex: limb.clavicle,
          worldPos: worldOf(limb.upper),
          color: spec.color,
          shape: "shoulder",
          limbId: limb.id,
        });
      }
      if (limb.kind === "leg" && limb.tip !== null) {
        list.push({
          id: spec.endHandle,
          label: limb.side === "L" ? "Left Ankle" : "Right Ankle",
          jointIndex: limb.end,
          worldPos: worldOf(limb.end),
          color: spec.color,
          shape: "shoulder",
          limbId: spec.limbId,
        });
        list.push({
          id: limb.side === "L" ? "leftToe" : "rightToe",
          label: limb.side === "L" ? "Left Toe IK" : "Right Toe IK",
          jointIndex: limb.tip,
          worldPos: worldOf(limb.tip),
          color: spec.color,
          shape: "effector",
          pinned: spec.pinned,
          pinKey: spec.pinKey,
          limbId: spec.limbId,
        });
      } else {
        list.push({
          id: spec.endHandle,
          label: spec.label,
          jointIndex: limb.end,
          worldPos: worldOf(limb.end),
          color: spec.color,
          shape: "effector",
          pinned: spec.pinned,
          pinKey: spec.pinKey,
          limbId: spec.limbId,
        });
      }
      if (editor.rigState.showPoles) {
        const poleSkel = poleOverrides[spec.limbId] ?? computeDefaultPolePos(fk, limb, basis);
        list.push({
          id: spec.poleHandle,
          label: spec.poleLabel,
          jointIndex: limb.lower,
          worldPos: toWorld(poleSkel),
          color: spec.color,
          shape: "pole",
          tetherWorld: worldOf(limb.lower),
          limbId: spec.limbId,
        });
      }
    }
    return list;
  }, [rigActive, rig, bones, activeWorldPoints, dragJointsPreview, editor.joints, editor.rigState.pins, editor.rigState.showPoles, poleOverrides]);

  const startRigDrag = (
    e: React.PointerEvent<SVGElement>,
    handle: ControlHandleId,
    jointIndex: number,
    worldPos: Vec3,
    limbId?: LimbId,
  ) => {
    if (!rig || !bones) return;
    e.stopPropagation();
    e.preventDefault();
    callbacks.current.onSelectJoint(jointIndex);
    const svg = e.currentTarget.ownerSVGElement;
    const rect = svg?.getBoundingClientRect();
    const px = ((e.clientX - (rect?.left ?? 0)) / Math.max(1, rect?.width ?? width)) * width;
    const py = ((e.clientY - (rect?.top ?? 0)) / Math.max(1, rect?.height ?? height)) * height;
    e.currentTarget.setPointerCapture(e.pointerId);
    setActiveRigHandle(handle);
    interactingCb.current?.(true);
    const startJoints = callbacks.current.joints;
    const arm = handle.endsWith("Shoulder") && limbId ? rig.limbs[limbId] : undefined;
    const shoulderPole = arm ? {
      limbId: arm.id,
      pos: poleOverrides[arm.id] ?? computeDefaultPolePos(
        computeSkeletonFK(startJoints, bones.parents),
        arm,
        detectSkeletonBasis(startJoints, bones.parents, rig, bones.restJoints),
      ),
    } : undefined;
    if (limbId && !handle.endsWith("Pole") && poleOverrides[limbId]) {
      setPoleOverrides((prev) => {
        const next = { ...prev };
        delete next[limbId];
        return next;
      });
    }
    rigDrag.current = {
      handle,
      startX: px,
      startY: py,
      startWorldPos: [...worldPos] as Vec3,
      startJoints,
      latestJoints: startJoints,
      shoulderPole,
      ...(limbId && handle.endsWith("Pole") ? { latestPole: { limbId, pos: worldPos } } : {}),
    };
  };

  const moveRigDrag = (e: React.PointerEvent<SVGElement>) => {
    const rd = rigDrag.current;
    if (!rd || !rig || !bones) return;
    e.stopPropagation();
    const svg = e.currentTarget.ownerSVGElement;
    const rect = svg?.getBoundingClientRect();
    const px = ((e.clientX - (rect?.left ?? 0)) / Math.max(1, rect?.width ?? width)) * width;
    const py = ((e.clientY - (rect?.top ?? 0)) / Math.max(1, rect?.height ?? height)) * height;
    const dsx = px - rd.startX;
    const dsy = py - rd.startY;
    const worldDelta = screenDeltaToWorldPlane(rd.startWorldPos, dsx, dsy, project);
    if (!worldDelta) return;
    const targetWorld = vAdd(rd.startWorldPos, worldDelta);
    const invM = bones.skelToWorld ? invertAffineRowMajor(bones.skelToWorld) : null;
    const targetSkel = invM ? transformPointRowMajor(targetWorld, invM) : targetWorld;
    const isPole = rd.handle.endsWith("Pole");
    const fixedPole = rd.shoulderPole;
    const nextPoles = isPole && rd.latestPole ? { ...poleOverrides, [rd.latestPole.limbId]: targetSkel }
      : fixedPole ? { ...poleOverrides, [fixedPole.limbId]: fixedPole.pos } : poleOverrides;
    if (isPole && rd.latestPole) {
      rd.latestPole = { limbId: rd.latestPole.limbId, pos: targetSkel };
      setPoleOverrides(nextPoles);
    }

    const solved = solveFullBodyHandleDrag(rd.startJoints, bones.parents, rig, rd.handle, targetSkel, {
      followThrough: callbacks.current.rigState.followThrough,
      followStrength: callbacks.current.rigState.followStrength,
      pins: callbacks.current.rigState.pins,
      constraints: callbacks.current.rigState.constraints,
      poleOverrides: nextPoles,
      restJoints: bones.restJoints,
    });
    if (fixedPole && solved !== rd.startJoints && poleOverrides[fixedPole.limbId] !== fixedPole.pos) {
      setPoleOverrides(nextPoles);
    }
    rd.latestJoints = solved;
    // Update only the lightweight SVG rig overlay during drag; commit to mesh on mouse release
    setDragJointsPreview(solved);
  };

  const endRigDrag = (e: React.PointerEvent<SVGElement>, isCancel = false) => {
    const rd = rigDrag.current;
    if (!rd) return;
    if (!isCancel) e.stopPropagation();
    rigDrag.current = null;
    setActiveRigHandle(null);
    setDragJointsPreview(null);
    liveRotateCb.current?.(null);
    interactingCb.current?.(false);
    if (rd.latestJoints !== rd.startJoints) {
      callbacks.current.onUpdateJoints(rd.latestJoints, `Pose ${rd.handle}`);
      callbacks.current.onCommit();
    }
  };

  return (
    <>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", zIndex: 8, pointerEvents: "none" }}
        aria-label="Pose skeleton bones"
      >
        {!rigActive && points.map((p, i) => {
          const par = bones?.parents[i] ?? -1;
          const pp = par >= 0 ? points[par] : null;
          if (!p || !pp || !isJointVisible(i) || !isJointVisible(par)) return null;
          // In DCC convention, the bone segment from `par -> i` swings when `par` rotates.
          const isSelectedBone = par === selected;
          const jPath = bones?.joints[par] || bones?.joints[i] || "";
          const colors = isSelectedBone
            ? { stroke: "#ffd37d", fill: "rgba(255, 211, 125, 0.38)" }
            : jointSideColor(jPath);
          const poly = kitePolygon(pp[0], pp[1], p[0], p[1]);
          const op = isSelectedBone ? 0.98 : depthOpacity(par);
          const parName = (bones?.joints[par] || "").split("/").pop() || "";
          const childName = (bones?.joints[i] || "").split("/").pop() || "";
          if (poly) {
            return (
              <polygon
                key={`bone-${i}`}
                points={poly}
                fill={colors.fill}
                stroke={colors.stroke}
                strokeWidth={isSelectedBone ? 2 : 1.25}
                strokeLinejoin="round"
                opacity={op}
                style={{ pointerEvents: interactive ? "all" : "none", cursor: "pointer" }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  e.preventDefault();
                  editor.onSelectJoint(par);
                }}
              >
                <title>{`${parName} → ${childName} (click to select ${parName})`}</title>
              </polygon>
            );
          }
          return (
            <line
              key={`bone-${i}`}
              x1={pp[0]}
              y1={pp[1]}
              x2={p[0]}
              y2={p[1]}
              stroke={colors.stroke}
              strokeWidth={isSelectedBone ? 3.5 : 1.75}
              opacity={op}
              style={{ pointerEvents: interactive ? "stroke" : "none", cursor: "pointer" }}
              onPointerDown={(e) => {
                e.stopPropagation();
                e.preventDefault();
                editor.onSelectJoint(par);
              }}
            >
              <title>{`${parName} → ${childName} (click to select ${parName})`}</title>
            </line>
          );
        })}
        {!rigActive && points.map((p, i) => {
          if (!p || !isJointVisible(i)) return null;
          const isSel = i === selected;
          const jPath = bones?.joints[i] || "";
          const colors = isSel ? { stroke: "#ffd37d", fill: "#ffcb73" } : jointSideColor(jPath);
          return (
            <circle
              key={`joint-${i}`}
              cx={p[0]}
              cy={p[1]}
              r={isSel ? 5.5 : 3.2}
              fill={isSel ? "#ffcb73" : colors.stroke}
              stroke="#0f172a"
              strokeWidth={1.25}
              opacity={isSel ? 1 : depthOpacity(i)}
              style={{ pointerEvents: interactive ? "all" : "none", cursor: "pointer" }}
              onPointerDown={(e) => {
                e.stopPropagation();
                e.preventDefault();
                editor.onSelectJoint(i);
              }}
            >
              <title>{`${jPath.split("/").pop() || jPath} — click pivot to select`}</title>
            </circle>
          );
        })}
        {rigActive && rig && points.map((p, i) => {
          const par = bones?.parents[i] ?? -1;
          const pp = par >= 0 ? points[par] : null;
          if (!p || !pp || !rig.controlJointSet.has(i) || !rig.controlJointSet.has(par)) return null;
          const jPath = bones?.joints[i] || "";
          const colors = jointSideColor(jPath);
          return (
            <line
              key={`rig-bone-${i}`}
              x1={pp[0]}
              y1={pp[1]}
              x2={p[0]}
              y2={p[1]}
              stroke={isDraggingAny ? "#ffd37d" : colors.stroke}
              strokeWidth={isDraggingAny ? 2.75 : 2}
              opacity={isDraggingAny ? 0.92 : 0.45}
              style={{ pointerEvents: "none" }}
            />
          );
        })}
        {rigActive &&
          controlHandles.map((h) => {
            const p2 = project(h.worldPos);
            if (!p2) return null;
            const isHot = activeRigHandle === h.id || hoverRigHandle === h.id;
            const isSel = h.jointIndex === selected && h.shape !== "pole";
            const tether2 = h.tetherWorld ? project(h.tetherWorld) : null;
            return (
              <g key={`rig-handle-${h.id}`}>
                {tether2 && (
                  <line
                    x1={tether2[0]}
                    y1={tether2[1]}
                    x2={p2[0]}
                    y2={p2[1]}
                    stroke={h.color}
                    strokeWidth={1.25}
                    strokeDasharray="3 3"
                    opacity={isHot ? 0.9 : 0.55}
                    style={{ pointerEvents: "none" }}
                  />
                )}
                <g
                  style={{ pointerEvents: interactive ? "all" : "none", cursor: activeRigHandle === h.id ? "grabbing" : "grab" }}
                  onPointerEnter={() => setHoverRigHandle(h.id)}
                  onPointerLeave={() => setHoverRigHandle((cur) => (cur === h.id ? null : cur))}
                  onPointerDown={(e) => startRigDrag(e, h.id, h.jointIndex, h.worldPos, h.limbId)}
                  onPointerMove={moveRigDrag}
                  onPointerUp={(e) => endRigDrag(e)}
                  onPointerCancel={(e) => endRigDrag(e, true)}
                  onDoubleClick={
                    h.pinKey
                      ? (e) => {
                          e.stopPropagation();
                          e.preventDefault();
                          const k = h.pinKey!;
                          editor.onChangeRigState({
                            pins: { ...editor.rigState.pins, [k]: !editor.rigState.pins[k] },
                          });
                        }
                      : undefined
                  }
                >
                  {h.shape === "pelvis" && (
                    <polygon
                      points={`${p2[0]},${p2[1] - 12} ${p2[0] + 12},${p2[1]} ${p2[0]},${p2[1] + 12} ${p2[0] - 12},${p2[1]}`}
                      fill={isHot || isSel ? "rgba(250, 204, 21, 0.5)" : "rgba(250, 204, 21, 0.28)"}
                      stroke={h.color}
                      strokeWidth={isHot || isSel ? 2.5 : 1.75}
                    />
                  )}
                  {h.shape === "effector" && (
                    <rect
                      x={p2[0] - 8}
                      y={p2[1] - 8}
                      width={16}
                      height={16}
                      rx={4}
                      fill={isHot || isSel ? h.color : "rgba(15, 23, 42, 0.72)"}
                      stroke={h.pinned ? "#facc15" : h.color}
                      strokeWidth={h.pinned ? 2.5 : isHot || isSel ? 2.25 : 1.75}
                    />
                  )}
                  {h.shape === "torso" && (
                    <circle
                      cx={p2[0]}
                      cy={p2[1]}
                      r={isHot || isSel ? 9 : 7.5}
                      fill={isHot || isSel ? "rgba(226, 232, 240, 0.45)" : "rgba(15, 23, 42, 0.65)"}
                      stroke={h.pinned ? "#facc15" : h.color}
                      strokeWidth={h.pinned ? 2.5 : isHot || isSel ? 2.25 : 1.5}
                    />
                  )}
                  {h.shape === "shoulder" && (
                    <>
                      <circle cx={p2[0]} cy={p2[1]} r={8}
                        fill={isHot || isSel ? h.color : "rgba(15, 23, 42, 0.75)"}
                        stroke={h.color} strokeWidth={isHot || isSel ? 2.25 : 1.75} />
                      <circle cx={p2[0]} cy={p2[1]} r={2.5}
                        fill={isHot || isSel ? "#0f172a" : h.color} />
                    </>
                  )}
                  {h.shape === "pole" && (
                    <polygon
                      points={`${p2[0]},${p2[1] - 6} ${p2[0] + 6},${p2[1]} ${p2[0]},${p2[1] + 6} ${p2[0] - 6},${p2[1]}`}
                      fill={isHot ? h.color : "rgba(15, 23, 42, 0.75)"}
                      stroke={h.color}
                      strokeWidth={1.5}
                    />
                  )}
                  {h.pinned && (
                    <circle
                      cx={p2[0] + 8}
                      cy={p2[1] - 8}
                      r={3.5}
                      fill="#facc15"
                      stroke="#0f172a"
                      strokeWidth={1}
                      style={{ pointerEvents: "none" }}
                    />
                  )}
                  <title>{`${h.label}${h.pinned ? " (Pinned)" : ""} — drag to pose`}</title>
                </g>
              </g>
            );
          })}
        {selScreen && !activeRigHandle &&
          arcHandles.map((arc) => {
            if (!arc.d) return null;
            const isHot = activeAxis === arc.idx || hoverAxis === arc.idx;
            const startDrag = (e: React.PointerEvent<SVGElement>) => {
              const joint = editor.joints[selected];
              if (!joint || !selWorld || !selScreen) return;
              e.stopPropagation();
              e.preventDefault();
              const svg = e.currentTarget.ownerSVGElement;
              const rect = svg?.getBoundingClientRect();
              const px = ((e.clientX - (rect?.left ?? 0)) / Math.max(1, rect?.width ?? width)) * width;
              const py = ((e.clientY - (rect?.top ?? 0)) / Math.max(1, rect?.height ?? height)) * height;
              const p3 = arc.midPt3D;
              const radial = norm3([p3[0] - selWorld[0], p3[1] - selWorld[1], p3[2] - selWorld[2]]);
              const tan3 = norm3(cross3(arc.axisNormal, radial));
              const p2a = project(p3);
              const p2b = project(add3(p3, tan3, worldRingRadius * 0.15));
              let sign = 1;
              if (p2a && p2b) {
                const rx = p2a[0] - selScreen[0];
                const ry = p2a[1] - selScreen[1];
                const tx = p2b[0] - p2a[0];
                const ty = p2b[1] - p2a[1];
                const cross2d = rx * ty - ry * tx;
                if (Math.abs(cross2d) > 1e-4) sign = cross2d >= 0 ? 1 : -1;
              }
              const startAngle = Math.atan2(py - selScreen[1], px - selScreen[0]);
              e.currentTarget.setPointerCapture(e.pointerId);
              setActiveAxis(arc.idx);
              setLiveDeg(joint.rotationOffset[arc.idx]);
              interactingCb.current?.(true);
              drag.current = {
                index: selected,
                pivotX: selScreen[0],
                pivotY: selScreen[1],
                startAngle,
                prevAngle: startAngle,
                accumRad: 0,
                sign,
                value: joint.rotationOffset[arc.idx],
                latestValue: joint.rotationOffset[arc.idx],
                axis: arc.idx,
                baseRotation: [...joint.rotation] as [number, number, number, number],
                startOffset: [...joint.rotationOffset] as [number, number, number],
              };
            };
            const moveDrag = (e: React.PointerEvent<SVGElement>) => {
              const d = drag.current;
              if (!d) return;
              e.stopPropagation();
              const svg = e.currentTarget.ownerSVGElement;
              const rect = svg?.getBoundingClientRect();
              const px = ((e.clientX - (rect?.left ?? 0)) / Math.max(1, rect?.width ?? width)) * width;
              const py = ((e.clientY - (rect?.top ?? 0)) / Math.max(1, rect?.height ?? height)) * height;
              const angle = Math.atan2(py - d.pivotY, px - d.pivotX);
              let da = angle - d.prevAngle;
              if (da > Math.PI) da -= Math.PI * 2;
              if (da < -Math.PI) da += Math.PI * 2;
              d.prevAngle = angle;
              d.accumRad += da * d.sign;
              const nextVal = d.value + (d.accumRad * 180) / Math.PI;
              d.latestValue = nextVal;
              setLiveDeg(nextVal);
              if (rigActive && bones && rig) {
                const baseJoints = callbacks.current.joints;
                const nextJoints = cloneJoints(baseJoints);
                if (nextJoints[d.index]) {
                  const rotationOffset: [number, number, number] = [...d.startOffset];
                  rotationOffset[d.axis] = nextVal;
                  nextJoints[d.index].rotationOffset = rotationOffset;
                  if (callbacks.current.rigState.constraints) {
                    clampPrimaryBoneConstraints(nextJoints, bones.parents, rig, undefined, undefined, bones.restJoints);
                  }
                  enforceRigPins(baseJoints, nextJoints, bones.parents, rig, callbacks.current.rigState.pins, {
                    editedJointIndex: d.index,
                    constraints: callbacks.current.rigState.constraints,
                    restJoints: bones.restJoints,
                  });
                  d.latestValue = nextJoints[d.index].rotationOffset[d.axis];
                  setLiveDeg(d.latestValue);
                  setDragJointsPreview(nextJoints);
                }
              } else if (liveRotateCb.current) {
                const rotationOffset: [number, number, number] = [...d.startOffset];
                rotationOffset[d.axis] = nextVal;
                liveRotateCb.current({
                  nodeId: callbacks.current.nodeId,
                  entryId: callbacks.current.entryId,
                  skeletonPath: callbacks.current.skeletonPath,
                  jointIndex: d.index,
                  baseRotation: d.baseRotation,
                  rotationOffset,
                });
              } else {
                callbacks.current.onRotateJoint(d.index, d.axis, nextVal);
              }
            };
            const endDrag = (e: React.PointerEvent<SVGElement>, isCancel = false) => {
              const d = drag.current;
              if (!d) return;
              if (!isCancel) e.stopPropagation();
              drag.current = null;
              setActiveAxis(null);
              setLiveDeg(null);
              liveRotateCb.current?.(null);
              interactingCb.current?.(false);
              if (rigActive && bones && rig) {
                const baseJoints = callbacks.current.joints;
                const nextJoints = cloneJoints(baseJoints);
                if (nextJoints[d.index]) {
                  const rotationOffset: [number, number, number] = [...d.startOffset];
                  rotationOffset[d.axis] = d.latestValue;
                  nextJoints[d.index].rotationOffset = rotationOffset;
                  if (callbacks.current.rigState.constraints) {
                    clampPrimaryBoneConstraints(nextJoints, bones.parents, rig, undefined, undefined, bones.restJoints);
                  }
                  enforceRigPins(baseJoints, nextJoints, bones.parents, rig, callbacks.current.rigState.pins, {
                    editedJointIndex: d.index,
                    constraints: callbacks.current.rigState.constraints,
                    restJoints: bones.restJoints,
                  });
                }
                setDragJointsPreview(null);
                callbacks.current.onUpdateJoints(nextJoints, "Rotate pose control");
                callbacks.current.onCommit();
              } else {
                setDragJointsPreview(null);
                callbacks.current.onRotateJoint(d.index, d.axis, d.latestValue);
                callbacks.current.onCommit();
              }
            };
            return (
              <g key={`arc-handle-${arc.label}`}>
                {arc.guideD && (
                  <path
                    d={arc.guideD}
                    fill="none"
                    stroke={arc.color}
                    strokeWidth={1.25}
                    strokeDasharray="4 4"
                    opacity={0.45}
                    style={{ pointerEvents: "none" }}
                  />
                )}
                {arc.wedgeD && (
                  <path
                    d={arc.wedgeD}
                    fill={arc.color}
                    opacity={0.22}
                    style={{ pointerEvents: "none" }}
                  />
                )}
                {arc.sweepD && (
                  <path
                    d={arc.sweepD}
                    fill="none"
                    stroke={arc.color}
                    strokeWidth={3.5}
                    strokeLinecap="round"
                    opacity={0.95}
                    style={{ pointerEvents: "none" }}
                  />
                )}
                {arc.startPt2D && selScreen && (
                  <line
                    x1={selScreen[0]}
                    y1={selScreen[1]}
                    x2={arc.startPt2D[0]}
                    y2={arc.startPt2D[1]}
                    stroke={arc.color}
                    strokeWidth={1.25}
                    strokeDasharray="3 3"
                    opacity={0.7}
                    style={{ pointerEvents: "none" }}
                  />
                )}
                {arc.endPt2D && selScreen && (
                  <>
                    <line
                      x1={selScreen[0]}
                      y1={selScreen[1]}
                      x2={arc.endPt2D[0]}
                      y2={arc.endPt2D[1]}
                      stroke={arc.color}
                      strokeWidth={2}
                      opacity={0.95}
                      style={{ pointerEvents: "none" }}
                    />
                    <circle
                      cx={arc.endPt2D[0]}
                      cy={arc.endPt2D[1]}
                      r={5}
                      fill={arc.color}
                      stroke="#ffffff"
                      strokeWidth={1.5}
                      style={{ pointerEvents: "none" }}
                    />
                    {liveDeg !== null && (
                      <g
                        transform={`translate(${(arc.endPt2D[0] + 12).toFixed(1)}, ${(arc.endPt2D[1] - 12).toFixed(1)})`}
                        style={{ pointerEvents: "none" }}
                      >
                        <rect
                          x={-4}
                          y={-12}
                          width={106}
                          height={18}
                          rx={4}
                          fill="rgba(15, 23, 42, 0.92)"
                          stroke={arc.color}
                          strokeWidth={1.25}
                        />
                        <text
                          x={49}
                          y={0}
                          textAnchor="middle"
                          fontSize={10}
                          fontWeight={700}
                          fill="#f8fafc"
                          style={{ userSelect: "none" }}
                        >
                          {`${arc.label} ${liveDeg >= 0 ? "+" : ""}${liveDeg.toFixed(1)}° (${arc.deltaDeg >= 0 ? "+" : ""}${arc.deltaDeg.toFixed(0)}°)`}
                        </text>
                      </g>
                    )}
                  </>
                )}
                <path
                  d={arc.d}
                  fill="none"
                  stroke={arc.color}
                  strokeWidth={isHot ? 4 : 2.5}
                  strokeLinecap="round"
                  opacity={activeAxis !== null && activeAxis !== arc.idx ? 0.25 : 0.95}
                  style={{ pointerEvents: "none" }}
                />
                <path
                  d={arc.d}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={16}
                  style={{ pointerEvents: interactive ? "stroke" : "none", cursor: "grab" }}
                  onPointerEnter={() => setHoverAxis(arc.idx)}
                  onPointerLeave={() => setHoverAxis((a) => (a === arc.idx ? null : a))}
                  onPointerDown={startDrag}
                  onPointerMove={moveDrag}
                  onPointerUp={(e) => endDrag(e)}
                  onPointerCancel={(e) => endDrag(e, true)}
                >
                  <title>Drag along arc to rotate local {arc.label}</title>
                </path>
                {arc.midPt2D && (
                  <g
                    style={{ pointerEvents: interactive ? "all" : "none", cursor: "grab" }}
                    onPointerEnter={() => setHoverAxis(arc.idx)}
                    onPointerLeave={() => setHoverAxis((a) => (a === arc.idx ? null : a))}
                    onPointerDown={startDrag}
                    onPointerMove={moveDrag}
                    onPointerUp={(e) => endDrag(e)}
                    onPointerCancel={(e) => endDrag(e, true)}
                  >
                    <circle
                      cx={arc.midPt2D[0]}
                      cy={arc.midPt2D[1]}
                      r={isHot ? 7 : 5.5}
                      fill={arc.color}
                      stroke="#0f172a"
                      strokeWidth={1.5}
                      opacity={activeAxis !== null && activeAxis !== arc.idx ? 0.25 : 1}
                    />
                    <text
                      x={arc.midPt2D[0]}
                      y={arc.midPt2D[1] + 3}
                      textAnchor="middle"
                      fontSize={8.5}
                      fontWeight={700}
                      fill="#ffffff"
                      style={{ pointerEvents: "none", userSelect: "none" }}
                    >
                      {arc.label}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
      </svg>
      <div
        style={{
          position: "absolute",
          bottom: 52,
          left: 16,
          zIndex: 9,
          padding: "9px 12px",
          border: "1px solid #527078",
          borderRadius: 8,
          background: "#17202beF",
          maxWidth: "calc(100% - 32px)",
          fontSize: 11,
        }}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <strong>{rigActive ? (rig?.isMetaHuman ? "MetaHuman Control Rig" : "Humanoid Control Rig") : "Pose bones · X-ray"}</strong>
        <div style={{ margin: "5px 0", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {activeRigHandle
            ? `Dragging ${activeRigHandle}${editor.rigState.followThrough ? " · Full-Body IK" : " · Limb IK"}`
            : editor.joints[selected]?.name.split("/").pop() || "Select a control"}
          {activeAxis !== null && liveDeg !== null ? ` · ${"XYZ"[activeAxis]}: ${liveDeg.toFixed(1)}°` : ""}
        </div>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {rig && (
            <>
              <button
                aria-pressed={rigActive}
                onClick={() => editor.onChangeRigState({ mode: "rig" })}
                style={{ padding: "3px 8px", borderColor: rigActive ? "#f2ca80" : undefined }}
              >
                Control Rig
              </button>
              <button
                aria-pressed={!rigActive}
                onClick={() => editor.onChangeRigState({ mode: "fk" })}
                style={{ padding: "3px 8px", borderColor: !rigActive ? "#f2ca80" : undefined }}
              >
                FK Bones
              </button>
            </>
          )}
          {rigActive ? (
            <>
              <button
                aria-pressed={editor.rigState.followThrough}
                onClick={() => editor.onChangeRigState({ followThrough: !editor.rigState.followThrough })}
                style={{ padding: "3px 8px", borderColor: editor.rigState.followThrough ? "#38bdf8" : undefined }}
                title="Dragging an arm or leg pulls clavicle, spine, and pelvis naturally"
              >
                Follow-Through
              </button>
              <button
                aria-pressed={editor.rigState.constraints}
                onClick={() => editor.onChangeRigState({ constraints: !editor.rigState.constraints })}
                style={{ padding: "3px 8px", borderColor: editor.rigState.constraints ? "#22c55e" : undefined }}
                title="Enforce natural anatomical bend limits on primary bones"
              >
                Limits
              </button>
              <button
                aria-pressed={editor.rigState.showPoles}
                onClick={() => editor.onChangeRigState({ showPoles: !editor.rigState.showPoles })}
                style={{ padding: "3px 8px", borderColor: editor.rigState.showPoles ? "#f2ca80" : undefined }}
              >
                Poles
              </button>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap", width: "100%", marginTop: 2, alignItems: "center" }}>
                <span style={{ color: "#91a5ac", fontSize: 10 }}>Pin:</span>
                {(
                  [
                    ["head", "Head"],
                    ["pelvis", "Pelvis"],
                    ["leftHand", "L Hand"],
                    ["rightHand", "R Hand"],
                    ["leftFoot", "L Foot"],
                    ["rightFoot", "R Foot"],
                  ] as Array<[keyof RigPins, string]>
                ).map(([key, label]) => {
                  const active = Boolean(editor.rigState.pins[key]);
                  return (
                    <button
                      key={key}
                      aria-pressed={active}
                      onClick={() =>
                        editor.onChangeRigState({
                          pins: { ...editor.rigState.pins, [key]: !active },
                        })
                      }
                      style={{
                        padding: "2px 7px",
                        borderColor: active ? "#facc15" : undefined,
                        background: active ? "rgba(250, 204, 21, 0.16)" : undefined,
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </>
          ) : (
            (["primary", "chain", "all"] as BoneVisMode[]).map((m) => (
              <button
                key={m}
                aria-pressed={visMode === m}
                onClick={() => setVisMode(m)}
                style={{
                  padding: "3px 8px",
                  borderColor: visMode === m ? "#f2ca80" : undefined,
                  textTransform: "capitalize",
                }}
              >
                {m === "primary" ? "Primary bones" : m === "chain" ? "Selected chain" : "All joints"}
              </button>
            ))
          )}
        </div>
        <div style={{ marginTop: 5, color: "#b0c2cd" }}>
          {rigActive
            ? "Drag Pelvis/Hand/Foot handles for IK posing, diamond poles to aim elbows/knees, or X/Y/Z arcs to rotate."
            : "Click a bone or joint pivot; drag an X/Y/Z arc handle along its arc to rotate."}
        </div>
        {(!matrix || error) && <div role="status">{error || "Waiting for viewport camera…"}</div>}
      </div>
    </>
  );
}
