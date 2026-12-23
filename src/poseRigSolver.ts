import type { PoseJoint } from "./fileRegistry";
import type { FingerName, HandSide, LimbChain, LimbId, MetaHumanRig } from "./poseRigMetaHuman";

export type Vec3 = [number, number, number];
/** Hamilton quaternion [w, x, y, z], matching OpenUSD PoseJoint.rotation */
export type Quat = [number, number, number, number];
export type Mat4 = number[][];

export type RigPins = {
  leftFoot: boolean;
  rightFoot: boolean;
  leftHand: boolean;
  rightHand: boolean;
  head?: boolean;
  pelvis?: boolean;
};

export type RestJoint = {
  translation: Vec3;
  rotation: Quat;
  scale: Vec3;
};

export type RigFollowOptions = {
  followThrough: boolean;
  followStrength: number; // 0..1
  pins: RigPins;
  constraints?: boolean;
  poleOverrides?: Partial<Record<LimbId, Vec3>>;
  restJoints?: RestJoint[];
};

export type SkeletonBasis = {
  up: Vec3;
  right: Vec3;
  forward: Vec3;
};

export type SkeletonFK = {
  pos: Vec3[];
  rot: Quat[];
  scale: Vec3[];
};

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const EPS = 1e-7;

export function vAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
export function vSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
export function vScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
export function vDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
export function vCross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
export function vLen(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}
export function vNorm(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const l = vLen(a);
  return l > EPS ? [a[0] / l, a[1] / l, a[2] / l] : fallback;
}
export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function quatNorm(q: Quat): Quat {
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  if (l < EPS) return [1, 0, 0, 0];
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

export function quatConj(q: Quat): Quat {
  return [q[0], -q[1], -q[2], -q[3]];
}

export function quatMul(a: Quat, b: Quat): Quat {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

export function quatRotateVec(q: Quat, v: Vec3): Vec3 {
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + (y * tz - z * ty),
    v[1] + w * ty + (z * tx - x * tz),
    v[2] + w * tz + (x * ty - y * tx),
  ];
}

export function quatFromAxisAngle(axis: Vec3, rad: number): Quat {
  const n = vNorm(axis, [1, 0, 0]);
  const half = rad * 0.5;
  const s = Math.sin(half);
  return [Math.cos(half), n[0] * s, n[1] * s, n[2] * s];
}

export function quatFromTwoVectors(from: Vec3, to: Vec3): Quat {
  const a = vNorm(from, [1, 0, 0]);
  const b = vNorm(to, [1, 0, 0]);
  const d = clamp(vDot(a, b), -1, 1);
  if (d > 1 - 1e-6) return [1, 0, 0, 0];
  if (d < -1 + 1e-6) {
    const ortho = Math.abs(a[0]) < 0.9 ? vCross([1, 0, 0], a) : vCross([0, 1, 0], a);
    return quatFromAxisAngle(ortho, Math.PI);
  }
  const c = vCross(a, b);
  return quatNorm([1 + d, c[0], c[1], c[2]]);
}

export function quatToAxisAngle(q: Quat): { axis: Vec3; rad: number } {
  const nq = quatNorm(q[0] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q);
  const rad = 2 * Math.acos(clamp(nq[0], -1, 1));
  const s = Math.sqrt(Math.max(0, 1 - nq[0] * nq[0]));
  if (s < 1e-6) return { axis: [1, 0, 0], rad: 0 };
  return { axis: [nq[1] / s, nq[2] / s, nq[3] / s], rad };
}

export function quatClampAngle(q: Quat, maxRad: number): Quat {
  const { axis, rad } = quatToAxisAngle(q);
  if (rad <= maxRad) return quatNorm(q);
  return quatFromAxisAngle(axis, maxRad);
}

/**
 * Matches OpenUSD pose_node.py:
 * offset = Gf.Rotation(X, rx) * Gf.Rotation(Y, ry) * Gf.Rotation(Z, rz)
 * In Hamilton convention: q_z(rz) * q_y(ry) * q_x(rx).
 */
export function eulerXYZToQuat(deg: Vec3): Quat {
  const rx = deg[0] * DEG2RAD * 0.5;
  const ry = deg[1] * DEG2RAD * 0.5;
  const rz = deg[2] * DEG2RAD * 0.5;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  return quatNorm([
    cz * cy * cx + sz * sy * sx,
    cz * cy * sx - sz * sy * cx,
    cz * sy * cx + sz * cy * sx,
    sz * cy * cx - cz * sy * sx,
  ]);
}

/** Exact inverse of eulerXYZToQuat, returning [rx, ry, rz] in degrees. */
export function quatToEulerXYZ(q: Quat): Vec3 {
  const [w, x, y, z] = quatNorm(q);
  const sinrCosp = 2 * (w * x + y * z);
  const cosrCosp = 1 - 2 * (x * x + y * y);
  const rx = Math.atan2(sinrCosp, cosrCosp);

  const sinp = clamp(2 * (w * y - z * x), -1, 1);
  const ry = Math.asin(sinp);

  const sinyCosp = 2 * (w * z + x * y);
  const cosyCosp = 1 - 2 * (y * y + z * z);
  const rz = Math.atan2(sinyCosp, cosyCosp);

  return [rx * RAD2DEG, ry * RAD2DEG, rz * RAD2DEG];
}

/**
 * Matches pose_node.py:
 * qd = (offset * base).GetQuat() in OpenUSD row-vector convention
 *    = base * offset in Hamilton convention.
 */
export function composeLocalQuat(base: Quat, offsetDeg: Vec3): Quat {
  if (!offsetDeg[0] && !offsetDeg[1] && !offsetDeg[2]) return quatNorm(base);
  return quatNorm(quatMul(base, eulerXYZToQuat(offsetDeg)));
}

export function localQuatToOffset(base: Quat, targetLocal: Quat): Vec3 {
  const qOff = quatNorm(quatMul(quatConj(quatNorm(base)), quatNorm(targetLocal)));
  return quatToEulerXYZ(qOff);
}

/** Transform a point by OpenUSD row-major 4x4 matrix: p_out = [p, 1] * M */
export function transformPointRowMajor(p: Vec3, m: Mat4): Vec3 {
  const w = p[0] * m[0][3] + p[1] * m[1][3] + p[2] * m[2][3] + m[3][3];
  const invW = Math.abs(w) > EPS ? 1 / w : 1;
  return [
    (p[0] * m[0][0] + p[1] * m[1][0] + p[2] * m[2][0] + m[3][0]) * invW,
    (p[0] * m[0][1] + p[1] * m[1][1] + p[2] * m[2][1] + m[3][1]) * invW,
    (p[0] * m[0][2] + p[1] * m[1][2] + p[2] * m[2][2] + m[3][2]) * invW,
  ];
}

/** Invert an affine 4x4 row-major matrix (rigid + uniform/non-uniform scale). */
export function invertAffineRowMajor(m: Mat4): Mat4 | null {
  const a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
  const a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
  const a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;

  const r00 = c00 * invDet;
  const r01 = -(a01 * a22 - a02 * a21) * invDet;
  const r02 = (a01 * a12 - a02 * a11) * invDet;

  const r10 = c01 * invDet;
  const r11 = (a00 * a22 - a02 * a20) * invDet;
  const r12 = -(a00 * a12 - a02 * a10) * invDet;

  const r20 = c02 * invDet;
  const r21 = -(a00 * a21 - a01 * a20) * invDet;
  const r22 = (a00 * a11 - a01 * a10) * invDet;

  const tx = m[3][0], ty = m[3][1], tz = m[3][2];
  const itx = -(tx * r00 + ty * r10 + tz * r20);
  const ity = -(tx * r01 + ty * r11 + tz * r21);
  const itz = -(tx * r02 + ty * r12 + tz * r22);

  return [
    [r00, r01, r02, 0],
    [r10, r11, r12, 0],
    [r20, r21, r22, 0],
    [itx, ity, itz, 1],
  ];
}

export function cloneJoints(joints: PoseJoint[]): PoseJoint[] {
  return joints.map((j) => ({
    ...j,
    translation: [...j.translation] as Vec3,
    rotation: [...j.rotation] as Quat,
    scale: [...j.scale] as Vec3,
    rotationOffset: [...j.rotationOffset] as Vec3,
    translationOffset: [...j.translationOffset] as Vec3,
  }));
}

export function computeSkeletonFK(joints: PoseJoint[], parents: number[], useRest = false): SkeletonFK {
  const n = joints.length;
  const pos: Vec3[] = new Array(n);
  const rot: Quat[] = new Array(n);
  const scale: Vec3[] = new Array(n);
  const done = new Uint8Array(n);

  const evalJoint = (i: number) => {
    if (done[i]) return;
    done[i] = 1;
    const j = joints[i];
    const t: Vec3 = useRest
      ? j.translation
      : [
          j.translation[0] + j.translationOffset[0],
          j.translation[1] + j.translationOffset[1],
          j.translation[2] + j.translationOffset[2],
        ];
    const q: Quat = useRest ? quatNorm(j.rotation) : composeLocalQuat(j.rotation, j.rotationOffset);
    const s: Vec3 = j.scale;
    const p = parents[i] ?? -1;
    if (p >= 0 && p < n && p !== i) {
      evalJoint(p);
      const ps = scale[p];
      const scaledT: Vec3 = [t[0] * ps[0], t[1] * ps[1], t[2] * ps[2]];
      pos[i] = vAdd(pos[p], quatRotateVec(rot[p], scaledT));
      rot[i] = quatNorm(quatMul(rot[p], q));
      scale[i] = [ps[0] * s[0], ps[1] * s[1], ps[2] * s[2]];
    } else {
      pos[i] = [...t];
      rot[i] = q;
      scale[i] = [...s];
    }
  };

  for (let i = 0; i < n; i++) evalJoint(i);
  return { pos, rot, scale };
}

export function computeRestFK(
  joints: PoseJoint[],
  parents: number[],
  restJoints?: RestJoint[],
): SkeletonFK {
  if (restJoints && restJoints.length === joints.length) {
    const asPose: PoseJoint[] = restJoints.map((r, i) => ({
      name: joints[i].name,
      translation: r.translation,
      rotation: r.rotation,
      scale: r.scale,
      rotationOffset: [0, 0, 0],
      translationOffset: [0, 0, 0],
    }));
    return computeSkeletonFK(asPose, parents, true);
  }
  return computeSkeletonFK(joints, parents, true);
}

/** Detect character up / right / forward axes in skeleton space from the rest pose. */
export function detectSkeletonBasis(
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  restJoints?: RestJoint[],
): SkeletonBasis {
  const rest = computeRestFK(joints, parents, restJoints);
  const pelvisPos = rest.pos[rig.pelvis];
  const topIdx = rig.head ?? rig.spine[rig.spine.length - 1] ?? rig.pelvis;
  let up: Vec3 = [0, 1, 0];
  if (topIdx !== rig.pelvis) {
    const rawUp = vSub(rest.pos[topIdx], pelvisPos);
    if (vLen(rawUp) > EPS) {
      // Snap to closest cardinal axis if nearly aligned (standard Y-up or Z-up)
      const n = vNorm(rawUp);
      const ay = Math.abs(n[1]), az = Math.abs(n[2]);
      if (az > 0.85) up = [0, 0, Math.sign(n[2]) || 1];
      else if (ay > 0.85) up = [0, Math.sign(n[1]) || 1, 0];
      else up = n;
    }
  }

  let right: Vec3 = [1, 0, 0];
  const lRef = rig.limbs.leftArm?.upper ?? rig.limbs.leftLeg?.upper;
  const rRef = rig.limbs.rightArm?.upper ?? rig.limbs.rightLeg?.upper;
  if (lRef !== undefined && rRef !== undefined) {
    // Character's anatomical right is from left side to right side
    const rawR = vSub(rest.pos[rRef], rest.pos[lRef]);
    const proj = vSub(rawR, vScale(up, vDot(rawR, up)));
    if (vLen(proj) > EPS) right = vNorm(proj);
  }

  // Right-handed: forward = right × up (if right=+X, up=+Y => forward=-Z; if right=-X, up=+Y => forward=+Z)
  // Better: check feet/toes to disambiguate forward direction!
  let forward = vNorm(vCross(up, right), [0, 0, 1]);
  const foot = rig.limbs.leftLeg?.end ?? rig.limbs.rightLeg?.end;
  const ball = rig.limbs.leftLeg?.tip ?? rig.limbs.rightLeg?.tip;
  if (foot !== undefined && ball !== null && ball !== undefined) {
    const toeDir = vSub(rest.pos[ball], rest.pos[foot]);
    const toeProj = vSub(toeDir, vScale(up, vDot(toeDir, up)));
    if (vLen(toeProj) > EPS && vDot(toeProj, forward) < 0) {
      forward = vScale(forward, -1);
    }
  }

  return { up, right, forward };
}

/** Set a joint's skeleton-space rotation directly, updating its local rotationOffset. */
export function setJointSkelRotation(
  joints: PoseJoint[],
  parents: number[],
  fk: SkeletonFK,
  idx: number,
  targetSkelRot: Quat,
): void {
  const p = parents[idx] ?? -1;
  const parentRot: Quat = p >= 0 && p < joints.length ? fk.rot[p] : [1, 0, 0, 0];
  const targetLocal = quatNorm(quatMul(quatConj(parentRot), targetSkelRot));
  joints[idx].rotationOffset = localQuatToOffset(joints[idx].rotation, targetLocal);
}

/** Apply an incremental skeleton-space rotation delta around joint `idx` (preserving base). */
export function applySkelDeltaRotation(
  joints: PoseJoint[],
  parents: number[],
  fk: SkeletonFK,
  idx: number,
  deltaSkelRot: Quat,
): void {
  const targetSkelRot = quatNorm(quatMul(deltaSkelRot, fk.rot[idx]));
  setJointSkelRotation(joints, parents, fk, idx, targetSkelRot);
}

/** Compute default pole vector in skeleton space for a limb (elbow behind, knee in front). */
export function computeDefaultPolePos(
  fk: SkeletonFK,
  limb: LimbChain,
  basis: SkeletonBasis,
): Vec3 {
  const pA = fk.pos[limb.upper];
  const pB = fk.pos[limb.lower];
  const pC = fk.pos[limb.end];
  const ac = vSub(pC, pA);
  const acLen = vLen(ac);
  const l1 = vLen(vSub(pB, pA));
  const l2 = vLen(vSub(pC, pB));
  const offsetDist = Math.max(0.15, (l1 + l2) * 0.45);

  const mid = vScale(vAdd(pA, pC), 0.5);
  if (acLen > EPS) {
    const acDir = vScale(ac, 1 / acLen);
    const ab = vSub(pB, pA);
    const proj = vAdd(pA, vScale(acDir, vDot(ab, acDir)));
    const bendVec = vSub(pB, proj);
    if (vLen(bendVec) > (l1 + l2) * 0.04) {
      return vAdd(mid, vScale(vNorm(bendVec), offsetDist));
    }
  }
  // Nearly straight: elbows bend backward, knees bend forward
  const hint = limb.kind === "leg" ? basis.forward : vScale(basis.forward, -1);
  return vAdd(mid, vScale(hint, offsetDist));
}

/**
 * Clamp a joint's parent-relative anatomical rotation from rest using exponential-map
 * projection onto an orthonormal basis (e1, e2, e3) in rest-pose skeleton space.
 * Limits are in degrees: [min, max] per axis.
 */
function clampJointAnatomical(
  joints: PoseJoint[],
  parents: number[],
  restFK: SkeletonFK,
  idx: number,
  e1: Vec3,
  lim1: [number, number],
  e2: Vec3,
  lim2: [number, number],
  e3: Vec3,
  lim3: [number, number],
): void {
  const curFK = computeSkeletonFK(joints, parents);
  const p = parents[idx] ?? -1;
  const qParentDelta: Quat =
    p >= 0 && p < joints.length ? quatNorm(quatMul(curFK.rot[p], quatConj(restFK.rot[p]))) : [1, 0, 0, 0];
  // R_cur_joint = qParentDelta * qAnat * R_rest_joint  =>  qAnat = conj(qParentDelta) * R_cur_joint * conj(R_rest_joint)
  const qAnat = quatNorm(quatMul(quatMul(quatConj(qParentDelta), curFK.rot[idx]), quatConj(restFK.rot[idx])));
  const { axis, rad } = quatToAxisAngle(qAnat);
  if (rad < 1e-6) return;

  const w = vScale(axis, rad);
  const c1 = vDot(w, e1);
  const c2 = vDot(w, e2);
  const c3 = vDot(w, e3);
  const k1 = clamp(c1, lim1[0] * DEG2RAD, lim1[1] * DEG2RAD);
  const k2 = clamp(c2, lim2[0] * DEG2RAD, lim2[1] * DEG2RAD);
  const k3 = clamp(c3, lim3[0] * DEG2RAD, lim3[1] * DEG2RAD);

  if (Math.abs(k1 - c1) < 1e-5 && Math.abs(k2 - c2) < 1e-5 && Math.abs(k3 - c3) < 1e-5) return;

  const wClamped = vAdd(vAdd(vScale(e1, k1), vScale(e2, k2)), vScale(e3, k3));
  const clampedRad = vLen(wClamped);
  const qClamped: Quat = clampedRad > 1e-6 ? quatFromAxisAngle(vScale(wClamped, 1 / clampedRad), clampedRad) : [1, 0, 0, 0];
  const targetSkelRot = quatNorm(quatMul(quatMul(qParentDelta, qClamped), restFK.rot[idx]));
  setJointSkelRotation(joints, parents, curFK, idx, targetSkelRot);
}

function clampClavicleRotation(
  joints: PoseJoint[], parents: number[], restFK: SkeletonFK,
  index: number, side: HandSide, basis: SkeletonBasis,
): void {
  const elevation: [number, number] = side === "R" ? [-10, 22] : [-22, 10];
  clampJointAnatomical(joints, parents, restFK, index,
    basis.forward, elevation, basis.up, [-18, 18], basis.right, [-12, 12]);
}

/**
 * Enforce natural anatomical bend, swing, and twist constraints on primary MetaHuman/humanoid bones.
 * Operates top-down in skeleton hierarchy order so child constraints use updated parent frames.
 */
export function clampPrimaryBoneConstraints(
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  basisOverride?: SkeletonBasis,
  solvedLimb?: LimbId | null,
  restJoints?: RestJoint[],
): void {
  const basis = basisOverride ?? detectSkeletonBasis(joints, parents, rig, restJoints);
  const restFK = computeRestFK(joints, parents, restJoints);
  // Orthonormal anatomical axes in rest skeleton space:
  // eRight = character right, eUp = character up, eFwd = character forward
  const eRight = basis.right;
  const eUp = basis.up;
  const eFwd = basis.forward;

  // Spine segments (distributed natural total range: bend [-30, +55], twist [-45, +45], side [-35, +35])
  if (rig.spine.length > 0) {
    const n = rig.spine.length;
    const minBend = -35 / n;
    const maxBend = 60 / n;
    const maxTwist = 50 / n;
    const maxSide = 40 / n;
    for (const sIdx of rig.spine) {
      clampJointAnatomical(
        joints,
        parents,
        restFK,
        sIdx,
        eRight,
        [minBend, maxBend],
        eUp,
        [-maxTwist, maxTwist],
        eFwd,
        [-maxSide, maxSide],
      );
    }
  }

  // Neck & Head
  const headChain = [...rig.neck, ...(rig.head !== null ? [rig.head] : [])];
  if (headChain.length > 0) {
    const n = headChain.length;
    for (const hIdx of headChain) {
      clampJointAnatomical(
        joints,
        parents,
        restFK,
        hIdx,
        eRight,
        [-48 / n, 48 / n],
        eUp,
        [-68 / n, 68 / n],
        eFwd,
        [-38 / n, 38 / n],
      );
    }
  }

  // Clavicles
  if (rig.clavicleL !== null) clampClavicleRotation(joints, parents, restFK, rig.clavicleL, "L", basis);
  if (rig.clavicleR !== null) clampClavicleRotation(joints, parents, restFK, rig.clavicleR, "R", basis);

  // Arms: upperarm (shoulder), lowerarm (elbow hinge), hand (wrist)
  for (const limb of [rig.limbs.leftArm, rig.limbs.rightArm]) {
    if (!limb || limb.id === solvedLimb) continue;
    clampUpperLimb(joints, parents, restFK, limb, basis);
    const sideSign = limb.side === "R" ? 1 : -1;
    const armAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eRight, sideSign));
    // Elbow hinge: flexion axis bends forearm forward/inward (never hyper-extends backward!)
    const foreAxis = vNorm(vSub(restFK.pos[limb.end], restFK.pos[limb.lower]), armAxis);
    const elbowHinge = vNorm(vCross(foreAxis, eFwd), eUp);
    const elbowLateral = vNorm(vCross(elbowHinge, foreAxis), eFwd);
    clampJointAnatomical(
      joints,
      parents,
      restFK,
      limb.lower,
      elbowHinge,
      [-2, 145],
      elbowLateral,
      [-6, 6],
      foreAxis,
      [-85, 85],
    );
    clampWrist(joints, parents, restFK, limb, basis);
  }

  // Legs: thigh (hip), calf (knee hinge), foot (ankle), toes (ball)
  for (const limb of [rig.limbs.leftLeg, rig.limbs.rightLeg]) {
    if (!limb || limb.id === solvedLimb) continue;
    clampUpperLimb(joints, parents, restFK, limb, basis);
    const legAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eUp, -1));
    // Knee hinge: calf bends BACKWARD (toward -eFwd), never forward past straight!
    const calfAxis = vNorm(vSub(restFK.pos[limb.end], restFK.pos[limb.lower]), legAxis);
    const kneeFlexAxis = vNorm(vCross(calfAxis, vScale(eFwd, -1)), vScale(eRight, -1));
    const kneeLatAxis = vNorm(vCross(kneeFlexAxis, calfAxis), eFwd);
    clampJointAnatomical(
      joints,
      parents,
      restFK,
      limb.lower,
      kneeFlexAxis,
      [-2, 145],
      kneeLatAxis,
      [-6, 6],
      calfAxis,
      [-12, 12],
    );
    clampAnkleAndToe(joints, parents, restFK, limb, basis);
  }

  // Fingers (L & R): MCP knuckle cone + strict PIP/DIP hinge limits
  for (const side of ["L", "R"] as const) {
    const handIdx = side === "L" ? rig.limbs.leftArm?.end : rig.limbs.rightArm?.end;
    if (handIdx === undefined) continue;
    const chains = rig.fingers[side];
    const handPos = restFK.pos[handIdx];
    const idxRoot = chains.index[0];
    const pnkRoot = chains.pinky[0];
    let palmNormal: Vec3 = vScale(eUp, -1);
    if (idxRoot !== undefined && pnkRoot !== undefined) {
      const vIdx = vSub(restFK.pos[idxRoot], handPos);
      const vPnk = vSub(restFK.pos[pnkRoot], handPos);
      palmNormal = vNorm(side === "L" ? vCross(vIdx, vPnk) : vCross(vPnk, vIdx), palmNormal);
      if (vDot(palmNormal, eUp) > 0.25) palmNormal = vScale(palmNormal, -1);
    }
    for (const fname of ["thumb", "index", "middle", "ring", "pinky"] as const) {
      const chain = chains[fname];
      for (let k = 0; k < chain.length; k++) {
        const jIdx = chain[k];
        const nextIdx = chain[k + 1];
        let boneDir: Vec3;
        if (nextIdx !== undefined) boneDir = vNorm(vSub(restFK.pos[nextIdx], restFK.pos[jIdx]));
        else if (k > 0) boneDir = vNorm(vSub(restFK.pos[jIdx], restFK.pos[chain[k - 1]]));
        else boneDir = vNorm(vSub(restFK.pos[jIdx], handPos));
        const curlAxis = vNorm(vCross(boneDir, palmNormal), eFwd);
        const spreadAxis = vNorm(vCross(curlAxis, boneDir), palmNormal);
        if (k === 0) {
          const isThumb = fname === "thumb";
          clampJointAnatomical(
            joints,
            parents,
            restFK,
            jIdx,
            curlAxis,
            isThumb ? [-35, 65] : [-20, 95],
            spreadAxis,
            isThumb ? [-45, 45] : [-22, 22],
            boneDir,
            isThumb ? [-30, 30] : [-10, 10],
          );
        } else {
          clampJointAnatomical(
            joints,
            parents,
            restFK,
            jIdx,
            curlAxis,
            [-5, k === 1 ? 105 : 85],
            spreadAxis,
            [-4, 4],
            boneDir,
            [-4, 4],
          );
        }
      }
    }
  }
}

function clampUpperLimb(
  joints: PoseJoint[],
  parents: number[],
  restFK: SkeletonFK,
  limb: LimbChain,
  basis: SkeletonBasis,
): void {
  const eRight = basis.right;
  const eUp = basis.up;
  const eFwd = basis.forward;
  const sideSign = limb.side === "R" ? 1 : -1;
  if (limb.kind === "arm") {
    const armAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eRight, sideSign));
    // Positive angle around armHoriAxis swings arm FORWARD (+eFwd); negative swings BACKWARD
    const armHoriAxis = vNorm(vCross(armAxis, eFwd), eUp);
    // Positive angle around armElevAxis swings arm UPWARD (+eUp); negative lowers toward ribs
    const armElevAxis = vNorm(vCross(armAxis, eUp), eFwd);
    // Orthogonalize armElevAxis against armHoriAxis and armAxis
    const armElevOrtho = vNorm(vCross(armAxis, armHoriAxis), armElevAxis);
    const elevSign = vDot(armElevOrtho, armElevAxis) >= 0 ? 1 : -1;
    const elevMin = elevSign > 0 ? -65 : -155;
    const elevMax = elevSign > 0 ? 155 : 65;
    clampJointAnatomical(
      joints,
      parents,
      restFK,
      limb.upper,
      armHoriAxis,
      [-55, 135],
      armElevOrtho,
      [elevMin, elevMax],
      armAxis,
      [-75, 75],
    );
  } else {
    const legAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eUp, -1));
    const hipFlexAxis = vNorm(vCross(legAxis, eFwd), eRight);
    const hipAbdAxis = vNorm(vCross(hipFlexAxis, legAxis), eFwd);
    const abdMin = sideSign > 0 ? -25 : -55;
    const abdMax = sideSign > 0 ? 55 : 25;
    clampJointAnatomical(
      joints,
      parents,
      restFK,
      limb.upper,
      hipFlexAxis,
      [-38, 125],
      hipAbdAxis,
      [abdMin, abdMax],
      legAxis,
      [-35, 35],
    );
  }
}

function clampWrist(
  joints: PoseJoint[],
  parents: number[],
  restFK: SkeletonFK,
  limb: LimbChain,
  basis: SkeletonBasis,
): void {
  const eRight = basis.right;
  const eUp = basis.up;
  const eFwd = basis.forward;
  const sideSign = limb.side === "R" ? 1 : -1;
  const armAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eRight, sideSign));
  const foreAxis = vNorm(vSub(restFK.pos[limb.end], restFK.pos[limb.lower]), armAxis);
  const elbowHinge = vNorm(vCross(foreAxis, eFwd), eUp);
  const elbowLateral = vNorm(vCross(elbowHinge, foreAxis), eFwd);
  clampJointAnatomical(
    joints,
    parents,
    restFK,
    limb.end,
    elbowHinge,
    [-75, 75],
    elbowLateral,
    [-35, 35],
    foreAxis,
    [-25, 25],
  );
}

function clampAnkleAndToe(
  joints: PoseJoint[],
  parents: number[],
  restFK: SkeletonFK,
  limb: LimbChain,
  basis: SkeletonBasis,
): void {
  const eRight = basis.right;
  const eUp = basis.up;
  const eFwd = basis.forward;
  const legAxis = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vScale(eUp, -1));
  const calfAxis = vNorm(vSub(restFK.pos[limb.end], restFK.pos[limb.lower]), legAxis);
  const kneeFlexAxis = vNorm(vCross(calfAxis, vScale(eFwd, -1)), vScale(eRight, -1));
  const kneeLatAxis = vNorm(vCross(kneeFlexAxis, calfAxis), eFwd);

  // Ankle bend limits: asymmetric dorsiflexion (toes up: -22°) vs plantarflexion (toes down: +45°)
  clampJointAnatomical(
    joints,
    parents,
    restFK,
    limb.end,
    kneeFlexAxis,
    [-22, 45],
    kneeLatAxis,
    [-18, 18],
    calfAxis,
    [-18, 18],
  );

  // Toes (ball_l / ball_r): bend up (+65°) / curl down (-45°)
  if (limb.tip !== null) {
    const toeDirRaw = vSub(restFK.pos[limb.tip], restFK.pos[limb.end]);
    const toeDirProj = vSub(toeDirRaw, vScale(eUp, vDot(toeDirRaw, eUp)));
    const toeFwd = vLen(toeDirProj) > EPS ? vNorm(toeDirProj) : eFwd;
    const toeBendAxis = vNorm(vCross(toeFwd, eUp), vScale(eRight, -1));
    const toeUpAxis = vNorm(vCross(toeBendAxis, toeFwd), eUp);
    clampJointAnatomical(
      joints,
      parents,
      restFK,
      limb.tip,
      toeBendAxis,
      [-45, 65],
      toeUpAxis,
      [-12, 12],
      toeFwd,
      [-10, 10],
    );
  }
}

/**
 * Solve leg 2-bone IK from the Toes (ball_l / ball_r) with anatomical ankle bend limits.
 * Computes the ankle position from targetToePos (optionally pivoting the heel upward around
 * the toes by `heelLiftDeg`), solves thigh->calf->foot IK, clamps ankle limits, and keeps
 * the toes anchored at targetToePos.
 */
export function solveLegIKFromToes(
  joints: PoseJoint[],
  parents: number[],
  limb: LimbChain,
  targetToePos: Vec3,
  basis: SkeletonBasis,
  options?: {
    polePos?: Vec3;
    keepFootRot?: Quat | null;
    keepToeRot?: Quat | null;
    heelLiftDeg?: number;
    constraints?: boolean;
    restJoints?: RestJoint[];
  },
): void {
  const useConstraints = options?.constraints !== false;
  if (limb.tip === null) {
    solveTwoBoneIK(joints, parents, limb, targetToePos, basis, {
      polePos: options?.polePos,
      keepEndRot: options?.keepFootRot,
      constraints: useConstraints,
      restJoints: options?.restJoints,
    });
    return;
  }

  const restFK = computeRestFK(joints, parents, options?.restJoints);
  const fk0 = computeSkeletonFK(joints, parents);
  const footRotBase = options?.keepFootRot ?? fk0.rot[limb.end];
  const toeRotBase = options?.keepToeRot ?? fk0.rot[limb.tip];

  // Rest offset from ankle (foot) to toes (ball) rotated into desired foot orientation
  const footToToeRest = vSub(restFK.pos[limb.tip], restFK.pos[limb.end]);
  const footDeltaRest = quatNorm(quatMul(footRotBase, quatConj(restFK.rot[limb.end])));
  let desiredFootRot = footRotBase;
  let footToToe = quatRotateVec(footDeltaRest, footToToeRest);

  const heelLiftDeg = options?.heelLiftDeg ?? 0;
  if (Math.abs(heelLiftDeg) > 1e-4) {
    const toeDirProj = vSub(footToToe, vScale(basis.up, vDot(footToToe, basis.up)));
    const toeFwd = vLen(toeDirProj) > EPS ? vNorm(toeDirProj) : basis.forward;
    // Positive heelLiftDeg pitches heel UP around ball (toeFwd × up, negative angle lifts ankle upward)
    const liftAxis = vNorm(vCross(toeFwd, basis.up), vScale(basis.right, -1));
    const qLift = quatFromAxisAngle(liftAxis, -clamp(heelLiftDeg, 0, 65) * DEG2RAD);
    desiredFootRot = quatNorm(quatMul(qLift, footRotBase));
    footToToe = quatRotateVec(qLift, footToToe);
  }

  // Desired ankle position so that `ball` lands at `targetToePos`
  let targetAnklePos = vSub(targetToePos, footToToe);

  solveTwoBoneIK(joints, parents, limb, targetAnklePos, basis, {
    polePos: options?.polePos,
    keepEndRot: desiredFootRot,
    constraints: useConstraints,
    restJoints: options?.restJoints,
  });

  if (useConstraints) {
    clampAnkleAndToe(joints, parents, restFK, limb, basis);
  }

  // If ankle clamping shifted the toe away from targetToePos, iterate a few compensating solves
  // so the toes stay planted at targetToePos while the ankle strictly respects its bend limits.
  for (let iter = 0; iter < 3; iter++) {
    const fk1 = computeSkeletonFK(joints, parents);
    const toeErr = vSub(targetToePos, fk1.pos[limb.tip]);
    if (vLen(toeErr) <= 5e-4) break;
    targetAnklePos = vAdd(fk1.pos[limb.end], toeErr);
    const clampedFootRot = fk1.rot[limb.end];
    solveTwoBoneIK(joints, parents, limb, targetAnklePos, basis, {
      polePos: options?.polePos,
      keepEndRot: clampedFootRot,
      constraints: useConstraints,
      restJoints: options?.restJoints,
    });
    if (useConstraints) {
      clampAnkleAndToe(joints, parents, restFK, limb, basis);
    }
  }

  // Counter-rotate toes (ball) to keep toes aligned with ground / keepToeRot (within toe limits)
  if (toeRotBase) {
    const fk2 = computeSkeletonFK(joints, parents);
    setJointSkelRotation(joints, parents, fk2, limb.tip, toeRotBase);
    if (useConstraints) {
      clampAnkleAndToe(joints, parents, restFK, limb, basis);
    }
  }
}

function twoBoneReach(l1: number, l2: number, constraints: boolean): [number, number] {
  const max = l1 + l2;
  const geometricMin = Math.max(Math.abs(l1 - l2), max * 1e-6);
  const bendLimit = 145 * DEG2RAD;
  const naturalMin = Math.sqrt(Math.max(0, l1 * l1 + l2 * l2 - 2 * l1 * l2 * Math.cos(Math.PI - bendLimit)));
  return [constraints ? Math.max(geometricMin, naturalMin) : geometricMin, max];
}

/**
 * Analytical 2-bone IK solver in skeleton space.
 * Modifies `joints[limb.upper]`, `joints[limb.lower]`, and optionally `joints[limb.end]` in-place.
 */
export function solveTwoBoneIK(
  joints: PoseJoint[],
  parents: number[],
  limb: LimbChain,
  targetPos: Vec3,
  basis: SkeletonBasis,
  options?: { polePos?: Vec3; keepEndRot?: Quat | null; constraints?: boolean; restJoints?: RestJoint[] },
): void {
  const fk0 = computeSkeletonFK(joints, parents);
  const pA = fk0.pos[limb.upper];
  const pB = fk0.pos[limb.lower];
  const pC = fk0.pos[limb.end];

  const vAB = vSub(pB, pA);
  const vBC = vSub(pC, pB);
  const l1 = vLen(vAB);
  const l2 = vLen(vBC);
  if (l1 < EPS || l2 < EPS) return;
  if (!options?.polePos && vLen(vSub(targetPos, pC)) <= (l1 + l2) * 1e-6) {
    if (options?.keepEndRot) setJointSkelRotation(joints, parents, fk0, limb.end, options.keepEndRot);
    return;
  }

  const useConstraints = options?.constraints !== false;
  const polePos = options?.polePos ?? computeDefaultPolePos(fk0, limb, basis);
  const toTarget = vSub(targetPos, pA);
  const rawDist = vLen(toTarget);
  const [minDist, maxDist] = twoBoneReach(l1, l2, useConstraints);
  const dist = clamp(rawDist, minDist, maxDist);
  const dirT = rawDist > EPS ? vScale(toTarget, 1 / rawDist) : vNorm(vSub(pC, pA), [0, -1, 0]);

  // Law of cosines for angle at upper joint between target direction and upper bone
  const cosAngleA = clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1);
  const angleA = Math.acos(cosAngleA);

  // Bend direction in plane of dirT and (polePos - pA)
  const toPole = vSub(polePos, pA);
  let bendDir = vSub(toPole, vScale(dirT, vDot(toPole, dirT)));
  if (vLen(bendDir) < EPS) {
    const fallback = limb.kind === "leg" ? basis.forward : vScale(basis.forward, -1);
    bendDir = vSub(fallback, vScale(dirT, vDot(fallback, dirT)));
    if (vLen(bendDir) < EPS) bendDir = vCross(dirT, basis.right);
  }
  bendDir = vNorm(bendDir);

  // Prevent knee inversion whenever natural constraints are enabled
  const restFK = computeRestFK(joints, parents, options?.restJoints);
  if (useConstraints && limb.kind === "leg") {
    const pParent = parents[limb.upper] ?? -1;
    const qPelvisDelta: Quat =
      pParent >= 0 && pParent < joints.length
        ? quatNorm(quatMul(fk0.rot[pParent], quatConj(restFK.rot[pParent])))
        : [1, 0, 0, 0];
    const posedFwd = quatRotateVec(qPelvisDelta, basis.forward);
    if (vDot(bendDir, posedFwd) < 0.05) {
      const fwdProj = vSub(posedFwd, vScale(dirT, vDot(posedFwd, dirT)));
      if (vLen(fwdProj) > EPS) bendDir = vNorm(fwdProj);
    }
  }

  // Desired elbow/knee position
  const desiredB = vAdd(
    pA,
    vAdd(vScale(dirT, Math.cos(angleA) * l1), vScale(bendDir, Math.sin(angleA) * l1)),
  );
  const desiredABDir = vNorm(vSub(desiredB, pA));
  const desiredBCDir = vNorm(vSub(vAdd(pA, vScale(dirT, dist)), desiredB));

  // Step 1: Compute upper joint rotation from its zero-twist rest frame in the current parent
  // so nearly-straight rest poses never introduce 180° "candy-wrapper" twist at the shoulder/hip.
  const pUpper = parents[limb.upper] ?? -1;
  const qParentDelta: Quat =
    pUpper >= 0 && pUpper < joints.length
      ? quatNorm(quatMul(fk0.rot[pUpper], quatConj(restFK.rot[pUpper])))
      : [1, 0, 0, 0];
  const baseUpperRot = quatNorm(quatMul(qParentDelta, restFK.rot[limb.upper]));
  const restABDir = vNorm(vSub(restFK.pos[limb.lower], restFK.pos[limb.upper]), vAB);
  const restABInParent = quatRotateVec(qParentDelta, restABDir);
  const qSwingUpper = quatFromTwoVectors(restABInParent, desiredABDir);
  const rotUpperZeroTwist = quatNorm(quatMul(qSwingUpper, baseUpperRot));

  // Align the limb's natural bend plane (forward for elbow, backward for knee) with wantBend,
  // clamping axial roll to natural anatomical twist limits so shoulders/hips never pinch.
  const naturalBendAxis = limb.kind === "leg" ? vScale(basis.forward, -1) : basis.forward;
  const restBendRef = vNorm(
    vSub(naturalBendAxis, vScale(restABDir, vDot(naturalBendAxis, restABDir))),
    basis.up,
  );
  const swungBendRef = quatRotateVec(qSwingUpper, quatRotateVec(qParentDelta, restBendRef));
  const curBend = vSub(swungBendRef, vScale(desiredABDir, vDot(swungBendRef, desiredABDir)));
  const wantBend = vSub(desiredBCDir, vScale(desiredABDir, vDot(desiredBCDir, desiredABDir)));
  let qTwistUpper: Quat = [1, 0, 0, 0];
  if (vLen(curBend) > EPS && vLen(wantBend) > EPS) {
    const cb = vNorm(curBend);
    const wb = vNorm(wantBend);
    const cosT = clamp(vDot(cb, wb), -1, 1);
    const sinT = vDot(vCross(cb, wb), desiredABDir);
    let twistRad = Math.atan2(sinT, cosT);
    if (useConstraints) {
      const maxTwistRad = (limb.kind === "leg" ? 40 : 75) * DEG2RAD;
      twistRad = clamp(twistRad, -maxTwistRad, maxTwistRad);
    }
    qTwistUpper = quatFromAxisAngle(desiredABDir, twistRad);
  }

  const finalUpperRot = quatNorm(quatMul(qTwistUpper, rotUpperZeroTwist));
  setJointSkelRotation(joints, parents, fk0, limb.upper, finalUpperRot);
  if (useConstraints) {
    clampUpperLimb(joints, parents, restFK, limb, basis);
  }

  // Step 2: Recompute FK for lower joint from zero-twist rest frame.
  // With natural constraints enabled, enforce a strict 1-DOF anatomical hinge on the elbow/knee
  // so it can never bend sideways or hyper-extend backward.
  const fk1 = computeSkeletonFK(joints, parents);
  const qUpperDelta = quatNorm(quatMul(fk1.rot[limb.upper], quatConj(restFK.rot[limb.upper])));
  const baseLowerRot = quatNorm(quatMul(qUpperDelta, restFK.rot[limb.lower]));
  const restBCDir = vNorm(vSub(restFK.pos[limb.end], restFK.pos[limb.lower]), vBC);
  const restBCInUpper = quatRotateVec(qUpperDelta, restBCDir);
  let finalLowerRot: Quat;
  if (useConstraints) {
    const actualABDir = vNorm(vSub(fk1.pos[limb.lower], fk1.pos[limb.upper]), desiredABDir);
    const rawFlexDir = quatRotateVec(qUpperDelta, restBendRef);
    const hingeFlexDir = vNorm(
      vSub(rawFlexDir, vScale(actualABDir, vDot(rawFlexDir, actualABDir))),
      basis.forward,
    );
    const hingeAxis = vNorm(vCross(actualABDir, hingeFlexDir), basis.up);
    const cosAngleB = clamp((l1 * l1 + l2 * l2 - dist * dist) / (2 * l1 * l2), -1, 1);
    const bendAngle = clamp(Math.PI - Math.acos(cosAngleB), 0, 145 * DEG2RAD);
    const restBendAngle = Math.atan2(vDot(restBCInUpper, hingeFlexDir), vDot(restBCInUpper, actualABDir));
    const qHinge = quatFromAxisAngle(hingeAxis, bendAngle - restBendAngle);
    finalLowerRot = quatNorm(quatMul(qHinge, baseLowerRot));
  } else {
    const qSwingLower = quatFromTwoVectors(restBCInUpper, desiredBCDir);
    finalLowerRot = quatNorm(quatMul(qSwingLower, baseLowerRot));
  }
  setJointSkelRotation(joints, parents, fk1, limb.lower, finalLowerRot);

  // Step 3: Optionally preserve end-effector world/skeleton rotation (e.g. pinned foot flat on ground)
  if (options?.keepEndRot) {
    const fk2 = computeSkeletonFK(joints, parents);
    setJointSkelRotation(joints, parents, fk2, limb.end, options.keepEndRot);
  }
  if (useConstraints && limb.kind === "arm") {
    clampWrist(joints, parents, restFK, limb, basis);
  }

}

export type ControlHandleId =
  | "pelvis"
  | "chest"
  | "head"
  | "leftShoulder"
  | "rightShoulder"
  | "leftHand"
  | "rightHand"
  | "leftFoot"
  | "rightFoot"
  | "leftToe"
  | "rightToe"
  | "leftElbowPole"
  | "rightElbowPole"
  | "leftKneePole"
  | "rightKneePole";

function limbForHandle(handle: ControlHandleId): LimbId | null {
  switch (handle) {
    case "leftHand":
    case "leftElbowPole":
      return "leftArm";
    case "rightHand":
    case "rightElbowPole":
      return "rightArm";
    case "leftFoot":
    case "leftToe":
    case "leftKneePole":
      return "leftLeg";
    case "rightFoot":
    case "rightToe":
    case "rightKneePole":
      return "rightLeg";
    default:
      return null;
  }
}

/**
 * Full-body IK solver for dragging a control handle in skeleton space.
 * Starts from `startJoints` (captured at pointer-down) so dragging is deterministic and never drifts.
 */
export function solveFullBodyHandleDrag(
  startJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  handle: ControlHandleId,
  targetSkelPos: Vec3,
  options: RigFollowOptions,
): PoseJoint[] {
  const joints = cloneJoints(startJoints);
  const restJoints = options.restJoints;
  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const fk0 = computeSkeletonFK(joints, parents);
  if (handle === "leftShoulder" || handle === "rightShoulder") {
    const left = handle === "leftShoulder";
    const arm = left ? rig.limbs.leftArm : rig.limbs.rightArm;
    if (arm?.clavicle == null) return startJoints;
    const pivot = fk0.pos[arm.clavicle];
    const current = vSub(fk0.pos[arm.upper], pivot);
    const target = vSub(targetSkelPos, pivot);
    if (vLen(current) < EPS || vLen(target) < EPS) return startJoints;
    const delta = quatFromTwoVectors(current, target);
    if (quatToAxisAngle(delta).rad < EPS) return startJoints;
    applySkelDeltaRotation(joints, parents, fk0, arm.clavicle, delta);
    if (options.constraints !== false) {
      clampClavicleRotation(joints, parents, computeRestFK(startJoints, parents, restJoints), arm.clavicle, arm.side, basis);
    }
    // The shoulder owns its goal, and the wrist keeps its drag-start transform.
    const startRotation = fk0.rot[arm.clavicle];
    const posedRotation = computeSkeletonFK(joints, parents).rot[arm.clavicle];
    const { axis, rad } = quatToAxisAngle(quatMul(posedRotation, quatConj(startRotation)));
    if (rad < EPS) return startJoints;
    const wrist = fk0.pos[arm.end];
    const l1 = vLen(vSub(fk0.pos[arm.lower], fk0.pos[arm.upper]));
    const l2 = vLen(vSub(wrist, fk0.pos[arm.lower]));
    if (l1 < EPS || l2 < EPS) return startJoints;
    const [naturalMin, max] = twoBoneReach(l1, l2, options.constraints !== false);
    const startDistance = vLen(vSub(wrist, fk0.pos[arm.upper]));
    const min = Math.min(startDistance, naturalMin);
    const inReach = (angle: number) => {
      const shoulder = vAdd(pivot, quatRotateVec(quatFromAxisAngle(axis, angle), current));
      const distance = vLen(vSub(wrist, shoulder));
      return distance >= min - max * 1e-8 && distance <= max * (1 + 1e-8);
    };
    if (!inReach(rad)) {
      let low = 0;
      let high = rad;
      for (let step = 0; step < 14; step++) {
        const mid = (low + high) / 2;
        if (inReach(mid)) low = mid;
        else high = mid;
      }
      if (low < 1e-5) return startJoints;
      setJointSkelRotation(joints, parents, fk0, arm.clavicle,
        quatMul(quatFromAxisAngle(axis, low), startRotation));
    }
    solveTwoBoneIK(joints, parents, arm, wrist, basis, {
      polePos: options.poleOverrides?.[arm.id] ?? computeDefaultPolePos(fk0, arm, basis),
      keepEndRot: fk0.rot[arm.end],
      constraints: options.constraints !== false && startDistance >= naturalMin,
    });
    return joints;
  }

  // Capture pinned limb end positions & orientations at drag start
  const pinnedTargets: Partial<Record<LimbId, { pos: Vec3; rot: Quat }>> = {};
  const pinMap: Array<[LimbId, boolean]> = [
    ["leftLeg", options.pins.leftFoot],
    ["rightLeg", options.pins.rightFoot],
    ["leftArm", options.pins.leftHand],
    ["rightArm", options.pins.rightHand],
  ];
  const draggedLimbId = limbForHandle(handle);
  const draggedLimb = draggedLimbId ? rig.limbs[draggedLimbId] : undefined;
  if (draggedLimb && !handle.endsWith("Pole")) {
    const reach = vLen(vSub(fk0.pos[draggedLimb.lower], fk0.pos[draggedLimb.upper]))
      + vLen(vSub(fk0.pos[draggedLimb.end], fk0.pos[draggedLimb.lower]));
    if (vLen(vSub(targetSkelPos, fk0.pos[draggedLimb.end])) <= reach * 1e-6) return startJoints;
  }
  for (const [id, isPinned] of pinMap) {
    if (isPinned && id !== draggedLimbId && rig.limbs[id]) {
      const endIdx = rig.limbs[id]!.end;
      pinnedTargets[id] = { pos: fk0.pos[endIdx], rot: fk0.rot[endIdx] };
    }
  }

  const pinHead = Boolean(options.pins.head && handle !== "head" && rig.head !== null);
  const pinnedHeadRot: Quat | null = pinHead && rig.head !== null ? fk0.rot[rig.head] : null;
  const pinnedHeadPos: Vec3 | null = pinHead && rig.head !== null ? fk0.pos[rig.head] : null;
  const pinPelvis = Boolean(options.pins.pelvis && handle !== "pelvis");

  const strength = options.followThrough ? clamp(options.followStrength, 0, 1) : 0;
  const useConstraints = options.constraints !== false;

  if (handle === "pelvis") {
    let clampedTarget = targetSkelPos;
    // Respect spatial pins so dragging pelvis cannot stretch the spine or legs past rigid bone reach
    if (pinHead && pinnedHeadPos) {
      const spineLen = vLen(vSub(fk0.pos[rig.head!], fk0.pos[rig.pelvis]));
      const fromHead = vSub(clampedTarget, pinnedHeadPos);
      const d = vLen(fromHead);
      if (spineLen > EPS && d > spineLen * 0.999) {
        clampedTarget = vAdd(pinnedHeadPos, vScale(fromHead, (spineLen * 0.999) / d));
      }
    }
    for (const legId of ["leftLeg", "rightLeg"] as const) {
      const pinned = pinnedTargets[legId];
      const leg = rig.limbs[legId];
      if (!pinned || !leg) continue;
      const legReach =
        vLen(vSub(fk0.pos[leg.lower], fk0.pos[leg.upper])) +
        vLen(vSub(fk0.pos[leg.end], fk0.pos[leg.lower]));
      const hipOffset = vSub(fk0.pos[leg.upper], fk0.pos[rig.pelvis]);
      const anchor = leg.tip !== null ? fk0.pos[leg.tip] : pinned.pos;
      const nextHip = vAdd(clampedTarget, hipOffset);
      const fromAnchor = vSub(nextHip, anchor);
      const d = vLen(fromAnchor);
      const maxHipDist = legReach + (leg.tip !== null ? vLen(vSub(fk0.pos[leg.tip], fk0.pos[leg.end])) : 0);
      if (d > maxHipDist * 0.995 && d > EPS) {
        const clampedHip = vAdd(anchor, vScale(fromAnchor, (maxHipDist * 0.995) / d));
        clampedTarget = vSub(clampedHip, hipOffset);
      }
    }
    const delta = vSub(clampedTarget, fk0.pos[rig.pelvis]);
    // Convert skeleton-space delta to pelvis parent local space
    const pParent = parents[rig.pelvis] ?? -1;
    const parentRot: Quat = pParent >= 0 ? fk0.rot[pParent] : [1, 0, 0, 0];
    const parentScale: Vec3 = pParent >= 0 ? fk0.scale[pParent] : [1, 1, 1];
    const localDelta = quatRotateVec(quatConj(parentRot), delta);
    joints[rig.pelvis].translationOffset = [
      joints[rig.pelvis].translationOffset[0] + localDelta[0] / (Math.abs(parentScale[0]) > EPS ? parentScale[0] : 1),
      joints[rig.pelvis].translationOffset[1] + localDelta[1] / (Math.abs(parentScale[1]) > EPS ? parentScale[1] : 1),
      joints[rig.pelvis].translationOffset[2] + localDelta[2] / (Math.abs(parentScale[2]) > EPS ? parentScale[2] : 1),
    ];
  } else if (handle === "leftHand" || handle === "rightHand") {
    const limb = rig.limbs[handle === "leftHand" ? "leftArm" : "rightArm"];
    if (limb) {
      const pShoulder = fk0.pos[limb.upper];
      const pHand = fk0.pos[limb.end];
      const armReach = vLen(vSub(fk0.pos[limb.lower], pShoulder)) + vLen(vSub(pHand, fk0.pos[limb.lower]));
      const pullVec = vSub(targetSkelPos, pHand);
      const toTarget = vSub(targetSkelPos, pShoulder);
      const targetDist = vLen(toTarget);

      if (strength > 0 && armReach > EPS) {
        // Engagement ramps from gentle follow-through inside reach to strong follow-through beyond reach
        const reachRatio = targetDist / armReach;
        const engage = clamp(strength * (0.22 + 0.78 * clamp((reachRatio - 0.55) / 0.65, 0, 1)), 0, 1);

        // 1. Clavicle follow-through (subtle shoulder reach/shrug, max ~18 deg)
        if (limb.clavicle !== null) {
          const fkNow = computeSkeletonFK(joints, parents);
          const curDir = vNorm(vSub(fkNow.pos[limb.upper], fkNow.pos[limb.clavicle]));
          const wantDir = vNorm(vSub(targetSkelPos, fkNow.pos[limb.clavicle]));
          const qClav = quatClampAngle(quatFromTwoVectors(curDir, wantDir), 18 * DEG2RAD * engage);
          applySkelDeltaRotation(joints, parents, fkNow, limb.clavicle, qClav);
        }

        // 2. Spine bend + twist follow-through distributed across spine_01..spine_05
        if (rig.spine.length > 0) {
          const weights = rig.spine.map((_, idx) => idx + 1);
          const wSum = weights.reduce((a, b) => a + b, 0);
          for (let s = 0; s < rig.spine.length; s++) {
            const sIdx = rig.spine[s];
            const fkNow = computeSkeletonFK(joints, parents);
            const curDir = vNorm(vSub(fkNow.pos[limb.upper], fkNow.pos[sIdx]));
            const wantDir = vNorm(vSub(vAdd(fkNow.pos[limb.upper], pullVec), fkNow.pos[sIdx]));
            const share = (weights[s] / wSum) * engage * 0.65;
            const maxSegRad = (34 * DEG2RAD) * (weights[s] / wSum);
            const qRaw = quatFromTwoVectors(curDir, wantDir);
            const { axis, rad } = quatToAxisAngle(qRaw);
            const qSeg = quatFromAxisAngle(axis, clamp(rad * share, -maxSegRad, maxSegRad));
            applySkelDeltaRotation(joints, parents, fkNow, sIdx, qSeg);
          }
        }

        // 3. Pelvis shift when pulling past comfortable reach (skipped when pelvis is pinned)
        if (reachRatio > 0.92 && !pinPelvis) {
          const fkNow = computeSkeletonFK(joints, parents);
          const remaining = vSub(targetSkelPos, fkNow.pos[limb.upper]);
          const remDist = vLen(remaining);
          if (remDist > armReach * 0.95) {
            const excess = (remDist - armReach * 0.95) * strength * 0.75;
            const shiftDir = vNorm(remaining);
            const maxShift = armReach * 0.45;
            let shift = vScale(shiftDir, Math.min(excess, maxShift));
            // Keep pelvis within leg reach of any pinned feet so feet never lift off the ground
            for (const legId of ["leftLeg", "rightLeg"] as const) {
              const pinned = pinnedTargets[legId];
              const leg = rig.limbs[legId];
              if (!pinned || !leg) continue;
              const legReach =
                vLen(vSub(fkNow.pos[leg.lower], fkNow.pos[leg.upper])) +
                vLen(vSub(fkNow.pos[leg.end], fkNow.pos[leg.lower]));
              const nextHip = vAdd(fkNow.pos[leg.upper], shift);
              const fromFoot = vSub(nextHip, pinned.pos);
              const d = vLen(fromFoot);
              if (d > legReach * 0.995 && d > EPS) {
                const clampedHip = vAdd(pinned.pos, vScale(fromFoot, (legReach * 0.995) / d));
                shift = vSub(clampedHip, fkNow.pos[leg.upper]);
              }
            }
            const pParent = parents[rig.pelvis] ?? -1;
            const parentRot: Quat = pParent >= 0 ? fkNow.rot[pParent] : [1, 0, 0, 0];
            const parentScale: Vec3 = pParent >= 0 ? fkNow.scale[pParent] : [1, 1, 1];
            const localShift = quatRotateVec(quatConj(parentRot), shift);
            joints[rig.pelvis].translationOffset = [
              joints[rig.pelvis].translationOffset[0] + localShift[0] / (Math.abs(parentScale[0]) > EPS ? parentScale[0] : 1),
              joints[rig.pelvis].translationOffset[1] + localShift[1] / (Math.abs(parentScale[1]) > EPS ? parentScale[1] : 1),
              joints[rig.pelvis].translationOffset[2] + localShift[2] / (Math.abs(parentScale[2]) > EPS ? parentScale[2] : 1),
            ];
          }
        }
      }

    }
  } else if (handle === "leftFoot" || handle === "rightFoot" || handle === "leftToe" || handle === "rightToe") {
    const limb = rig.limbs[handle === "leftFoot" || handle === "leftToe" ? "leftLeg" : "rightLeg"];
    if (limb) {
      const pHip = fk0.pos[limb.upper];
      const legReach = vLen(vSub(fk0.pos[limb.lower], pHip)) + vLen(vSub(fk0.pos[limb.end], fk0.pos[limb.lower]));
      const dist = vLen(vSub(targetSkelPos, pHip));
      if (strength > 0 && !pinPelvis && legReach > EPS && dist > legReach * 0.95) {
        const excess = Math.min((dist - legReach * 0.95) * strength * 0.65, legReach * 0.35);
        const shift = vScale(vNorm(vSub(targetSkelPos, pHip)), excess);
        const pParent = parents[rig.pelvis] ?? -1;
        const parentRot: Quat = pParent >= 0 ? fk0.rot[pParent] : [1, 0, 0, 0];
        const parentScale: Vec3 = pParent >= 0 ? fk0.scale[pParent] : [1, 1, 1];
        const localShift = quatRotateVec(quatConj(parentRot), shift);
        joints[rig.pelvis].translationOffset = [
          joints[rig.pelvis].translationOffset[0] + localShift[0] / (Math.abs(parentScale[0]) > EPS ? parentScale[0] : 1),
          joints[rig.pelvis].translationOffset[1] + localShift[1] / (Math.abs(parentScale[1]) > EPS ? parentScale[1] : 1),
          joints[rig.pelvis].translationOffset[2] + localShift[2] / (Math.abs(parentScale[2]) > EPS ? parentScale[2] : 1),
        ];
      }
    }
  } else if (handle === "head" && rig.head !== null) {
    const chain = [...rig.neck, rig.head];
    const baseIdx = chain[0];
    const curDir = vNorm(vSub(fk0.pos[rig.head], fk0.pos[baseIdx]), basis.up);
    const wantDir = vNorm(vSub(targetSkelPos, fk0.pos[baseIdx]), basis.up);
    const qAll = quatClampAngle(quatFromTwoVectors(curDir, wantDir), 55 * DEG2RAD);
    const { axis, rad } = quatToAxisAngle(qAll);
    for (let i = 0; i < chain.length; i++) {
      const fkNow = computeSkeletonFK(joints, parents);
      applySkelDeltaRotation(joints, parents, fkNow, chain[i], quatFromAxisAngle(axis, rad / chain.length));
    }
  } else if (handle === "chest" && rig.spine.length > 0) {
    const topSpine = rig.spine[rig.spine.length - 1];
    const curDir = vNorm(vSub(fk0.pos[topSpine], fk0.pos[rig.pelvis]), basis.up);
    const wantDir = vNorm(vSub(targetSkelPos, fk0.pos[rig.pelvis]), basis.up);
    const qAll = quatClampAngle(quatFromTwoVectors(curDir, wantDir), 50 * DEG2RAD);
    const { axis, rad } = quatToAxisAngle(qAll);
    for (let i = 0; i < rig.spine.length; i++) {
      const fkNow = computeSkeletonFK(joints, parents);
      applySkelDeltaRotation(joints, parents, fkNow, rig.spine[i], quatFromAxisAngle(axis, rad / rig.spine.length));
    }
  }

  if (useConstraints) {
    // Constrain follow-through before solving the active limb. Its geometric
    // limits are enforced in the solve, where they can account for the target.
    clampPrimaryBoneConstraints(joints, parents, rig, basis, draggedLimbId, restJoints);
  }

  // Stabilize pinned head 3D position (via spine+neck CCD) & orientation after torso/pelvis motion
  if (pinHead && rig.head !== null && pinnedHeadRot) {
    stabilizePinnedHead(
      joints,
      parents,
      rig,
      pinnedHeadPos,
      pinnedHeadRot,
      basis,
      useConstraints,
      restJoints,
      true,
    );
  }
  if (draggedLimb) {
    const isPole = handle.endsWith("Pole");
    const isToe = handle === "leftToe" || handle === "rightToe";
    if (isToe && draggedLimb.tip !== null) {
      solveLegIKFromToes(joints, parents, draggedLimb, targetSkelPos, basis, {
        polePos: options.poleOverrides?.[draggedLimb.id],
        keepFootRot: fk0.rot[draggedLimb.end],
        keepToeRot: fk0.rot[draggedLimb.tip],
        constraints: useConstraints,
        restJoints,
      });
    } else {
      solveTwoBoneIK(joints, parents, draggedLimb, isPole ? fk0.pos[draggedLimb.end] : targetSkelPos, basis, {
        polePos: isPole ? targetSkelPos : options.poleOverrides?.[draggedLimb.id],
        keepEndRot: draggedLimb.kind === "leg" || isPole ? fk0.rot[draggedLimb.end] : null,
        constraints: useConstraints,
        restJoints,
      });
      if (useConstraints && draggedLimb.kind === "leg") {
        clampAnkleAndToe(joints, parents, computeRestFK(startJoints, parents, restJoints), draggedLimb, basis);
      }
    }
  }

  // Re-solve all pinned limbs so planted toes/feet & pinned hands stay locked!
  for (const [id, pinned] of Object.entries(pinnedTargets) as Array<[LimbId, { pos: Vec3; rot: Quat }]>) {
    const limb = rig.limbs[id];
    if (!limb) continue;
    if (limb.kind === "leg" && limb.tip !== null) {
      solveLegIKFromToes(joints, parents, limb, fk0.pos[limb.tip], basis, {
        polePos: options.poleOverrides?.[id],
        keepFootRot: fk0.rot[limb.end],
        keepToeRot: fk0.rot[limb.tip],
        constraints: useConstraints,
        restJoints,
      });
    } else {
      solveTwoBoneIK(joints, parents, limb, pinned.pos, basis, {
        polePos: options.poleOverrides?.[id],
        keepEndRot: pinned.rot,
        constraints: useConstraints,
        restJoints,
      });
    }
  }

  return joints;
}

/** Rotate a group of joints (spine or neck+head) smoothly around character bend/twist/side axes. */
export function applyGroupedChainRotation(
  baseJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  chainIndices: number[],
  bendDeg: number,
  twistDeg: number,
  sideDeg: number,
  constraints = true,
  restJoints?: RestJoint[],
  pins?: Partial<RigPins> | boolean,
): PoseJoint[] {
  const joints = cloneJoints(baseJoints);
  if (!chainIndices.length) return joints;
  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const weights = chainIndices.map((_, i) => i + 1);
  const wSum = weights.reduce((a, b) => a + b, 0);

  for (let i = 0; i < chainIndices.length; i++) {
    const idx = chainIndices[i];
    const w = weights[i] / wSum;
    const fk = computeSkeletonFK(joints, parents);
    const qBend = quatFromAxisAngle(basis.right, bendDeg * w * DEG2RAD);
    const qTwist = quatFromAxisAngle(basis.up, twistDeg * w * DEG2RAD);
    const qSide = quatFromAxisAngle(basis.forward, sideDeg * w * DEG2RAD);
    const delta = quatNorm(quatMul(qTwist, quatMul(qSide, qBend)));
    applySkelDeltaRotation(joints, parents, fk, idx, delta);
  }
  if (constraints) {
    clampPrimaryBoneConstraints(joints, parents, rig, basis, undefined, restJoints);
  }
  const normalizedPins: RigPins | null =
    typeof pins === "boolean"
      ? { leftFoot: false, rightFoot: false, leftHand: false, rightHand: false, head: pins, pelvis: false }
      : pins
        ? {
            leftFoot: Boolean(pins.leftFoot),
            rightFoot: Boolean(pins.rightFoot),
            leftHand: Boolean(pins.leftHand),
            rightHand: Boolean(pins.rightHand),
            head: Boolean(pins.head),
            pelvis: Boolean(pins.pelvis),
          }
        : null;
  if (normalizedPins) {
    const excludeHead = rig.head !== null && chainIndices.includes(rig.head);
    enforceRigPins(
      baseJoints,
      joints,
      parents,
      rig,
      { ...normalizedPins, head: excludeHead ? false : normalizedPins.head },
      { constraints, restJoints, basis, allowSpineForHead: false },
    );
  }
  return joints;
}

/**
 * Re-solve all active pins (head, left/right hands, left/right feet) onto `joints`
 * using the pre-edit pose `baseJoints` as pin targets. Used by arc rotations and spine sliders.
 */
export function enforceRigPins(
  baseJoints: PoseJoint[],
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  pins: RigPins,
  options?: {
    editedJointIndex?: number;
    constraints?: boolean;
    restJoints?: RestJoint[];
    basis?: SkeletonBasis;
    allowSpineForHead?: boolean;
  },
): void {
  const useConstraints = options?.constraints !== false;
  const restJoints = options?.restJoints;
  const basis = options?.basis ?? detectSkeletonBasis(baseJoints, parents, rig, restJoints);
  const fk0 = computeSkeletonFK(baseJoints, parents);
  const edited = options?.editedJointIndex;

  const isDescendantOrSame = (jointIdx: number, ancestorIdx: number | undefined): boolean => {
    if (ancestorIdx === undefined || ancestorIdx < 0) return false;
    let cur = jointIdx;
    while (cur >= 0) {
      if (cur === ancestorIdx) return true;
      cur = parents[cur] ?? -1;
    }
    return false;
  };

  if (pins.head && rig.head !== null && edited !== rig.head && !rig.neck.includes(edited ?? -1)) {
    const allowSpine = options?.allowSpineForHead ?? !rig.spine.includes(edited ?? -1);
    stabilizePinnedHead(
      joints,
      parents,
      rig,
      fk0.pos[rig.head],
      fk0.rot[rig.head],
      basis,
      useConstraints,
      restJoints,
      allowSpine,
    );
  }

  const pinEntries: Array<[LimbId, boolean]> = [
    ["leftLeg", pins.leftFoot],
    ["rightLeg", pins.rightFoot],
    ["leftArm", pins.leftHand],
    ["rightArm", pins.rightHand],
  ];
  for (const [id, isPinned] of pinEntries) {
    if (!isPinned) continue;
    const limb = rig.limbs[id];
    if (!limb) continue;
    // Don't fight the user if they are directly rotating a bone inside this pinned limb
    if (
      edited !== undefined &&
      (edited === limb.upper ||
        edited === limb.lower ||
        edited === limb.end ||
        edited === limb.tip ||
        (limb.clavicle !== null && edited === limb.clavicle))
    ) {
      continue;
    }
    // Only re-solve if the edited joint is an ancestor of this limb (or unspecified)
    if (edited !== undefined && !isDescendantOrSame(limb.upper, edited)) continue;

    if (limb.kind === "leg" && limb.tip !== null) {
      solveLegIKFromToes(joints, parents, limb, fk0.pos[limb.tip], basis, {
        keepFootRot: fk0.rot[limb.end],
        keepToeRot: fk0.rot[limb.tip],
        constraints: useConstraints,
        restJoints,
      });
    } else {
      solveTwoBoneIK(joints, parents, limb, fk0.pos[limb.end], basis, {
        keepEndRot: fk0.rot[limb.end],
        constraints: useConstraints,
        restJoints,
      });
    }
  }
}

function stabilizePinnedHead(
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  pinnedHeadPos: Vec3 | null,
  pinnedHeadRot: Quat,
  basis: SkeletonBasis,
  useConstraints: boolean,
  restJoints?: RestJoint[],
  allowSpine = true,
): void {
  if (rig.head === null) return;
  const headChain = [...rig.neck, rig.head];
  if (!headChain.length) return;
  const restFK = useConstraints ? computeRestFK(joints, parents, restJoints) : null;

  const clampSpineAndNeck = () => {
    if (!restFK) return;
    if (allowSpine && rig.spine.length > 0) {
      const sn = rig.spine.length;
      for (const sIdx of rig.spine) {
        clampJointAnatomical(
          joints,
          parents,
          restFK,
          sIdx,
          basis.right,
          [-35 / sn, 60 / sn],
          basis.up,
          [-50 / sn, 50 / sn],
          basis.forward,
          [-40 / sn, 40 / sn],
        );
      }
    }
    const hn = headChain.length;
    for (const hIdx of headChain) {
      clampJointAnatomical(
        joints,
        parents,
        restFK,
        hIdx,
        basis.right,
        [-48 / hn, 48 / hn],
        basis.up,
        [-68 / hn, 68 / hn],
        basis.forward,
        [-38 / hn, 38 / hn],
      );
    }
  };

  // Step 1: Multi-iteration CCD along spine + neck to keep head pinned at pinnedHeadPos in 3D space
  const posChain = allowSpine ? [...rig.spine, ...rig.neck] : [...rig.neck];
  if (pinnedHeadPos && posChain.length > 0) {
    for (let iter = 0; iter < 6; iter++) {
      const fkCheck = computeSkeletonFK(joints, parents);
      if (vLen(vSub(pinnedHeadPos, fkCheck.pos[rig.head])) <= 1e-3) break;
      for (let i = posChain.length - 1; i >= 0; i--) {
        const jIdx = posChain[i];
        const fkNow = computeSkeletonFK(joints, parents);
        const curVec = vSub(fkNow.pos[rig.head], fkNow.pos[jIdx]);
        const wantVec = vSub(pinnedHeadPos, fkNow.pos[jIdx]);
        if (vLen(curVec) > EPS && vLen(wantVec) > EPS) {
          const qStep = quatClampAngle(quatFromTwoVectors(curVec, wantVec), 14 * DEG2RAD);
          if (quatToAxisAngle(qStep).rad > 1e-4) {
            applySkelDeltaRotation(joints, parents, fkNow, jIdx, qStep);
          }
        }
      }
      clampSpineAndNeck();
    }
  }

  // Step 2: Counter-rotate head (and remaining neck slack) to hold pinnedHeadRot in 3D space
  const fkHead = computeSkeletonFK(joints, parents);
  setJointSkelRotation(joints, parents, fkHead, rig.head, pinnedHeadRot);
  clampSpineAndNeck();
}

/**
 * Apply curl (0..1) and spread (-1..1) to a MetaHuman hand's fingers.
 * Automatically infers curl/spread axes from each finger's rest pose geometry.
 */
export function applyHandFingerPose(
  baseJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  side: HandSide,
  curls: Record<FingerName, number>,
  spread: number,
  restJoints?: RestJoint[],
): PoseJoint[] {
  const joints = cloneJoints(baseJoints);
  const rest = computeRestFK(joints, parents, restJoints);
  const handIdx = side === "L" ? rig.limbs.leftArm?.end : rig.limbs.rightArm?.end;
  if (handIdx === undefined) return joints;

  const chains = rig.fingers[side];
  const idxRoot = chains.index[0];
  const pnkRoot = chains.pinky[0];
  const handPos = rest.pos[handIdx];
  const basis = detectSkeletonBasis(joints, parents, rig);
  let palmNormal = vScale(basis.up, -1);
  let acrossPalm = basis.forward;
  if (idxRoot !== undefined && pnkRoot !== undefined) {
    const vIdx = vSub(rest.pos[idxRoot], handPos);
    const vPnk = vSub(rest.pos[pnkRoot], handPos);
    acrossPalm = vNorm(vSub(vPnk, vIdx), acrossPalm);
    const normal = vCross(vIdx, vPnk);
    if (vLen(normal) > EPS) {
      const unitNormal = vNorm(normal);
      let flex = 0;
      for (const chain of [chains.index, chains.middle, chains.ring, chains.pinky]) {
        if (chain.length < 3) continue;
        const [a, b, c] = chain.map(index => rest.pos[index]);
        flex += vDot(unitNormal, vSub(vNorm(vSub(c, b)), vNorm(vSub(b, a))));
      }
      const thumb = chains.thumb[0];
      const thumbSide = thumb === undefined ? 0 : vDot(unitNormal, vSub(rest.pos[thumb], handPos));
      // The resting finger bend gives the palm side even on mirrored or rolled wrists.
      const palmSide = Math.abs(flex) > 0.05 ? flex : Math.abs(thumbSide) > 0.05 * vLen(vIdx) ? thumbSide : vDot(unitNormal, palmNormal);
      palmNormal = palmSide < 0 ? vScale(unitNormal, -1) : unitNormal;
    }
  }

  const spreadSign: Record<FingerName, number> = {
    thumb: -1.2,
    index: -0.7,
    middle: 0,
    ring: 0.6,
    pinky: 1.1,
  };

  const fingerNames: FingerName[] = ["thumb", "index", "middle", "ring", "pinky"];
  for (const name of fingerNames) {
    const chain = chains[name];
    if (!chain.length) continue;
    const curl = clamp(curls[name] ?? 0, -0.35, 1.2);
    const maxSegDeg = name === "thumb" ? [32, 40, 55] : [75, 85, 70];

    for (let k = 0; k < chain.length; k++) {
      const jIdx = chain[k];
      // Reset this finger joint to true rest first, then apply curl/spread cleanly
      joints[jIdx].rotationOffset =
        restJoints && restJoints.length === joints.length
          ? localQuatToOffset(joints[jIdx].rotation, restJoints[jIdx].rotation)
          : [0, 0, 0];
      const nextIdx = chain[k + 1];
      let boneDir: Vec3;
      if (nextIdx !== undefined) {
        boneDir = vNorm(vSub(rest.pos[nextIdx], rest.pos[jIdx]));
      } else if (k > 0) {
        boneDir = vNorm(vSub(rest.pos[jIdx], rest.pos[chain[k - 1]]));
      } else {
        boneDir = vNorm(vSub(rest.pos[jIdx], handPos));
      }

      // Curl axis is perpendicular to boneDir and palmNormal so positive rotation curls into palmNormal
      const curlAxis = vNorm(vCross(boneDir, palmNormal), [0, 0, 1]);
      const fkNow = computeSkeletonFK(joints, parents);
      const parent = parents[jIdx];
      const parentDelta = parent >= 0 ? quatMul(fkNow.rot[parent], quatConj(rest.rot[parent])) : null;
      const posedAxis = (axis: Vec3) => parentDelta ? quatRotateVec(parentDelta, axis) : axis;
      const qCurl = quatFromAxisAngle(posedAxis(curlAxis), curl * (maxSegDeg[k] ?? 65) * DEG2RAD);
      let delta = qCurl;
      if (k === 0 && Math.abs(spread) > 1e-4) {
        const outward = vDot(vCross(palmNormal, boneDir), acrossPalm) < 0 ? -1 : 1;
        const qSpread = quatFromAxisAngle(posedAxis(palmNormal), outward * spread * spreadSign[name] * 18 * DEG2RAD);
        delta = quatNorm(quatMul(qSpread, qCurl));
      }
      applySkelDeltaRotation(joints, parents, fkNow, jIdx, delta);
    }
  }

  return joints;
}

function getToeBendAxisRest(
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  side: HandSide,
  restJoints?: RestJoint[],
): { tipIdx: number; bendAxis: Vec3; restFK: SkeletonFK } | null {
  const leg = side === "L" ? rig.limbs.leftLeg : rig.limbs.rightLeg;
  if (!leg || leg.tip === null) return null;
  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const restFK = computeRestFK(joints, parents, restJoints);
  const toeDirRaw = vSub(restFK.pos[leg.tip], restFK.pos[leg.end]);
  const toeDirProj = vSub(toeDirRaw, vScale(basis.up, vDot(toeDirRaw, basis.up)));
  const toeFwd = vLen(toeDirProj) > EPS ? vNorm(toeDirProj) : basis.forward;
  // Positive rotation around (toeFwd × up) bends toes UP (dorsiflexion); negative curls toes DOWN.
  const bendAxis = vNorm(vCross(toeFwd, basis.up), vScale(basis.right, -1));
  return { tipIdx: leg.tip, bendAxis, restFK };
}

/** Read current anatomical toe bend angle in degrees (+ = toes up, - = toes curled down). */
export function getToeBendDeg(
  joints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  side: HandSide,
  restJoints?: RestJoint[],
): number {
  const info = getToeBendAxisRest(joints, parents, rig, side, restJoints);
  if (!info) return 0;
  const { tipIdx, bendAxis, restFK } = info;
  const curFK = computeSkeletonFK(joints, parents);
  const p = parents[tipIdx] ?? -1;
  const qParentDelta: Quat =
    p >= 0 && p < joints.length ? quatNorm(quatMul(curFK.rot[p], quatConj(restFK.rot[p]))) : [1, 0, 0, 0];
  const qAnat = quatNorm(quatMul(quatMul(quatConj(qParentDelta), curFK.rot[tipIdx]), quatConj(restFK.rot[tipIdx])));
  const { axis, rad } = quatToAxisAngle(qAnat);
  return vDot(vScale(axis, rad), bendAxis) * RAD2DEG;
}

/** Set anatomical toe bend angle in degrees (+ = toes up, - = toes curled down). */
export function applyToeBend(
  baseJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  side: HandSide,
  bendDeg: number,
  constraints = true,
  restJoints?: RestJoint[],
): PoseJoint[] {
  const joints = cloneJoints(baseJoints);
  const info = getToeBendAxisRest(joints, parents, rig, side, restJoints);
  if (!info) return joints;
  const { tipIdx, bendAxis, restFK } = info;
  const clampedDeg = constraints ? clamp(bendDeg, -45, 65) : clamp(bendDeg, -90, 90);
  if (restJoints && restJoints.length === joints.length) {
    joints[tipIdx].rotationOffset = localQuatToOffset(joints[tipIdx].rotation, restJoints[tipIdx].rotation);
  } else {
    joints[tipIdx].rotationOffset = [0, 0, 0];
  }
  const fkNow = computeSkeletonFK(joints, parents);
  const p = parents[tipIdx] ?? -1;
  const qParentDelta: Quat =
    p >= 0 && p < joints.length ? quatNorm(quatMul(fkNow.rot[p], quatConj(restFK.rot[p]))) : [1, 0, 0, 0];
  const posedAxis = quatRotateVec(qParentDelta, bendAxis);
  const qBend = quatFromAxisAngle(posedAxis, clampedDeg * DEG2RAD);
  applySkelDeltaRotation(joints, parents, fkNow, tipIdx, qBend);
  return joints;
}

/**
 * Lift the heel (0..65°) while pivoting around the toes (ball_l / ball_r).
 * Keeps toes planted at their current position, solves leg IK to the lifted ankle,
 * and enforces anatomical ankle & toe bend limits.
 */
export function applyHeelLift(
  baseJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  side: HandSide,
  liftDeg: number,
  constraints = true,
  restJoints?: RestJoint[],
): PoseJoint[] {
  const joints = cloneJoints(baseJoints);
  const leg = side === "L" ? rig.limbs.leftLeg : rig.limbs.rightLeg;
  if (!leg || leg.tip === null) return joints;
  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const fk0 = computeSkeletonFK(joints, parents);
  solveLegIKFromToes(joints, parents, leg, fk0.pos[leg.tip], basis, {
    keepFootRot: fk0.rot[leg.end],
    keepToeRot: fk0.rot[leg.tip],
    heelLiftDeg: clamp(liftDeg, 0, 65),
    constraints,
    restJoints,
  });
  return joints;
}

/** Reflect a skeleton-space quaternion across the plane with unit normal `n` (sagittal plane). */
function reflectQuatAcrossPlane(q: Quat, n: Vec3): Quat {
  const { axis, rad } = quatToAxisAngle(q);
  // Reflecting an axial vector (rotation axis) across plane normal n:
  // v_reflected = - (v - 2 (v·n) n) = 2 (v·n) n - v
  const d = vDot(axis, n);
  const reflAxis: Vec3 = [2 * d * n[0] - axis[0], 2 * d * n[1] - axis[1], 2 * d * n[2] - axis[2]];
  return quatFromAxisAngle(reflAxis, rad);
}

/**
 * Mirror pose across the character's sagittal plane (L->R, R->L, or Swap L<->R).
 * Works with asymmetric MetaHuman left/right local bone axes by mirroring skeleton-space deltas.
 */
export function mirrorPose(
  sourceJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  mode: "LtoR" | "RtoL" | "swap",
  restJoints?: RestJoint[],
): PoseJoint[] {
  const joints = cloneJoints(sourceJoints);
  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const restFK = computeRestFK(joints, parents, restJoints);
  const curFK = computeSkeletonFK(joints, parents, false);

  // Precompute skeleton-space delta rotation from rest for every joint: R_delta = R_cur * R_rest^-1
  const deltas: Quat[] = joints.map((_, i) => quatNorm(quatMul(curFK.rot[i], quatConj(restFK.rot[i]))));

  // Build desired skeleton-space rotations for all joints
  const targetSkelRots: Array<Quat | null> = new Array(joints.length).fill(null);

  for (const [lIdx, rIdx] of rig.mirrorPairs) {
    if (mode === "LtoR") {
      targetSkelRots[rIdx] = quatNorm(quatMul(reflectQuatAcrossPlane(deltas[lIdx], basis.right), restFK.rot[rIdx]));
    } else if (mode === "RtoL") {
      targetSkelRots[lIdx] = quatNorm(quatMul(reflectQuatAcrossPlane(deltas[rIdx], basis.right), restFK.rot[lIdx]));
    } else {
      targetSkelRots[rIdx] = quatNorm(quatMul(reflectQuatAcrossPlane(deltas[lIdx], basis.right), restFK.rot[rIdx]));
      targetSkelRots[lIdx] = quatNorm(quatMul(reflectQuatAcrossPlane(deltas[rIdx], basis.right), restFK.rot[lIdx]));
    }
  }

  if (mode === "swap") {
    for (const cIdx of rig.centerJoints) {
      targetSkelRots[cIdx] = quatNorm(quatMul(reflectQuatAcrossPlane(deltas[cIdx], basis.right), restFK.rot[cIdx]));
    }
    // Mirror pelvis lateral translation
    const tOff = joints[rig.pelvis].translationOffset;
    const pParent = parents[rig.pelvis] ?? -1;
    const parentRot: Quat = pParent >= 0 ? curFK.rot[pParent] : [1, 0, 0, 0];
    const skelShift = quatRotateVec(parentRot, tOff);
    const d = vDot(skelShift, basis.right);
    const reflShift = vSub(skelShift, vScale(basis.right, 2 * d));
    joints[rig.pelvis].translationOffset = quatRotateVec(quatConj(parentRot), reflShift);
  }

  // Apply top-down in parent order so each child uses the updated parent skeleton rotation
  const applied = new Uint8Array(joints.length);
  const applyOrder: number[] = [];
  const visit = (i: number) => {
    if (applied[i]) return;
    const p = parents[i] ?? -1;
    if (p >= 0 && p < joints.length && p !== i) visit(p);
    applied[i] = 1;
    applyOrder.push(i);
  };
  for (let i = 0; i < joints.length; i++) visit(i);

  for (const idx of applyOrder) {
    const targetRot = targetSkelRots[idx];
    if (!targetRot) continue;
    const fkNow = computeSkeletonFK(joints, parents);
    setJointSkelRotation(joints, parents, fkNow, idx, targetRot);
  }

  return joints;
}

/** Reset to Rest/Bind pose, or align arms/legs cleanly into T-Pose or A-Pose. */
export function applyPosePreset(
  sourceJoints: PoseJoint[],
  parents: number[],
  rig: MetaHumanRig,
  preset: "rest" | "tpose" | "apose",
  restJoints?: RestJoint[],
): PoseJoint[] {
  const joints = cloneJoints(sourceJoints);
  const hasRest = Boolean(restJoints && restJoints.length === joints.length);
  for (let i = 0; i < joints.length; i++) {
    const j = joints[i];
    if (hasRest) {
      const r = restJoints![i];
      j.rotationOffset = localQuatToOffset(j.rotation, r.rotation);
      j.translationOffset = [
        r.translation[0] - j.translation[0],
        r.translation[1] - j.translation[1],
        r.translation[2] - j.translation[2],
      ];
    } else {
      j.rotationOffset = [0, 0, 0];
      j.translationOffset = [0, 0, 0];
    }
  }
  if (preset === "rest") return joints;

  const basis = detectSkeletonBasis(joints, parents, rig, restJoints);
  const armDropRad = preset === "tpose" ? 0 : 45 * DEG2RAD;
  const alignBone = (jointIdx: number, childIdx: number, wantDir: Vec3) => {
    const fk = computeSkeletonFK(joints, parents);
    const curDir = vSub(fk.pos[childIdx], fk.pos[jointIdx]);
    if (vLen(curDir) < EPS) return;
    const q = quatFromTwoVectors(curDir, wantDir);
    applySkelDeltaRotation(joints, parents, fk, jointIdx, q);
  };

  const down = vScale(basis.up, -1);
  if (rig.limbs.leftArm) {
    const outL = vNorm(vAdd(vScale(vScale(basis.right, -1), Math.cos(armDropRad)), vScale(down, Math.sin(armDropRad))));
    alignBone(rig.limbs.leftArm.upper, rig.limbs.leftArm.lower, outL);
    alignBone(rig.limbs.leftArm.lower, rig.limbs.leftArm.end, outL);
  }
  if (rig.limbs.rightArm) {
    const outR = vNorm(vAdd(vScale(basis.right, Math.cos(armDropRad)), vScale(down, Math.sin(armDropRad))));
    alignBone(rig.limbs.rightArm.upper, rig.limbs.rightArm.lower, outR);
    alignBone(rig.limbs.rightArm.lower, rig.limbs.rightArm.end, outR);
  }
  if (rig.limbs.leftLeg) {
    alignBone(rig.limbs.leftLeg.upper, rig.limbs.leftLeg.lower, down);
    alignBone(rig.limbs.leftLeg.lower, rig.limbs.leftLeg.end, down);
  }
  if (rig.limbs.rightLeg) {
    alignBone(rig.limbs.rightLeg.upper, rig.limbs.rightLeg.lower, down);
    alignBone(rig.limbs.rightLeg.lower, rig.limbs.rightLeg.end, down);
  }
  return joints;
}
