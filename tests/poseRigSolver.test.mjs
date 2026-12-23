import test from "node:test";
import assert from "node:assert/strict";
import { detectMetaHumanRig, hasAnyFingers } from "../src/poseRigMetaHuman.ts";
import {
  applyGroupedChainRotation,
  applyHandFingerPose,
  applyHeelLift,
  applyPosePreset,
  applyToeBend,
  clampPrimaryBoneConstraints,
  computeSkeletonFK,
  detectSkeletonBasis,
  enforceRigPins,
  eulerXYZToQuat,
  getToeBendDeg,
  mirrorPose,
  quatConj,
  quatMul,
  quatRotateVec,
  quatToAxisAngle,
  quatToEulerXYZ,
  solveFullBodyHandleDrag,
  solveTwoBoneIK,
  vAdd,
  vCross,
  vDot,
  vLen,
  vNorm,
  vScale,
  vSub,
} from "../src/poseRigSolver.ts";

function near(a, b, tol = 1e-4, msg = "") {
  assert.ok(Math.abs(a - b) <= tol, `${msg} expected ${a} ≈ ${b} (tol ${tol})`);
}

function makeJoint(name, t) {
  return {
    name,
    translation: t,
    rotation: [1, 0, 0, 0],
    scale: [1, 1, 1],
    rotationOffset: [0, 0, 0],
    translationOffset: [0, 0, 0],
  };
}

function buildMetaHumanSkeleton() {
  const defs = [
    ["root", -1, [0, 0, 0]],
    ["pelvis", 0, [0, 0.95, 0]],
    ["spine_01", 1, [0, 0.1, 0]],
    ["spine_02", 2, [0, 0.1, 0]],
    ["spine_03", 3, [0, 0.1, 0]],
    ["spine_04", 4, [0, 0.1, 0]],
    ["spine_05", 5, [0, 0.1, 0]],
    ["neck_01", 6, [0, 0.1, 0]],
    ["head", 7, [0, 0.12, 0]],
    ["clavicle_l", 6, [-0.06, 0.02, 0]],
    ["upperarm_l", 9, [-0.12, 0, 0]],
    ["lowerarm_l", 10, [-0.22, -0.22, 0]],
    ["hand_l", 11, [-0.20, -0.20, 0]],
    ["index_01_l", 12, [-0.08, -0.02, 0.02]],
    ["index_02_l", 13, [-0.04, 0, 0]],
    ["index_03_l", 14, [-0.03, 0, 0]],
    ["pinky_01_l", 12, [-0.07, -0.02, -0.03]],
    ["pinky_02_l", 16, [-0.03, 0, 0]],
    ["clavicle_r", 6, [0.06, 0.02, 0]],
    ["upperarm_r", 18, [0.12, 0, 0]],
    ["lowerarm_r", 19, [0.22, -0.22, 0]],
    ["hand_r", 20, [0.20, -0.20, 0]],
    ["thigh_l", 1, [-0.1, -0.05, 0]],
    ["calf_l", 22, [0, -0.45, 0]],
    ["foot_l", 23, [0, -0.45, 0]],
    ["ball_l", 24, [0, 0, 0.12]],
    ["thigh_r", 1, [0.1, -0.05, 0]],
    ["calf_r", 26, [0, -0.45, 0]],
    ["foot_r", 27, [0, -0.45, 0]],
    ["ball_r", 28, [0, 0, 0.12]],
    ["upperarm_twist_01_l", 10, [-0.05, -0.05, 0]],
  ];
  return {
    joints: defs.map(([name, , t]) => makeJoint(name, t)),
    parents: defs.map(([, p]) => p),
    paths: defs.map(([name]) => name),
  };
}

test("eulerXYZToQuat matches OpenUSD Gf.Rotation(X,30)*Gf.Rotation(Y,45)*Gf.Rotation(Z,60)", () => {
  const q = eulerXYZToQuat([30, 45, 60]);
  near(q[0], 0.82236317, 1e-6);
  near(q[1], 0.02226003, 1e-6);
  near(q[2], 0.43967974, 1e-6);
  near(q[3], 0.36042341, 1e-6);
  const back = quatToEulerXYZ(q);
  near(back[0], 30, 1e-4);
  near(back[1], 45, 1e-4);
  near(back[2], 60, 1e-4);
});

test("detectMetaHumanRig detects spine, limbs, fingers, and ignores twist helpers", () => {
  const { parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  assert.ok(rig);
  assert.equal(rig.isMetaHuman, true);
  assert.equal(rig.spine.length, 5);
  assert.equal(rig.limbs.leftArm?.end, 12);
  assert.equal(rig.limbs.rightLeg?.end, 28);
  assert.equal(hasAnyFingers(rig), true);
  assert.deepEqual(rig.fingers.L.index, [13, 14, 15]);
});

test("solveTwoBoneIK hits target while preserving bone lengths", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const basis = detectSkeletonBasis(joints, parents, rig);
  const fkBefore = computeSkeletonFK(joints, parents);
  const limb = rig.limbs.leftArm;
  const l1Before = vLen(vSub(fkBefore.pos[limb.lower], fkBefore.pos[limb.upper]));
  const l2Before = vLen(vSub(fkBefore.pos[limb.end], fkBefore.pos[limb.lower]));

  const target = [-0.45, 1.35, 0.25];
  solveTwoBoneIK(joints, parents, limb, target, basis);

  const fkAfter = computeSkeletonFK(joints, parents);
  assert.ok(vLen(vSub(fkAfter.pos[limb.end], target)) < 1e-3);
  near(vLen(vSub(fkAfter.pos[limb.lower], fkAfter.pos[limb.upper])), l1Before, 1e-5);
  near(vLen(vSub(fkAfter.pos[limb.end], fkAfter.pos[limb.lower])), l2Before, 1e-5);
});

test("solveFullBodyHandleDrag keeps pinned toes planted when pelvis lowers while respecting ankle dorsiflexion limit", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const fkBefore = computeSkeletonFK(joints, parents);
  const leftToeBefore = fkBefore.pos[rig.limbs.leftLeg.tip];
  const rightToeBefore = fkBefore.pos[rig.limbs.rightLeg.tip];

  const solved = solveFullBodyHandleDrag(joints, parents, rig, "pelvis", [0, 0.72, 0], {
    followThrough: true,
    followStrength: 0.75,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
  });

  const fkAfter = computeSkeletonFK(solved, parents);
  near(fkAfter.pos[rig.pelvis][1], 0.72, 1e-3);
  assert.ok(vLen(vSub(fkAfter.pos[rig.limbs.leftLeg.tip], leftToeBefore)) < 3e-3, "left toes stay planted");
  assert.ok(vLen(vSub(fkAfter.pos[rig.limbs.rightLeg.tip], rightToeBefore)) < 3e-3, "right toes stay planted");
});

test("solveFullBodyHandleDrag engages spine & clavicle while keeping pinned feet planted", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const fkBefore = computeSkeletonFK(joints, parents);
  const leftFootBefore = fkBefore.pos[rig.limbs.leftLeg.end];

  const solved = solveFullBodyHandleDrag(joints, parents, rig, "leftHand", [-0.5, 1.85, 0.75], {
    followThrough: true,
    followStrength: 0.85,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
  });

  assert.ok(rig.spine.some((idx) => vLen(solved[idx].rotationOffset) > 0.5));
  assert.ok(vLen(solved[rig.clavicleL].rotationOffset) > 0.5);

  const fkAfter = computeSkeletonFK(solved, parents);
  assert.ok(
    vLen(vSub(fkAfter.pos[rig.limbs.leftLeg.end], leftFootBefore)) < 5e-3,
    `left foot moved by ${vLen(vSub(fkAfter.pos[rig.limbs.leftLeg.end], leftFootBefore))}`,
  );
});

test("mirrorPose mirrors left arm symmetrically to right arm", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const basis = detectSkeletonBasis(joints, parents, rig);

  solveTwoBoneIK(joints, parents, rig.limbs.leftArm, [-0.4, 1.6, 0.25], basis);
  const mirrored = mirrorPose(joints, parents, rig, "LtoR");

  const fk = computeSkeletonFK(mirrored, parents);
  const lHand = fk.pos[rig.limbs.leftArm.end];
  const rHand = fk.pos[rig.limbs.rightArm.end];
  near(rHand[0], -lHand[0], 1e-3);
  near(rHand[1], lHand[1], 1e-3);
  near(rHand[2], lHand[2], 1e-3);
});

test("applyPosePreset, grouped spine, and finger curls work cleanly", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);

  const tpose = applyPosePreset(joints, parents, rig, "tpose");
  const fkT = computeSkeletonFK(tpose, parents);
  near(fkT.pos[rig.limbs.leftArm.end][1], fkT.pos[rig.limbs.leftArm.upper][1], 1e-2);

  const bent = applyGroupedChainRotation(joints, parents, rig, rig.spine, 25, 10, 0);
  assert.ok(rig.spine.every((idx) => vLen(bent[idx].rotationOffset) > 0.1));

  const curled = applyHandFingerPose(
    joints,
    parents,
    rig,
    "L",
    { thumb: 0.5, index: 1.0, middle: 1.0, ring: 1.0, pinky: 1.0 },
    0.2,
  );
  assert.ok(vLen(curled[rig.fingers.L.index[0]].rotationOffset) > 10);
});

test("clampPrimaryBoneConstraints prevents knee hyper-extension while allowing natural flexion", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const calfIdx = rig.limbs.leftLeg.lower;

  // Attempt unnatural forward hyper-extension (-60 deg around X bends foot forward in +Z)
  joints[calfIdx].rotationOffset = [-60, 0, 0];
  clampPrimaryBoneConstraints(joints, parents, rig);
  assert.ok(
    joints[calfIdx].rotationOffset[0] >= -3,
    `expected knee hyper-extension clamped near 0, got ${joints[calfIdx].rotationOffset[0]}`,
  );

  // Natural backward knee bend (+90 deg around X bends foot backward in -Z) should be preserved
  joints[calfIdx].rotationOffset = [90, 0, 0];
  clampPrimaryBoneConstraints(joints, parents, rig);
  near(joints[calfIdx].rotationOffset[0], 90, 1.5, "natural knee flexion");
});

test("natural bend constraints clamp extreme spine bends and elbow collapse", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);

  // Extreme 130 deg spine bend should be clamped to anatomical total (~60 deg)
  const clampedSpine = applyGroupedChainRotation(joints, parents, rig, rig.spine, 130, 0, 0, true);
  const totalBend = rig.spine.reduce((sum, idx) => sum + Math.abs(clampedSpine[idx].rotationOffset[0]), 0);
  assert.ok(totalBend <= 65, `expected total spine bend <= 65°, got ${totalBend.toFixed(1)}°`);

  // Pulling hand directly onto shoulder with constraints keeps natural min distance (max ~145° elbow bend)
  const fk0 = computeSkeletonFK(joints, parents);
  const shoulder = fk0.pos[rig.limbs.leftArm.upper];
  const solved = solveFullBodyHandleDrag(joints, parents, rig, "leftHand", shoulder, {
    followThrough: false,
    followStrength: 0,
    pins: { leftFoot: false, rightFoot: false, leftHand: false, rightHand: false },
    constraints: true,
  });
  const fk1 = computeSkeletonFK(solved, parents);
  const handToShoulder = vLen(vSub(fk1.pos[rig.limbs.leftArm.end], fk1.pos[rig.limbs.leftArm.upper]));
  assert.ok(handToShoulder > 0.12, `expected elbow constraint to keep hand away from shoulder, got ${handToShoulder}`);
});

test("constrained hand IK keeps its reachable target after the joint limits are applied", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const limb = rig.limbs.leftArm;
  const target = [-0.45, 1.35, 0.25];
  const solved = solveFullBodyHandleDrag(joints, parents, rig, "leftHand", target, {
    followThrough: false,
    followStrength: 0,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
    constraints: true,
  });
  near(vLen(vSub(computeSkeletonFK(solved, parents).pos[limb.end], target)), 0, 1e-4);
});

test("a fully extended foot stays in place when its handle has not moved", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const limb = rig.limbs.leftLeg;
  const target = computeSkeletonFK(joints, parents).pos[limb.end];
  const solved = solveFullBodyHandleDrag(joints, parents, rig, "leftFoot", target, {
    followThrough: true,
    followStrength: 0.75,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
    constraints: true,
  });
  assert.deepEqual(solved, joints);
});

test("shoulder IK moves the clavicle while holding the unpinned wrist and leaving other controls alone", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const before = computeSkeletonFK(joints, parents);
  for (const [handle, id, other] of [
    ["leftShoulder", "leftArm", "rightArm"],
    ["rightShoulder", "rightArm", "leftArm"],
  ]) {
    const arm = rig.limbs[id];
    const target = vAdd(before.pos[arm.upper], [0, -0.015, 0]);
    const solved = solveFullBodyHandleDrag(joints, parents, rig, handle, target, {
      followThrough: true, followStrength: 1,
      pins: { leftFoot: false, rightFoot: false, leftHand: false, rightHand: false },
      constraints: true,
    });
    const after = computeSkeletonFK(solved, parents);
    assert.ok(before.pos[arm.upper][1] - after.pos[arm.upper][1] > 0.01);
    near(vLen(vSub(after.pos[arm.end], before.pos[arm.end])), 0, 1e-5);
    for (const axis of [[1, 0, 0], [0, 1, 0]]) {
      near(vLen(vSub(quatRotateVec(after.rot[arm.end], axis), quatRotateVec(before.rot[arm.end], axis))), 0, 1e-5);
    }
    assert.deepEqual(solved[rig.limbs[other].clavicle], joints[rig.limbs[other].clavicle]);
    const changed = new Set([arm.clavicle, arm.upper, arm.lower, arm.end]);
    solved.forEach((joint, index) => {
      if (!changed.has(index)) assert.deepEqual(joint, joints[index]);
    });
    near(vLen(vSub(after.pos[arm.upper], before.pos[arm.clavicle])), vLen(vSub(before.pos[arm.upper], before.pos[arm.clavicle])));
    const lifted = solveFullBodyHandleDrag(joints, parents, rig, handle, vAdd(before.pos[arm.upper], [0, 0.015, 0]), {
      followThrough: false, followStrength: 0,
      pins: { leftFoot: false, rightFoot: false, leftHand: false, rightHand: false },
    });
    near(vLen(vSub(computeSkeletonFK(lifted, parents).pos[arm.end], before.pos[arm.end])), 0, 1e-5);
  }
});

test("finger curl follows a rolled wrist and already curled parent joints", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const wrist = rig.limbs.leftArm.end;
  const rolled = joints.map((joint, i) => i === wrist ? { ...joint, rotationOffset: [117, -45, 62] } : joint);
  const curls = { thumb: 0, index: 0.75, middle: 0, ring: 0, pinky: 0.5 };
  const flatResult = computeSkeletonFK(applyHandFingerPose(joints, parents, rig, "L", curls, 0.4), parents);
  const rolledResult = computeSkeletonFK(applyHandFingerPose(rolled, parents, rig, "L", curls, 0.4), parents);
  const wristLocal = (fk, index) => quatRotateVec(quatConj(fk.rot[wrist]), vSub(fk.pos[index], fk.pos[wrist]));
  for (const index of [...rig.fingers.L.index, ...rig.fingers.L.pinky]) {
    near(vLen(vSub(wristLocal(flatResult, index), wristLocal(rolledResult, index))), 0, 1e-5);
  }
  const before = computeSkeletonFK(joints, parents);
  const straight = vSub(before.pos[rig.fingers.L.index[2]], before.pos[rig.fingers.L.index[0]]);
  const curled = vSub(flatResult.pos[rig.fingers.L.index[2]], flatResult.pos[rig.fingers.L.index[0]]);
  assert.ok(curled[1] < straight[1] - vLen(vScale(straight, 0.2)));
});

test("toe bend control bends toes accurately and enforces natural limits", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);

  const bent = applyToeBend(joints, parents, rig, "L", 35, true);
  near(getToeBendDeg(bent, parents, rig, "L"), 35, 1.0, "35 deg toe bend");

  const clampedUp = applyToeBend(joints, parents, rig, "L", 110, true);
  near(getToeBendDeg(clampedUp, parents, rig, "L"), 65, 1.0, "max toe bend clamped to 65 deg");

  const clampedDown = applyToeBend(joints, parents, rig, "R", -90, true);
  near(getToeBendDeg(clampedDown, parents, rig, "R"), -45, 1.0, "min toe curl clamped to -45 deg");
});

test("leg IK drives from the toes with ankle bend limits and heel lift pivots around toes", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const leg = rig.limbs.leftLeg;
  const fk0 = computeSkeletonFK(joints, parents);
  const toeBefore = fk0.pos[leg.tip];
  const ankleBefore = fk0.pos[leg.end];

  const targetToe = [toeBefore[0], toeBefore[1] + 0.18, toeBefore[2] + 0.2];
  const solvedToe = solveFullBodyHandleDrag(joints, parents, rig, "leftToe", targetToe, {
    followThrough: false,
    followStrength: 0,
    pins: { leftFoot: false, rightFoot: true, leftHand: false, rightHand: false },
    constraints: true,
  });
  const fkToe = computeSkeletonFK(solvedToe, parents);
  assert.ok(vLen(vSub(fkToe.pos[leg.tip], targetToe)) < 3e-3, "leftToe IK should hit target");
  assert.ok(Math.abs(solvedToe[leg.end].rotationOffset[0]) <= 50, "ankle bend should respect natural limit");

  const lifted = applyHeelLift(joints, parents, rig, "L", 35, true);
  const fkLift = computeSkeletonFK(lifted, parents);
  assert.ok(fkLift.pos[leg.end][1] > ankleBefore[1] + 0.03, "heel lift should raise ankle");
  assert.ok(vLen(vSub(fkLift.pos[leg.tip], toeBefore)) < 3e-3, "toes should stay planted during heel lift");
});

test("arm IK never produces candy-wrapper axial twist at the shoulder across overhead and bent poses", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const arm = rig.limbs.rightArm;
  const restFK = computeSkeletonFK(joints, parents, true);
  const restBoneAxis = vNorm(vSub(restFK.pos[arm.lower], restFK.pos[arm.upper]));

  const targets = [
    [0.35, 1.78, 0.05],  // raised overhead (bent elbow like screenshot)
    [0.42, 1.65, -0.15], // raised behind head
    [0.25, 1.45, 0.35],  // raised forward
    [0.10, 1.35, 0.30],  // across chest
    [0.45, 1.10, -0.10], // low behind back
  ];

  for (const target of targets) {
    const solved = solveFullBodyHandleDrag(joints, parents, rig, "rightHand", target, {
      followThrough: false,
      followStrength: 0,
      pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
      constraints: true,
    });
    const fk = computeSkeletonFK(solved, parents);

    // Extract axial twist component of upperarm_r relative to rest in parent frame
    const p = parents[arm.upper];
    const qParentDelta = quatMul(fk.rot[p], quatConj(restFK.rot[p]));
    const qAnat = quatMul(quatMul(quatConj(qParentDelta), fk.rot[arm.upper]), quatConj(restFK.rot[arm.upper]));
    // Swing-twist decomposition around restBoneAxis: twist quaternion has vector part parallel to restBoneAxis
    const proj = vDot([qAnat[1], qAnat[2], qAnat[3]], restBoneAxis);
    const twistRad = 2 * Math.atan2(Math.abs(proj), Math.abs(qAnat[0]));
    const twistDeg = (twistRad * 180) / Math.PI;
    assert.ok(twistDeg <= 76, `shoulder axial twist too large (${twistDeg.toFixed(1)}°) for target ${target}`);

    // Verify elbow bends strictly in its 1-DOF anatomical hinge plane (zero sideways/backward break)
    const basis = detectSkeletonBasis(joints, parents, rig);
    const qUpperDelta = quatMul(fk.rot[arm.upper], quatConj(restFK.rot[arm.upper]));
    const abDir = vNorm(vSub(fk.pos[arm.lower], fk.pos[arm.upper]));
    const bcDir = vNorm(vSub(fk.pos[arm.end], fk.pos[arm.lower]));
    const restFlex = vNorm(vSub(basis.forward, vScale(restBoneAxis, vDot(basis.forward, restBoneAxis))));
    const flexDir = vNorm(vSub(quatRotateVec(qUpperDelta, restFlex), vScale(abDir, vDot(quatRotateVec(qUpperDelta, restFlex), abDir))));
    const hingeAxis = vNorm(vCross(abDir, flexDir));
    const sidewaysComp = Math.abs(vDot(bcDir, hingeAxis));
    assert.ok(sidewaysComp < 1e-3, `elbow bent sideways (${sidewaysComp.toFixed(4)}) for target ${target}`);
    assert.ok(vDot(bcDir, flexDir) >= -1e-3, `elbow hyper-extended backward for target ${target}`);
  }
});

test("clampPrimaryBoneConstraints enforces limits on neck/head, clavicle, hip, wrist, and fingers", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);

  // Over-rotate head, clavicle, hip, wrist, and finger PIP past anatomical limits
  joints[rig.head].rotationOffset = [120, 140, 90];
  joints[rig.clavicleL].rotationOffset = [60, 60, 60];
  joints[rig.limbs.leftLeg.upper].rotationOffset = [150, 90, 90];
  joints[rig.limbs.leftArm.end].rotationOffset = [140, 90, 90];
  const indexPip = rig.fingers.L.index[1];
  joints[indexPip].rotationOffset = [90, 90, 90];

  clampPrimaryBoneConstraints(joints, parents, rig);

  assert.ok(vLen(joints[rig.head].rotationOffset) < 95, "head should be clamped");
  assert.ok(vLen(joints[rig.clavicleL].rotationOffset) < 40, "clavicle should be clamped");
  assert.ok(vLen(joints[rig.limbs.leftLeg.upper].rotationOffset) < 145, "hip should be clamped");
  assert.ok(vLen(joints[rig.limbs.leftArm.end].rotationOffset) < 95, "wrist should be clamped");
  // Finger PIP should have minimal sideways/twist components after hinge clamping
  const pipRot = joints[indexPip].rotationOffset;
  assert.ok(Math.abs(pipRot[0]) < 15 && Math.abs(pipRot[1]) < 15, `finger PIP off-hinge should be clamped: ${pipRot}`);
});

test("limits and rest preset use true UsdSkel restJoints even when an upstream FBX pose is baked into joints", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const restJoints = joints.map((j) => ({
    translation: [...j.translation],
    rotation: [...j.rotation],
    scale: [...j.scale],
  }));

  // Simulate an upstream FBX frame where left knee is already bent +90° in joint.rotation
  const calfIdx = rig.limbs.leftLeg.lower;
  joints[calfIdx].rotation = eulerXYZToQuat([90, 0, 0]);
  // Now try to add another +90° bend (total 180° from true rest, which exceeds 145° knee limit!)
  joints[calfIdx].rotationOffset = [90, 0, 0];

  clampPrimaryBoneConstraints(joints, parents, rig, undefined, undefined, restJoints);
  // Total knee bend relative to true rest must be clamped to <= 145° (so offset <= ~55°)
  assert.ok(
    joints[calfIdx].rotationOffset[0] <= 57,
    `expected knee offset clamped against true rest (<= 57°), got ${joints[calfIdx].rotationOffset[0].toFixed(1)}°`,
  );

  // Reset preset with restJoints returns the pre-posed FBX skeleton to its true rest pose
  const reset = applyPosePreset(joints, parents, rig, "rest", restJoints);
  const fkReset = computeSkeletonFK(reset, parents);
  const fkTrueRest = computeSkeletonFK(buildMetaHumanSkeleton().joints, parents, true);
  assert.ok(
    vLen(vSub(fkReset.pos[rig.limbs.leftLeg.end], fkTrueRest.pos[rig.limbs.leftLeg.end])) < 1e-3,
    "Reset preset should restore true rest pose",
  );
});

test("pelvis, head, and independent hand pins hold their targets during full-body IK", () => {
  const { joints, parents, paths } = buildMetaHumanSkeleton();
  const rig = detectMetaHumanRig(paths, parents);
  const fk0 = computeSkeletonFK(joints, parents);

  // 1. Pinned pelvis stays anchored even when pulling a hand far past arm reach
  const pelvisPinned = solveFullBodyHandleDrag(joints, parents, rig, "leftHand", [-0.9, 1.85, 0.9], {
    followThrough: true,
    followStrength: 1.0,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false, pelvis: true, head: false },
  });
  const fkPelvis = computeSkeletonFK(pelvisPinned, parents);
  near(vLen(vSub(fkPelvis.pos[rig.pelvis], fk0.pos[rig.pelvis])), 0, 1e-5, "pinned pelvis should not shift");

  // 2. Pinned head holds its world orientation when spine bends
  const headRotBefore = fk0.rot[rig.head];
  const bentSpine = applyGroupedChainRotation(joints, parents, rig, rig.spine, 25, 20, 0, true, undefined, true);
  const fkHead = computeSkeletonFK(bentSpine, parents);
  const headDelta = quatToAxisAngle(quatMul(fkHead.rot[rig.head], quatConj(headRotBefore))).rad * (180 / Math.PI);
  assert.ok(headDelta < 2.0, `pinned head should hold orientation when spine bends, drifted ${headDelta.toFixed(2)}°`);

  // 3. Independent hand pin: pin rightHand only while moving pelvis
  const rightHandBefore = fk0.pos[rig.limbs.rightArm.end];
  const leftHandBefore = fk0.pos[rig.limbs.leftArm.end];
  const headPosBefore = fk0.pos[rig.head];
  const movedPelvis = solveFullBodyHandleDrag(joints, parents, rig, "pelvis", [0.12, 0.90, 0.04], {
    followThrough: true,
    followStrength: 0.75,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: true, pelvis: false, head: true },
  });
  const fkHands = computeSkeletonFK(movedPelvis, parents);
  assert.ok(vLen(vSub(fkHands.pos[rig.limbs.rightArm.end], rightHandBefore)) < 3e-3, "pinned right hand stays locked in 3D");
  assert.ok(vLen(vSub(fkHands.pos[rig.limbs.leftArm.end], leftHandBefore)) > 0.05, "unpinned left hand moves with torso");
  assert.ok(
    vLen(vSub(fkHands.pos[rig.head], headPosBefore)) < 0.025,
    `pinned head stays anchored in 3D space when pelvis sways, drifted ${vLen(vSub(fkHands.pos[rig.head], headPosBefore)).toFixed(3)}m`,
  );

  // 4. enforceRigPins keeps pinned limbs & head locked during pelvis arc rotation
  const bentStart = solveFullBodyHandleDrag(joints, parents, rig, "rightHand", [0.45, 1.35, 0.25], {
    followThrough: false,
    followStrength: 0,
    pins: { leftFoot: true, rightFoot: true, leftHand: false, rightHand: false },
  });
  const fkBent = computeSkeletonFK(bentStart, parents);
  const rotated = bentStart.map((j, i) => (i === rig.pelvis ? { ...j, rotationOffset: [0, -15, 0] } : { ...j }));
  enforceRigPins(
    bentStart,
    rotated,
    parents,
    rig,
    { leftFoot: true, rightFoot: true, leftHand: false, rightHand: true, head: true, pelvis: false },
    { editedJointIndex: rig.pelvis, constraints: true },
  );
  const fkRot = computeSkeletonFK(rotated, parents);
  assert.ok(vLen(vSub(fkRot.pos[rig.limbs.rightArm.end], fkBent.pos[rig.limbs.rightArm.end])) < 3e-3, "pinned right hand stays locked during pelvis rotation");
  assert.ok(vLen(vSub(fkRot.pos[rig.limbs.leftLeg.tip], fkBent.pos[rig.limbs.leftLeg.tip])) < 3e-3, "pinned left toes stay locked during pelvis rotation");
});
