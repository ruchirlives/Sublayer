export type LimbId = "leftArm" | "rightArm" | "leftLeg" | "rightLeg";
export type HandSide = "L" | "R";
export type FingerName = "thumb" | "index" | "middle" | "ring" | "pinky";

export type LimbChain = {
  id: LimbId;
  side: HandSide;
  kind: "arm" | "leg";
  clavicle: number | null;
  upper: number;
  lower: number;
  end: number;
  tip: number | null;
};

export type FingerChains = Record<FingerName, number[]>;

export type MetaHumanRig = {
  isMetaHuman: boolean;
  pelvis: number;
  root: number | null;
  spine: number[];
  neck: number[];
  head: number | null;
  clavicleL: number | null;
  clavicleR: number | null;
  limbs: Partial<Record<LimbId, LimbChain>>;
  fingers: Record<HandSide, FingerChains>;
  mirrorPairs: Array<[number, number]>;
  centerJoints: number[];
  controlJointSet: Set<number>;
};

const HELPER_RE =
  /(?:^|\/)(?:FACIAL_|.*(?:corrective|twist|bulge|_half|_side_|_inn_|_out_|_fwd_|_bck_|_pec_|latissimus|_scap_|_dip_|_pip_|_mcp_|_palm|eyeEdge|eyeshell|cartilage|saliva))/i;

function leafName(path: string): string {
  const leaf = path.split("/").pop() || path;
  const colon = leaf.split(":").pop() || leaf;
  return colon.toLowerCase();
}

function findJoint(leaves: string[], aliases: string[], preferNonHelper = true, rawPaths?: string[]): number | null {
  for (const alias of aliases) {
    const target = alias.toLowerCase();
    for (let i = 0; i < leaves.length; i++) {
      if (leaves[i] === target) {
        if (!preferNonHelper || !rawPaths || !HELPER_RE.test(rawPaths[i])) {
          return i;
        }
      }
    }
  }
  return null;
}

function collectOrdered(leaves: string[], candidates: string[][], rawPaths: string[]): number[] {
  const found: number[] = [];
  for (const aliases of candidates) {
    const idx = findJoint(leaves, aliases, true, rawPaths);
    if (idx !== null && !found.includes(idx)) {
      found.push(idx);
    }
  }
  return found;
}

function detectFingers(leaves: string[], rawPaths: string[], side: HandSide): FingerChains {
  const s = side.toLowerCase();
  const sideWord = side === "L" ? "left" : "right";
  const capWord = side === "L" ? "l" : "r";
  const fingerNames: FingerName[] = ["thumb", "index", "middle", "ring", "pinky"];
  const chains: FingerChains = { thumb: [], index: [], middle: [], ring: [], pinky: [] };

  for (const finger of fingerNames) {
    const joints: number[] = [];
    for (const num of ["01", "02", "03"]) {
      const nInt = String(Number(num));
      const idx = findJoint(
        leaves,
        [
          `${finger}_${num}_${s}`,
          `${sideWord}hand${finger}${nInt}`,
          `${sideWord}_${finger}_${num}`,
          `${capWord}_${finger}_${num}`,
          `${finger}${nInt}_${s}`,
          `${finger}_${nInt}_${s}`,
        ],
        true,
        rawPaths,
      );
      if (idx !== null && !joints.includes(idx)) {
        joints.push(idx);
      }
    }
    chains[finger] = joints;
  }
  return chains;
}

function mirrorLeafKey(leaf: string): { side: HandSide | "C"; base: string } {
  if (leaf.endsWith("_l")) return { side: "L", base: leaf.slice(0, -2) };
  if (leaf.endsWith("_r")) return { side: "R", base: leaf.slice(0, -2) };
  if (leaf.endsWith(".l")) return { side: "L", base: leaf.slice(0, -2) };
  if (leaf.endsWith(".r")) return { side: "R", base: leaf.slice(0, -2) };
  if (leaf.startsWith("left")) return { side: "L", base: leaf.slice(4) };
  if (leaf.startsWith("right")) return { side: "R", base: leaf.slice(5) };
  if (leaf.startsWith("l_")) return { side: "L", base: leaf.slice(2) };
  if (leaf.startsWith("r_")) return { side: "R", base: leaf.slice(2) };
  return { side: "C", base: leaf };
}

export function detectMetaHumanRig(jointPaths: string[], _parents: number[]): MetaHumanRig | null {
  if (!jointPaths.length) return null;
  const leaves = jointPaths.map(leafName);

  const pelvis = findJoint(leaves, ["pelvis", "hips", "hip", "mixamorig:hips"], true, jointPaths);
  if (pelvis === null) return null;

  const root = findJoint(leaves, ["root"], true, jointPaths);
  const spine = collectOrdered(
    leaves,
    [
      ["spine_01", "spine", "lowerback", "abdomen"],
      ["spine_02", "spine1"],
      ["spine_03", "spine2", "chest", "upperback"],
      ["spine_04", "spine3"],
      ["spine_05", "upperchest"],
    ],
    jointPaths,
  );
  const neck = collectOrdered(
    leaves,
    [
      ["neck_01", "neck"],
      ["neck_02", "neck1"],
    ],
    jointPaths,
  );
  const head = findJoint(leaves, ["head"], true, jointPaths);
  const clavicleL = findJoint(leaves, ["clavicle_l", "leftshoulder", "lshoulder", "leftcollar"], true, jointPaths);
  const clavicleR = findJoint(leaves, ["clavicle_r", "rightshoulder", "rshoulder", "rightcollar"], true, jointPaths);

  const upperArmL = findJoint(leaves, ["upperarm_l", "leftarm", "leftupperarm", "lupperarm"], true, jointPaths);
  const lowerArmL = findJoint(leaves, ["lowerarm_l", "leftforearm", "leftlowerarm", "lforearm"], true, jointPaths);
  const handL = findJoint(leaves, ["hand_l", "lefthand", "lhand"], true, jointPaths);

  const upperArmR = findJoint(leaves, ["upperarm_r", "rightarm", "rightupperarm", "rupperarm"], true, jointPaths);
  const lowerArmR = findJoint(leaves, ["lowerarm_r", "rightforearm", "rightlowerarm", "rforearm"], true, jointPaths);
  const handR = findJoint(leaves, ["hand_r", "righthand", "rhand"], true, jointPaths);

  const thighL = findJoint(leaves, ["thigh_l", "leftupleg", "leftthigh", "lthigh"], true, jointPaths);
  const calfL = findJoint(leaves, ["calf_l", "leftleg", "leftshin", "lshin"], true, jointPaths);
  const footL = findJoint(leaves, ["foot_l", "leftfoot", "lfoot"], true, jointPaths);
  const ballL = findJoint(leaves, ["ball_l", "lefttoebase", "lefttoe", "ltoe"], true, jointPaths);

  const thighR = findJoint(leaves, ["thigh_r", "rightupleg", "rightthigh", "rthigh"], true, jointPaths);
  const calfR = findJoint(leaves, ["calf_r", "rightleg", "rightshin", "rshin"], true, jointPaths);
  const footR = findJoint(leaves, ["foot_r", "rightfoot", "rfoot"], true, jointPaths);
  const ballR = findJoint(leaves, ["ball_r", "righttoebase", "righttoe", "rtoe"], true, jointPaths);

  const limbs: Partial<Record<LimbId, LimbChain>> = {};
  if (upperArmL !== null && lowerArmL !== null && handL !== null) {
    limbs.leftArm = { id: "leftArm", side: "L", kind: "arm", clavicle: clavicleL, upper: upperArmL, lower: lowerArmL, end: handL, tip: null };
  }
  if (upperArmR !== null && lowerArmR !== null && handR !== null) {
    limbs.rightArm = { id: "rightArm", side: "R", kind: "arm", clavicle: clavicleR, upper: upperArmR, lower: lowerArmR, end: handR, tip: null };
  }
  if (thighL !== null && calfL !== null && footL !== null) {
    limbs.leftLeg = { id: "leftLeg", side: "L", kind: "leg", clavicle: null, upper: thighL, lower: calfL, end: footL, tip: ballL };
  }
  if (thighR !== null && calfR !== null && footR !== null) {
    limbs.rightLeg = { id: "rightLeg", side: "R", kind: "leg", clavicle: null, upper: thighR, lower: calfR, end: footR, tip: ballR };
  }

  // Require at least two limbs to classify as a controllable humanoid/MetaHuman rig
  if (Object.keys(limbs).length < 2) return null;

  const fingers: Record<HandSide, FingerChains> = {
    L: detectFingers(leaves, jointPaths, "L"),
    R: detectFingers(leaves, jointPaths, "R"),
  };

  const isMetaHuman =
    leaves.includes("spine_01") ||
    leaves.includes("upperarm_l") ||
    leaves.includes("thigh_l") ||
    leaves.includes("clavicle_l");

  // Build mirror pairs for all non-helper joints
  const leftByBase = new Map<string, number>();
  const rightByBase = new Map<string, number>();
  const centerJoints: number[] = [];
  for (let i = 0; i < leaves.length; i++) {
    if (HELPER_RE.test(jointPaths[i])) continue;
    const { side, base } = mirrorLeafKey(leaves[i]);
    if (side === "L") leftByBase.set(base, i);
    else if (side === "R") rightByBase.set(base, i);
    else centerJoints.push(i);
  }
  const mirrorPairs: Array<[number, number]> = [];
  for (const [base, lIdx] of leftByBase.entries()) {
    const rIdx = rightByBase.get(base);
    if (rIdx !== undefined) mirrorPairs.push([lIdx, rIdx]);
  }

  const controlJointSet = new Set<number>([pelvis, ...spine, ...neck]);
  if (head !== null) controlJointSet.add(head);
  if (clavicleL !== null) controlJointSet.add(clavicleL);
  if (clavicleR !== null) controlJointSet.add(clavicleR);
  for (const limb of Object.values(limbs)) {
    if (!limb) continue;
    controlJointSet.add(limb.upper);
    controlJointSet.add(limb.lower);
    controlJointSet.add(limb.end);
    if (limb.tip !== null) controlJointSet.add(limb.tip);
  }

  return {
    isMetaHuman,
    pelvis,
    root,
    spine,
    neck,
    head,
    clavicleL,
    clavicleR,
    limbs,
    fingers,
    mirrorPairs,
    centerJoints,
    controlJointSet,
  };
}

export function hasAnyFingers(rig: MetaHumanRig): boolean {
  for (const side of ["L", "R"] as const) {
    for (const chain of Object.values(rig.fingers[side])) {
      if (chain.length > 0) return true;
    }
  }
  return false;
}
