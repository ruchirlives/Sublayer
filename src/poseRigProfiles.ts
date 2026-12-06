export type RigProfile = { version: 1; name: string; roles: Record<string, string[]> };

const humanoid: Record<string, [string[], string]> = {
  pelvis: [["Hips", "Hip", "Pelvis"], "pelvis"],
  spine: [["Spine", "LowerBack", "Abdomen"], "spine_01"],
  chest: [["Spine1", "Chest", "UpperBack"], "spine_03"],
  upperChest: [["Spine2", "UpperChest"], "spine_05"],
  neck: [["Neck", "Neck1"], "neck_01"],
  head: [["Head"], "head"],
  leftShoulder: [["LeftShoulder", "LShoulder", "LeftCollar"], "clavicle_l"],
  leftUpperArm: [["LeftArm", "LeftUpperArm", "LUpperArm"], "upperarm_l"],
  leftLowerArm: [["LeftForeArm", "LeftLowerArm", "LForeArm"], "lowerarm_l"],
  leftHand: [["LeftHand", "LHand"], "hand_l"],
  rightShoulder: [["RightShoulder", "RShoulder", "RightCollar"], "clavicle_r"],
  rightUpperArm: [["RightArm", "RightUpperArm", "RUpperArm"], "upperarm_r"],
  rightLowerArm: [["RightForeArm", "RightLowerArm", "RForeArm"], "lowerarm_r"],
  rightHand: [["RightHand", "RHand"], "hand_r"],
  leftUpperLeg: [["LeftUpLeg", "LeftThigh", "LThigh"], "thigh_l"],
  leftLowerLeg: [["LeftLeg", "LeftShin", "LShin"], "calf_l"],
  leftFoot: [["LeftFoot", "LFoot"], "foot_l"],
  leftToes: [["LeftToeBase", "LeftToe", "LToe"], "ball_l"],
  rightUpperLeg: [["RightUpLeg", "RightThigh", "RThigh"], "thigh_r"],
  rightLowerLeg: [["RightLeg", "RightShin", "RShin"], "calf_r"],
  rightFoot: [["RightFoot", "RFoot"], "foot_r"],
  rightToes: [["RightToeBase", "RightToe", "RToe"], "ball_r"],
};

export const bvhHumanoid: RigProfile = {
  version: 1,
  name: "Common BVH humanoid",
  roles: Object.fromEntries(Object.entries(humanoid).map(([role, [aliases]]) => [role, aliases])),
};
export const metaHuman: RigProfile = {
  version: 1,
  name: "MetaHuman body",
  roles: Object.fromEntries(Object.entries(humanoid).map(([role, [, joint]]) => [role, [joint]])),
};

export function parseRigProfile(value: unknown): RigProfile {
  if (!value || typeof value !== "object") throw new Error("Expected a rig profile JSON object.");
  const { version, name, roles } = value as Partial<RigProfile>;
  if (version !== 1 || typeof name !== "string" || !name.trim() || name.length > 128 ||
      !roles || typeof roles !== "object" || Array.isArray(roles)) {
    throw new Error("A profile needs version 1, a name and a roles object.");
  }
  const entries = Object.entries(roles);
  if (!entries.length || entries.length > 1024 || entries.some(([role, aliases]) =>
    !role.trim() || role.length > 128 || !Array.isArray(aliases) || !aliases.length || aliases.length > 64 ||
    aliases.some(alias => typeof alias !== "string" || !alias.trim() || alias.length > 4096))) {
    throw new Error("Each rig role needs one or more joint paths or aliases.");
  }
  return { version: 1, name: name.trim(), roles: Object.fromEntries(entries) };
}

const STORAGE_KEY = "sublayer.poseRigProfiles.v1";

export function loadRigProfiles(): RigProfile[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(stored) ? stored.map(parseRigProfile) : [];
  } catch {
    return [];
  }
}

export function saveRigProfile(profile: RigProfile) {
  const profiles = [...loadRigProfiles().filter(existing => existing.name !== profile.name), profile];
  localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles));
  return profiles;
}

export function removeRigProfile(name: string) {
  const profiles = loadRigProfiles().filter(profile => profile.name !== name);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles));
  return profiles;
}

function jointLeaf(path: string) {
  return (path.split("/").pop() ?? "").split(":").pop()?.toLowerCase();
}

export function resolveRigRole(aliases: string[] | undefined, paths: string[]) {
  if (!aliases) return "";
  const exactPaths = paths.filter(path => aliases.includes(`/${path}`) || (path.includes("/") && aliases.includes(path)));
  if (exactPaths.length) return exactPaths.length === 1 ? exactPaths[0] : "";
  const leafAliases = aliases.filter(alias => !alias.includes("/")).map(jointLeaf);
  const matches = paths.filter(path => leafAliases.includes(jointLeaf(path)));
  return matches.length === 1 ? matches[0] : "";
}
