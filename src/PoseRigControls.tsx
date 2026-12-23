import { useMemo, useRef, useState } from "react";
import type { PoseJoint } from "./fileRegistry";
import type { PoseRigUiState } from "./PoseViewportEditor";
import { detectMetaHumanRig, hasAnyFingers, type FingerName, type HandSide } from "./poseRigMetaHuman";
import {
  applyGroupedChainRotation,
  applyHandFingerPose,
  applyHeelLift,
  applyPosePreset,
  applyToeBend,
  getToeBendDeg,
  mirrorPose,
  type RestJoint,
} from "./poseRigSolver";

const FINGER_NAMES: FingerName[] = ["thumb", "index", "middle", "ring", "pinky"];
const FINGER_LABELS: Record<FingerName, string> = {
  thumb: "Thumb",
  index: "Index",
  middle: "Middle",
  ring: "Ring",
  pinky: "Pinky",
};

function inferParentsFromPaths(paths: string[]): number[] {
  const indexByPath = new Map<string, number>();
  paths.forEach((p, i) => indexByPath.set(p, i));
  return paths.map((p) => {
    const slash = p.lastIndexOf("/");
    if (slash <= 0) return -1;
    const parentPath = p.slice(0, slash);
    return indexByPath.get(parentPath) ?? -1;
  });
}

export function PoseRigControls({
  joints,
  restJoints,
  parents: providedParents,
  rigState,
  onChangeRigState,
  onApplyJoints,
  onStatus,
}: {
  joints: PoseJoint[];
  restJoints?: RestJoint[];
  parents?: number[];
  rigState: PoseRigUiState;
  onChangeRigState: (patch: Partial<PoseRigUiState>) => void;
  onApplyJoints: (next: PoseJoint[], label?: string) => void;
  onStatus: (msg: string) => void;
}) {
  const jointPaths = useMemo(() => joints.map((j) => j.name), [joints]);
  const parents = useMemo(
    () => (providedParents && providedParents.length === joints.length ? providedParents : inferParentsFromPaths(jointPaths)),
    [providedParents, jointPaths, joints.length],
  );
  const rig = useMemo(() => detectMetaHumanRig(jointPaths, parents), [jointPaths, parents]);

  const [handSide, setHandSide] = useState<HandSide>("L");
  const [fingerCurls, setFingerCurls] = useState<Record<HandSide, Record<FingerName, number>>>({
    L: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
    R: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
  });
  const [fingerSpread, setFingerSpread] = useState<Record<HandSide, number>>({ L: 0, R: 0 });
  const [spineVals, setSpineVals] = useState<[number, number, number]>([0, 0, 0]);
  const [headVals, setHeadVals] = useState<[number, number, number]>([0, 0, 0]);
  const [heelLiftVals, setHeelLiftVals] = useState<Record<HandSide, number>>({ L: 0, R: 0 });
  const spineBaseRef = useRef<PoseJoint[] | null>(null);
  const headBaseRef = useRef<PoseJoint[] | null>(null);
  const heelBaseRef = useRef<Record<HandSide, PoseJoint[] | null>>({ L: null, R: null });

  if (!rig) return null;

  const updateSpine = (axis: 0 | 1 | 2, deg: number) => {
    const base = spineBaseRef.current ?? joints;
    if (!spineBaseRef.current) spineBaseRef.current = joints;
    const nextVals: [number, number, number] = [...spineVals];
    nextVals[axis] = deg;
    setSpineVals(nextVals);
    const solved = applyGroupedChainRotation(
      base,
      parents,
      rig,
      rig.spine,
      nextVals[0],
      nextVals[1],
      nextVals[2],
      rigState.constraints,
      restJoints,
      rigState.pins,
    );
    onApplyJoints(solved, "Spine control");
  };

  const commitSpine = () => {
    spineBaseRef.current = null;
    setSpineVals([0, 0, 0]);
  };

  const updateHead = (axis: 0 | 1 | 2, deg: number) => {
    const chain = [...rig.neck, ...(rig.head !== null ? [rig.head] : [])];
    if (!chain.length) return;
    const base = headBaseRef.current ?? joints;
    if (!headBaseRef.current) headBaseRef.current = joints;
    const nextVals: [number, number, number] = [...headVals];
    nextVals[axis] = deg;
    setHeadVals(nextVals);
    const solved = applyGroupedChainRotation(
      base,
      parents,
      rig,
      chain,
      nextVals[0],
      nextVals[1],
      nextVals[2],
      rigState.constraints,
      restJoints,
    );
    onApplyJoints(solved, "Head control");
  };

  const commitHead = () => {
    headBaseRef.current = null;
    setHeadVals([0, 0, 0]);
  };

  const updateHeelLift = (side: HandSide, deg: number) => {
    const base = heelBaseRef.current[side] ?? joints;
    if (!heelBaseRef.current[side]) heelBaseRef.current[side] = joints;
    setHeelLiftVals((prev) => ({ ...prev, [side]: deg }));
    const solved = applyHeelLift(base, parents, rig, side, deg, rigState.constraints, restJoints);
    onApplyJoints(solved, `${side === "L" ? "Left" : "Right"} heel lift`);
  };

  const commitHeelLift = (side: HandSide) => {
    heelBaseRef.current[side] = null;
    setHeelLiftVals((prev) => ({ ...prev, [side]: 0 }));
  };

  const hasToes = Boolean(rig.limbs.leftLeg?.tip != null || rig.limbs.rightLeg?.tip != null);
  const leftToeDeg = rig.limbs.leftLeg?.tip != null ? getToeBendDeg(joints, parents, rig, "L", restJoints) : 0;
  const rightToeDeg = rig.limbs.rightLeg?.tip != null ? getToeBendDeg(joints, parents, rig, "R", restJoints) : 0;

  const applyFingers = (side: HandSide, curls: Record<FingerName, number>, spread: number) => {
    setFingerCurls((prev) => ({ ...prev, [side]: curls }));
    setFingerSpread((prev) => ({ ...prev, [side]: spread }));
    const solved = applyHandFingerPose(joints, parents, rig, side, curls, spread, restJoints);
    onApplyJoints(solved, `${side === "L" ? "Left" : "Right"} hand fingers`);
  };

  const currentCurls = fingerCurls[handSide];
  const currentSpread = fingerSpread[handSide];
  const masterCurl =
    (currentCurls.index + currentCurls.middle + currentCurls.ring + currentCurls.pinky) / 4;

  const runMirror = (mode: "LtoR" | "RtoL" | "swap") => {
    const mirrored = mirrorPose(joints, parents, rig, mode, restJoints);
    onApplyJoints(mirrored, `Mirror pose (${mode})`);
    onStatus(mode === "swap" ? "Swapped left and right pose." : mode === "LtoR" ? "Mirrored Left → Right." : "Mirrored Right → Left.");
  };

  const runPreset = (preset: "rest" | "tpose" | "apose") => {
    const next = applyPosePreset(joints, parents, rig, preset, restJoints);
    setFingerCurls({
      L: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
      R: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
    });
    setFingerSpread({ L: 0, R: 0 });
    spineBaseRef.current = null;
    headBaseRef.current = null;
    heelBaseRef.current = { L: null, R: null };
    setSpineVals([0, 0, 0]);
    setHeadVals([0, 0, 0]);
    setHeelLiftVals({ L: 0, R: 0 });
    onApplyJoints(next, `Pose preset (${preset})`);
    onStatus(preset === "rest" ? "Reset pose to rest." : preset === "tpose" ? "Applied T-Pose." : "Applied A-Pose.");
  };

  const togglePin = (key: keyof PoseRigUiState["pins"]) => {
    onChangeRigState({ pins: { ...rigState.pins, [key]: !rigState.pins[key] } });
  };

  return (
    <div className="pose-rig-panel">
      <div className="pose-rig-header">
        <strong>{rig.isMetaHuman ? "MetaHuman Control Rig" : "Humanoid Control Rig"}</strong>
        <div className="pose-rig-seg">
          <button
            type="button"
            aria-pressed={rigState.mode === "rig"}
            className={rigState.mode === "rig" ? "active" : ""}
            onClick={() => onChangeRigState({ mode: "rig" })}
          >
            Rig
          </button>
          <button
            type="button"
            aria-pressed={rigState.mode === "fk"}
            className={rigState.mode === "fk" ? "active" : ""}
            onClick={() => onChangeRigState({ mode: "fk" })}
          >
            FK
          </button>
        </div>
      </div>

      <label className="pose-rig-check">
        <input
          type="checkbox"
          checked={rigState.followThrough}
          onChange={(e) => onChangeRigState({ followThrough: e.target.checked })}
        />
        <span>Full-body IK follow-through</span>
      </label>

      <label className="pose-rig-check">
        <input
          type="checkbox"
          checked={rigState.constraints}
          onChange={(e) => onChangeRigState({ constraints: e.target.checked })}
        />
        <span>Natural bend limits</span>
      </label>

      {rigState.followThrough && (
        <label className="pose-rig-slider">
          <span>Follow strength ({Math.round(rigState.followStrength * 100)}%)</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={rigState.followStrength}
            onChange={(e) => onChangeRigState({ followStrength: Number(e.target.value) })}
          />
        </label>
      )}

      <div className="pose-rig-pins">
        <span className="pose-rig-sublabel">Pinned effectors</span>
        <div className="pose-rig-btn-grid pose-rig-btn-3">
          <button type="button" className={rigState.pins.head ? "active" : ""} onClick={() => togglePin("head")}>
            Head
          </button>
          <button type="button" className={rigState.pins.leftHand ? "active" : ""} onClick={() => togglePin("leftHand")}>
            L Hand
          </button>
          <button type="button" className={rigState.pins.rightHand ? "active" : ""} onClick={() => togglePin("rightHand")}>
            R Hand
          </button>
          <button type="button" className={rigState.pins.pelvis ? "active" : ""} onClick={() => togglePin("pelvis")}>
            Pelvis
          </button>
          <button type="button" className={rigState.pins.leftFoot ? "active" : ""} onClick={() => togglePin("leftFoot")}>
            L Foot
          </button>
          <button type="button" className={rigState.pins.rightFoot ? "active" : ""} onClick={() => togglePin("rightFoot")}>
            R Foot
          </button>
        </div>
      </div>

      {rig.spine.length > 0 && (
        <details className="pose-rig-group">
          <summary>Spine &amp; Head</summary>
          <div className="pose-rig-group-body">
            <span className="pose-rig-sublabel">Spine ({rig.spine.length} bones)</span>
            {(["Bend", "Twist", "Side"] as const).map((lbl, idx) => (
              <label key={lbl} className="pose-rig-slider">
                <span>{lbl} ({spineVals[idx].toFixed(0)}°)</span>
                <input
                  type="range"
                  min={-45}
                  max={45}
                  step={1}
                  value={spineVals[idx]}
                  onChange={(e) => updateSpine(idx as 0 | 1 | 2, Number(e.target.value))}
                  onPointerUp={commitSpine}
                  onKeyUp={commitSpine}
                />
              </label>
            ))}
            {rig.head !== null && (
              <>
                <span className="pose-rig-sublabel">Neck &amp; Head</span>
                {(["Nod", "Turn", "Tilt"] as const).map((lbl, idx) => (
                  <label key={lbl} className="pose-rig-slider">
                    <span>{lbl} ({headVals[idx].toFixed(0)}°)</span>
                    <input
                      type="range"
                      min={-45}
                      max={45}
                      step={1}
                      value={headVals[idx]}
                      onChange={(e) => updateHead(idx as 0 | 1 | 2, Number(e.target.value))}
                      onPointerUp={commitHead}
                      onKeyUp={commitHead}
                    />
                  </label>
                ))}
              </>
            )}
          </div>
        </details>
      )}

      {hasToes && (
        <details className="pose-rig-group">
          <summary>Feet &amp; Toes</summary>
          <div className="pose-rig-group-body">
            {rig.limbs.leftLeg?.tip != null && (
              <>
                <label className="pose-rig-slider">
                  <span>Left Toes Bend ({leftToeDeg.toFixed(0)}°)</span>
                  <input
                    type="range"
                    min={rigState.constraints ? -45 : -90}
                    max={rigState.constraints ? 65 : 90}
                    step={1}
                    value={leftToeDeg}
                    onChange={(e) =>
                      onApplyJoints(
                        applyToeBend(joints, parents, rig, "L", Number(e.target.value), rigState.constraints, restJoints),
                        "Left toes bend",
                      )
                    }
                  />
                </label>
                <label className="pose-rig-slider">
                  <span>Left Heel Lift / Tip-Toe ({heelLiftVals.L.toFixed(0)}°)</span>
                  <input
                    type="range"
                    min={0}
                    max={65}
                    step={1}
                    value={heelLiftVals.L}
                    onChange={(e) => updateHeelLift("L", Number(e.target.value))}
                    onPointerUp={() => commitHeelLift("L")}
                    onKeyUp={() => commitHeelLift("L")}
                  />
                </label>
              </>
            )}
            {rig.limbs.rightLeg?.tip != null && (
              <>
                <label className="pose-rig-slider">
                  <span>Right Toes Bend ({rightToeDeg.toFixed(0)}°)</span>
                  <input
                    type="range"
                    min={rigState.constraints ? -45 : -90}
                    max={rigState.constraints ? 65 : 90}
                    step={1}
                    value={rightToeDeg}
                    onChange={(e) =>
                      onApplyJoints(
                        applyToeBend(joints, parents, rig, "R", Number(e.target.value), rigState.constraints, restJoints),
                        "Right toes bend",
                      )
                    }
                  />
                </label>
                <label className="pose-rig-slider">
                  <span>Right Heel Lift / Tip-Toe ({heelLiftVals.R.toFixed(0)}°)</span>
                  <input
                    type="range"
                    min={0}
                    max={65}
                    step={1}
                    value={heelLiftVals.R}
                    onChange={(e) => updateHeelLift("R", Number(e.target.value))}
                    onPointerUp={() => commitHeelLift("R")}
                    onKeyUp={() => commitHeelLift("R")}
                  />
                </label>
              </>
            )}
          </div>
        </details>
      )}

      {hasAnyFingers(rig) && (
        <details className="pose-rig-group">
          <summary>Hands &amp; Fingers</summary>
          <div className="pose-rig-group-body">
            <div className="pose-rig-seg">
              <button type="button" className={handSide === "L" ? "active" : ""} onClick={() => setHandSide("L")}>
                Left Hand
              </button>
              <button type="button" className={handSide === "R" ? "active" : ""} onClick={() => setHandSide("R")}>
                Right Hand
              </button>
            </div>
            <label className="pose-rig-slider">
              <span>All fingers curl ({Math.round(masterCurl * 100)}%)</span>
              <input
                type="range"
                min={-0.25}
                max={1.1}
                step={0.05}
                value={masterCurl}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  applyFingers(handSide, { thumb: v * 0.7, index: v, middle: v, ring: v, pinky: v }, currentSpread);
                }}
              />
            </label>
            <label className="pose-rig-slider">
              <span>Spread ({Math.round(currentSpread * 100)}%)</span>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={currentSpread}
                onChange={(e) => applyFingers(handSide, currentCurls, Number(e.target.value))}
              />
            </label>
            {FINGER_NAMES.filter((f) => rig.fingers[handSide][f].length > 0).map((f) => (
              <label key={f} className="pose-rig-slider">
                <span>{FINGER_LABELS[f]} ({Math.round(currentCurls[f] * 100)}%)</span>
                <input
                  type="range"
                  min={-0.25}
                  max={1.1}
                  step={0.05}
                  value={currentCurls[f]}
                  onChange={(e) => applyFingers(handSide, { ...currentCurls, [f]: Number(e.target.value) }, currentSpread)}
                />
              </label>
            ))}
          </div>
        </details>
      )}

      <div className="pose-rig-actions">
        <span className="pose-rig-sublabel">Mirror &amp; Presets</span>
        <div className="pose-rig-btn-grid pose-rig-btn-3">
          <button type="button" onClick={() => runMirror("LtoR")}>L → R</button>
          <button type="button" onClick={() => runMirror("RtoL")}>R → L</button>
          <button type="button" onClick={() => runMirror("swap")}>Swap</button>
        </div>
        <div className="pose-rig-btn-grid pose-rig-btn-3">
          <button type="button" onClick={() => runPreset("apose")}>A-Pose</button>
          <button type="button" onClick={() => runPreset("tpose")}>T-Pose</button>
          <button type="button" onClick={() => runPreset("rest")}>Reset</button>
        </div>
      </div>
    </div>
  );
}
