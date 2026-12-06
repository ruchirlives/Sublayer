import { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { BvhAxis, BvhSource, PoseRetarget, PoseRetargetJoint } from "./fileRegistry";
import { NumberInput } from "./NumberInput";
import {
  bvhHumanoid, loadRigProfiles, metaHuman, parseRigProfile,
  removeRigProfile, resolveRigRole, saveRigProfile, type RigProfile,
} from "./poseRigProfiles";

export type BvhInfo = { joints: string[]; frameCount: number; frameTime: number | null };
const axes: BvhAxis[] = ["X", "-X", "Y", "-Y", "Z", "-Z"];
const defaults: PoseRetarget = { joints: [], rootMotion: "inPlace", horizontalScale: 1, verticalScale: 1 };

export function BvhSourceSettings({ value, onChange }: { value: BvhSource; onChange: (value: BvhSource) => void }) {
  return <>
    <div className="pose-fields">
      <label>Source units<select value={value.metersPerUnit} onChange={e => onChange({ ...value, metersPerUnit: Number(e.target.value) })}>
        <option value={0.001}>Millimeters</option><option value={0.01}>Centimeters</option>
        <option value={1}>Meters</option><option value={0.0254}>Inches</option><option value={0.3048}>Feet</option>
        {![0.001, 0.01, 1, 0.0254, 0.3048].includes(value.metersPerUnit) && <option value={value.metersPerUnit}>{value.metersPerUnit} m/unit</option>}
      </select></label>
      <label>Meters per unit<NumberInput min={1e-9} max={1000} step={0.001} value={value.metersPerUnit}
        onChange={e => { const n = Number(e.target.value); if (n >= 1e-9 && n <= 1000) onChange({ ...value, metersPerUnit: n }); }}/></label>
    </div>
    <div className="pose-fields">
      <label>Source up<select value={value.upAxis} onChange={e => {
        const upAxis = e.target.value as BvhAxis;
        const forwardAxis = upAxis.slice(-1) === value.forwardAxis.slice(-1) ? (upAxis.slice(-1) === "Z" ? "-Y" : "Z") : value.forwardAxis;
        onChange({ ...value, upAxis, forwardAxis });
      }}>{axes.map(axis => <option key={axis}>{axis}</option>)}</select></label>
      <label>Source forward<select value={value.forwardAxis} onChange={e => onChange({ ...value, forwardAxis: e.target.value as BvhAxis })}>
        {axes.filter(axis => axis.slice(-1) !== value.upAxis.slice(-1)).map(axis => <option key={axis}>{axis}</option>)}
      </select></label>
    </div>
    <label>Source reference pose<select value={value.referenceFrame === null ? "offsets" : "frame"}
      onChange={e => onChange({ ...value, referenceFrame: e.target.value === "offsets" ? null : 0 })}>
      <option value="offsets">BVH hierarchy offsets</option><option value="frame">Calibration frame</option>
    </select></label>
    {value.referenceFrame !== null && <label>Calibration frame (zero-based)<NumberInput min={0} max={9999} step={1}
      value={value.referenceFrame} onChange={e => {
        const referenceFrame = Number(e.target.value);
        if (Number.isInteger(referenceFrame) && referenceFrame >= 0 && referenceFrame < 10000) onChange({ ...value, referenceFrame });
      }}/></label>}
  </>;
}

export function PoseRetargetEditor({ source, target, value, onApply }: {
  source: BvhInfo; target: string[]; value?: PoseRetarget; onApply: (settings: PoseRetarget) => void;
}) {
  const [profiles, setProfiles] = useState(loadRigProfiles);
  const [draft, setDraft] = useState<PoseRetarget>(value ?? defaults);
  const [sourceProfile, setSourceProfile] = useState("");
  const [targetProfile, setTargetProfile] = useState("");
  const [role, setRole] = useState("");
  const [name, setName] = useState("");
  const [message, setMessage] = useState("");

  function applyProfile(side: "source" | "target", profile: RigProfile) {
    const known = new Map(draft.joints.map(joint => [joint.role, joint]));
    const paths = side === "source" ? source.joints : target;
    const roles = new Set([...known.keys(), ...Object.keys(profile.roles)]);
    setDraft({ ...draft, joints: [...roles].map(role => ({
      ...(known.get(role) ?? { role, source: "", target: "" }),
      [side]: resolveRigRole(Object.prototype.hasOwnProperty.call(profile.roles, role) ? profile.roles[role] : undefined, paths),
    })) });
  }

  function profilePicker(side: "source" | "target", preset: RigProfile, selected: string, setSelected: (value: string) => void) {
    return <label>{side === "source" ? "Source rig profile" : "Target rig profile"}<select value={selected}
      onChange={e => {
        const index = e.target.value;
        setSelected(index);
        if (index) applyProfile(side, index === "preset" ? preset : profiles[Number(index)]);
      }}>
      <option value="">Choose profile</option><option value="preset">{preset.name}</option>
      {profiles.map((profile, index) => <option key={profile.name} value={index}>{profile.name}</option>)}
    </select></label>;
  }

  function profileFromDraft(side: "source" | "target") {
    return parseRigProfile({ version: 1, name, roles: Object.fromEntries(
      draft.joints.filter(joint => joint[side]).map(joint => [joint.role, [`/${joint[side]}`]]),
    ) });
  }

  async function exportProfile(side: "source" | "target") {
    try {
      const profile = profileFromDraft(side);
      const { save } = await import("@tauri-apps/plugin-dialog");
      const path = await save({ defaultPath: `${profile.name.replace(/[^\w -]/g, "_")}.json`, filters: [{ name: "Rig profile", extensions: ["json"] }] });
      if (path) {
        await invoke("export_pose_rig_profile", { path, json: JSON.stringify(profile, null, 2) });
        setMessage(`Exported ${profile.name}.`);
      }
    } catch (error) { setMessage(String(error)); }
  }

  function storeProfile(profile: RigProfile) {
    setProfiles(saveRigProfile(profile));
    setSourceProfile("");
    setTargetProfile("");
    setMessage(`Saved ${profile.name} to the profile library.`);
  }

  function updateJoint(role: string, patch: Partial<PoseRetargetJoint>) {
    setDraft({ ...draft, joints: draft.joints.map(joint => joint.role === role ? { ...joint, ...patch } : joint) });
  }

  function commit() {
    const joints = draft.joints.filter(joint => joint.source && joint.target);
    const roles = new Set(joints.map(joint => joint.role));
    if (!joints.length) return setMessage("Map at least one source and target joint.");
    if (joints.some(joint => !source.joints.includes(joint.source) || !target.includes(joint.target))) {
      return setMessage("Replace or clear all missing joint paths before applying.");
    }
    if (new Set(joints.map(joint => joint.source)).size !== joints.length ||
        new Set(joints.map(joint => joint.target)).size !== joints.length) {
      return setMessage("Each source and target joint can appear in only one applied role.");
    }
    if (draft.rootMotion !== "inPlace" && !roles.has("pelvis")) return setMessage("Map the pelvis role to transfer root motion.");
    if (draft.rootMotion === "scaleToCharacter" &&
        !["left", "right"].some(side => ["UpperLeg", "LowerLeg", "Foot"].every(part => roles.has(side + part)))) {
      return setMessage("Map the upper leg, lower leg and foot on at least one side to scale motion.");
    }
    onApply({ ...draft, joints });
    setMessage(`Applied ${joints.length} joint mappings.`);
  }

  return <div className="pose-entry-body">
    <span className="pose-badge">{source.frameCount} {source.frameCount === 1 ? "frame" : "frames"}{source.frameTime ? ` · ${(1 / source.frameTime).toFixed(2)} fps` : ""}</span>
    <div className="pose-fields">
      {profilePicker("source", bvhHumanoid, sourceProfile, setSourceProfile)}
      {profilePicker("target", metaHuman, targetProfile, setTargetProfile)}
    </div>
    <div className="pose-profile-joints">
      {draft.joints.map(joint => <div key={joint.role} className="pose-joint-editor">
        <div className="pose-profile-heading"><strong>{joint.role}</strong><button type="button" aria-label={`Remove ${joint.role}`}
          onClick={() => setDraft({ ...draft, joints: draft.joints.filter(item => item.role !== joint.role) })}>×</button></div>
        <div className="pose-fields">
          {(["source", "target"] as const).map(side => {
            const paths = side === "source" ? source.joints : target;
            return <label key={side}>{side === "source" ? "Source joint" : "Target joint"}<select
              title={joint[side]} value={joint[side]} onChange={e => updateJoint(joint.role, { [side]: e.target.value })}>
              <option value="">Unmapped</option>
              {joint[side] && !paths.includes(joint[side]) && <option value={joint[side]}>{joint[side]} (missing)</option>}
              {paths.map(path => <option key={path} value={path}>{path}</option>)}
            </select></label>;
          })}
        </div>
      </div>)}
    </div>
    <div className="pose-toolbar">
      <input aria-label="New joint role" placeholder="Joint role" value={role} maxLength={128} onChange={e => setRole(e.target.value)}/>
      <button disabled={!role.trim() || draft.joints.length >= 1024 || draft.joints.some(joint => joint.role === role.trim())}
        onClick={() => { setDraft({ ...draft, joints: [...draft.joints, { role: role.trim(), source: "", target: "" }] }); setRole(""); }}>Add role</button>
    </div>
    <label>Root motion<select value={draft.rootMotion} onChange={e => setDraft({ ...draft, rootMotion: e.target.value as PoseRetarget["rootMotion"] })}>
      <option value="inPlace">In place (keep vertical motion)</option><option value="preserveDistance">Preserve distance</option>
      <option value="scaleToCharacter">Scale to character</option>
    </select></label>
    <div className="pose-fields">
      {(["horizontalScale", "verticalScale"] as const).map(key => <label key={key}>{key === "horizontalScale" ? "Horizontal scale" : "Vertical scale"}
        <NumberInput min={0} max={1000} step={0.05} value={draft[key]} disabled={key === "horizontalScale" && draft.rootMotion === "inPlace"}
          onChange={e => { const n = Number(e.target.value); if (n >= 0 && n <= 1000) setDraft({ ...draft, [key]: n }); }}/></label>)}
    </div>
    <button onClick={commit}>Apply retarget mapping</button>
    <details className="pose-source-details">
      <summary>Manage rig profiles</summary>
      <div className="pose-joint-editor">
        <label>Profile name<input value={name} maxLength={128} onChange={e => setName(e.target.value)}/></label>
        <div className="pose-entry-actions">{(["source", "target"] as const).map(side => <button key={side} disabled={!name.trim()}
          onClick={() => { try { storeProfile(profileFromDraft(side)); } catch (error) { setMessage(String(error)); } }}>
          {profiles.some(profile => profile.name === name.trim()) ? "Replace" : "Save"} {side} profile
        </button>)}</div>
        <div className="pose-entry-actions">{(["source", "target"] as const).map(side => <button key={side} disabled={!name.trim()}
          onClick={() => void exportProfile(side)}>Export {side} JSON…</button>)}</div>
        <label>Import rig profile JSON<input type="file" accept=".json,application/json" onChange={async e => {
          const file = e.currentTarget.files?.[0];
          e.currentTarget.value = "";
          if (!file) return;
          try {
            if (file.size > 1024 * 1024) throw new Error("Rig profiles must be smaller than 1 MiB.");
            const profile = parseRigProfile(JSON.parse(await file.text()));
            if (loadRigProfiles().some(existing => existing.name === profile.name)) throw new Error("A profile with that name already exists.");
            storeProfile(profile);
          } catch (error) { setMessage(String(error)); }
        }}/></label>
        <button disabled={!profiles.some(profile => profile.name === name.trim())} onClick={() => {
          try {
            setProfiles(removeRigProfile(name.trim()));
            setSourceProfile("");
            setTargetProfile("");
            setMessage("Removed the saved profile.");
          } catch (error) { setMessage(String(error)); }
        }}>Remove named profile</button>
      </div>
    </details>
    {message && <p className="pose-note" role="status">{message}</p>}
  </div>;
}
