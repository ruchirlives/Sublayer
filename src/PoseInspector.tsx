import { CanvasReferenceSelect } from "./CanvasReferencePicker";
import { Fragment, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { PoseEntry, PoseJoint, PoseMapping, PoseSettings, Dependency } from "./fileRegistry";
import { NumberInput } from "./NumberInput";
import type { PoseEditing, PoseRigUiState } from "./PoseViewportEditor";
import { PoseRigControls } from "./PoseRigControls";
import { PoseFacialControls } from "./PoseFacialControls";
import type { RestJoint } from "./poseRigSolver";
import { BvhSourceSettings, PoseRetargetEditor, type BvhInfo } from "./PoseRetargetEditor";
import "./PoseInspector.css";

type Skeleton = {path:string; joints:string[]; parents?:number[]; poseJoints:PoseJoint[]; restJoints?:RestJoint[]; blendShapes:string[];blendShapeWeights:number[]; bvhSource?:boolean; instanceProxy?:boolean; hasFacialRig?:boolean; facialControls?:string[]};
type Scan = {skeletons:Skeleton[]; animations:{path:string;startTime:number; name:string; bvh?:BvhInfo}[]};
const leaf = (path:string) => path.split(/[\\/]/).filter(Boolean).pop() || path;
const readable = (name:string) => name.replace(/_/g," ");
const animationLabel = (path:string) => `${readable(leaf(path.substring(0,path.lastIndexOf("/"))))} · ${readable(leaf(path))}`;

export function PoseInspector({value,graph,dependencies,onChange,onStatus,currentFrame,editing,onEdit,rigState,onChangeRigState}:{
 value?:PoseSettings|null; graph:string; dependencies:Dependency[];
 onChange:(v:PoseSettings,d?:Dependency[])=>void; onStatus:(s:string)=>void;
 currentFrame:number; editing:PoseEditing|null; onEdit:(edit:Omit<PoseEditing,"nodeId">|null)=>void;
 rigState:PoseRigUiState; onChangeRigState:(patch:Partial<PoseRigUiState>)=>void;
}) {
 const cfg=value || {entries:[],mappings:[]};
 const latest=useRef({cfg,dependencies,onChange}); latest.current={cfg,dependencies,onChange};
 const [scan,setScan]=useState<Scan|null>(null);
 const [busy,setBusy]=useState<string|null>(null);
 const [sourcePath,setSourcePath]=useState("");
 const [captureSkeleton,setCaptureSkeleton]=useState("");
 const [expandedEntries,setExpandedEntries]=useState<string[]>([]);
 const skeletons=(scan?.skeletons || []).filter(skeleton=>!skeleton.bvhSource&&!skeleton.instanceProxy);
 const available=(scan?.animations || []).filter(a=>!cfg.entries.some(e=>!e.dependencyId && e.animationPath===a.path));
 const selectedSource=available.some(a=>a.path===sourcePath)?sourcePath:available[0]?.path || "";
 const selectedSkeleton=skeletons.some(s=>s.path===captureSkeleton)?captureSkeleton:skeletons[0]?.path || "";
 const updateEntry=(id:string,patch:Partial<PoseEntry>)=>onChange({...cfg,entries:cfg.entries.map(e=>e.id===id?{...e,...patch}:e)});
 const updateMapping=(id:string,patch:Partial<PoseMapping>)=>{
  const current=latest.current;
  current.onChange({...current.cfg,mappings:current.cfg.mappings.map(row=>row.id===id?{...row,...patch}:row)});
 };
 async function inspect(capture=false):Promise<Scan> {
  const upstream=JSON.parse(graph);
  if(!capture)upstream.nodes=upstream.nodes.map((n:Record<string,unknown>)=>n.id===upstream.targetNodeId?{...n,pose:{entries:[],mappings:[]}}:n);
  return invoke<Scan>("usd_request",{request:{operation:"inspect_stage_skeletons",frame:currentFrame,graph:upstream}});
 }
 async function scanInput(){setBusy("Scanning input…");try{setScan(await inspect());}catch(e){onStatus(String(e));}finally{setBusy(null);}}
 function addUpstream(){
  const anim=available.find(a=>a.path===selectedSource);
  if(!anim)return;
  const entry:PoseEntry={id:crypto.randomUUID(),name:anim.bvh?anim.name:animationLabel(anim.path),
   animationPath:anim.path,mode:"clip",poseTime:anim.bvh?0:anim.startTime,
   ...(anim.bvh?{bvh:{metersPerUnit:0.01,upAxis:"Y",forwardAxis:"Z",referenceFrame:null}}:{})};
  onChange({...cfg,entries:[...cfg.entries,entry]});
 }
 async function createPose(){setBusy("Capturing current pose…");try{
  const result=await inspect(true);
  const skeleton=result.skeletons.find(s=>s.path===selectedSkeleton);
  if(!skeleton?.poseJoints.length)throw new Error("Select a valid skeleton and scan the input first.");
  const entry:PoseEntry={id:crypto.randomUUID(),name:`Pose ${latest.current.cfg.entries.filter(e=>e.joints).length+1}`,animationPath:"",mode:"pose",poseTime:currentFrame,joints:skeleton.poseJoints,blendShapes:skeleton.blendShapes,blendShapeWeights:skeleton.blendShapeWeights};
  const current=latest.current;const existing=current.cfg.mappings.find(r=>r.skeletonPath===skeleton.path);
  const mappings=existing?current.cfg.mappings.map(r=>r.id===existing.id?{...r,entryId:entry.id,enabled:true,retarget:undefined}:r):[...current.cfg.mappings,{id:crypto.randomUUID(),skeletonPath:skeleton.path,entryId:entry.id,enabled:true}];
  current.onChange({...current.cfg,entries:[...current.cfg.entries,entry],mappings});
  onEdit({entryId:entry.id,skeletonPath:skeleton.path,jointIndex:0});
 }catch(e){onStatus(String(e));}finally{setBusy(null);}}
 function editPose(entry:PoseEntry){const row=cfg.mappings.find(r=>r.entryId===entry.id);if(!row){onStatus("Map this pose to a skeleton before editing bones.");return;}onEdit({entryId:entry.id,skeletonPath:row.skeletonPath,jointIndex:0});}
 const unusedSkeleton=skeletons.find(s=>!cfg.mappings.some(r=>r.skeletonPath===s.path));
 return <div className="inspector-stack pose-inspector pose-node-inspector">
  <div className="inspector-section-toolbar">
   <button type="button" disabled={!!busy} onClick={scanInput}>Scan inputs</button>
   {busy && <span className="hint" role="status">{busy}</span>}
  </div>
  <section className="inspector-section inspector-stack">
   <div className="inspector-section-toolbar">
    <strong>Animation assignments</strong>
    <button type="button" disabled={!unusedSkeleton || !!busy}
      onClick={()=>unusedSkeleton && onChange({...cfg,mappings:[...cfg.mappings,{id:crypto.randomUUID(),skeletonPath:unusedSkeleton.path,entryId:null}]})}>
     Add assignment
    </button>
   </div>
   <div className="inspector-table-scroll inspector-table-panel">
    <table className="inspector-table pose-mappings" aria-label="Pose animation assignments">
     <colgroup><col className="inspector-row-toggle"/><col/><col/><col className="inspector-row-action"/></colgroup>
     <thead><tr><th scope="col">On</th><th scope="col">Skeleton</th><th scope="col">Animation or pose</th><th scope="col" aria-label="Actions"/></tr></thead>
     <tbody>
      {!cfg.mappings.length && <tr><td colSpan={4} className="inspector-table-empty">
       {scan ? (skeletons.length ? "Add an assignment to apply a pose or clip." : "No target skeletons found.") : "Scan inputs to find target skeletons."}
      </td></tr>}
      {cfg.mappings.map(row => {
       const entry=cfg.entries.find(item=>item.id===row.entryId);
       const source=entry?.bvh ? scan?.animations.find(animation=>animation.path===entry.animationPath)?.bvh : undefined;
       const target=entry?.bvh ? skeletons.find(skeleton=>skeleton.path===row.skeletonPath)?.joints : undefined;
       return <Fragment key={row.id}>
        <tr className={row.enabled===false?"pose-muted-row":undefined}>
         <td><input type="checkbox" aria-label="Enable assignment" checked={row.enabled!==false}
           onChange={event=>updateMapping(row.id,{enabled:event.target.checked})}/></td>
         <td><CanvasReferenceSelect aria-label="Target skeleton" title={row.skeletonPath} value={row.skeletonPath}
           onValueChange={path=>{if(path!==row.skeletonPath)updateMapping(row.id,{skeletonPath:path,retarget:undefined});}}>
          {!skeletons.some(s=>s.path===row.skeletonPath)&&<option value={row.skeletonPath}>{readable(leaf(row.skeletonPath))}</option>}
          {skeletons.map(s=><option key={s.path} value={s.path} title={s.path}>{readable(leaf(s.path))}</option>)}
         </CanvasReferenceSelect></td>
         <td><select aria-label="Assigned animation or pose" title={entry?.name || "Keep upstream pose"} value={row.entryId || ""}
           onChange={event=>updateMapping(row.id,{entryId:event.target.value || null,retarget:undefined})}>
          <option value="">Keep upstream pose</option>
          {cfg.entries.map(item=><option key={item.id} value={item.id}>{item.name}</option>)}
         </select></td>
         <td><button type="button" className="inspector-remove-row" aria-label="Remove assignment" title="Remove assignment"
           onClick={()=>onChange({...cfg,mappings:cfg.mappings.filter(item=>item.id!==row.id)})}>×</button></td>
        </tr>
        {entry?.bvh && <tr><td colSpan={4} className="pose-detail-cell">
         <details className="pose-retarget-details">
          <summary>BVH retargeting · {row.retarget ? row.retarget.joints.length + " mapped joints" : "Set up joints"}</summary>
          {source&&target?.length ? <PoseRetargetEditor key={JSON.stringify([entry.id,row.skeletonPath,row.retarget,source.joints,target])}
           source={source} target={target} value={row.retarget}
           onApply={retarget=>{updateMapping(row.id,{retarget});onStatus("Applied "+retarget.joints.length+" BVH joint mappings.");}}/>
           : <p className="hint">Scan inputs to find this BVH animation and skeleton.</p>}
         </details>
        </td></tr>}
       </Fragment>;
      })}
     </tbody>
    </table>
   </div>
  </section>
  <section className="inspector-section inspector-stack">
   <div className="inspector-section-toolbar"><strong>Pose and animation library</strong></div>
   <div className="pose-source-row">
    <select aria-label="Capture skeleton" value={selectedSkeleton} onChange={event=>setCaptureSkeleton(event.target.value)} disabled={!skeletons.length}>
     <option value="" disabled>Choose skeleton</option>
     {skeletons.map(s=><option key={s.path} value={s.path} title={s.path}>{readable(leaf(s.path))}</option>)}
    </select>
    <button type="button" disabled={!selectedSkeleton || !!busy} onClick={createPose}>Capture frame {currentFrame}</button>
   </div>
   {!!available.length && <div className="pose-source-row">
    <select aria-label="Upstream animation" value={selectedSource} onChange={event=>setSourcePath(event.target.value)}>
     {available.map(a=><option title={a.path} key={a.path} value={a.path}>{a.bvh?a.name:animationLabel(a.path)}</option>)}
    </select>
    <button type="button" onClick={addUpstream}>Add animation</button>
   </div>}
   <div className="inspector-table-scroll inspector-table-panel">
    <table className="inspector-table pose-library-table" aria-label="Pose and animation library">
     <colgroup><col/><col className="pose-library-type"/></colgroup>
     <thead><tr><th scope="col">Name</th><th scope="col">Type</th></tr></thead>
     <tbody>
      {!cfg.entries.length && <tr><td colSpan={2} className="inspector-table-empty">Capture a pose or scan connected USD and BVH animations.</td></tr>}
      {cfg.entries.map(entry=>{
       const editingEntry=editing?.entryId===entry.id;
       const expanded=editingEntry || expandedEntries.includes(entry.id);
       return <Fragment key={entry.id}>
        <tr>
         <td><button type="button" className="pose-library-toggle" aria-expanded={expanded} disabled={editingEntry}
           onClick={()=>setExpandedEntries(current=>current.includes(entry.id)
            ? current.filter(id=>id!==entry.id) : [...current,entry.id])}>
          <span aria-hidden="true">{expanded ? "▾" : "▸"}</span>
          <span title={entry.name}>{entry.name}</span>
         </button></td>
         <td>{entry.joints?"Editable pose":entry.bvh?"BVH":entry.mode==="clip"?"USD clip":"USD pose"}</td>
        </tr>
        {expanded && <tr><td colSpan={2} className="pose-detail-cell">
         <div className="pose-entry-body"><label>Name<input aria-label="Entry name" value={entry.name} onChange={e=>updateEntry(entry.id,{name:e.target.value})}/></label>
          {!entry.joints && <div className="pose-fields"><label>Playback<select value={entry.mode} onChange={e=>updateEntry(entry.id,{mode:e.target.value as "pose"|"clip"})}><option value="clip">Animation clip</option><option value="pose">Pose at frame</option></select></label>{entry.mode==="pose"&&<label>{entry.bvh?"BVH frame (zero-based)":"Frame"}<NumberInput min={entry.bvh?0:undefined} max={entry.bvh?9999:undefined} step={entry.bvh?1:undefined} value={entry.poseTime} onChange={e=>{const n=Number(e.target.value);if(!entry.bvh || (Number.isInteger(n)&&n>=0&&n<10000))updateEntry(entry.id,{poseTime:n});}}/></label>}</div>}
          {entry.bvh&&<BvhSourceSettings value={entry.bvh} onChange={bvh=>updateEntry(entry.id,{bvh})}/>}
          {entry.joints && <button onClick={()=>editing?.entryId===entry.id?onEdit(null):editPose(entry)}>{editing?.entryId===entry.id?"Finish editing":"Edit rig / bones in viewport"}</button>}
          {entry.joints && (() => {
            const mappedRow = cfg.mappings.find(r => r.entryId === entry.id);
            const skelInfo = mappedRow ? skeletons.find(s => s.path === mappedRow.skeletonPath) : undefined;
            const hasFaceJoints = entry.joints.some(j => j.name.includes("FACIAL_"));
            if (!skelInfo?.hasFacialRig && !hasFaceJoints && !entry.facialControls) return null;
            return (
              <PoseFacialControls
                value={entry.facialControls}
                availableControls={skelInfo?.facialControls}
                onChange={facialControls => updateEntry(entry.id, { facialControls })}
                onStatus={onStatus}
              />
            );
          })()}
          {entry.joints && editing?.entryId===entry.id && (
           <PoseRigControls
            joints={entry.joints}
            restJoints={skeletons.find(s=>s.path===editing.skeletonPath)?.restJoints}
            parents={skeletons.find(s=>s.path===editing.skeletonPath)?.parents}
            rigState={rigState}
            onChangeRigState={onChangeRigState}
            onApplyJoints={nextJoints=>updateEntry(entry.id,{joints:nextJoints})}
            onStatus={onStatus}
           />
          )}
          {entry.joints && editing?.entryId===entry.id && (()=>{const joint=entry.joints[editing.jointIndex];return joint?<details className="pose-rig-group" open={rigState.mode==="fk" || undefined}><summary>Selected joint fine-tune ({leaf(joint.name)})</summary><div className="pose-joint-editor" style={{marginTop:6}}><label>Joint<select value={editing.jointIndex} onChange={e=>onEdit({...editing,jointIndex:Number(e.target.value)})}>{entry.joints.map((j,i)=><option key={j.name} value={i}>{leaf(j.name)}</option>)}</select></label>{(["rotationOffset","translationOffset"] as const).map(key=><div key={key}><span className="pose-note">{key==="rotationOffset"?"Local rotation offset (°)":"Local translation offset"}</span><div className="pose-axis-fields">{["X","Y","Z"].map((axis,index)=><label key={axis}>{axis}<NumberInput step={key==="rotationOffset"?1:0.01} value={joint[key][index]} onChange={e=>{const v=[...joint[key]] as [number,number,number];v[index]=Number(e.target.value);updateEntry(entry.id,{joints:entry.joints!.map((j,i)=>i===editing.jointIndex?{...j,[key]:v}:j)});}}/></label>)}</div></div>)}<button onClick={()=>updateEntry(entry.id,{joints:entry.joints!.map((j,i)=>i===editing.jointIndex?{...j,rotationOffset:[0,0,0],translationOffset:[0,0,0]}:j)})}>Reset joint offsets</button></div></details>:null;})()}
          <div className="pose-entry-actions"><button onClick={()=>onChange({...cfg,entries:[...cfg.entries,{...structuredClone(entry),id:crypto.randomUUID(),name:`${entry.name} copy`}]})}>Duplicate</button><button onClick={()=>{onChange({...cfg,entries:cfg.entries.filter(e=>e.id!==entry.id),mappings:cfg.mappings.map(r=>r.entryId===entry.id?{...r,entryId:null,retarget:undefined}:r)});if(editing?.entryId===entry.id)onEdit(null);}}>Delete</button></div>
          {!entry.joints && <details className="pose-source-details"><summary>Source path</summary><code>{entry.dependencyId?dependencies.find(d=>d.id===entry.dependencyId)?.path:"Upstream stage"}<br/>{entry.animationPath}</code></details>}
         </div>
        </td></tr>}
       </Fragment>;
      })}
     </tbody>
    </table>
   </div>
  </section>
 </div>;
}
