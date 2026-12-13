import {useId,useState} from "react";
import {isTauri} from "@tauri-apps/api/core";
import {PrimSelectionPicker} from "./PrimSelectionPicker";
import {PrimSelectionTable} from "./PrimSelectionTable";
import {CanvasPickButton, ReferenceChoice} from "./CanvasReferencePicker";

function isPattern(value: string) {
 return /[*?]/.test(value);
}

function validateSelection(value: string) {
 if (isPattern(value)) {
  if (value.length > 512 || /\s/.test(value)) return "Enter a wildcard pattern up to 512 characters without spaces.";
 } else if (!/^\/(?:[^/\s.{}\[\]]+\/)*[^/\s.{}\[\]]+$/.test(value) || value.length > 4096) {
  return "Enter an absolute USD prim path or a wildcard such as *Body*.";
 }
}

export function HandoffSelection({
 graph,
 selection,
 onChange,
 disabled,
 pickerTitle = "Select handoff prims",
 selectionHint = "Selections include children and required materials, rigs and parent transforms. Unselected objects remain in the live output.",
}: {
 graph: string;
 selection?: string[] | null;
 onChange: (value: string[] | null) => void;
 disabled: boolean;
 pickerTitle?: string;
 selectionHint?: string;
}){
 const [open,setOpen]=useState(false);
 const [picked,setPicked]=useState("");
 const modeName=useId();
 return <details className="node-options handoff-selection"><summary>Contents · {selection==null?"Whole scene":`${selection.length} selections`}</summary>
  <div className="handoff-modes">
   <label><input type="radio" name={modeName} checked={selection==null} disabled={disabled} onChange={()=>onChange(null)}/> Whole scene</label>
   <label><input type="radio" name={modeName} checked={selection!=null} disabled={disabled} onChange={()=>onChange(selection || [])}/> Selected objects</label>
  </div>
  {selection!=null&&<>
   <div className="handoff-search">
    <button type="button" disabled={disabled||!isTauri()} onClick={()=>setOpen(true)} title={selectionHint}>Browse prims…</button>
    {!disabled && <CanvasPickButton onPick={path=>{
     const normalized = path.startsWith("/Handoff/") ? "/Scene/" + path.slice("/Handoff/".length) : path;
     if(selection.length)setPicked(normalized);
     else onChange([normalized]);
    }}/>}
   </div>
   <p className="hint">Add paths or wildcard rules such as <code>*Body*</code>. Rules are evaluated when you create the handoff.</p>
   <PrimSelectionTable values={selection} onChange={onChange} disabled={disabled}
    validate={validateSelection} isPattern={isPattern} maxRows={1000}/>
   {picked&&<ReferenceChoice path={picked} current={selection.join(", ")} onCancel={()=>setPicked("")}
    onReplace={()=>{onChange([picked]);setPicked("");}}
    onAdd={()=>{if(selection.length<1000)onChange([...new Set([...selection,picked])]);setPicked("");}}/>}
  </>}

  {open && selection!=null && <PrimSelectionPicker
   open
   graph={graph}
   selection={selection || []}
   disabled={disabled}
   onChange={onChange}
   onClose={()=>setOpen(false)}
   title={pickerTitle}
   validate={validateSelection}
   isPattern={isPattern}
   selectionHint="Wildcard rows are evaluated against the upstream scene when the handoff is created."
   description="Tick an object to include it and all its children. Use the arrows to explore the scene."
  />}
 </details>;
}
