import {useId,useState} from "react";
import {isTauri} from "@tauri-apps/api/core";
import {PrimSelectionPicker} from "./PrimSelectionPicker";

export function HandoffSelection({
 graph,
 selection,
 onChange,
 disabled,
 pickerTitle = "Choose handoff objects",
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
 const modeName=useId();
 return <details className="node-options handoff-selection"><summary>Contents · {selection==null?"Whole scene":`${selection.length} selections`}</summary>
  <div className="handoff-modes">
   <label><input type="radio" name={modeName} checked={selection==null} disabled={disabled} onChange={()=>onChange(null)}/> Whole scene</label>
   <label><input type="radio" name={modeName} checked={selection!=null} disabled={disabled} onChange={()=>onChange(selection || [])}/> Selected objects</label>
  </div>
  {selection!=null&&<><button disabled={disabled||!isTauri()} onClick={()=>setOpen(true)} title={selectionHint}>Choose objects…</button>{!selection.length&&<p className="hint">Choose at least one object.</p>}
   {selection.map(path=><div className="handoff-selection-chip" key={path} title={path}><span>{path.split("/").pop()}</span><button type="button" disabled={disabled} aria-label={`Remove ${path}`} onClick={()=>onChange(selection.filter(value=>value!==path))}>×</button></div>)}
  </>}

  <PrimSelectionPicker
   open={open}
   graph={graph}
   selection={selection || []}
   disabled={disabled}
   onChange={onChange}
   onClose={()=>setOpen(false)}
   title={pickerTitle}
   description="Tick an object to include it and all its children. Use the arrows to explore the scene."
  />
 </details>;
}
