import {useEffect,useId,useRef,useState,type ReactNode} from "react";
import {invoke} from "@tauri-apps/api/core";
import {createPortal} from "react-dom";
import {PrimSelectionTable} from "./PrimSelectionTable";

type Prim = {path:string;name:string;type:string;instance:boolean;instanceProxy:boolean;hasChildren:boolean;replaceable?:boolean};
type Children = {children:Prim[];nextOffset:number|null};

export type PrimSelectType = "Mesh" | "BasisCurves" | "Material" | "Volume" | "Prim" | "Any";

export function PrimSelectionPicker({graph, selection, onChange, disabled, open, onClose, onDone, title, description, selectType, single, selectionHint, accepts, validate, isPattern}: {
 graph: string;
 selection: string[];
 onChange: (selection: string[]) => void;
 disabled?: boolean;
 open: boolean;
 onClose: () => void;
 onDone?: () => void;
 title: string;
 description: string;
 selectType?: PrimSelectType;
 single?: boolean;
 selectionHint?: string;
 accepts?: (path: string) => boolean;
 validate?: (value: string) => string | undefined;
 isPattern?: (value: string) => boolean;
}) {
 const defaultTypeFilter = selectType && selectType !== "Any" && selectType !== "Prim" ? selectType : "";
 const [search,setSearch]=useState(""),[rows,setRows]=useState<Record<string,Children>>({}),[expanded,setExpanded]=useState<Set<string>>(new Set(["/"])),[busy,setBusy]=useState(false),[error,setError]=useState("");
 const [typeFilter,setTypeFilter]=useState(defaultTypeFilter);
 const generation=useRef(0);
 const [pattern,setPattern]=useState(false);
 const modeName=useId();
 useEffect(()=>{if(open)setTypeFilter(defaultTypeFilter);},[open,defaultTypeFilter]);
 const trimmedSearch=search.trim();
 const flatList=!!trimmedSearch||!!typeFilter;
 async function load(parent:string,offset=0,token=generation.current){
  setBusy(true);
  try{
   const value=await invoke<Children>("usd_request",{request:{operation:"scene_children",graph,parent,offset,search:trimmedSearch,searchPattern:pattern,
    ...(typeFilter?{primType:typeFilter}:{}),
    ...(selectType==="Prim"?{replacementPicker:true}:{})}});
   if(token!==generation.current)return;
   setRows(old=>({...old,[parent]:{...value,children:offset?[...(old[parent]?.children || []),...value.children]:value.children}}));setError("");
  }catch(e){if(token===generation.current)setError(String(e));}finally{if(token===generation.current)setBusy(false);}
 }
 useEffect(()=>{
  generation.current++;setRows({});setExpanded(new Set(["/"]));setError("");
  if(!open){setBusy(false);return;}
  const token=generation.current;const timer=setTimeout(()=>void load("/",0,token),trimmedSearch?300:0);
  return ()=>{clearTimeout(timer);generation.current++;};
 },[graph,search,open,selectType,pattern,typeFilter]);
 function toggle(path:string){
  const chosen=selection;
  onChange(chosen.includes(path) ? chosen.filter(p=>p!==path)
   : single ? [path] : selectType ? [...chosen,path] : [...chosen.filter(p=>!p.startsWith(path+"/")),path]);
 }
 function canSelect(prim:Prim){
  return (selectType==="Prim" ? !!prim.replaceable : !selectType || selectType==="Any" || prim.type===selectType)
    && (!!selectType || !prim.instanceProxy)
    && !(selectType==="BasisCurves" && prim.instanceProxy)
    && (!accepts || accepts(prim.path));
 }
 const matchingPaths=flatList && ((pattern&&trimmedSearch) || typeFilter) ? (rows["/"]?.children ?? []).filter(canSelect).map(prim=>prim.path) : [];
 const canAddPattern=!single && pattern && !!trimmedSearch && !!validate && !validate(trimmedSearch) && !selection.includes(trimmedSearch);
 function addMatches(){
  const paths=new Set([...selection,...matchingPaths]);
  onChange([...paths].filter(path=>{
   if(selectType)return true;
   for(let slash=path.lastIndexOf("/");slash>0;slash=path.lastIndexOf("/",slash-1)){
    if(paths.has(path.slice(0,slash)))return false;
   }
   return true;
  }));
 }
 function tree(parent:string,depth:number):ReactNode{return <ul className="handoff-tree-list">{rows[parent]?.children.map(prim=>{
  const chosen=selection;
  const ancestor=!selectType && chosen.find(p=>prim.path.startsWith(p+"/"));
  const direct=chosen.includes(prim.path);
  const partial=!selectType&&!ancestor&&!direct&&chosen.some(p=>p.startsWith(prim.path+"/"));
  const isExpanded=expanded.has(prim.path);
  const selectable=(selectType==="Prim" ? prim.replaceable : !selectType || selectType==="Any" || prim.type===selectType)
    && (!accepts || accepts(prim.path));
  const detail=selectType?(prim.instanceProxy&&prim.type===selectType?"Instance proxy":""):ancestor?"Included by parent":prim.instanceProxy?"Select its containing instance":prim.instance?"Whole instance":partial?"Contains selections":"";
  return <li key={prim.path}>
   <div className={"handoff-object-row "+(direct||ancestor?"included":"")} style={{paddingLeft:flatList?8:8+depth*18}}>
    {!flatList&&prim.hasChildren?<button className="handoff-expand" type="button" aria-label={`${isExpanded?"Collapse":"Expand"} ${prim.name}`} aria-expanded={isExpanded} disabled={busy} onClick={()=>{
     setExpanded(old=>{const next=new Set(old);next.has(prim.path)?next.delete(prim.path):next.add(prim.path);return next;});
     if(!isExpanded&&!rows[prim.path])void load(prim.path);
    }}>{isExpanded?"▾":"▸"}</button>:<span className="handoff-expand-space" aria-hidden="true"/>}
    <label className="handoff-object-label" title={ancestor?`Included by ${ancestor}. Remove that selection to choose its children individually.`:prim.instanceProxy&&(!selectType||selectType==="BasisCurves")?`${prim.path} · Instance proxy cannot be selected directly.`:prim.path}>
     {selectable && <input type="checkbox" ref={input=>{if(input)input.indeterminate=partial;}} checked={!!ancestor||direct} disabled={disabled||!!ancestor||((!selectType||selectType==="BasisCurves")&&prim.instanceProxy)} onChange={()=>toggle(prim.path)}/>}
     <span className="handoff-object-text"><span className="handoff-object-name">{prim.name}</span>{flatList&&<small className="handoff-object-path">{prim.path}</small>}</span>
     <span className="handoff-object-type">{prim.type}</span>
    </label>
    {detail&&<small className="handoff-object-state">{detail}</small>}
   </div>
   {!flatList&&isExpanded&&tree(prim.path,depth+1)}
  </li>;
 })}{rows[parent]?.nextOffset!=null&&<li><button className="handoff-more" disabled={busy} onClick={()=>void load(parent,rows[parent].nextOffset!)}>Show more objects…</button></li>}</ul>;}
 const chosen=selection;
 return open ? createPortal(<div className="override-backdrop" onKeyDown={event=>{if(event.key==="Escape"){event.stopPropagation();onClose();}}}><section className="override-modal handoff-picker" role="dialog" aria-modal="true" aria-labelledby={`${modeName}-title`}>
   <div className="handoff-picker-heading"><h2 id={`${modeName}-title`}>{title}</h2><button type="button" onClick={()=>onClose()} aria-label="Close object picker">×</button></div>
   <p className="hint">{description}</p>
   <div className="handoff-picker-body">
    <section className="handoff-object-browser" aria-label="Input prims">
     <div className="handoff-search"><input autoFocus aria-label="Search input prims" maxLength={512} placeholder={pattern?"Pattern, e.g. */Body*":"Search objects by name or path…"} value={search} onChange={e=>setSearch(e.target.value)}/>{search&&<button type="button" onClick={()=>setSearch("")}>Clear search</button>}</div>
     <div className="prim-pattern-mode">
      <label><input type="checkbox" checked={pattern} onChange={e=>setPattern(e.target.checked)}/> Match wildcard pattern</label>
      <select aria-label="Filter by prim type" value={typeFilter} onChange={e=>setTypeFilter(e.target.value)}>
       <option value="">All types</option>
       <option value="BasisCurves">Curves (BasisCurves)</option>
       <option value="Mesh">Meshes (Mesh)</option>
       <option value="Material">Materials</option>
       <option value="Volume">Volumes</option>
      </select>
      {!single&&matchingPaths.length>0&&<button type="button" disabled={disabled||busy} onClick={addMatches}>Add loaded matches ({matchingPaths.length})</button>}
      {canAddPattern&&<button type="button" disabled={disabled||busy} onClick={()=>onChange([...selection,trimmedSearch])}>Add pattern</button>}
     </div>
     <div className="handoff-tree-heading"><strong>{trimmedSearch?"Search results":typeFilter?`${typeFilter} objects`:"Scene hierarchy"}</strong>{!flatList&&<button type="button" onClick={()=>setExpanded(new Set(["/"]))}>Collapse all</button>}</div>
     <div className="handoff-object-tree" aria-busy={busy}>
      {tree("/",0)}
      {busy&&<p className="hint" role="status">Loading objects…</p>}
      {!busy&&rows["/"]&&!rows["/"].children.length&&<p className="hint">{trimmedSearch?"No matching objects. Try another name.":typeFilter?`No ${typeFilter} objects found.`:"No objects available."}</p>}
     </div>
    </section>
    <section className="handoff-selected" aria-label="Selected objects">
     <div className="handoff-selected-heading"><strong>Selected ({chosen.length})</strong><button type="button" disabled={disabled||!chosen.length} onClick={()=>onChange([])}>Clear all</button></div>
     <p className="hint">{selectionHint ?? (selectType ? (single ? `Choose one ${selectType.toLowerCase()}.` : `Choose the ${selectType.toLowerCase()} objects to replace.`) : "Each selection includes its entire subtree.")}</p>
     {!chosen.length&&!validate&&<p className="handoff-selection-empty">Nothing selected yet.<br/>Tick objects in the scene list.</p>}
     <PrimSelectionTable values={chosen} onChange={onChange} disabled={disabled} single={single} validate={validate} isPattern={isPattern}/>
    </section>
   </div>
   {error&&<p role="alert">{error}</p>}
   <div className="handoff-picker-footer"><span>{chosen.length?selectType?`${chosen.length} selected`:`${chosen.length} selections · children included`:"No objects selected"}</span><button className="primary" type="button" onClick={onDone || onClose}>{onDone ? "Apply picks" : "Done"}</button></div>
  </section></div>,document.body) : null;
}
