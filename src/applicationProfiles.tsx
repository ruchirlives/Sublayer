import {defaultEditScope,preparationProfileSignature,addMissingProfiles,editCategories,scopeCapability,updateApplicationProfile,parseApplicationCatalog} from "./profilePolicy";
import {createContext,useContext,useEffect,useState,type ReactNode} from "react";
import {invoke,isTauri} from "@tauri-apps/api/core";
import type {Data} from "./fileRegistry";
import {NumberInput} from "./NumberInput";
import defaults from "../src-tauri/application-defaults.json";

export type Capability={status:"supported"|"unsupported"|"unverified";reason:string};
export type ApplicationProfile={id:string;revision:number;app:string;applicationVersion:string;adapterVersion:number;upAxis:"Y"|"Z";metersPerUnit:number;scale:number;executable:string;importBehavior:string;exportBehavior:string;capabilities:Record<string,Capability>};
export type MegascansLibrarySettings={libraryRoot:string;downloadsDirs:string[];socketEnabled:boolean;socketPort:number};
export type ApplicationCatalog={version:number;revision?:number;applications:ApplicationProfile[];megascansLibrary?:MegascansLibrarySettings;defaultEcorchePath?:string};
export type PolicySnapshot={profile:ApplicationProfile;editScope:string[]};
export function findProfile(catalog:ApplicationCatalog,data:Pick<Data,"app"|"applicationProfileId">){return catalog.applications.find(p=>p.id===data.applicationProfileId);}
const Context=createContext<{catalog:ApplicationCatalog;path:string;error:string;reload:()=>Promise<void>;save:(value:ApplicationCatalog)=>Promise<void>}>({catalog:{version:1,applications:[]},path:"",error:"",reload:async()=>{},save:async()=>{}});
export const useApplicationCatalog=()=>useContext(Context);
export function ApplicationCatalogProvider({children}:{children:ReactNode}){
 const [catalog,setCatalog]=useState<ApplicationCatalog>(isTauri()?{version:1,applications:[]}:defaults as ApplicationCatalog);
 const [path,setPath]=useState(""),[error,setError]=useState("");
 async function reload(){try{const value=await invoke<{catalog:ApplicationCatalog;path:string}>("load_application_profiles");setCatalog(value.catalog);setPath(value.path);setError("");}catch(e){setCatalog({version:1,applications:[]});setError(String(e));}}
 useEffect(()=>{if(isTauri())void reload();},[]);
 async function save(value:ApplicationCatalog){value={...value,revision:Math.max(value.revision || 1,(catalog.revision || 1)+1)};await invoke("save_application_profiles",{catalog:value});await reload();}
 return <Context.Provider value={{catalog,path,error,reload,save}}>{children}</Context.Provider>;
}
export function ApplicationSettings({focusProfileId,focusVisit}:{focusProfileId?:string;focusVisit?:number}){
 const state=useApplicationCatalog();
 const [text,setText]=useState(JSON.stringify(state.catalog,null,2)),[dirty,setDirty]=useState(false),[message,setMessage]=useState(""),[busy,setBusy]=useState(false),[selected,setSelected]=useState<string>("");
 useEffect(()=>{if(!dirty)setText(JSON.stringify(state.catalog,null,2));},[state.catalog,dirty]);
 let draft:ApplicationCatalog|null=null,parseError="";
 try{draft=parseApplicationCatalog(text);}catch(e){parseError=String(e);}
 function edit(mutator:(value:ApplicationCatalog)=>void){if(!draft)return;const next=structuredClone(draft);mutator(next);setText(JSON.stringify(next,null,2));setDirty(true);}
 function update(id:string,patch:Partial<ApplicationProfile>){if(!draft)return;const next=updateApplicationProfile(draft,state.catalog,id,patch);setText(JSON.stringify(next,null,2));if(patch.id && patch.id!==id && selected===id)setSelected(patch.id);setDirty(true);}
 useEffect(()=>{if(focusProfileId)setSelected(focusProfileId);},[focusProfileId,focusVisit]);
 const activeSelection=selected || draft?.applications[0]?.id || "megascans-library";
 const isMegascans=activeSelection==="megascans-library";
 const isAnatomy=activeSelection==="anatomy-ecorche";
 const isRawJson=activeSelection==="raw-json";
 const profileIndex=!isMegascans && !isAnatomy && !isRawJson && draft ? draft.applications.findIndex(p=>p.id===activeSelection) : -1;
 const profile=profileIndex>=0 && draft ? draft.applications[profileIndex] : (!isMegascans && !isAnatomy && !isRawJson ? draft?.applications[0] : undefined);
 const resolvedProfileIndex=profile && draft ? draft.applications.indexOf(profile) : -1;

 async function handleSave(successMsg="Saved shared application settings. Existing handoff/native snapshots are unchanged."){
  setBusy(true);
  try{
   await state.save(JSON.parse(text));
   setDirty(false);
   setMessage(successMsg);
  }catch(e){
   setMessage(String(e));
  }finally{
   setBusy(false);
  }
 }

 async function handleReload(){
  setBusy(true);
  try{
   const value=await invoke<{catalog:ApplicationCatalog}>("load_application_profiles");
   setDirty(false);
   setText(JSON.stringify(value.catalog,null,2));
   await state.reload();
   setMessage("Reloaded application configuration; local edits discarded.");
  }catch(e){
   setMessage(String(e));
  }finally{
   setBusy(false);
  }
 }

 function handleAddApplication(){
  edit(value=>{
   let id="new-application",i=1;
   while(value.applications.some(p=>p.id===id))id=`new-application-${i++}`;
   const p=structuredClone(defaults.applications[0]) as ApplicationProfile;
   p.id=id;p.app="New application";p.revision=1;p.applicationVersion="Unverified";p.executable="";p.importBehavior="Not configured";p.exportBehavior="Not configured";
   value.applications.push(p);
   setSelected(id);
  });
 }

 return <section className="applications-tab">
  <header className="apps-header">
   <div className="apps-header-title">
    <h1>Applications</h1>
    <span className="apps-path-pill" title={state.path || "Desktop application configuration directory / applications.json"}>
     {state.path ? state.path.split(/[\\/]/).pop() : "applications.json"}
    </span>
    {dirty && <span className="apps-dirty-badge">Unsaved changes</span>}
   </div>
   <div className="apps-header-actions">
    <button type="button" className="apps-btn-primary" disabled={busy||!isTauri()} onClick={()=>void handleSave()}>
     {busy ? "Saving…" : dirty ? "Save changes *" : "Save"}
    </button>
    <button type="button" disabled={busy} onClick={()=>void handleReload()}>Reload</button>
    <button type="button" disabled={!draft} onClick={handleAddApplication}>+ Add application</button>
   </div>
  </header>

  {(state.error || parseError || message) && (
   <div className="apps-banners">
    {state.error && <p className="apps-banner apps-banner-error" role="alert">{state.error}</p>}
    {parseError && <p className="apps-banner apps-banner-error" role="alert">{parseError}</p>}
    {message && <p className="apps-banner apps-banner-info" role="status">{message}</p>}
   </div>
  )}

  <div className="apps-layout">
   <nav className="apps-sidebar" aria-label="Application settings navigation">
    <div className="apps-sidebar-group">
     <div className="apps-sidebar-label">Application profiles</div>
     {draft?.applications.map(p=>{
      const active=!isMegascans && !isAnatomy && !isRawJson && profile?.id===p.id;
      const hasExe=Boolean(p.executable?.trim());
      return <button
       key={p.id}
       type="button"
       className={"apps-nav-item"+(active?" is-active":"")}
       onClick={()=>setSelected(p.id)}
      >
       <span className="apps-nav-name">{p.app || p.id}</span>
       <span className="apps-nav-meta">
        <span className={"apps-status-dot "+(hasExe?"is-ready":"is-missing")} title={hasExe?"Executable configured":"No executable set"}/>
        <span>{p.applicationVersion || "Unverified"} · r{p.revision}</span>
       </span>
      </button>;
     })}
    </div>

    <div className="apps-sidebar-group">
     <div className="apps-sidebar-label">Libraries &amp; bridges</div>
     <button
      type="button"
      className={"apps-nav-item"+(isMegascans?" is-active":"")}
      onClick={()=>setSelected("megascans-library")}
     >
      <span className="apps-nav-name">Megascans / Fab</span>
      <span className="apps-nav-meta">
       <span className={"apps-status-dot "+(draft?.megascansLibrary?.libraryRoot?"is-ready":"is-missing")}/>
       <span>{draft?.megascansLibrary?.libraryRoot ? "Library set" : "Not configured"}</span>
      </span>
     </button>
     <button
      type="button"
      className={"apps-nav-item"+(isAnatomy?" is-active":"")}
      onClick={()=>setSelected("anatomy-ecorche")}
     >
      <span className="apps-nav-name">Anatomy / Écorché</span>
      <span className="apps-nav-meta">
       <span className={"apps-status-dot "+(draft?.defaultEcorchePath?.trim()?"is-ready":"is-missing")}/>
       <span>{draft?.defaultEcorchePath?.trim() ? "Asset set" : "Built-in procedural"}</span>
      </span>
     </button>
    </div>

    <div className="apps-sidebar-group">
     <div className="apps-sidebar-label">Advanced</div>
     <button
      type="button"
      className={"apps-nav-item"+(isRawJson?" is-active":"")}
      onClick={()=>setSelected("raw-json")}
     >
      <span className="apps-nav-name">JSON &amp; templates</span>
      <span className="apps-nav-meta"><span>applications.json</span></span>
     </button>
    </div>
   </nav>

   <div className="apps-detail">
    {isMegascans && draft && (
     <section id="megascans-library" className="apps-card">
      <div className="apps-card-head">
       <div>
        <h2>Megascans / Fab library</h2>
        <p className="apps-card-sub">Use Fab&apos;s Download button and format picker in Fab Browser. Sublayer saves downloaded files directly into your central library. External browsers can also use watched Downloads folders.</p>
       </div>
      </div>

      <div className="apps-form-grid">
       <label className="apps-field apps-field-full">
        <span>Central library folder</span>
        <div className="apps-input-row">
         <input value={draft.megascansLibrary?.libraryRoot || ""} placeholder="Choose central Megascans / Fab library folder…" onChange={e=>edit(v=>{v.megascansLibrary={...defaults.megascansLibrary,...v.megascansLibrary,libraryRoot:e.target.value};})}/>
         <button type="button" disabled={!isTauri()} onClick={async()=>{try{const {open}=await import("@tauri-apps/plugin-dialog");const folder=await open({directory:true,multiple:false});if(folder)edit(v=>{v.megascansLibrary={...defaults.megascansLibrary,...v.megascansLibrary,libraryRoot:folder};});}catch(e){setMessage(String(e));}}}>Browse…</button>
        </div>
       </label>

       <div className="apps-field apps-field-full">
        <span>Watched Downloads folders</span>
        <div className="apps-folder-list">
         {(draft.megascansLibrary?.downloadsDirs || []).length===0 && (
          <p className="apps-empty-note">No watched Downloads folders added.</p>
         )}
         {(draft.megascansLibrary?.downloadsDirs || []).map((folder,index)=><div key={index} className="apps-input-row">
          <input aria-label={`Downloads folder ${index+1}`} value={folder} onChange={e=>edit(v=>{if(v.megascansLibrary)v.megascansLibrary.downloadsDirs[index]=e.target.value;})}/>
          <button type="button" className="apps-btn-ghost" onClick={()=>edit(v=>{v.megascansLibrary?.downloadsDirs.splice(index,1);})}>Remove</button>
         </div>)}
         <div>
          <button type="button" disabled={!isTauri()} onClick={async()=>{try{const {open}=await import("@tauri-apps/plugin-dialog");const folder=await open({directory:true,multiple:false});if(folder)edit(v=>{v.megascansLibrary={...defaults.megascansLibrary,...v.megascansLibrary,downloadsDirs:[...(v.megascansLibrary?.downloadsDirs || []),folder]};});}catch(e){setMessage(String(e));}}}>+ Add Downloads folder…</button>
         </div>
        </div>
       </div>

       <div className="apps-field">
        <span>Bridge / Fab socket</span>
        <label className="apps-checkbox-row">
         <input type="checkbox" checked={draft.megascansLibrary?.socketEnabled ?? true} onChange={e=>edit(v=>{v.megascansLibrary={...defaults.megascansLibrary,...v.megascansLibrary,socketEnabled:e.target.checked};})}/>
         <span>Enable local Bridge / Fab socket</span>
        </label>
       </div>

       <label className="apps-field">
        <span>Socket port</span>
        <NumberInput min={1024} max={65535} step={1} value={draft.megascansLibrary?.socketPort ?? 24981} onChange={e=>edit(v=>{v.megascansLibrary={...defaults.megascansLibrary,...v.megascansLibrary,socketPort:Number(e.target.value)};})}/>
       </label>
      </div>

      <div className="apps-card-footer">
       <button type="button" className="apps-btn-primary" disabled={busy||!isTauri()} onClick={()=>void handleSave("Saved application settings and restarted the library socket.")}>
        Save &amp; restart socket
       </button>
      </div>
     </section>
    )}

    {isAnatomy && draft && (
     <section id="anatomy-ecorche" className="apps-card">
      <div className="apps-card-head">
       <div>
        <h2>Anatomy / Écorché asset</h2>
        <p className="apps-card-sub">Default external écorché (such as Z-Anatomy <code>z_anatomy_full.usdc</code>) used automatically by Cache Sculptor nodes unless overridden on an individual node.</p>
       </div>
      </div>

      <div className="apps-form-grid">
       <label className="apps-field apps-field-full">
        <span>Default écorché file (USD / OBJ / Blend)</span>
        <div className="apps-input-row">
         <input
          value={draft.defaultEcorchePath || ""}
          placeholder="Leave empty for built-in procedural écorché, or browse for z_anatomy_full.usdc…"
          onChange={e=>edit(v=>{v.defaultEcorchePath=e.target.value;})}
         />
         <button type="button" disabled={!isTauri()} onClick={async()=>{try{const {open}=await import("@tauri-apps/plugin-dialog");const picked=await open({multiple:false,filters:[{name:"Écorché (USD / OBJ / Blend)",extensions:["usd","usda","usdc","obj","blend"]}]});if(typeof picked==="string" && picked)edit(v=>{v.defaultEcorchePath=picked;});}catch(e){setMessage(String(e));}}}>Browse…</button>
         {draft.defaultEcorchePath && (
          <button type="button" className="apps-btn-ghost" onClick={()=>edit(v=>{v.defaultEcorchePath="";})}>Clear</button>
         )}
        </div>
       </label>
      </div>

      <div className="apps-card-footer">
       <button type="button" className="apps-btn-primary" disabled={busy||!isTauri()} onClick={()=>void handleSave("Saved default anatomy / écorché setting.")}>
        Save
       </button>
      </div>
     </section>
    )}

    {isRawJson && (
     <section className="apps-card">
      <div className="apps-card-head">
       <div>
        <h2>Shared configuration JSON &amp; templates</h2>
        <p className="apps-card-sub">File: <code>{state.path || "Desktop application configuration directory / applications.json"}</code>. Node edit scopes remain in each node; no project-level profile configuration.</p>
       </div>
      </div>
      <div className="apps-template-actions">
       <button type="button" disabled={!draft} onClick={()=>{if(draft){setText(JSON.stringify(addMissingProfiles(draft,defaults as ApplicationCatalog),null,2));setDirty(true);setMessage("Added missing bundled profiles; existing profiles were preserved. Save to apply.");}}}>Add missing bundled profiles</button>
       <button type="button" onClick={()=>{setText(JSON.stringify(defaults,null,2));setDirty(true);setMessage("Bundled template loaded locally. Increase revisions before saving over existing profiles.");}}>Load bundled template</button>
      </div>
      <textarea className="catalog-json" spellCheck={false} aria-label="Application profile JSON" value={text} onChange={e=>{setText(e.target.value);setDirty(true);}}/>
     </section>
    )}

    {!isMegascans && !isAnatomy && !isRawJson && profile && draft && (
     <>
      <section className="apps-card">
       <div className="apps-card-head">
        <div>
         <div className="apps-profile-title-row">
          <h2>{profile.app || "Untitled application"}</h2>
          <span className="apps-badge">{profile.id}</span>
          <span className="apps-badge">rev {profile.revision}</span>
         </div>
         <p className="apps-card-sub">Edits advance the profile revision once per saved revision. Profile IDs are stable node references.</p>
        </div>
        <button
         type="button"
         className="apps-btn-danger"
         onClick={()=>{
          if(resolvedProfileIndex<0)return;
          const nextSel=draft.applications[resolvedProfileIndex+1]?.id || draft.applications[resolvedProfileIndex-1]?.id || "megascans-library";
          edit(v=>{v.applications.splice(resolvedProfileIndex,1);});
          setSelected(nextSel);
         }}
        >
         Remove profile
        </button>
       </div>

       <div className="apps-form-grid">
        <label className="apps-field">
         <span>Application name</span>
         <input aria-label={`Application ${profile.id}`} value={profile.app} onChange={e=>update(profile.id,{app:e.target.value})}/>
        </label>
        <label className="apps-field" title="Stable node reference ID. Changing or removing an ID makes nodes using it unavailable.">
         <span>Profile ID</span>
         <input aria-label={`Profile ID ${resolvedProfileIndex+1}`} value={profile.id} onChange={e=>update(profile.id,{id:e.target.value})}/>
        </label>
        <label className="apps-field">
         <span>Executable path</span>
         <div className="apps-input-row">
          <input aria-label={`Executable ${profile.id}`} placeholder="Select application executable (.exe)…" value={profile.executable} onChange={e=>update(profile.id,{executable:e.target.value})}/>
          <button type="button" disabled={!isTauri()} onClick={async()=>{try{const {open}=await import("@tauri-apps/plugin-dialog");const path=await open({multiple:false,filters:[{name:"Executable",extensions:["exe"]}]});if(path)update(profile.id,{executable:path});}catch(e){setMessage(String(e));}}}>Browse…</button>
         </div>
        </label>
        <div className="apps-field-trio">
         <label className="apps-field">
          <span>App version</span>
          <input title="Exact version or wildcard, e.g. 5.2.x" aria-label={`App version ${profile.id}`} value={profile.applicationVersion} onChange={e=>update(profile.id,{applicationVersion:e.target.value})}/>
         </label>
         <label className="apps-field">
          <span>Adapter version</span>
          <NumberInput aria-label={`Adapter version ${profile.id}`} min="1" step={1} value={profile.adapterVersion} onChange={e=>update(profile.id,{adapterVersion:Number(e.target.value)})}/>
         </label>
         <label className="apps-field">
          <span>Revision</span>
          <NumberInput aria-label={`Revision ${profile.id}`} min="1" step={1} value={profile.revision} onChange={e=>update(profile.id,{revision:Number(e.target.value)})}/>
         </label>
        </div>
       </div>
      </section>

      <section className="apps-card">
       <div className="apps-card-head">
        <div>
         <h3>Coordinates &amp; units</h3>
         <p className="apps-card-sub">Default target convention when preparing new handoffs for this application.</p>
        </div>
       </div>
       <div className="apps-field-trio">
        <label className="apps-field">
         <span>Up axis</span>
         <select aria-label={`Up axis ${profile.id}`} value={profile.upAxis} onChange={e=>update(profile.id,{upAxis:e.target.value as "Y"|"Z"})}>
          <option value="Y">Y-up</option>
          <option value="Z">Z-up</option>
         </select>
        </label>
        <label className="apps-field">
         <span>Meters per unit</span>
         <NumberInput aria-label={`Meters per unit ${profile.id}`} min="0.000001" step="0.001" value={profile.metersPerUnit} onChange={e=>update(profile.id,{metersPerUnit:Number(e.target.value)})}/>
        </label>
        <label className="apps-field">
         <span>Default scale</span>
         <NumberInput aria-label={`Default scale ${profile.id}`} min="0.000001" step="0.1" value={profile.scale} onChange={e=>update(profile.id,{scale:Number(e.target.value)})}/>
        </label>
       </div>
      </section>

      <section className="apps-card">
       <div className="apps-card-head">
        <div>
         <h3>USD edit capabilities</h3>
         <p className="apps-card-sub">Declaring support authorizes implemented operations only; unverified capabilities fail closed.</p>
        </div>
       </div>
       <div className="apps-cap-table-wrap">
        <table className="apps-cap-table">
         <thead>
          <tr><th>Category</th><th>Status</th><th>Reason / verification evidence</th></tr>
         </thead>
         <tbody>
          {editCategories.map(key=>{
           const capStatus=profile.capabilities?.[key]?.status || "unverified";
           return <tr key={key}>
            <td className="apps-cap-name">{names[key]}</td>
            <td className="apps-cap-status">
             <select
              className={"apps-cap-select is-"+capStatus}
              aria-label={`${key} capability status`}
              value={capStatus}
              onChange={e=>update(profile.id,{capabilities:{...profile.capabilities,[key]:{status:e.target.value as Capability["status"],reason:profile.capabilities?.[key]?.reason || "Verification required"}}})}
             >
              <option value="supported">supported</option>
              <option value="unsupported">unsupported</option>
              <option value="unverified">unverified</option>
             </select>
            </td>
            <td>
             <input
              aria-label={`${key} capability reason`}
              value={profile.capabilities?.[key]?.reason || ""}
              onChange={e=>update(profile.id,{capabilities:{...profile.capabilities,[key]:{status:capStatus,reason:e.target.value}}})}
             />
            </td>
           </tr>;
          })}
         </tbody>
        </table>
       </div>
      </section>

      <details className="apps-card apps-notes-details">
       <summary>Import &amp; export behavior notes</summary>
       <p className="apps-card-sub" style={{marginTop:8}}>Behavior notes document the adapter contract; changing notes does not change executable import/export options.</p>
       <div className="apps-notes-grid">
        <label className="apps-field">
         <span>Import behavior notes</span>
         <textarea aria-label={`Import behavior ${profile.id}`} value={profile.importBehavior} onChange={e=>update(profile.id,{importBehavior:e.target.value})}/>
        </label>
        <label className="apps-field">
         <span>Export behavior notes</span>
         <textarea aria-label={`Export behavior ${profile.id}`} value={profile.exportBehavior} onChange={e=>update(profile.id,{exportBehavior:e.target.value})}/>
        </label>
       </div>
      </details>
     </>
    )}
   </div>
  </div>
 </section>;
}
const names:Record<string,string>={transforms:"Transforms",points:"Geometry points",topology:"Topology",uvs:"UVs",materials:"Materials and bindings",animation:"Animation",skeletons:"Skeletons and skinning",deletions:"Explicit deletions"};
export function NodeEditScope({data,onChange,onConfigure}:{data:Data;onChange:(patch:Partial<Data>)=>void;onConfigure:()=>void}){
 const {catalog}=useApplicationCatalog(),profile=findProfile(catalog,data),chosen=data.editScope || [];
 const snapshot=data.publicationPolicy || data.manualBaseline?.policy || data.nativeImport?.policy || data.nativePreparation?.policy || data.handoff?.policy;
 const changed=snapshot && (preparationProfileSignature(snapshot.profile)!==preparationProfileSignature(profile)||JSON.stringify(snapshot.editScope)!==JSON.stringify(chosen));
 return <details className="node-options"><summary>Allowed edits ({chosen.length})</summary>
  <div className="compact-scopes">{editCategories.filter(key=>scopeCapability(profile,key).enabled || chosen.includes(key)).map(key=>{const enabled=scopeCapability(profile,key).enabled;return <label key={key} title={profile?.capabilities[key]?.reason}><input type="checkbox" checked={chosen.includes(key)} disabled={!enabled} onChange={e=>onChange({editScope:e.target.checked?[...chosen,key]:chosen.filter(s=>s!==key)})}/>{names[key]}</label>;})}</div>
  {!editCategories.some(key=>scopeCapability(profile,key).enabled)&&<p className="hint">No verified edit capabilities are enabled for this application.</p>}
  <button disabled={!defaultEditScope(profile).length} onClick={()=>onChange({editScope:defaultEditScope(profile)})}>Allow supported</button>
  <button onClick={onConfigure}>Application settings</button>
  {!!chosen.length&&<button onClick={()=>onChange({editScope:[]})}>Preserve all</button>}
  {changed&&<p className="hint">Apply updated permissions before reviewing.</p>}
 </details>;
}
