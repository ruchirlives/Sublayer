import test from "node:test";
import assert from "node:assert/strict";
import {appendLinkedSource, detachNodeFromEdges, extractBranch, groupOutputs, insertExistingNodeOnEdge, insertToolbarNode} from "../src/graphInsertion.ts";
const node=(id,operation,x,y=0)=>({id,type:"stage",position:{x,y},data:{operation}});
const project=()=>({version:2,viewport:{pinnedNodeId:"d"},dependencies:[],nodes:[node("s","source",0),node("a","transform",350),node("b","output",700,50),node("d","output",1050),node("other","source",0,400)],edges:[{id:"sa",source:"s",target:"a",sourceHandle:"out",targetHandle:"in"},{id:"ab",source:"a",target:"b"},{id:"ad",source:"a",target:"d"},{id:"bd",source:"b",target:"d"}]});
test("adding a named linked Source preserves the graph and can safely be retried", () => {
  const before = project();
  const ids = ["glb", "import"];
  const after = appendLinkedSource(before, "I:/AI/output/3d/Model.glb", "Model", () => ids.shift());
  assert.equal(after.node.data.inputDependencyId, "glb");
  assert.equal(after.node.data.label, "Model");
  assert.equal(after.project.dependencies[0].path, "I:/AI/output/3d/Model.glb");
  assert.deepEqual(after.project.edges, before.edges);
  assert.equal(after.project.viewport, before.viewport);
  assert.equal(after.project.nodes.length, before.nodes.length + 1);
  const retry = appendLinkedSource(after.project, "i:/ai/output/3d/model.glb", "Retry");
  assert.equal(retry.project, after.project);
  assert.equal(retry.node.id, after.node.id);
});
test("extract a branch through its first predecessor while preserving secondary inputs", () => {
  const original = project();
  original.edges.push({ id: "other-b", source: "other", target: "b" });
  const ids = ["link", "linked-source"];
  const branch = extractBranch(original, "a", "E:/Parent.sublayer", () => ids.shift());
  assert.equal(branch.predecessor, "s");
  assert.deepEqual(branch.project.nodes.map(item => item.id), ["linked-source", "a", "b", "d", "other"]);
  assert.equal(branch.project.nodes[0].data.sourceProjectFollowPin, true);
  assert.equal(branch.project.nodes[0].data.inputDependencyId, "link");
  assert.deepEqual(branch.project.edges[0], { ...original.edges[0], source: "linked-source", selected: false });
  assert.deepEqual(branch.project.edges.at(-1), { ...original.edges.at(-1), selected: false });
  assert.equal(branch.project.viewport.pinnedNodeId, "d");
  assert.equal(original.edges[0].source, "s");
});

test("extract a root without introducing a project link", () => {
  const branch = extractBranch(project(), "s", null);
  assert.equal(branch.predecessor, null);
  assert.deepEqual(branch.project.nodes.map(item => item.id), ["s", "a", "b", "d"]);
  assert.deepEqual(branch.project.dependencies, []);
});
test("grouping two outputs adds a selected Group and preserves existing branches", () => {
  const before = project();
  const group = node("group", "group", 0);
  let edgeNumber = 0;
  const after = groupOutputs(before, group, "a", "other", () => `group-edge-${++edgeNumber}`);
  assert.deepEqual(after.nodes.at(-1), { ...group, selected: true, position: { x: 696, y: 200 } });
  assert.deepEqual(after.edges, [...before.edges,
    { id: "group-edge-1", source: "a", target: "group" },
    { id: "group-edge-2", source: "other", target: "group" },
  ]);
  assert.equal(groupOutputs(before, group, "a", "a"), before);
  assert.equal(groupOutputs(before, group, "a", "missing"), before);
});
test("ComfyUI can be dropped over an edge without connecting to the USD graph", () => {
  const before = project();
  const after = insertToolbarNode(before, node("comfy", "comfyui", 200), { kind: "edge", id: "sa" });
  assert.deepEqual(after.edges, before.edges);
  assert.deepEqual(after.nodes.at(-1).position, { x: 200, y: 0 });
  assert.equal(insertExistingNodeOnEdge(after, "comfy", "sa"), after);
});

test("MAGI-2 stays separate from USD graph edges", () => {
  const before = project();
  const after = insertToolbarNode(before, node("magi", "magi2", 200), { kind: "edge", id: "sa" });
  assert.deepEqual(after.edges, before.edges);
  assert.deepEqual(after.nodes.at(-1).position, { x: 200, y: 0 });
  assert.equal(insertExistingNodeOnEdge(after, "magi", "sa"), after);
});
test("edge insertion preserves downstream edge identity, shifts all descendants once, and keeps unrelated nodes",()=>{
 const p=project(),before=structuredClone(p),added=node("new","transform",99);
 const next=insertToolbarNode(p,added,{kind:"edge",id:"sa"},()=>"newedge");
 assert.deepEqual(p,before);
 assert.deepEqual(next.nodes.find(n=>n.id==="new").position,{x:350,y:0});
 for(const id of ["a","b","d"]){const old=p.nodes.find(n=>n.id===id),moved=next.nodes.find(n=>n.id===id);assert.equal(moved.position.x-old.position.x,346);assert.equal(moved.position.y,old.position.y);}
 assert.equal(next.nodes.find(n=>n.id==="other").position.x,0);
 assert.equal(next.edges.find(e=>e.id==="sa").source,"new");
 assert.equal(next.edges.find(e=>e.id==="newedge").source,"s");
 assert.equal(next.edges.find(e=>e.id==="newedge").sourceHandle,"out");
 assert.equal(next.edges.find(e=>e.id==="sa").targetHandle,"in");
 assert.equal(next.viewport.pinnedNodeId,"d");
});
test("Non-Output targets connect downstream; Output targets connect upstream",()=>{
 const p=project(),added=node("new","application",99);
 const afterSource=insertToolbarNode(p,added,{kind:"node",id:"s"},()=>"newedge");
 assert.deepEqual(afterSource.edges.at(-1),{id:"newedge",source:"s",target:"new"});
 assert.equal(afterSource.nodes.find(n=>n.id==="s").position.x,0);
 for(const operation of ["transform","application","assetOverride","materialx"]){
  const variant=structuredClone(p);variant.nodes.find(n=>n.id==="a").data.operation=operation;
  const next=insertToolbarNode(variant,added,{kind:"node",id:"a"},()=>"newedge");
  assert.deepEqual(next.edges.at(-1),{id:"newedge",source:"a",target:"new"});
  assert.deepEqual(next.nodes.find(n=>n.id==="new").position,{x:696,y:0});
  assert.equal(next.nodes.find(n=>n.id==="a").position.x,350);
  assert.deepEqual(next.nodes.find(n=>n.id==="b").position,{x:700,y:228});
  assert.deepEqual(next.nodes.find(n=>n.id==="d").position,{x:1050,y:178});
  assert.equal(next.nodes.find(n=>n.id==="other").position.x,0);
  assert.deepEqual(next.edges.slice(0,p.edges.length),p.edges);
 }
 const beforeOutput=insertToolbarNode(p,added,{kind:"node",id:"b"},()=>"newedge");
 assert.deepEqual(beforeOutput.edges.at(-1),{id:"newedge",source:"new",target:"b"});
 assert.equal(beforeOutput.nodes.find(n=>n.id==="a").position.x,350);
 assert.equal(beforeOutput.nodes.find(n=>n.id==="d").position.x,1396);
});
test("empty-canvas drop preserves exact position and missing targets leave project untouched",()=>{
 const p=project(),added=node("new","source",100,200);
 const next=insertToolbarNode(p,added,null);
 assert.deepEqual(next.nodes.at(-1).position,{x:100,y:200});
 assert.equal(next.edges.length,p.edges.length);
 assert.throws(()=>insertToolbarNode(p,added,{kind:"edge",id:"deleted"}));
 assert.throws(()=>insertToolbarNode(p,node("a","source",0),null));
});
test("detachNodeFromEdges removes node links and reconnects upstream to downstream",()=>{
 const p=project();
 let n=0;
 const next=detachNodeFromEdges(p,"a",()=>`re-${++n}`);
 assert.equal(next.edges.some(e=>e.source==="a"||e.target==="a"),false);
 assert.equal(next.edges.some(e=>e.source==="s"&&e.target==="b"),true);
 assert.equal(next.edges.some(e=>e.source==="s"&&e.target==="d"),true);
 assert.equal(next.edges.some(e=>e.id==="bd"),true);
});
test("insertExistingNodeOnEdge splits target edge and rejects cycles",()=>{
 const p=project();
 const detached=detachNodeFromEdges(p,"a",()=>"sb");
 let n=0;
 const inserted=insertExistingNodeOnEdge(detached,"a","bd",()=>`ins-${++n}`);
 assert.equal(inserted.edges.some(e=>e.id==="bd"),false);
 assert.equal(inserted.edges.some(e=>e.source==="b"&&e.target==="a"),true);
 assert.equal(inserted.edges.some(e=>e.source==="a"&&e.target==="d"),true);
 const incidentAttempt=insertExistingNodeOnEdge(p,"b","bd",()=>"inc");
 assert.deepEqual(incidentAttempt.edges,p.edges);
});
