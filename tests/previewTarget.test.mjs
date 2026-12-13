import test from "node:test";
import assert from "node:assert/strict";
import {comfyCanvasOutput, previewTarget, sceneHierarchyKey} from "../src/previewTarget.ts";

test("ComfyUI canvas uses the saved image after completion and otherwise keeps the scene", () => {
  const preview = { name: "temp.png", mime: "image/png", url: "/view?type=temp", temporary: true };
  const saved = { name: "result.png", mime: "image/png", url: "/view?type=output", temporary: false };
  const video = { name: "result.mp4", mime: "video/mp4", url: "/view?type=output", temporary: false };
  assert.equal(comfyCanvasOutput(), undefined);
  assert.equal(comfyCanvasOutput({ status: "Running", outputs: [preview] }), undefined);
  assert.equal(comfyCanvasOutput({ status: "Completed", outputs: [video] }), undefined);
  assert.equal(comfyCanvasOutput({ status: "Completed", outputs: [preview, video, saved] }), saved);
  assert.equal(comfyCanvasOutput({ status: "Completed", outputs: [preview] }), preview);
});

test("groom point and strand edits keep the same scene hierarchy", () => {
  const graph = {
    targetNodeId: "hair",
    nodes: [{ id: "hair", operation: "hair", hair: { simEnabled: true } }],
    edges: [],
  };
  const before = sceneHierarchyKey(JSON.stringify(graph));
  graph.nodes[0].hair.groomDeltas = { "/Scene/Curves": { pointsZB64: "updated", countsZB64: "updated" } };
  assert.equal(sceneHierarchyKey(JSON.stringify(graph)), before);
  graph.nodes[0].hair.targetQuery = "/Scene/OtherCurves";
  assert.notEqual(sceneHierarchyKey(JSON.stringify(graph)), before);
  graph.nodes.push({ id: "output", operation: "output" });
  graph.targetNodeId = "output";
  assert.notEqual(sceneHierarchyKey(JSON.stringify(graph)), before);
});
const project={version:2,nodes:[{id:"app",data:{label:"Blender",operation:"application",inputDependencyId:null,publishedDependencyId:null}}],edges:[],dependencies:[]};
test("empty application states do not issue a render request",()=>{
  assert.equal(previewTarget(project,"app","handoff").path,"");
  assert.equal(previewTarget(project,"app","handoff").title,"No handoff USD yet");
  assert.equal(previewTarget(project,"app","published").title,"No saved live adjustment");
  assert.equal(previewTarget(project,"app","input").title,"No incoming scene");
});
test("handoff previews the linked file while published preview uses the live adjustment",()=>{
  const p=structuredClone(project);
  p.nodes[0].data.handoff={dependencyId:"handoff"};p.nodes[0].data.publishedDependencyId="output";
  p.dependencies=[{id:"handoff",path:"I:/handoff.usda"},{id:"output",path:"I:/published.usda"}];
  assert.equal(previewTarget(p,"app","handoff").path,"I:/handoff.usda");
  assert.equal(previewTarget(p,"app","published").graph,undefined);
  p.nodes[0].data.liveAdjustment={id:"adjustment"};
  const published=JSON.parse(previewTarget(p,"app","published").graph);
  assert.deepEqual(published.nodes[0].liveAdjustment,{id:"adjustment"});
  assert.equal(p.nodes[0].data.publishedDependencyId,"output");
});

test("empty MetaHuman shows DNA guidance without submitting a render", () => {
 const p={version:2,nodes:[{id:"dna",data:{label:"MetaHuman",operation:"metahuman"}}],edges:[],dependencies:[]};
 const target=previewTarget(p,"dna");
 assert.equal(target.graph,undefined);
 assert.match(target.title,/DNA/);
});
