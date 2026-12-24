import test from "node:test";
import assert from "node:assert/strict";
import {
  fileKey,
  storeProject,
  expandProject,
  registerFiles,
  relinkDependency,
  referencedBy,
  editNodeData,
  overrideDependency,
  overrideInputs,
  graphPreview,
  garmentCacheTargetGraph,
  moveAttachmentPrimToGizmo,
} from "../src/fileRegistry.ts";

test("moving a Character attachment to its gizmo preserves the gizmo position and linear transform", () => {
  const rule = {
    offsetTranslation: [2, -4, 6], offsetPivot: [3, 5, -1],
    offsetRotation: [30, -20, 90], offsetScale: [-2, 3, 0.5],
  };
  const moved = { ...rule, ...moveAttachmentPrimToGizmo(rule) };
  assert.deepEqual(moved.offsetTranslation, [5, 1, 5]);
  assert.equal(moved.offsetPivot, undefined);
  assert.deepEqual(moved.offsetRotation, rule.offsetRotation);
  assert.deepEqual(moved.offsetScale, rule.offsetScale);
  assert.deepEqual(moveAttachmentPrimToGizmo(moved).offsetTranslation, moved.offsetTranslation);
});

test("Source USD cache keeps original provenance and changes preview identity on refresh", () => {
  const original = node("source");
  original.data.path = "I:/original.sublayer";
  const project = storeProject([original], [], [], () => "original");
  const registered = registerFiles(project.dependencies, ["I:/snapshot.usdc"], "usd", () => "snapshot");
  project.dependencies = registered.dependencies;
  project.nodes[0].data.inputDependencyId = "snapshot";
  project.nodes[0].data.sourceConversion = { originalDependencyId: "original", cacheId: "cache", revision: 1, followPin: true };
  assert.equal(expandProject(project).nodes[0].data.path, "I:/snapshot.usdc");
  assert.equal(referencedBy(project, "original")[0].id, "source");
  const initial = graphPreview(project, "source");
  const graph = JSON.parse(initial);
  assert.equal(graph.nodes[0].inputDependencyId, "snapshot");
  assert.equal(graph.nodes[0].sourceConversionPreserveRoot, true);
  assert.equal(graph.dependencies.some(d => d.id === "original"), false);
  project.nodes[0].data.sourceConversion.revision = 2;
  assert.notEqual(graphPreview(project, "source"), initial);
  assert.equal(editNodeData(project, "source", { path: "I:/other.usd" }).nodes[0].data.sourceConversion, undefined);
});

test("Marvelous Designer unifies the linked OBJ material only on output", () => {
  const entry = node("md");
  entry.data.operation = "marvelous_designer";
  entry.data.mdBridgePath = "I:/garment.obj";
  const project = storeProject([entry], [], [], () => "garment");
  assert.equal(JSON.parse(graphPreview(project, "md")).nodes[0].mdUnifyMaterial, undefined);
  const enabled = editNodeData(project, "md", { mdUnifyMaterial: true });
  assert.equal(expandProject(enabled).nodes[0].data.mdUnifyMaterial, true);
  assert.equal(JSON.parse(graphPreview(enabled, "md")).nodes[0].mdUnifyMaterial, true);
  assert.equal(JSON.parse(graphPreview(enabled, "md", true)).nodes[0].mdUnifyMaterial, undefined);
  const disabled = editNodeData(enabled, "md", { mdUnifyMaterial: false });
  assert.equal(graphPreview(disabled, "md"), graphPreview(project, "md"));
});

test("Hair post-effect settings stay saved and reach the preview graph", () => {
  const hair = node("hair");
  hair.data.operation = "hair";
  const effect = {preset:"dreads", strandsPerGuide:16, guideStep:1, radius:0.004, width:0.0015, turns:3, seed:0};
  hair.data.hair = {simEnabled:true, postEffect:effect};
  const project = storeProject([hair], [], [], () => "hair");
  assert.deepEqual(project.nodes[0].data.hair.postEffect, effect);
  const preview = JSON.parse(graphPreview(project, "hair"));
  assert.equal(preview.nodes[0].hair.simEnabled, true);
  assert.deepEqual(preview.nodes[0].hair.postEffect, effect);
});

test("Source prim replacements survive saving and reach the preview graph", () => {
  const source = node("source", "I:/scene.usda");
  const rules = [{ id: "row", enabled: true,
    source: { mode: "prim", value: "/Scene/Asset/Donor" },
    target: { mode: "pattern", value: "Old*" } }];
  const project = storeProject([source], [], [], () => "scene");
  const edited = editNodeData(project, "source", { sourceReplacements: rules, sourcePassThrough: false });
  const restored = JSON.parse(JSON.stringify(edited));
  assert.deepEqual(expandProject(restored).nodes[0].data.sourceReplacements, rules);
  assert.deepEqual(JSON.parse(graphPreview(restored, "source")).nodes[0].sourceReplacements, rules);
  assert.equal(expandProject(restored).nodes[0].data.sourcePassThrough, false);
  assert.equal(JSON.parse(graphPreview(restored, "source")).nodes[0].sourcePassThrough, false);
  assert.equal(JSON.parse(graphPreview(project, "source")).nodes[0].sourcePassThrough, undefined);
  assert.equal(project.nodes[0].data.sourceReplacements, undefined);
});

test("Marvelous Designer handoff paths stay scoped to the node in project JSON", () => {
  const mdA = node("md-a");
  mdA.data.operation = "marvelous_designer";
  const mdB = node("md-b");
  mdB.data.operation = "marvelous_designer";
  const project = storeProject([mdA, mdB], [], [], () => "dep");
  const updated = editNodeData(project, "md-a", {
    mdHandoffAbcPath: "I:/ProjectA/Hero_avatar_pose.abc",
    mdHandoffObjPath: "I:/ProjectA/Hero_avatar.obj",
  });
  const expanded = expandProject(JSON.parse(JSON.stringify(updated)));
  assert.equal(expanded.nodes[0].data.mdHandoffAbcPath, "I:/ProjectA/Hero_avatar_pose.abc");
  assert.equal(expanded.nodes[0].data.mdHandoffObjPath, "I:/ProjectA/Hero_avatar.obj");
  assert.equal(expanded.nodes[1].data.mdHandoffAbcPath, undefined);
  assert.equal(expanded.nodes[1].data.mdHandoffObjPath, undefined);
  assert.equal(graphPreview(updated, "md-a"), graphPreview(project, "md-a"));
});

test("Marvelous Designer solidify settings affect the garment output only", () => {
  const entry = node("md");
  entry.data.operation = "marvelous_designer";
  entry.data.mdBridgePath = "I:/garment.obj";
  const project = storeProject([entry], [], [], () => "garment");
  const settings = { thicknessMm: 2, offset: -1, edgeMode: "closed", rimSegments: 2 };
  const enabled = editNodeData(project, "md", { mdSolidify: settings });
  assert.deepEqual(expandProject(enabled).nodes[0].data.mdSolidify, settings);
  assert.deepEqual(JSON.parse(graphPreview(enabled, "md")).nodes[0].mdSolidify, settings);
  assert.equal(JSON.parse(graphPreview(enabled, "md", true)).nodes[0].mdSolidify, undefined);
  const disabled = editNodeData(enabled, "md", { mdSolidify: { ...settings, thicknessMm: 0 } });
  assert.equal(graphPreview(disabled, "md"), graphPreview(project, "md"));
});

test("Marvelous Designer Alembic wrap mode settings affect output only", () => {
  const entry = node("md");
  entry.data.operation = "marvelous_designer";
  entry.data.mdGarmentCachePath = "I:/garment.abc";
  entry.data.mdGarmentCache = { targetMeshPaths: ["/Scene/Dress"], startFrame: 0, transferMode: "wrap", subdivide: true, smoothNormals: true };
  const project = storeProject([entry], [], [], () => "cache");
  assert.deepEqual(expandProject(project).nodes[0].data.mdGarmentCache, entry.data.mdGarmentCache);
  assert.equal(JSON.parse(graphPreview(project, "md")).nodes[0].mdGarmentCache.transferMode, "wrap");
  assert.equal(JSON.parse(graphPreview(project, "md")).nodes[0].mdGarmentCache.subdivide, true);
  assert.equal(JSON.parse(graphPreview(project, "md")).nodes[0].mdGarmentCache.smoothNormals, true);
  assert.equal(JSON.parse(graphPreview(project, "md", true)).nodes[0].mdGarmentCache, undefined);
  const solidified = editNodeData(project, "md", { mdSolidify: { thicknessMm: 2, offset: -1, edgeMode: "closed", rimSegments: 1 } });
  assert.equal(JSON.parse(graphPreview(solidified, "md")).nodes[0].mdSolidify.thicknessMm, 2);
  assert.equal(JSON.parse(graphPreview(solidified, "md", true)).nodes[0].mdSolidify, undefined);
});

test("Marvelous Designer retains the rest garment and links a separate Alembic cache", () => {
  const entry = node("md");
  entry.data.operation = "marvelous_designer";
  entry.data.mdBridgePath = "I:/garment.obj";
  entry.data.mdGarmentCachePath = "I:/garment.abc";
  entry.data.mdGarmentCache = { targetMeshPaths: ["/Scene/Coat", "/Scene/Hem"], materialPath: "/Scene/Silk", startFrame: 40 };
  const ids = ["rest", "cache"];
  const stored = storeProject([entry], [], [], () => ids.shift());
  const project = JSON.parse(JSON.stringify(stored));
  assert.deepEqual(referencedBy(project, "cache").map(n => n.id), ["md"]);
  const output = JSON.parse(graphPreview(project, "md"));
  assert.deepEqual(output.nodes[0].mdGarmentCache, entry.data.mdGarmentCache);
  assert.equal(output.nodes[0].mdBridgeDependencyId, "rest");
  assert.deepEqual(output.dependencies.map(d => d.id), ["rest", "cache"]);
  assert.equal(JSON.parse(graphPreview(project, "md", true)).nodes[0].mdGarmentCache, undefined);
  const cleared = editNodeData(project, "md", { mdGarmentCachePath: "", mdGarmentCache: undefined });
  assert.equal(expandProject(cleared).nodes[0].data.mdBridgePath, "I:/garment.obj");
  assert.equal(expandProject(cleared).nodes[0].data.mdGarmentCachePath, "");
});

test("Marvelous Designer target picker keeps the connected scene before a garment is pulled", () => {
  const md = node("md");
  md.data.operation = "marvelous_designer";
  const edge = { id: "input", source: "source", target: "md" };
  const project = storeProject([node("source", "I:/scene.usda"), md], [edge], [], () => "scene");
  const upstream = JSON.parse(garmentCacheTargetGraph(project, "md"));
  assert.deepEqual(upstream.edges, [edge]);
  assert.deepEqual(upstream.dependencies, [{ id: "scene", path: "I:/scene.usda" }]);
  assert.equal(upstream.nodes.find(n => n.id === "md").operation, "output");

  const withGarment = editNodeData(project, "md", {
    mdBridgePath: "I:/rest.obj", mdGarmentCachePath: "I:/garment.abc",
    mdGarmentCache: { targetMeshPath: "/Scene/Coat", startFrame: 20 },
  });
  const composed = JSON.parse(garmentCacheTargetGraph(withGarment, "md"));
  assert.deepEqual(composed.edges, [edge]);
  assert.deepEqual(composed.dependencies.map(d => d.path), ["I:/scene.usda", "I:/rest.obj"]);
  assert.equal(composed.nodes.find(n => n.id === "md").operation, "marvelous_designer");
  assert.equal(composed.nodes.find(n => n.id === "md").mdGarmentCacheDependencyId, undefined);
});

test("MAGI-2 keeps first frame, last frame and saved video in the shared registry", () => {
  const entry = node("magi");
  entry.data.operation = "magi2";
  entry.data.magiFirstFramePath = "I:/frames/start.png";
  entry.data.magiLastFramePath = "I:/frames/end.png";
  entry.data.magiVideoPath = "I:/clips/video.mp4";
  const ids = ["first", "last", "video"];
  const project = storeProject([entry], [], [], () => ids.shift());
  assert.equal(project.nodes[0].data.magiVideoDependencyId, "video");
  assert.equal(project.nodes[0].data.magiFirstFramePath, undefined);
  assert.deepEqual(referencedBy(project, "last").map(entry => entry.id), ["magi"]);
  const merged = relinkDependency(project, "first", "I:/frames/end.png");
  assert.equal(merged.nodes[0].data.magiFirstFrameDependencyId, "last");
  const expanded = expandProject(merged).nodes[0].data;
  assert.equal(expanded.magiFirstFramePath, "I:/frames/end.png");
  assert.equal(expanded.magiVideoPath, "I:/clips/video.mp4");
});

test("ComfyUI links the original JSON and reuses it across nodes", () => {
  const a = node("comfy-a");
  const b = node("comfy-b");
  for (const entry of [a, b]) {
    entry.data.operation = "comfyui";
    entry.data.comfyApiUrl = "http://127.0.0.1:8188";
    entry.data.comfyWorkflowPath = "I:/AI/workflows/magi.json";
  }
  const project = storeProject([a, b], [], [], () => "workflow");
  assert.deepEqual(project.dependencies, [{ id: "workflow", kind: "asset", path: "I:/AI/workflows/magi.json" }]);
  assert.equal(project.nodes[0].data.comfyWorkflowDependencyId, "workflow");
  assert.equal(project.nodes[0].data.comfyWorkflowPath, undefined);
  assert.deepEqual(referencedBy(project, "workflow").map(entry => entry.id), ["comfy-a", "comfy-b"]);
  const updated = editNodeData(project, "comfy-a", { comfyWorkflowPath: "I:/AI/workflows/other.json" });
  assert.equal(expandProject(updated).nodes[1].data.comfyWorkflowPath, "I:/AI/workflows/magi.json");
  assert.equal(expandProject(updated).nodes[0].data.comfyWorkflowPath, "I:/AI/workflows/other.json");
  const merged = relinkDependency(updated, "workflow", "I:/AI/workflows/other.json");
  assert.equal(merged.nodes[0].data.comfyWorkflowDependencyId, merged.nodes[1].data.comfyWorkflowDependencyId);
});

test("ComfyUI capture slots survive project save and dependency relinks", () => {
  const entry = node("comfy");
  entry.data.operation = "comfyui";
  const project = storeProject([entry], [], []);
  const first = editNodeData(project, "comfy", { comfyFirstFramePath: "I:/shots/first.png" });
  const both = editNodeData(first, "comfy", { comfyLastFramePath: "I:/shots/last.png" });
  const linked = expandProject(JSON.parse(JSON.stringify(both))).nodes[0].data;
  assert.equal(linked.comfyFirstFramePath, "I:/shots/first.png");
  assert.equal(linked.comfyLastFramePath, "I:/shots/last.png");
  const resized = relinkDependency(both, both.nodes[0].data.comfyLastFrameDependencyId, "I:/shots/last2.png");
  assert.equal(expandProject(resized).nodes[0].data.comfyLastFramePath, "I:/shots/last2.png");
});

test("ComfyUI preserves prompt and input selections until the workflow is relinked", () => {
  const entry = node("comfy");
  entry.data.operation = "comfyui";
  entry.data.comfyWorkflowPath = "I:/workflows/image.json";
  entry.data.comfyFirstFrameTarget = { nodeId: "2", input: "image" };
  entry.data.comfyPrompt = "Overcast afternoon";
  entry.data.comfyPromptTarget = { nodeId: "70:45", input: "text" };
  const project = storeProject([entry], [], [], () => "workflow");
  const reopened = expandProject(JSON.parse(JSON.stringify(project)));
  assert.deepEqual(reopened.nodes[0].data.comfyFirstFrameTarget, { nodeId: "2", input: "image" });
  assert.deepEqual(reopened.nodes[0].data.comfyPromptTarget, { nodeId: "70:45", input: "text" });
  const relinked = relinkDependency(project, "workflow", "I:/workflows/video.json");
  assert.equal(relinked.nodes[0].data.comfyFirstFrameTarget, null);
  assert.equal(relinked.nodes[0].data.comfyPromptTarget, null);
  assert.equal(relinked.nodes[0].data.comfyPrompt, "Overcast afternoon");
});
const node = (id, path = "", nativeProject = "", publishedPath = "") => ({
  id,
  type: "stage",
  position: { x: 0, y: 0 },
  selected: true,
  data: {
    label: id,
    operation: "source",
    app: "",
    axis: "preserve",
    scale: 1,
    path,
    nativeProject,
    publishedPath,
  },
});
let counter = 0;
const id = () => `test-${++counter}`;
test("single JSON stores originals once and nodes store only IDs", () => {
  const p = storeProject(
    [
      node("a", "I:/original.usd"),
      node("b", "i:\\ORIGINAL.usd", "I:/native.blend"),
    ],
    [],
    [],
    id,
  );
  assert.equal(p.version, 2);
  assert.equal(p.dependencies.length, 2);
  assert.equal(
    p.nodes[0].data.inputDependencyId,
    p.nodes[1].data.inputDependencyId,
  );
  assert.equal(p.nodes[0].data.path, undefined);
  assert.equal(p.nodes[1].data.nativeProject, undefined);
  const expanded = expandProject(p);
  assert.equal(expanded.nodes[1].data.path, "I:/original.usd");
  assert.equal(expanded.nodes[0].selected, true);
});
test("Browse-style registration reuses Windows case/slash/path variants with warning IDs", () => {
  const initial = registerFiles([], ["I:/assets/scene.usd"], "usd", id);
  const again = registerFiles(
    initial.dependencies,
    ["i:\\assets\\part\\..\\SCENE.usd"],
    "asset",
    id,
  );
  assert.equal(again.dependencies.length, 1);
  assert.deepEqual(again.reused, initial.ids);
  assert.equal(
    fileKey("I:/assets/./scene.usd"),
    fileKey("i:\\ASSETS\\scene.usd"),
  );
});
test("relink preserves stable ID and changes every shared node view", () => {
  const p = storeProject(
    [node("a", "I:/old.usd"), node("b", "I:/old.usd")],
    [],
    [],
    id,
  );
  const dependency = p.dependencies[0];
  const relinked = relinkDependency(p, dependency.id, "Z:/replacement.usd");
  assert.equal(relinked.dependencies[0].id, dependency.id);
  assert.equal(referencedBy(relinked, dependency.id).length, 2);
  assert.ok(
    expandProject(relinked).nodes.every(
      (n) => n.data.path === "Z:/replacement.usd",
    ),
  );
  assert.equal(
    p.dependencies[0].path,
    "I:/old.usd",
    "input model stays immutable",
  );
});
test("relink to existing file merges dependencies and updates input, publication and assets", () => {
  const p = storeProject(
    [node("a", "I:/a.usd"), node("b", "I:/b.usd", "", "I:/a.usd")],
    [],
    [],
    id,
  );
  const a = p.dependencies[0].id,
    b = p.dependencies[1].id;
  p.nodes[1].data.assetDependencyIds = [a, b];
  const merged = relinkDependency(p, a, "i:\\B.usd");
  assert.equal(merged.dependencies.length, 1);
  assert.equal(merged.nodes[0].data.inputDependencyId, b);
  assert.equal(merged.nodes[1].data.publishedDependencyId, b);
  assert.deepEqual(merged.nodes[1].data.assetDependencyIds, [b]);
});
test("unreferenced asset registrations survive save/load round trip", () => {
  const assets = registerFiles(
    [],
    ["I:/textures/diffuse.png"],
    "asset",
    id,
  ).dependencies;
  const p = storeProject([node("a")], [], assets, id);
  assert.equal(p.dependencies.length, 1);
  assert.equal(referencedBy(p, assets[0].id).length, 0);
  assert.equal(
    storeProject(expandProject(p).nodes, [], p.dependencies, id).dependencies[0]
      .path,
    "I:/textures/diffuse.png",
  );
});
test("inspector edits keep a stable entry while typing and detach from shared originals", () => {
  let p = storeProject(
    [node("a", "I:/shared.usd"), node("b", "I:/shared.usd")],
    [],
    [],
    id,
  );
  const shared = p.dependencies[0].id;
  p = editNodeData(p, "a", { path: "I:/new.usd" });
  const own = p.nodes[0].data.inputDependencyId;
  assert.notEqual(own, shared);
  assert.equal(expandProject(p).nodes[1].data.path, "I:/shared.usd");
  const count = p.dependencies.length;
  p = editNodeData(p, "a", { path: "I:/newer.usd" });
  assert.equal(p.dependencies.length, count);
  assert.equal(p.nodes[0].data.inputDependencyId, own);
});

test("USD graph preview ignores UI moves but includes transform edits and every incoming edge", async () => {
  const { graphPreview } = await import("../src/fileRegistry.ts");
  const a = node("a", "I:/a.usd"),
    b = node("b", "I:/b.usd"),
    out = node("out");
  out.data.operation = "output";
  const p = storeProject(
    [a, b, out],
    [
      { id: "a-out", source: "a", target: "out" },
      { id: "b-out", source: "b", target: "out" },
    ],
    [],
    id,
  );
  const before = graphPreview(p, "out");
  p.nodes[0].position = { x: 900, y: 600 };
  p.nodes[0].data.label = "Renamed";
  assert.equal(graphPreview(p, "out"), before);
  assert.equal(JSON.parse(before).edges.length, 2);
  p.nodes[2].data.operation = "transform";
  p.nodes[2].data.transform = {
    translation: [2, 0, 0],
    rotation: [0, 45, 0],
    scale: [1, 2, 1],
  };
  assert.notEqual(graphPreview(p, "out"), before);
  const loaded = expandProject(p);
  assert.equal(loaded.nodes[2].data.transform.rotation[1], 45);
});

test("discovered missing assets retain provenance, shared node usage and explicit relinks", async () => {
  const { mergeUsdDiscovery } = await import("../src/fileRegistry.ts");
  let p = storeProject(
    [node("a", "I:/scene.usd"), node("b", "I:/scene.usd"), node("out")],
    [{ id: "a-out", source: "a", target: "out" }],
    [],
    id,
  );
  const source = p.nodes[0].data.inputDependencyId;
  p = mergeUsdDiscovery(
    p,
    source,
    [{ path: "I:/Texture/missing.png", kind: "asset" }],
    id,
  );
  const asset = p.dependencies.find((d) => d.kind === "asset");
  assert.deepEqual(
    referencedBy(p, asset.id).map((n) => n.id),
    ["a", "b", "out"],
  );
  p = relinkDependency(p, asset.id, "Z:/found/missing.png");
  p = mergeUsdDiscovery(
    p,
    source,
    [{ path: "I:/Texture/missing.png", kind: "asset" }],
    id,
  );
  assert.equal(p.dependencies.length, 2);
  assert.equal(
    p.dependencies.find((d) => d.id === asset.id).path,
    "Z:/found/missing.png",
  );
  assert.equal(
    p.dependencies.find((d) => d.id === asset.id).usdReferences[0].path,
    "I:/Texture/missing.png",
  );
  p = mergeUsdDiscovery(p, source, [], id);
  assert.equal(
    referencedBy(p, asset.id).length,
    0,
    "removed USD references no longer report usage",
  );
});

test("pinned preview scope refreshes for upstream changes and ignores downstream edits", async () => {
  const { graphPreview } = await import("../src/fileRegistry.ts");
  const a = node("a", "I:/a.usd"),
    t = node("t"),
    out = node("out");
  t.data.operation = "transform";
  out.data.operation = "output";
  const p = storeProject(
    [a, t, out],
    [
      { id: "at", source: "a", target: "t" },
      { id: "to", source: "t", target: "out" },
    ],
    [],
    id,
  );
  p.viewport = { pinnedNodeId: "t" };
  const before = graphPreview(p, p.viewport.pinnedNodeId);
  p.nodes[2].data.transform = {
    translation: [10, 0, 0],
    rotation: [0, 0, 0],
    scale: [1, 1, 1],
  };
  assert.equal(
    graphPreview(p, "t"),
    before,
    "downstream-only edits must not invalidate a pinned output",
  );
  p.dependencies[0].path = "I:/changed-source.usd";
  assert.notEqual(
    graphPreview(p, "t"),
    before,
    "upstream source changes must invalidate the pinned output",
  );
  assert.equal(JSON.parse(JSON.stringify(p)).viewport.pinnedNodeId, "t");
});

test("asset overrides are scoped and survive JSON round trips", () => {
  const source = node("source", "I:/scene.usd");
  const left = node("left"), right = node("right");
  left.data.operation = right.data.operation = "assetOverride";
  const p = storeProject([source, left, right], [{id:"a", source:"source", target:"left"},{id:"b", source:"source", target:"right"}], [], id);
  p.dependencies.push({id:"missing",kind:"asset",path:"I:/old/texture.png",usdReferences:[{sourceDependencyId:p.nodes[0].data.inputDependencyId,path:"I:/old/texture.png"}]});
  const next = overrideDependency(p,"left","missing","I:/new/texture.png");
  assert.equal(next.dependencies.find(d => d.id === "missing").path, "I:/old/texture.png");
  assert.equal(next.nodes[2].data.assetOverrides, undefined);
  assert.equal(next.nodes[1].data.assetOverrides.length, 1);
  assert.equal(overrideInputs(next,"left").length,1);
  const restored = storeProject(expandProject(next).nodes,next.edges,next.dependencies);
  assert.deepEqual(restored.nodes[1].data.assetOverrides,next.nodes[1].data.assetOverrides);
});

test("overrideInputs includes MaterialX rules, HDRI textures and mergeDiscoveredInputs reuses links", async () => {
  const { mergeDiscoveredInputs } = await import("../src/fileRegistry.ts");
  const mtlx = node("mtlx");
  mtlx.data.operation = "materialx";
  mtlx.data.materialXRules = [{
    id: "r1",
    pattern: "*",
    mode: "simple",
    material: { baseColorTextureDependencyId: "tex-1", roughnessTextureDependencyId: null, baseColor: [0.8, 0.8, 0.8], roughness: 0.4, metallic: 0, ior: 1.5, opacity: 1, uvScale: 1, useTexture: true, useRoughnessTexture: false, scope: "whole", primPath: "" },
  }];
  const hdri = node("hdri");
  hdri.data.operation = "hdri";
  hdri.data.hdri = { textureDependencyId: "hdri-1", intensity: 1, exposure: 0, rotation: 0, visible: true };
  const over = node("over");
  over.data.operation = "assetOverride";
  const p = storeProject(
    [mtlx, hdri, over],
    [{ id: "e1", source: "mtlx", target: "hdri" }, { id: "e2", source: "hdri", target: "over" }],
    [{ id: "tex-1", kind: "asset", path: "I:/textures/color.png" }, { id: "hdri-1", kind: "asset", path: "I:/textures/sky.exr" }],
    id,
  );
  const inputs = overrideInputs(p, "over").map((d) => d.id).sort();
  assert.deepEqual(inputs, ["hdri-1", "tex-1"]);
  const merged = mergeDiscoveredInputs(p, [
    { path: "i:/TEXTURES/color.png", kind: "asset" },
    { path: "I:/textures/packed.png", kind: "asset" },
  ], id);
  assert.equal(merged.dependencies.length, 3);
  assert.equal(merged.dependencies[2].path, "I:/textures/packed.png");
});

test("application executable is a shared registry link and does not affect USD preview identity", async () => {
  const { graphPreview } = await import("../src/fileRegistry.ts");
  const app = node("app", "", "I:/model.blend", "I:/model.usda");
  app.data.operation = "application";
  app.data.app = "Blender";
  app.data.appExecutable = "C:/Program Files/Blender/blender.exe";
  const p = storeProject([app],[],[],id);
  assert.equal(p.nodes[0].data.appExecutable, undefined);
  const executableId = p.nodes[0].data.appExecutableDependencyId;
  assert.equal(p.dependencies.find(d => d.id === executableId).kind,"executable");
  assert.equal(expandProject(p).nodes[0].data.appExecutable, app.data.appExecutable);
  assert.deepEqual(referencedBy(p, executableId).map(n => n.id), ["app"]);
  const next = editNodeData(p,"app",{appExecutable:"D:/Blender/blender.exe"});
  assert.equal(next.nodes[0].data.appExecutableDependencyId,executableId);
  assert.equal(graphPreview(next,"app"),graphPreview(p,"app"));
  const merged = relinkDependency(next,executableId,"I:/other/blender.exe");
  assert.equal(expandProject(merged).nodes[0].data.appExecutable,"I:/other/blender.exe");
});

test("application preparation composes its inputs while publication stays a leaf", async () => {
  const {graphPreview} = await import("../src/fileRegistry.ts");
  const source=node("source","I:/source.usd"), app=node("app","I:/own-input.usd","I:/native.blend","I:/published.usd");
  app.data.operation="application";
  const p=storeProject([source,app],[{id:"input",source:"source",target:"app"}],[],id);
  const published=JSON.parse(graphPreview(p,"app"));
  assert.deepEqual(published.nodes.map(n=>n.id),["app"]);
  const input=JSON.parse(graphPreview(p,"app",true));
  assert.equal(input.nodes.length,2);
  assert.equal(input.nodes[1].operation,"source");
  assert.equal(input.nodes[1].publishedDependencyId,null);
  assert.ok(!input.dependencies.some(d=>d.path==="I:/published.usd"));
  app.data.coordinateDraft={version:1,app:"Blender",upAxis:"Z",metersPerUnit:0.01,scale:2};
  const stored=storeProject([app],[],[],id);
  assert.deepEqual(expandProject(stored).nodes[0].data.coordinateDraft,app.data.coordinateDraft);
});

test("handoff registration preserves file roles, conversion and links across save/load", async()=>{
  const {recordHandoff} = await import("../src/fileRegistry.ts");
  const app=node("app","I:/source.usd","I:/native.blend","I:/published.usd");app.data.operation="application";
  const p=storeProject([app],[],[],id);
  const draft={version:1,upAxis:"Z",metersPerUnit:0.01,scale:2};
  const policy={profile:{id:"blender",revision:1},editScope:[]};
  const selectionRules = ["*Coat*", "/Scene/Boots"];
  const selection = ["/Scene/CoatA", "/Scene/Boots"];
  const recorded=recordHandoff(p,"app",{path:"I:/handoff.usda",layerPaths:["I:/handoff.layers/layer-0000.usda"],draft,policy,selectionRules,selection});
  assert.equal(expandProject(recorded).nodes[0].data.publishedPath,"I:/published.usd");
  assert.equal(expandProject(recorded).nodes[0].data.nativeProject,"I:/native.blend");
  assert.deepEqual(recorded.nodes[0].data.handoff.conversion,draft);
  assert.deepEqual(recorded.nodes[0].data.handoff.policy,policy);
  const restored=storeProject(expandProject(recorded).nodes,recorded.edges,recorded.dependencies);
  assert.deepEqual(restored.nodes[0].data.handoff,recorded.nodes[0].data.handoff);
  assert.deepEqual(restored.nodes[0].data.handoffSelection,selectionRules);
  assert.deepEqual(restored.nodes[0].data.handoff.selection,selection);
  assert.ok(referencedBy(restored,recorded.nodes[0].data.handoff.dependencyId).some(n=>n.id==="app"));
});

test("first import links native project and freezes actual handoff provenance without publishing",async()=>{
 const {recordNativeCreation}=await import("../src/fileRegistry.ts");
 const app=node("app","I:/input.usd","","I:/published.usd");app.data.operation="application";
 const p=storeProject([app],[],[],id);
 p.dependencies.push({id:"handoff",kind:"usd",path:"I:/handoff.usda"});
 const conversion={upAxis:"Z",metersPerUnit:0.01,scale:2};
 const result={baselinePath:"I:/baseline.usdc",path:"I:/native.blend",handoffDependencyId:"handoff",conversion,policy:{profile:{id:"blender",revision:1},editScope:[]},report:{adapterVersion:2,blenderVersion:"5.2.1"}};
 const next=recordNativeCreation(p,"app",result);
 assert.equal(expandProject(next).nodes[0].data.nativeProject,result.path);
 assert.equal(expandProject(next).nodes[0].data.publishedPath,"I:/published.usd");
 assert.deepEqual(next.nodes[0].data.nativeImport.conversion,conversion);
 assert.deepEqual(next.nodes[0].data.nativeImport.policy,result.policy);
 assert.throws(()=>recordNativeCreation(next,"app",result),/preserved/);
 assert.equal(p.nodes[0].data.nativeProjectDependencyId,null);
});

test("rerunning Quickstart stages a fresh round trip and clears the previous output only on commit", async () => {
  const {prepareQuickstart, recordHandoff, recordNativeCreation, recordManualBaseline} = await import("../src/fileRegistry.ts");
  const app = node("app", "I:/source.usd", "", "I:/published.usd");
  app.data.operation = "application";
  const policy = {profile:{id:"blender",revision:1},editScope:[]};
  const conversion = {upAxis:"Z",metersPerUnit:1};
  const original = recordHandoff(storeProject([app], [], [], id), "app", {
    path:"I:/old_handoff.usd", layerPaths:[], draft:conversion, policy,
  });
  const oldHandoff = original.nodes[0].data.handoff.dependencyId;
  const imported = recordNativeCreation(original, "app", {
    path:"I:/old.blend", baselinePath:"I:/old.baseline.usdc",
    handoffDependencyId:oldHandoff, conversion, policy, report:{},
  });
  const active = recordManualBaseline(imported, "app", {
    baselinePath:"I:/manual.usdc", nativeDependencyId:imported.nodes[0].data.nativeProjectDependencyId,
    handoffDependencyId:oldHandoff, conversion, policy, report:{},
  });
  const before = JSON.stringify(active);
  const staged = prepareQuickstart(active, "app", {
    path:"I:/old_handoff.usd", layerPaths:[], draft:conversion, policy,
  });
  assert.equal(JSON.stringify(active), before);
  assert.equal(staged.nodes[0].data.nativeProjectDependencyId, null);
  assert.equal(staged.nodes[0].data.manualBaseline, null);
  const next = recordNativeCreation(staged, "app", {
    path:"I:/old.blend", baselinePath:"I:/old.baseline.usdc",
    handoffDependencyId:staged.nodes[0].data.handoff.dependencyId, conversion, policy, report:{},
  });
  const view = expandProject(next).nodes[0].data;
  assert.equal(view.nativeProject, "I:/old.blend");
  assert.equal(view.publishedPath, "");
  assert.equal(view.nativeImport.handoffDependencyId, view.handoff.dependencyId);
  assert.equal(view.nativeImport.baselineDependencyId, active.nodes[0].data.nativeImport.baselineDependencyId);
  for (const dependency of active.dependencies) assert.ok(next.dependencies.some(d => d.id === dependency.id));
});

test("publication promotion keeps previous output on stale policy and persists all artifact roles",async()=>{
 const {recordNativeCreation,recordPublication}=await import("../src/fileRegistry.ts");
 const app=node("app");app.data.operation="application";app.data.applicationProfileId="blender";
 const base=storeProject([app],[],[],id);base.dependencies.push({id:"handoff",kind:"usd",path:"I:/handoff.usda"});
 const policy={profile:{id:"blender",revision:2},editScope:[]},conversion={upAxis:"Y",scale:1};
 const prepared=recordNativeCreation(base,"app",{path:"I:/native.blend",baselinePath:"I:/baseline.usdc",handoffDependencyId:"handoff",policy,conversion,report:{}});
 const baseline=prepared.nodes[0].data.nativeImport.baselineDependencyId;
 const result={path:"I:/published.usda",editLayerPath:"I:/published.edits.usda",baselineDependencyId:baseline,handoffDependencyId:"handoff",policy,conversion,report:{applied:[]},sourceRevisions:[],correspondence:[]};
 const published=recordPublication(prepared,"app","I:/edited.usda",result);
 const view=expandProject(published).nodes[0].data;
 assert.equal(view.publishedPath,result.path);assert.equal(view.nativeProject,"I:/native.blend");assert.equal(view.publication.baselineDependencyId,baseline);
 assert.equal(prepared.nodes[0].data.publishedDependencyId,null);
 const changed=structuredClone(published);changed.nodes[0].data.publicationPolicy={...policy,editScope:["points"]};
 assert.throws(()=>recordPublication(changed,"app","I:/edited.usda",result),/node output link was not updated/);
 assert.equal(expandProject(changed).nodes[0].data.publishedPath,result.path);
 const reconciled=recordPublication(changed,"app","I:/edited.usda",{...result,path:"I:/reconciled.usda",editLayerPath:"I:/reconciled.edits.usda",replacesPublicationDependencyId:changed.nodes[0].data.publication.dependencyId,reconciliation:{inputPath:"I:/reconciled.input.usda",layerPaths:["I:/reconciled.input.layers/layer.usda"],graphRevision:"a".repeat(64)}});
 assert.deepEqual(reconciled.nodes[0].data.nativeImport,prepared.nodes[0].data.nativeImport);
 assert.equal(expandProject(reconciled).nodes[0].data.publishedPath,"I:/reconciled.usda");
 const input=reconciled.nodes[0].data.publication.reconciliation.inputDependencyId;
 assert.ok(referencedBy(reconciled,input).some(n=>n.id==="app"));
 const stored=storeProject(expandProject(reconciled).nodes,reconciled.edges,reconciled.dependencies);
 assert.deepEqual(stored.nodes[0].data.publication.reconciliation,reconciled.nodes[0].data.publication.reconciliation);
 assert.throws(()=>recordPublication(reconciled,"app","I:/edited.usda",{...result,reconciliation:{inputPath:"I:/stale.usda",layerPaths:[],graphRevision:"b".repeat(64)},replacesPublicationDependencyId:"old"}),/previous publication changed/);

});

test("application input identity excludes its own publication and includes upstream publications",async()=>{
 const {graphPreview}=await import("../src/fileRegistry.ts");
 const upstream=node("upstream"),app=node("app");upstream.data.operation="application";app.data.operation="application";
 const p=storeProject([upstream,app],[{id:"edge",source:"upstream",target:"app"}],[],id);
 const before=graphPreview(p,"app",true);
 p.nodes[1].data.publication={sourceRevisions:[{path:"I:/own.usda"}]};p.nodes[1].data.publishedDependencyId="own";
 assert.equal(graphPreview(p,"app",true),before);
 p.nodes[0].data.publication={sourceRevisions:[{path:"I:/upstream.usda"}]};
 assert.notEqual(graphPreview(p,"app",true),before);
});

test("MaterialX settings, texture dependencies, preview signatures and shared relinks persist",async()=>{
 const {defaultMaterialX,graphPreview}=await import("../src/fileRegistry.ts");
 const n=node("material");n.data.operation="materialx";n.data.materialX={...structuredClone(defaultMaterialX),baseColorTextureDependencyId:"tex"};
 const project=storeProject([n],[],[{id:"tex",kind:"asset",path:"I:/color.png"}],id);
 assert.ok(referencedBy(project,"tex").some(n=>n.id==="material"));
 assert.ok(overrideInputs(project,"material").some(d=>d.id==="tex"));
 const before=graphPreview(project,"material");assert.ok(JSON.parse(before).dependencies.some(d=>d.id==="tex"));
 const changed=structuredClone(project);changed.nodes[0].data.materialX.roughness=.9;assert.notEqual(graphPreview(changed,"material"),before);
 const restored=storeProject(expandProject(project).nodes,project.edges,project.dependencies);assert.deepEqual(restored.nodes[0].data.materialX,n.data.materialX);
});

test("Find Missing verbatim Windows paths normalize to ordinary shared file links",async()=>{
 const {fileLink}=await import("../src/fileRegistry.ts");
 const raw=String.raw`\\?\I:\CGPROJECTS\Uranus\textures\BreastPlate_basecolor.png`;
 const ordinary="I:/CGPROJECTS/Uranus/textures/BreastPlate_basecolor.png";
 assert.equal(fileLink(raw),ordinary);assert.equal(fileKey(raw),fileKey(ordinary));
 const result=registerFiles([{id:"texture",kind:"asset",path:raw}],[ordinary],"asset",id);assert.equal(result.dependencies.length,1);assert.equal(result.dependencies[0].path,ordinary);
 assert.equal(fileLink(String.raw`\\?\UNC\server\share\image.png`),"//server/share/image.png");
});

test("manual baseline is independent of immutable native-import provenance and survives JSON",async()=>{
 const {recordNativeCreation,recordManualBaseline}=await import("../src/fileRegistry.ts");
 const app=node("app");app.data.operation="application";
 const base=storeProject([app],[],[],id);base.dependencies.push({id:"handoff",kind:"usd",path:"I:/handoff.usda"});
 const policy={profile:{id:"blender",revision:2},editScope:["points"]},conversion={upAxis:"Z",scale:1};
 const prepared=recordNativeCreation(base,"app",{path:"I:/native.blend",baselinePath:"I:/captured.usdc",handoffDependencyId:"handoff",policy,conversion,report:{}});
 prepared.nodes[0].data.handoff={dependencyId:"handoff",policy,conversion,layerDependencyIds:[]};
 const original=structuredClone(prepared.nodes[0].data.nativeImport);
 const result={baselinePath:"I:/manual.usdc",nativeDependencyId:prepared.nodes[0].data.nativeProjectDependencyId,handoffDependencyId:"handoff",policy,conversion,report:{origin:"manual"}};
 const next=recordManualBaseline(prepared,"app",result);
 assert.deepEqual(next.nodes[0].data.nativeImport,original);
 const stored=storeProject(expandProject(next).nodes,next.edges,next.dependencies);
 assert.deepEqual(stored.nodes[0].data.manualBaseline,next.nodes[0].data.manualBaseline);
 assert.deepEqual(referencedBy(stored,stored.nodes[0].data.manualBaseline.baselineDependencyId).map(n=>n.id),["app"]);
 assert.throws(()=>recordManualBaseline({...prepared,nodes:[]},"app",result),/changed/);
});
test("native creation without automatic baseline records preparation only",async()=>{
 const {recordNativeCreation}=await import("../src/fileRegistry.ts");
 const app=node("app");app.data.operation="application";const base=storeProject([app],[],[],id);
 const next=recordNativeCreation(base,"app",{path:"I:/native.blend",baselinePath:null,handoffDependencyId:"handoff",policy:{},conversion:{},report:{baselineCaptured:false}});
 assert.ok(next.nodes[0].data.nativePreparation);assert.equal(next.nodes[0].data.nativeImport,undefined);
 assert.equal(next.dependencies.some(d=>d.path.endsWith(".usdc")),false);
 assert.equal(expandProject(next).nodes[0].data.nativeProject,"I:/native.blend");
});

test("MetaHuman links DNA assets and carries LOD through previews and relinks", async () => {
  const {graphPreview} = await import("../src/fileRegistry.ts");
  const dna = node("dna", "I:/characters/head.dna");
  dna.data.operation = "metahuman";
  dna.data.metahumanLod = 3;
  const project = storeProject([dna], [], [], id);
  assert.equal(project.dependencies[0].kind, "asset");
  const updated = editNodeData(project, "dna", {path:"I:/characters/new.dna"});
  assert.equal(updated.dependencies[0].kind, "asset");
  assert.equal(expandProject(updated).nodes[0].data.metahumanLod, 3);
  const graph = JSON.parse(graphPreview(updated, "dna"));
  assert.equal(graph.nodes[0].metahumanLod, 3);
  assert.equal(graph.dependencies[0].path, "I:/characters/new.dna");
  assert.deepEqual(referencedBy(updated, updated.nodes[0].data.inputDependencyId).map(n=>n.id), ["dna"]);
});
