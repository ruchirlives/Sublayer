import test from "node:test";
import assert from "node:assert/strict";
import { graphPreview, expandProject, storeProject } from "../src/fileRegistry.ts";
import {
  buildDefaultGeometryNodeParams,
  extractCommittedBlenderSettings,
  filterBlenderObjects,
  getGeometryNodeObjects,
  hasBlenderDraftChanges,
  normalizeBlenderGeometryNodeObject,
  normalizeBlenderScene,
  reconcileBlenderDraftAfterRescan,
  toggleBlenderObjectSelection,
} from "../src/blenderDraft.ts";
import { previewTarget } from "../src/previewTarget.ts";

test("Blender scene survives save/reload and changes preview identity with shared objects", () => {
  const project = {
    version: 2,
    nodes: [{ id: "blender", type: "stage", position: { x: 0, y: 0 },
      data: { label: "Miko", operation: "blender", app: "Blender", axis: "preserve", scale: 1,
        nativeProjectDependencyId: "blend", blenderScene: "Octane", blenderSelections: ["Body"] } }],
    edges: [], dependencies: [{ id: "blend", kind: "nativeProject", path: "I:/Miko.blend" }],
  };
  const expanded = expandProject(JSON.parse(JSON.stringify(project)));
  const saved = storeProject(expanded.nodes, expanded.edges, project.dependencies);
  assert.equal(saved.nodes[0].data.blenderScene, "Octane");
  const octane = graphPreview(saved, "blender");
  assert.equal(JSON.parse(octane).nodes[0].blenderScene, "Octane");
  saved.nodes[0].data.blenderScene = "Cycles";
  assert.notEqual(graphPreview(saved, "blender"), octane);
});

test("Blender draft change detection covers selections, options, and Geometry Nodes", () => {
  const committed = extractCommittedBlenderSettings({
    blenderScene: "Scene",
    blenderSelections: ["Cube", "Sphere"],
    blenderMaterialMode: "off",
    blenderConvertProcedurals: false,
    blenderExportSkeletons: false,
    blenderGeometryNodeObject: null,
    blenderGeometryNodeParams: {},
  });

  // Order-independent selections should not be marked dirty
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderSelections: ["Sphere", "Cube"] }, committed),
    false
  );
  // Ticking/unticking objects marks dirty
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderSelections: ["Cube"] }, committed),
    true
  );
  // Scene, material mode, procedurals, skeletons mark dirty
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderScene: "OtherScene" }, committed),
    true
  );
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderMaterialMode: "auto" }, committed),
    true
  );
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderConvertProcedurals: true }, committed),
    true
  );
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderExportSkeletons: true }, committed),
    true
  );
  // Selecting GN object or changing GN params marks dirty
  assert.equal(
    hasBlenderDraftChanges({ ...committed, blenderGeometryNodeObject: "ScatterGN" }, committed),
    true
  );
  assert.equal(
    hasBlenderDraftChanges(
      { ...committed, blenderGeometryNodeParams: { GeometryNodes: { Socket_2: 5.0 } } },
      committed
    ),
    true
  );
});

test("normalizeBlenderScene and normalizeBlenderGeometryNodeObject map empty/whitespace to null", () => {
  assert.equal(normalizeBlenderScene(""), null);
  assert.equal(normalizeBlenderScene("   "), null);
  assert.equal(normalizeBlenderScene(undefined), null);
  assert.equal(normalizeBlenderScene("Octane"), "Octane");

  assert.equal(normalizeBlenderGeometryNodeObject(""), null);
  assert.equal(normalizeBlenderGeometryNodeObject("  \t "), null);
  assert.equal(normalizeBlenderGeometryNodeObject("ScatterGN"), "ScatterGN");
});

test("cascading Scene -> Collection -> Object filter and single-object toggle", () => {
  const objs = [
    { name: "Tree", type: "MESH", collections: ["Foliage"], scene: "Main", sceneVisible: true },
    { name: "Rock", type: "MESH", collections: ["Props"], scene: "Main", sceneVisible: false },
    { name: "Bush", type: "MESH", collections: ["Foliage", "Props"], scene: "Main", sceneVisible: true },
    { name: "AltCube", type: "MESH", collections: ["Props"], scene: "Lookdev", sceneVisible: true },
  ];

  // Filter by scene only (visible sorted first, then alphabetical)
  assert.deepEqual(
    filterBlenderObjects(objs, "Main", null, "").map((o) => o.name),
    ["Bush", "Tree", "Rock"]
  );
  // Filter by scene + collection
  assert.deepEqual(
    filterBlenderObjects(objs, "Main", "Props", "").map((o) => o.name),
    ["Bush", "Rock"]
  );
  // Filter by scene + collection + search query
  assert.deepEqual(
    filterBlenderObjects(objs, "Main", "Props", "roc").map((o) => o.name),
    ["Rock"]
  );
  // Single-object toggle
  let sel = toggleBlenderObjectSelection(["Bush"], "Rock");
  assert.deepEqual(sel.sort(), ["Bush", "Rock"]);
  sel = toggleBlenderObjectSelection(sel, "Bush");
  assert.deepEqual(sel, ["Rock"]);
});

test("Geometry Nodes discovery, defaults, rescan reconciliation, and project serialization", () => {
  const discovered = [
    {
      name: "ScatterGN",
      type: "MESH",
      collections: ["Gen"],
      scene: "Main",
      sceneVisible: true,
      activeScene: true,
      geometryNodes: [
        {
          name: "GeometryNodes",
          nodeGroup: "Scatter",
          hasGeometryInput: true,
          inputs: [
            { identifier: "Socket_2", name: "Density", socketType: "FLOAT", value: 12.0, defaultValue: 10.0 },
            { identifier: "Socket_3", name: "Seed", socketType: "INT", defaultValue: 4 },
          ],
        },
      ],
    },
    {
      name: "PlainMesh",
      type: "MESH",
      collections: ["Props"],
      scene: "Main",
      sceneVisible: true,
      activeScene: true,
    },
  ];

  const gnObjs = getGeometryNodeObjects(discovered, "Main");
  assert.equal(gnObjs.length, 1);
  assert.equal(gnObjs[0].name, "ScatterGN");

  const params = buildDefaultGeometryNodeParams(gnObjs[0], {
    GeometryNodes: { Socket_2: 25.5 },
  });
  assert.deepEqual(params, {
    GeometryNodes: { Socket_2: 25.5, Socket_3: 4 },
  });

  // Rescan preserves valid selections & GN overrides
  const draft = extractCommittedBlenderSettings({
    blenderScene: "Main",
    blenderSelections: ["PlainMesh", "DeletedMesh"],
    blenderGeometryNodeObject: "ScatterGN",
    blenderGeometryNodeParams: { GeometryNodes: { Socket_2: 25.5 } },
  });
  const res = reconcileBlenderDraftAfterRescan(draft, discovered, false);
  assert.equal(res.missingScene, false);
  assert.equal(res.missingGeometryNodeObject, false);
  assert.deepEqual(res.nextDraft.blenderSelections, ["PlainMesh"]);
  assert.equal(res.nextDraft.blenderGeometryNodeParams.GeometryNodes.Socket_2, 25.5);
  assert.equal(res.nextDraft.blenderGeometryNodeParams.GeometryNodes.Socket_3, 4);

  // Rescan flags missing GN object when deleted
  const missingGnRes = reconcileBlenderDraftAfterRescan(draft, [discovered[1]], false);
  assert.equal(missingGnRes.missingGeometryNodeObject, true);

  // Save/expand/graphPreview preserves GN fields
  const project = {
    version: 2,
    nodes: [
      {
        id: "b1",
        type: "stage",
        position: { x: 0, y: 0 },
        data: {
          label: "Blender",
          operation: "blender",
          app: "Blender",
          axis: "preserve",
          scale: 1,
          nativeProjectDependencyId: "blend",
          blenderScene: "Main",
          blenderSelections: [],
          blenderGeometryNodeObject: "ScatterGN",
          blenderGeometryNodeParams: params,
        },
      },
    ],
    edges: [],
    dependencies: [{ id: "blend", kind: "nativeProject", path: "I:/test.blend" }],
  };
  const expanded = expandProject(structuredClone(project));
  const saved = storeProject(expanded.nodes, expanded.edges, project.dependencies);
  assert.equal(saved.nodes[0].data.blenderGeometryNodeObject, "ScatterGN");
  const gp = JSON.parse(graphPreview(saved, "b1"));
  assert.equal(gp.nodes[0].blenderGeometryNodeObject, "ScatterGN");
  assert.equal(gp.nodes[0].blenderGeometryNodeParams.GeometryNodes.Socket_2, 25.5);
});

test("previewTarget distinguishes unimported scene mode from Geometry Nodes container mode", () => {
  const sceneProject = {
    version: 2,
    nodes: [
      {
        id: "b1",
        data: {
          label: "Blender",
          operation: "blender",
          nativeProjectDependencyId: "blend",
          blenderSelections: [],
        },
      },
    ],
    edges: [],
    dependencies: [{ id: "blend", kind: "nativeProject", path: "I:/test.blend" }],
  };
  const emptyTarget = previewTarget(sceneProject, "b1");
  assert.equal(emptyTarget.graph, undefined);
  assert.equal(emptyTarget.title, "No Blender objects imported");
  assert.match(emptyTarget.message, /Import/);

  const gnProject = structuredClone(sceneProject);
  gnProject.nodes[0].data.blenderGeometryNodeObject = "ScatterGN";
  const gnTarget = previewTarget(gnProject, "b1");
  assert.ok(gnTarget.graph);
});

test("reconcileBlenderDraftAfterRescan matches default 'Scene' when objects omit scene", () => {
  const discoveredNoScene = [
    { name: "Body", type: "MESH", collections: ["Character"], sceneVisible: true },
    { name: "Cloak", type: "MESH", collections: ["Cloth"], sceneVisible: false },
  ];
  const draft = extractCommittedBlenderSettings({
    blenderScene: "Scene",
    blenderSelections: ["Cloak"],
  });
  const res = reconcileBlenderDraftAfterRescan(draft, discoveredNoScene, false);
  assert.equal(res.missingScene, false);
  assert.deepEqual(res.nextDraft.blenderSelections, ["Cloak"]);
});

test("getGeometryNodeObjects with null scene filter returns GN objects across all scenes", () => {
  const objs = [
    { name: "Plain", type: "MESH", scene: "Main" },
    {
      name: "ScatterOtherScene",
      type: "MESH",
      scene: "FX",
      geometryNodes: [{ name: "GeometryNodes", nodeGroup: "FXGroup", hasGeometryInput: true, inputs: [] }],
    },
  ];
  assert.equal(getGeometryNodeObjects(objs, "Main").length, 0);
  const allGn = getGeometryNodeObjects(objs, null);
  assert.equal(allGn.length, 1);
  assert.equal(allGn[0].name, "ScatterOtherScene");
});
