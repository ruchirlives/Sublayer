import assert from "node:assert/strict";
import test from "node:test";
import {
  applyDownstreamPathRemap,
  defaultGroupRemapPrefixes,
  rewriteExactPrimPath,
} from "../src/downstreamPathRemap.ts";

function makeProject() {
  return {
    version: 2,
    dependencies: [],
    nodes: [
      {
        id: "src",
        type: "stage",
        position: { x: 0, y: 0 },
        data: { label: "Source", operation: "source", app: "", axis: "preserve", scale: 1 },
      },
      {
        id: "grp",
        type: "stage",
        position: { x: 200, y: 0 },
        data: {
          label: "Group",
          operation: "group",
          groupName: "Props",
          groupMode: "reparent",
          app: "",
          axis: "preserve",
          scale: 1,
        },
      },
      {
        id: "del",
        type: "stage",
        position: { x: 400, y: 0 },
        data: {
          label: "Delete",
          operation: "delete",
          app: "",
          axis: "preserve",
          scale: 1,
          deletePaths: ["/Scene/Rock/Mesh", "/Scene/Props/Input/Chair", "/Scene/Props/Already", "/Scene/Tree*"],
        },
      },
      {
        id: "mx",
        type: "stage",
        position: { x: 600, y: 0 },
        data: {
          label: "MaterialX",
          operation: "materialx",
          app: "",
          axis: "preserve",
          scale: 1,
          materialXRules: [
            { id: "r1", enabled: true, searchType: "simple", query: "/Scene/Rock/Mesh", material: { bindingTargets: [] } },
            { id: "r2", enabled: true, searchType: "regex", query: "^/Scene/Rock/.*", material: { bindingTargets: [] } },
          ],
        },
      },
      {
        id: "app",
        type: "stage",
        position: { x: 800, y: 0 },
        data: {
          label: "Blender",
          operation: "application",
          app: "Blender",
          axis: "preserve",
          scale: 1,
          handoffSelection: ["/Scene/Rock"],
          liveAdjustment: {
            revision: "rev1",
            layer: "#usda 1.0",
            guards: {},
            fileRevisions: [],
            report: {},
            policy: {},
            baselineDependencyId: "b1",
            handoffDependencyId: "h1",
            editedDependencyId: "e1",
          },
        },
      },
      {
        id: "sibling",
        type: "stage",
        position: { x: 400, y: 200 },
        data: {
          label: "Unrelated Delete",
          operation: "delete",
          app: "",
          axis: "preserve",
          scale: 1,
          deletePaths: ["/Scene/Rock/Mesh"],
        },
      },
    ],
    edges: [
      { id: "e1", source: "src", target: "grp" },
      { id: "e2", source: "grp", target: "del" },
      { id: "e3", source: "del", target: "mx" },
      { id: "e4", source: "mx", target: "app" },
    ],
  };
}

test("rewriteExactPrimPath prefixes children, strips legacy /Input, and avoids double prefixing", () => {
  assert.deepEqual(rewriteExactPrimPath("/Scene/Rock/Mesh", "/Scene", "/Scene/Props"), {
    changed: true,
    next: "/Scene/Props/Rock/Mesh",
    isPattern: false,
  });
  assert.deepEqual(rewriteExactPrimPath("/Scene/Props/Input/Chair", "/Scene", "/Scene/Props"), {
    changed: true,
    next: "/Scene/Props/Chair",
    isPattern: false,
  });
  assert.deepEqual(rewriteExactPrimPath("/Scene/Props/Already", "/Scene", "/Scene/Props"), {
    changed: false,
    next: "/Scene/Props/Already",
    isPattern: false,
  });
  assert.deepEqual(rewriteExactPrimPath("/Scene/Props/Input/Chair", "/Scene/Props", "/Scene"), {
    changed: true,
    next: "/Scene/Chair",
    isPattern: false,
  });
  assert.deepEqual(rewriteExactPrimPath("/Scene/Tree*", "/Scene", "/Scene/Props"), {
    changed: false,
    next: "/Scene/Tree*",
    isPattern: true,
  });
});

test("defaultGroupRemapPrefixes handles reparent, rename, and merge modes", () => {
  assert.deepEqual(defaultGroupRemapPrefixes({ groupName: "Props", groupMode: "reparent" }), {
    fromPrefix: "/Scene",
    toPrefix: "/Scene/Props",
  });
  assert.deepEqual(defaultGroupRemapPrefixes({ groupName: "NewProps", groupMode: "reparent" }, "OldProps"), {
    fromPrefix: "/Scene/OldProps",
    toPrefix: "/Scene/NewProps",
  });
  assert.deepEqual(defaultGroupRemapPrefixes({ groupName: "Props", groupMode: "merge" }), {
    fromPrefix: "/Scene/Props",
    toPrefix: "/Scene",
  });
});

test("applyDownstreamPathRemap updates only reachable exact paths and reports skipped regex/frozen items", () => {
  const project = makeProject();
  const { project: next, plan } = applyDownstreamPathRemap(project, "grp", "/Scene", "/Scene/Props");

  assert.equal(plan.reachableNodeCount, 3);
  assert.equal(plan.totalUpdatedPaths, 4);
  assert.equal(plan.updatedNodes.length, 3);

  const del = next.nodes.find((n) => n.id === "del");
  assert.deepEqual(del.data.deletePaths, [
    "/Scene/Props/Rock/Mesh",
    "/Scene/Props/Chair",
    "/Scene/Props/Already",
    "/Scene/Tree*",
  ]);

  const mx = next.nodes.find((n) => n.id === "mx");
  assert.equal(mx.data.materialXRules[0].query, "/Scene/Props/Rock/Mesh");
  assert.equal(mx.data.materialXRules[1].query, "^/Scene/Rock/.*");

  const app = next.nodes.find((n) => n.id === "app");
  assert.deepEqual(app.data.handoffSelection, ["/Scene/Props/Rock"]);

  // Unrelated sibling node is untouched
  const sibling = next.nodes.find((n) => n.id === "sibling");
  assert.deepEqual(sibling.data.deletePaths, ["/Scene/Rock/Mesh"]);

  // Skipped items include wildcard delete, regex MaterialX rule, and frozen liveAdjustment
  assert.ok(plan.skipped.some((s) => s.nodeId === "del" && s.field === "deletePaths"));
  assert.ok(plan.skipped.some((s) => s.nodeId === "mx" && s.field === "materialXRules"));
  assert.ok(plan.skipped.some((s) => s.nodeId === "app" && s.field === "liveAdjustment"));
});
