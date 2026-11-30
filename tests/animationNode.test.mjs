import test from "node:test";
import assert from "node:assert/strict";
import { graphPreview, storeProject } from "../src/fileRegistry.ts";
import { toolbarOperations } from "../src/graphInsertion.ts";

test("Animation assignments and pinned plugin settings persist and reach the preview graph", () => {
  const animation = {
    objects: [{
      id: "fly", name: "Fly Around", algorithmId: "example.fly", version: "1.0",
      parameters: { direction: [0, 1, 0], target: "/Scene/Guide" },
      startFrame: 1, endFrame: 120, playback: "loop", repeatUntil: 480, variation: "vary", seed: 4,
    }],
    assignments: [{ id: "bats", enabled: true, searchType: "simple", query: "bats*", objectId: "fly" }],
  };
  let counter = 0;
  const project = storeProject([
    { id: "source", type: "stage", position: { x: 0, y: 0 }, data: { label: "Source", operation: "source", path: "I:/bats.usda", nativeProject: "", publishedPath: "" } },
    { id: "motion", type: "stage", position: { x: 200, y: 0 }, data: { label: "Animation", operation: "animation", animation, path: "", nativeProject: "", publishedPath: "" } },
  ], [{ id: "link", source: "source", target: "motion" }], [], () => "dependency-" + ++counter);
  const reopened = JSON.parse(JSON.stringify(project));
  const graph = JSON.parse(graphPreview(reopened, "motion"));
  assert.ok(toolbarOperations.includes("animation"));
  assert.deepEqual(reopened.nodes.find(n => n.id === "motion").data.animation, animation);
  assert.deepEqual(graph.nodes.find(n => n.id === "motion").animation, animation);
  assert.equal(graph.nodes.length, 2);
});
