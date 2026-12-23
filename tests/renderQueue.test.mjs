import test from "node:test";
import assert from "node:assert/strict";
import { hairGuideGraph, viewportGraphContext } from "../src/viewportGraph.ts";
import { isViewportRenderingPhase, LatestRenderQueue, previewSize, viewportPreparationKey } from "../src/renderQueue.ts";
test("comb uses guide geometry while FX preview retains committed deltas and presets", () => {
  const hair = { postEffect: { preset: "dreads" }, groomDeltas: { lock: { count: 5 } } };
  const source = JSON.stringify({ nodes: [{ operation: "hair", hair }] });
  const guides = hairGuideGraph(source);
  assert.deepEqual(JSON.parse(guides).nodes[0].hair, { groomDeltas: hair.groomDeltas });
  assert.deepEqual(JSON.parse(source).nodes[0].hair, hair);
  assert.equal(hairGuideGraph(guides), guides);
  assert.notEqual(viewportGraphContext(guides), viewportGraphContext(source));
});

const settled = () => new Promise((resolve) => setImmediate(resolve));
function fixture() {
  let next = 0;
  const callbacks = new Map();
  const renders = [],
    frames = [],
    discarded = [],
    errors = [],
    busy = [];
  const queue = new LatestRenderQueue({
    render: (request) =>
      new Promise((resolve, reject) =>
        renders.push({ request, resolve, reject }),
      ),
    present: (frame) => frames.push(frame),
    discard: (frame) => discarded.push(frame),
    error: (error) => errors.push(error),
    busy: (value) => busy.push(value),
    schedule: (callback) => {
      const id = ++next;
      callbacks.set(id, callback);
      return id;
    },
    cancel: (id) => callbacks.delete(id),
  });
  const tick = () => {
    const batch = [...callbacks.values()];
    callbacks.clear();
    batch.forEach((callback) => callback());
  };
  return { queue, tick, renders, frames, discarded, errors, busy, callbacks };
}

test("continuous motion presents completed frames while keeping only the newest pending camera", async () => {
  const f = fixture();
  f.queue.enqueue("stage", { yaw: 1 });
  f.tick();
  for (let yaw = 2; yaw <= 100; yaw++) f.queue.enqueue("stage", { yaw });
  assert.equal(f.renders.length, 1, "never queue multiple backend requests");
  f.renders[0].resolve("first motion frame");
  await settled();
  assert.deepEqual(
    f.frames,
    ["first motion frame"],
    "new camera input must not starve display",
  );
  f.tick();
  assert.deepEqual(f.renders[1].request, { yaw: 100 });
  f.renders[1].resolve("latest motion frame");
  await settled();
  assert.equal(f.frames.length, 2);
});

test("release keeps the last full-quality request even with a preview in flight", async () => {
  const f = fixture();
  f.queue.enqueue("stage", { yaw: 1, interactive: true });
  f.tick();
  f.queue.enqueue("stage", { yaw: 2, interactive: true });
  f.queue.enqueue("stage", { yaw: 3, interactive: false });
  f.renders[0].resolve("preview");
  await settled();
  f.tick();
  assert.deepEqual(f.renders[1].request, { yaw: 3, interactive: false });
  f.renders[1].resolve("full quality");
  await settled();
  assert.deepEqual(f.frames, ["preview", "full quality"]);
  assert.equal(f.busy.at(-1), false);
});

test("a Cache Sculptor dab runs before its release while RTX is busy", async () => {
  const f = fixture();
  f.queue.enqueue("stage", {});
  f.tick();
  f.queue.enqueueRequired("stage", { cacheBrush: { strokeId: 1, newStroke: true } });
  f.queue.enqueue("stage", { cacheBrush: { strokeId: 1 } });
  f.queue.updatePending((request) => ({ ...request, cacheBrush: undefined }));
  f.queue.enqueueRequired("stage", { cacheBrush: { strokeId: 1, commitUsd: true } });

  for (let index = 0; index < 3; index++) {
    f.renders[index].resolve(index);
    await settled();
    f.tick();
  }
  assert.deepEqual(f.renders.map(({ request }) => request.cacheBrush), [
    undefined,
    { strokeId: 1, newStroke: true },
    { strokeId: 1, commitUsd: true },
    undefined,
  ]);
  f.renders[3].resolve(3);
  await settled();
});

test("a settled frame can rebase a queued orbit before it is sent", async () => {
  const f = fixture();
  f.queue.enqueue("stage", { panX: 0, interactive: false });
  f.tick();
  f.queue.enqueue("stage", { panX: 0, yaw: 50, interactive: true });
  f.renders[0].resolve("settled");
  await settled();
  f.queue.updatePending((request) => ({ ...request, panX: request.panX - 1 }));
  f.tick();
  assert.deepEqual(f.renders[1].request, { panX: -1, yaw: 50, interactive: true });
  f.renders[1].resolve("orbited");
  await settled();
});

test("scene changes reject old frames, including switching away and back", async () => {
  const f = fixture();
  f.queue.enqueue("A", 1);
  f.tick();
  f.queue.enqueue("B", 2);
  f.queue.enqueue("A", 3);
  f.renders[0].resolve("old A");
  await settled();
  assert.deepEqual(f.frames, []);
  f.tick();
  assert.equal(f.renders[1].request, 3);
  f.renders[1].resolve("new A");
  await settled();
  assert.deepEqual(f.frames, ["new A"]);
});

test("a queued groom commit runs before the new node preview and its stale image is discarded", async () => {
  const f = fixture();
  f.queue.enqueue("hair", "stroke in flight");
  f.tick();
  f.queue.enqueueRequired("hair", "last brush sample");
  f.queue.enqueueRequired("hair", "commit groom");
  f.queue.enqueue("other", "old preview");
  f.queue.enqueue("other", "latest preview");
  for (const [index, request] of ["stroke in flight", "last brush sample", "commit groom", "latest preview"].entries()) {
    assert.equal(f.renders[index].request, request);
    f.renders[index].resolve(request);
    await settled();
    f.tick();
  }
  assert.deepEqual(f.frames, ["latest preview"]);
  assert.deepEqual(f.discarded, ["stroke in flight", "last brush sample", "commit groom"]);
});

test("selecting a node with no preview keeps the old node's queued groom commit", async () => {
  const f = fixture();
  f.queue.enqueue("hair", "old preview");
  f.queue.enqueueRequired("hair", "commit groom");
  f.queue.clear();
  f.tick();
  assert.deepEqual(f.renders.map(({ request }) => request), ["commit groom"]);
  f.renders[0].resolve("old hair image");
  await settled();
  assert.deepEqual(f.frames, []);
  assert.equal(f.busy.at(-1), false);
});

test("errors do not block subsequent camera updates", async () => {
  const f = fixture();
  f.queue.enqueue("A", 1);
  f.tick();
  f.queue.enqueue("A", 2);
  f.renders[0].reject("render error");
  await settled();
  f.tick();
  assert.deepEqual(f.errors, ["render error"]);
  f.renders[1].resolve("recovered");
  await settled();
  assert.deepEqual(f.frames, ["recovered"]);
});

test("RTX first frame and material render phases preserve the active population on inspector switch", () => {
  for (const phase of [
    "NVIDIA RTX: rendering first frame after scene rebuild · no prepared preview",
    "NVIDIA RTX: rendering from prepared preview",
    "NVIDIA RTX: rendering updated materials",
    "NVIDIA RTX: rendering updated MaterialX shaders",
    "NVIDIA RTX: rendering NVIDIA frame",
    "NVIDIA RTX: refining preview",
    "Hydra Storm: Rendering scene...",
  ]) assert.equal(isViewportRenderingPhase(phase), true, phase);
  for (const phase of [
    "NVIDIA RTX: compiling USD graph (GlobalSkin)",
    "NVIDIA RTX: populating NVIDIA scene (GlobalSkin)",
    "NVIDIA RTX: checking shader assets",
  ]) assert.equal(isViewportRenderingPhase(phase), false, phase);
});

test("an unchanged pinned scene keeps preparation while inspector selection or camera changes", () => {
  const request = {path:"graph://pinned/output", graphKey:"dogon", renderer:"OmniverseRTX", frame:0, reloadTrigger:0};
  const key = viewportPreparationKey(request);
  assert.equal(viewportPreparationKey({...request, selectedNodeId:"different-inspector", yaw:45}), key);
  assert.notEqual(viewportPreparationKey({...request, graphKey:"changed"}), key);
  assert.notEqual(viewportPreparationKey({...request, reloadTrigger:1}), key);
  assert.notEqual(viewportPreparationKey({...request, activeHairNodeId:"hair", prepareHairSession:true}), key);
});

test("switching preparation cancels stale preview work and keeps required edits", async () => {
  const f = fixture();
  f.queue.enqueue("pinned", "old preview");
  f.tick();
  f.queue.enqueue("pinned", "old pending preview");
  f.queue.enqueueRequired("pinned", "commit groom");
  f.queue.clear();
  f.queue.enqueue("pinned", "new preview");
  f.renders[0].reject("Operation cancelled");
  await settled();
  f.tick();
  assert.equal(f.renders[1].request, "commit groom");
  f.renders[1].resolve("groom commit frame");
  await settled();
  f.tick();
  assert.equal(f.renders[2].request, "new preview");
  f.renders[2].resolve("new frame");
  await settled();
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.frames, ["new frame"]);
});

test("clear and disposal suppress stale frames and cancel scheduled work", async () => {
  const f = fixture();
  f.queue.enqueue("A", 1);
  f.tick();
  f.queue.clear();
  f.renders[0].resolve("stale");
  await settled();
  assert.deepEqual(f.frames, []);
  f.queue.enqueue("B", 2);
  f.queue.dispose();
  f.tick();
  assert.equal(f.renders.length, 1);
  assert.equal(f.callbacks.size, 0);
});

test("interactive resolution preserves aspect and release restores display resolution", () => {
  assert.deepEqual(previewSize(1920, 1440, true), { width: 1440, height: 1080 });
  assert.deepEqual(previewSize(1440, 1080, true, true), { width: 800, height: 600 });
  assert.deepEqual(previewSize(1440, 1080, false), {
    width: 1440,
    height: 1080,
  });
  assert.deepEqual(previewSize(400, 200, true), { width: 400, height: 200 });
});

test("scoped and scene transform values keep the same viewport context during a drag", () => {
  const node = { operation: "transform", transformTargets: [
    { id: "selected", paths: ["/Scene/Object"], transform: { translation: [0, 0, 0] } },
  ] };
  const context = () => viewportGraphContext(JSON.stringify({ nodes: [node] }));
  const before = context();
  node.transformTargets[0].transform.translation[0] = 3;
  node.sceneTransform = { rotation: [0, 45, 0] };
  assert.equal(context(), before);
  node.transformTargets[0].paths[0] = "/Scene/Other";
  assert.notEqual(context(), before);
});


test("continuous graph transform updates present moving frames before pointer release", async () => {
  const f = fixture();
  const graph = x => JSON.stringify({targetNodeId:"out", nodes:[
    {id:"move", operation:"transform", transform:{translation:[x,0,0]}, transformTargets:[{pattern:"/Scene/Box"}]},
    {id:"out",operation:"output"}], edges:[{id:"edge",source:"move",target:"out"}]});
  const enqueue = (x, interactive) => f.queue.enqueue(viewportGraphContext(graph(x)), {graph:graph(x),interactive});
  enqueue(1, true);
  f.tick();
  for (let x=2; x<=50; x++) enqueue(x,true);
  f.renders[0].resolve("prim at 1 while dragging");
  await settled();
  assert.deepEqual(f.frames,["prim at 1 while dragging"]);
  f.tick();
  assert.equal(JSON.parse(f.renders[1].request.graph).nodes[0].transform.translation[0],50);
  enqueue(51,false);
  f.renders[1].resolve("prim at 50 while dragging");
  await settled();
  f.tick();
  assert.equal(f.renders[2].request.interactive,false);
  f.renders[2].resolve("prim at 51 after release");
  await settled();
  assert.deepEqual(f.frames,["prim at 1 while dragging","prim at 50 while dragging","prim at 51 after release"]);
});

test("changing transform target paths invalidates in-flight images", async () => {
  const f = fixture();
  const graph = pattern => JSON.stringify({nodes:[{id:"move",operation:"transform",transformTargets:[{pattern}]}]});
  f.queue.enqueue(viewportGraphContext(graph("/Scene/A")),1);
  f.tick();
  f.queue.enqueue(viewportGraphContext(graph("/Scene/B")),2);
  f.renders[0].resolve("wrong target");
  await settled();
  assert.deepEqual(f.frames,[]);
});
