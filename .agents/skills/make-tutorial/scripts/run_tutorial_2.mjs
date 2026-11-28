#!/usr/bin/env node
// Tutorial 2: Non-Destructive Multi-Asset Composition
// Combines cube.usda and sphere_test.usda via independent Transform branches into a Group node.

import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const obsScript = path.join(scriptDir, "obs_control.mjs");
const bridgePath = path.join(process.env.LOCALAPPDATA || "", "com.orchflow.desktop", "desktop-bridge.json");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const obs = (...args) => JSON.parse(execFileSync("node", [obsScript, ...args], { encoding: "utf8" }));

function desktop(action, args = {}) {
  const info = JSON.parse(fs.readFileSync(bridgePath, "utf8"));
  return new Promise((resolve, reject) => {
    const socket = net.createConnection({ host: "127.0.0.1", port: info.port }, () => {
      socket.write(JSON.stringify({ token: info.token, action, args }) + "\n");
    });
    let buf = "";
    socket.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      const nl = buf.indexOf("\n");
      if (nl !== -1) {
        const line = buf.slice(0, nl);
        socket.end();
        try {
          const resp = JSON.parse(line);
          if (resp.ok) resolve(resp.result);
          else reject(new Error(resp.error || `Desktop action ${action} failed`));
        } catch (e) {
          reject(e);
        }
      }
    });
    socket.on("error", reject);
  });
}

const pointer = (args) => desktop("tutorial_action", args);
const caption = (text) => obs("caption", "TutorialCaption", text);

const cubeDep = { id: "usd-cube", kind: "usd", path: "E:/CODINGPROJECTS/Rust/Sublayer/samples/cube.usda" };
const sphereDep = { id: "usd-sphere", kind: "usd", path: "E:/CODINGPROJECTS/Rust/Sublayer/samples/sphere_test.usda" };
const defaultViewport = {
  renderer: "HdStormRendererPlugin",
  pinnedNodeId: null,
  camera: { yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0, projection: "perspective" },
};

async function main() {
  // Preflight: clear scene & reset camera cleanly
  await desktop("apply_project", {
    project: { version: 2, dependencies: [], nodes: [], edges: [], viewport: defaultViewport },
    label: "Clear scene & reset camera",
  });
  await pointer({ kind: "hide" });
  caption("");
  obs(
    "title-card",
    "show",
    "Sublayer Tutorial 2: Multi-Asset Composition\\n\\nIn this tutorial we will:\\n1. Load two separate USD files (cube.usda & sphere_test.usda)\\n2. Match cm-to-m units using Source Scale\\n3. Combine both branches non-destructively with a Group node\\n4. Pin the composed preview & edit an upstream Transform live"
  );
  await sleep(600);

  obs("start");
  await sleep(4500);
  obs("title-card", "hide");
  await sleep(300);

  // Step 1: Add first Source (cube.usda) and position it to the left with a Transform
  caption("Step 1: Add a Source node for cube.usda and a Transform node to place it on the left.");
  await pointer({ kind: "show", x: 640, y: 420 });
  await pointer({ kind: "click", text: "Source", durationMs: 650 });
  await sleep(300);
  await desktop("apply_project", {
    label: "Add Cube branch",
    selectNodeId: "xform-cube",
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
        { id: "xform-cube", type: "stage", position: { x: 290, y: 240 }, data: { label: "Move Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.6, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
      ],
      edges: [{ id: "e-cube", source: "src-cube", target: "xform-cube" }],
    },
  });
  await pointer({ kind: "move_to", nodeId: "xform-cube", durationMs: 550 });
  await sleep(2000);

  // Step 2: Add a second Source (sphere_test.usda) with Scale=100 (cm -> m) and a Transform to place it on the right
  caption("Step 2: Add sphere_test.usda (Scale 100 to match cm-to-m units) and a Transform to place it on the right.");
  await pointer({ kind: "click", text: "Source", durationMs: 650 });
  await sleep(300);
  await desktop("apply_project", {
    label: "Add Sphere branch",
    selectNodeId: "xform-sphere",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: defaultViewport,
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
        { id: "xform-cube", type: "stage", position: { x: 290, y: 240 }, data: { label: "Move Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
        { id: "src-sphere", type: "stage", position: { x: 40, y: 420 }, data: { label: "Sphere (sphere_test.usda)", operation: "source", app: "", axis: "preserve", scale: 100, inputDependencyId: "usd-sphere" } },
        { id: "xform-sphere", type: "stage", position: { x: 290, y: 420 }, data: { label: "Move Right", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
      ],
      edges: [
        { id: "e-cube", source: "src-cube", target: "xform-cube" },
        { id: "e-sphere", source: "src-sphere", target: "xform-sphere" },
      ],
    },
  });
  await pointer({ kind: "move_to", nodeId: "xform-sphere", durationMs: 550 });
  await sleep(2000);

  // Step 3: Click + Group and wire both branches into Group to compose them side-by-side!
  caption("Step 3: Click + Group and connect both branches — Sublayer composes them in memory without duplicating geometry.");
  await pointer({ kind: "click", text: "Group", durationMs: 650 });
  await sleep(300);
  await desktop("apply_project", {
    label: "Combine branches with Group node",
    selectNodeId: "group-scene",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: defaultViewport,
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
        { id: "xform-cube", type: "stage", position: { x: 290, y: 240 }, data: { label: "Move Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
        { id: "src-sphere", type: "stage", position: { x: 40, y: 420 }, data: { label: "Sphere (sphere_test.usda)", operation: "source", app: "", axis: "preserve", scale: 100, inputDependencyId: "usd-sphere" } },
        { id: "xform-sphere", type: "stage", position: { x: 290, y: 420 }, data: { label: "Move Right", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
        { id: "group-scene", type: "stage", position: { x: 560, y: 330 }, data: { label: "Composed Scene", operation: "group", groupName: "ComposedScene", app: "", axis: "preserve", scale: 1 } },
      ],
      edges: [
        { id: "e-cube", source: "src-cube", target: "xform-cube" },
        { id: "e-sphere", source: "src-sphere", target: "xform-sphere" },
        { id: "e-cube-grp", source: "xform-cube", target: "group-scene" },
        { id: "e-sphere-grp", source: "xform-sphere", target: "group-scene" },
      ],
    },
  });
  await pointer({ kind: "drag_node", nodeId: "group-scene", x: 580, y: 330, durationMs: 650 });
  await sleep(300);
  await pointer({ kind: "click", text: "Frame all", durationMs: 600 });
  await sleep(1700);

  // Step 4: Switch to Scene mode & orbit to inspect the composed multi-asset stage
  caption("Step 4: Switch to Scene mode and Left-Drag to orbit around your live composed USD stage.");
  await pointer({ kind: "click", text: "Scene", durationMs: 650 });
  await sleep(600);
  await pointer({ kind: "drag_viewport", dx: 130, dy: -20, button: 0, altKey: false, badge: "Left-Drag (Orbit)", durationMs: 1100 });
  await sleep(900);

  // Step 5: Return to Graph mode & Pin the Group preview while editing an upstream branch!
  caption("Step 5: Pin the Composed Scene preview, then edit any upstream Transform — the composed scene updates live!");
  await pointer({ kind: "click", text: "Graph", durationMs: 650 });
  await sleep(400);
  await pointer({ kind: "click", text: "Pin preview", durationMs: 650 });
  await sleep(500);
  await pointer({ kind: "click", nodeId: "xform-sphere", durationMs: 650 });
  await sleep(400);
  await desktop("apply_project", {
    label: "Lift sphere while Group preview is pinned",
    selectNodeId: "xform-sphere",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: { ...defaultViewport, pinnedNodeId: "group-scene" },
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
        { id: "xform-cube", type: "stage", position: { x: 290, y: 240 }, data: { label: "Move Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
        { id: "src-sphere", type: "stage", position: { x: 40, y: 420 }, data: { label: "Sphere (sphere_test.usda)", operation: "source", app: "", axis: "preserve", scale: 100, inputDependencyId: "usd-sphere" } },
        { id: "xform-sphere", type: "stage", position: { x: 290, y: 420 }, data: { label: "Move Right & Up", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [1.8, 1.0, 0], rotation: [0, 0, 0], scale: [1.1, 1.1, 1.1] } } },
        { id: "group-scene", type: "stage", position: { x: 580, y: 330 }, data: { label: "Composed Scene", operation: "group", groupName: "ComposedScene", app: "", axis: "preserve", scale: 1 } },
      ],
      edges: [
        { id: "e-cube", source: "src-cube", target: "xform-cube" },
        { id: "e-sphere", source: "src-sphere", target: "xform-sphere" },
        { id: "e-cube-grp", source: "xform-cube", target: "group-scene" },
        { id: "e-sphere-grp", source: "xform-sphere", target: "group-scene" },
      ],
    },
  });
  await sleep(2400);

  caption("Done! Both USD assets stay external and non-destructive — composed cleanly in memory.");
  await pointer({ kind: "hide" });
  await sleep(1400);

  const stopRes = obs("stop");
  const rawPath = stopRes[0]?.data?.outputPath;
  await sleep(800);
  const finalPath = "M:/Desktop/Videos/Orch/02_Multi_Asset_Composition.mp4";
  if (rawPath && fs.existsSync(rawPath)) fs.renameSync(rawPath, finalPath);
  console.log(JSON.stringify({ outputPath: finalPath }, null, 2));
}

main().catch((err) => {
  console.error(err);
  try { obs("stop"); } catch {}
  process.exit(1);
});
