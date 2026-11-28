#!/usr/bin/env node
// Tutorial 4: Viewport Views (Ortho / Persp) & Draw Modes
// Actively uses the virtual pointer to select from the View: and Draw: menus and toggle Persp / Ortho.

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
  materials: "auto",
  upAxis: "Y",
  camera: { yaw: 35, pitch: 20, zoom: 1.15, panX: 0, panY: 0, projection: "perspective" },
};

const nodes = [
  { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
  { id: "xform-cube", type: "stage", position: { x: 270, y: 240 }, data: { label: "Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
  { id: "src-sphere", type: "stage", position: { x: 40, y: 410 }, data: { label: "Sphere", operation: "source", app: "", axis: "preserve", scale: 100, inputDependencyId: "usd-sphere" } },
  { id: "xform-sphere", type: "stage", position: { x: 270, y: 410 }, data: { label: "Right", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
  { id: "group-scene", type: "stage", position: { x: 500, y: 325 }, data: { label: "Composed Scene", operation: "group", groupName: "ComposedScene", app: "", axis: "preserve", scale: 1 } },
];
const edges = [
  { id: "e-cube", source: "src-cube", target: "xform-cube" },
  { id: "e-sphere", source: "src-sphere", target: "xform-sphere" },
  { id: "e-cube-grp", source: "xform-cube", target: "group-scene" },
  { id: "e-sphere-grp", source: "xform-sphere", target: "group-scene" },
];

async function main() {
  // Preflight: clear scene completely first, then load the composed scene
  await desktop("apply_project", {
    label: "Clear scene",
    project: { version: 2, dependencies: [], viewport: defaultViewport, nodes: [], edges: [] },
  });
  await sleep(400);
  await desktop("apply_project", {
    label: "Load scene for Tutorial 4",
    selectNodeId: "group-scene",
    project: { version: 2, dependencies: [cubeDep, sphereDep], viewport: defaultViewport, nodes, edges },
  });
  await pointer({ kind: "hide" });
  caption("");
  obs(
    "title-card",
    "show",
    "Sublayer Tutorial 4: Ortho / Persp Views & Draw Modes\\n\\nIn this tutorial we will:\\n1. Switch to Scene mode & frame the composed stage\\n2. Select Ortho & Perspective presets from the View menu\\n3. Toggle the Persp / Ortho projection button (or press 5)\\n4. Cycle Draw modes: Solid, Wireframe, Points, Bounds & Shaded"
  );
  await sleep(600);

  obs("start");
  await sleep(4500);
  obs("title-card", "hide");
  await sleep(300);
  await pointer({ kind: "show", x: 640, y: 420 });
  await pointer({ kind: "click", text: "Frame all", durationMs: 550 });
  await sleep(400);

  // Step 1: Enter Scene mode
  caption("Step 1: Click Scene (or double-click the canvas) for an unobstructed 3D view.");
  await pointer({ kind: "click", text: "Scene", durationMs: 650 });
  await sleep(900);

  // Step 2: Select Ortho views from the View: dropdown (Front, Top, then back to 3/4 Persp)
  caption("Step 2: Use the View menu (or keys 1 / 3 / 7) to snap to Front, Top, or Right Orthographic views.");
  await pointer({ kind: "select_option", text: "View:", option: "Front (Ortho)", durationMs: 700 });
  await sleep(1400);
  await pointer({ kind: "select_option", text: "View:", option: "Top (Ortho)", durationMs: 600 });
  await sleep(1400);
  await pointer({ kind: "select_option", text: "View:", option: "3/4 Persp", durationMs: 600 });
  await sleep(1000);

  // Step 3: Toggle Persp / Ortho button directly
  caption("Step 3: Click the Persp / Ortho button (or press 5) to toggle Perspective vs. Orthographic projection from any angle.");
  await pointer({ kind: "click", text: "Persp", durationMs: 650 });
  await sleep(1400);
  await pointer({ kind: "click", text: "Ortho", durationMs: 600 });
  await sleep(1000);

  // Step 4: Cycle through the Draw: menu (Solid -> Wireframe -> Points -> Bounds -> Shaded)
  caption("Step 4: Use the Draw menu to inspect geometry in Solid, Wireframe, Points, Bounds, or Shaded modes.");
  await pointer({ kind: "select_option", text: "Draw:", option: "Draw: Solid", durationMs: 650 });
  await sleep(1200);
  await pointer({ kind: "select_option", text: "Draw:", option: "Draw: Wireframe", durationMs: 550 });
  await sleep(1400);
  await pointer({ kind: "select_option", text: "Draw:", option: "Draw: Points", durationMs: 550 });
  await sleep(1200);
  await pointer({ kind: "select_option", text: "Draw:", option: "Draw: Bounds", durationMs: 550 });
  await sleep(1200);
  await pointer({ kind: "select_option", text: "Draw:", option: "Draw: Shaded", durationMs: 550 });
  await sleep(1200);

  // Return to Graph mode
  caption("Done! Click Graph to return to your nodes — all viewport view & draw settings stay non-destructive.");
  await pointer({ kind: "click", text: "Graph", durationMs: 650 });
  await sleep(1200);
  await pointer({ kind: "hide" });
  await sleep(1000);

  const stopRes = obs("stop");
  const rawPath = stopRes[0]?.data?.outputPath;
  await sleep(800);
  const finalPath = "M:/Desktop/Videos/Orch/04_Viewport_Rendering_Modes.mp4";
  if (rawPath && fs.existsSync(rawPath)) fs.renameSync(rawPath, finalPath);
  console.log(JSON.stringify({ outputPath: finalPath }, null, 2));
}

main().catch((err) => {
  console.error(err);
  try { obs("stop"); } catch {}
  process.exit(1);
});
