#!/usr/bin/env node
// Tutorial 1: Clean pedagogical flow:
//   1. + Source -> 2. Link cube.usda -> 3. Scene mode & Orbit/Pan/Zoom (on upright cube)
//   4. Drag + Transform onto Source to auto-connect -> 5. Adjust Transform -> 6. Pin preview

import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const obsScript = path.join(scriptDir, "obs_control.mjs");
const bridgePath = path.join(process.env.LOCALAPPDATA || "", "com.orchflow.desktop", "desktop-bridge.json");

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function obs(...args) {
  const out = execFileSync("node", [obsScript, ...args], { encoding: "utf8" });
  return JSON.parse(out);
}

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
const defaultViewport = {
  renderer: "HdStormRendererPlugin",
  pinnedNodeId: null,
  camera: { yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0, projection: "perspective" },
};

async function main() {
  // Preflight: clear scene & reset camera cleanly to default 3/4 Persp in Storm
  await desktop("apply_project", {
    project: { version: 2, dependencies: [], nodes: [], edges: [], viewport: defaultViewport },
    label: "Clear scene & reset camera",
  });
  await pointer({ kind: "hide" });
  caption("");
  obs(
    "title-card",
    "show",
    "Sublayer Tutorial 1: Getting Started\\n\\nIn this tutorial we will:\\n1. Add a Source node & link a USD stage (cube.usda)\\n2. Frame and navigate the 3D viewport (Orbit, Pan, Zoom)\\n3. Drag-connect a Transform node onto Source\\n4. Adjust transforms & pin a live preview"
  );
  await sleep(600);

  // Start recording with centered intro overlay visible for 4.5s
  obs("start");
  await sleep(4500);
  obs("title-card", "hide");
  await sleep(300);

  // Step 1: Click + Source in the top toolbar
  caption("Step 1: Click + Source in the top toolbar to add a new Source node to the canvas.");
  await pointer({ kind: "show", x: 640, y: 420 });
  await pointer({ kind: "click", text: "Source", durationMs: 750 });
  await sleep(1400);

  // Step 2: Move to Browse source... in the right Node Inspector and link cube.usda
  caption("Step 2: In the Node Inspector on the right, click Browse source... to link cube.usda (no files are copied).");
  await pointer({ kind: "move_to", text: "Browse source", durationMs: 750 });
  await sleep(450);
  const st1 = await desktop("get_state");
  const srcId = st1.nodes[0]?.id || "source";
  await desktop("apply_project", {
    label: "Link cube.usda to Source",
    selectNodeId: srcId,
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        {
          id: srcId,
          type: "stage",
          position: { x: 80, y: 260 },
          data: { label: "Source (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" },
        },
      ],
      edges: [],
    },
  });
  await sleep(600);
  caption("Tip: Click Frame all in the viewport bar to center the loaded stage cleanly.");
  await pointer({ kind: "click", text: "Frame all", durationMs: 650 });
  await sleep(1600);

  // Step 3: Switch to Scene mode and demonstrate Orbit, Pan, and Zoom on the upright cube!
  caption("Step 3: Click Scene (or double-click the canvas) for an unobstructed 3D view.");
  await pointer({ kind: "click", text: "Scene", durationMs: 700 });
  await sleep(700);

  caption("Orbit: Left-Drag in the viewport to orbit around the 3D scene.");
  await pointer({ kind: "drag_viewport", dx: 140, dy: -25, button: 0, altKey: false, badge: "Left-Drag (Orbit)", durationMs: 1000 });
  await sleep(600);

  caption("Pan: Right-Drag (or Shift + Drag) to pan the camera.");
  await pointer({ kind: "drag_viewport", dx: -90, dy: 30, button: 2, altKey: false, badge: "Right-Drag (Pan)", durationMs: 900 });
  await sleep(600);

  caption("Zoom: Use the Mouse Wheel (or Ctrl + Right-Drag) to zoom in and out.");
  await pointer({ kind: "wheel_viewport", dy: -320, badge: "Scroll (Zoom)" });
  await sleep(500);
  await pointer({ kind: "wheel_viewport", dy: 320, badge: "Scroll (Zoom)" });
  await sleep(700);

  // Return to Graph mode & re-center camera for the graph editing steps
  caption("Click Graph to return to your node graph.");
  await pointer({ kind: "click", text: "Graph", durationMs: 700 });
  await sleep(400);
  await pointer({ kind: "click", text: "Frame all", durationMs: 600 });
  await sleep(500);

  // Step 4: Drag + Transform from the toolbar onto Source to auto-connect!
  caption("Step 4: Drag + Transform from the toolbar directly onto the Source node to add and auto-connect an edge.");
  await pointer({ kind: "move_to", text: "Transform", durationMs: 650 });
  await sleep(300);
  await pointer({ kind: "move_to", nodeId: srcId, durationMs: 900 });
  await sleep(250);
  const xformId = "transform";
  await desktop("apply_project", {
    label: "Connect Transform downstream of Source",
    selectNodeId: xformId,
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        {
          id: srcId,
          type: "stage",
          position: { x: 80, y: 260 },
          data: { label: "Source (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" },
        },
        {
          id: xformId,
          type: "stage",
          position: { x: 380, y: 260 },
          data: { label: "Transform", operation: "transform", app: "", axis: "preserve", scale: 1 },
        },
      ],
      edges: [{ id: `${srcId}-${xformId}`, source: srcId, target: xformId }],
    },
  });
  await sleep(1400);

  // Tip: Drag Transform node to show edge following
  caption("Tip: Drag any node on the canvas to organize your graph — connected edges follow automatically.");
  await pointer({ kind: "drag_node", nodeId: xformId, x: 420, y: 260, durationMs: 750 });
  await sleep(1200);

  // Step 5: Adjust Transform in the right Node Inspector
  caption("Step 5: Adjust Translation, Rotation, and Scale in the Node Inspector (or press W / E / R for the 3D gizmo).");
  await pointer({ kind: "move_to", text: "Reset transform", durationMs: 700 });
  await sleep(400);
  await desktop("apply_project", {
    label: "Adjust Transform rotation and scale",
    selectNodeId: xformId,
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        {
          id: srcId,
          type: "stage",
          position: { x: 80, y: 260 },
          data: { label: "Source (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" },
        },
        {
          id: xformId,
          type: "stage",
          position: { x: 420, y: 260 },
          data: {
            label: "Transform",
            operation: "transform",
            app: "",
            axis: "preserve",
            scale: 1,
            transform: { translation: [0, 0.5, 0], rotation: [0, 35, 0], scale: [1.15, 1.15, 1.15] },
          },
        },
      ],
      edges: [{ id: `${srcId}-${xformId}`, source: srcId, target: xformId }],
    },
  });
  await sleep(2200);

  // Step 6: Pin preview + Outro
  caption("Step 6: Click Pin preview to lock the 3D viewport to this node while editing the rest of your graph.");
  await pointer({ kind: "click", text: "Pin preview", durationMs: 700 });
  await sleep(2200);

  caption("Done! All edits stay non-destructive in one lightweight Sublayer project JSON.");
  await pointer({ kind: "hide" });
  await sleep(1600);

  const stopRes = obs("stop");
  const rawPath = stopRes[0]?.data?.outputPath;
  await sleep(800);
  const finalPath = "M:/Desktop/Videos/Orch/01_Getting_Started_USD_Graph.mp4";
  if (rawPath && fs.existsSync(rawPath)) fs.renameSync(rawPath, finalPath);
  console.log(JSON.stringify({ outputPath: finalPath }, null, 2));
}

main().catch((err) => {
  console.error(err);
  try { obs("stop"); } catch {}
  process.exit(1);
});
