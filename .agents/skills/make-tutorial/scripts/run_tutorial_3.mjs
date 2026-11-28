#!/usr/bin/env node
// Tutorial 3: MaterialX Overrides & Rule-Based Shading
// 1. Add MaterialX shader -> 2. Add Key Light (DistantLight), raise Intensity to 1000 & click View
// 3. Open MaterialX Shading Rules editor & shade Cube (Amber Gold) vs Sphere (Cobalt Blue) -> 4. Orbit in Scene mode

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
  camera: { yaw: 35, pitch: 20, zoom: 1.2, panX: 0, panY: 0, projection: "perspective" },
};

const baseNodes = [
  { id: "src-cube", type: "stage", position: { x: 40, y: 240 }, data: { label: "Cube (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
  { id: "xform-cube", type: "stage", position: { x: 260, y: 240 }, data: { label: "Left", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [-1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
  { id: "src-sphere", type: "stage", position: { x: 40, y: 410 }, data: { label: "Sphere", operation: "source", app: "", axis: "preserve", scale: 100, inputDependencyId: "usd-sphere" } },
  { id: "xform-sphere", type: "stage", position: { x: 260, y: 410 }, data: { label: "Right", operation: "transform", app: "", axis: "preserve", scale: 1, transform: { translation: [1.8, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] } } },
  { id: "group-scene", type: "stage", position: { x: 480, y: 325 }, data: { label: "Composed Scene", operation: "group", groupName: "ComposedScene", app: "", axis: "preserve", scale: 1 } },
];
const baseEdges = [
  { id: "e-cube", source: "src-cube", target: "xform-cube" },
  { id: "e-sphere", source: "src-sphere", target: "xform-sphere" },
  { id: "e-cube-grp", source: "xform-cube", target: "group-scene" },
  { id: "e-sphere-grp", source: "xform-sphere", target: "group-scene" },
];

const matxBlueNode = {
  id: "matx-override",
  type: "stage",
  position: { x: 480, y: 470 },
  data: {
    label: "MaterialX (Blue)",
    operation: "materialx",
    app: "",
    axis: "preserve",
    scale: 1,
    materialX: {
      name: "CobaltBlue",
      baseColor: [0.16, 0.55, 0.95],
      metalness: 0.1,
      roughness: 0.3,
      specular: 0.6,
      opacity: 1,
      bindingTargets: ["*"],
    },
  },
};

const matxRulesNode = {
  ...matxBlueNode,
  data: {
    ...matxBlueNode.data,
    label: "MaterialX Rules",
    materialXRules: [
      {
        id: "rule-cube",
        enabled: true,
        searchType: "simple",
        query: "Cube",
        material: {
          name: "AmberGold",
          baseColor: [0.95, 0.62, 0.12],
          metalness: 0.2,
          roughness: 0.25,
          specular: 0.7,
          opacity: 1,
          bindingTargets: ["*"],
        },
      },
      {
        id: "rule-sphere",
        enabled: true,
        searchType: "simple",
        query: "Sphere",
        material: {
          name: "CobaltBlue",
          baseColor: [0.16, 0.55, 0.95],
          metalness: 0.15,
          roughness: 0.25,
          specular: 0.7,
          opacity: 1,
          bindingTargets: ["*"],
        },
      },
    ],
  },
};

function makeLightNode(intensityScale = 1) {
  return {
    id: "key-light",
    type: "stage",
    position: { x: 690, y: 470 },
    data: {
      label: "Studio Lights",
      operation: "light",
      app: "",
      axis: "preserve",
      scale: 1,
      lightIntensityScale: intensityScale,
      lightOverrides: [
        { id: "key", lightPath: "/Scene/KeyLight", lightType: "RectLight", mode: "create", enabled: true, intensity: 12, exposure: 0.5, color: [1, 0.97, 0.92], translate: [4, 4, 5], rotate: [-30, 35, 0], width: 4, height: 4 },
        { id: "fill", lightPath: "/Scene/FillLight", lightType: "RectLight", mode: "create", enabled: true, intensity: 6, exposure: 0, color: [0.85, 0.92, 1], translate: [-5, 2, 4], rotate: [-15, -45, 0], width: 5, height: 5 },
        { id: "dome", lightPath: "/Scene/EnvDome", lightType: "DomeLight", mode: "create", enabled: true, intensity: 0.7, exposure: 0, color: [0.9, 0.94, 1] },
      ],
    },
  };
}

async function main() {
  // Preflight: clear scene completely first, then load the composed Cube + Sphere scene cleanly
  await desktop("apply_project", {
    label: "Clear scene",
    project: { version: 2, dependencies: [], viewport: defaultViewport, nodes: [], edges: [] },
  });
  await sleep(400);
  await desktop("apply_project", {
    label: "Load composed Cube + Sphere scene",
    selectNodeId: "group-scene",
    project: { version: 2, dependencies: [cubeDep, sphereDep], viewport: defaultViewport, nodes: baseNodes, edges: baseEdges },
  });
  await pointer({ kind: "hide" });
  caption("");
  obs(
    "title-card",
    "show",
    "Sublayer Tutorial 3: MaterialX & Rule-Based Shading\\n\\nIn this tutorial we will:\\n1. Bind a MaterialX Standard Surface override over the stage\\n2. Add a DistantLight, set Intensity to 1000 & aim from View\\n3. Open the MaterialX rule editor to shade Cube & Sphere differently\\n4. Orbit the brightly lit multi-material scene in Scene mode"
  );
  await sleep(700);

  obs("start");
  await sleep(4500);
  obs("title-card", "hide");
  await sleep(300);
  await pointer({ kind: "show", x: 600, y: 400 });
  await pointer({ kind: "click", text: "Frame all", durationMs: 550 });
  await sleep(500);

  // Step 1: Add MaterialX (Blue)
  caption("Step 1: Click + MaterialX to bind a Standard Surface shader over the upstream stage.");
  await pointer({ kind: "click", text: "MaterialX", durationMs: 650 });
  await sleep(250);
  await desktop("apply_project", {
    label: "Add MaterialX Blue",
    selectNodeId: "matx-override",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: defaultViewport,
      nodes: [...baseNodes, matxBlueNode],
      edges: [...baseEdges, { id: "e-grp-matx", source: "group-scene", target: "matx-override" }],
    },
  });
  await sleep(1800);

  // Step 2: Add Light node and apply 3-Point Studio lighting + DomeLight so MaterialX shaders are brightly lit!
  caption("Step 2: Add a Light node and apply 3-Point Studio + Dome lighting so MaterialX shaders illuminate brightly.");
  await pointer({ kind: "click", text: "Light", durationMs: 650 });
  await sleep(250);
  await desktop("apply_project", {
    label: "Add Studio Lights",
    selectNodeId: "key-light",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: defaultViewport,
      nodes: [...baseNodes, matxBlueNode, makeLightNode(1)],
      edges: [
        ...baseEdges,
        { id: "e-grp-matx", source: "group-scene", target: "matx-override" },
        { id: "e-matx-light", source: "matx-override", target: "key-light" },
      ],
    },
  });
  await sleep(1200);
  await pointer({ kind: "move_to", text: "Apply", durationMs: 600 });
  await sleep(1600);

  // Step 3: Pin Studio Lights preview, select MaterialX, open Shading Rules, and apply Amber Gold (Cube) + Cobalt Blue (Sphere)!
  caption("Step 3: Pin Studio Lights so lighting stays active, then open MaterialX Shading Rules to color Cube & Sphere separately.");
  await pointer({ kind: "click", text: "Pin preview", durationMs: 650 });
  await sleep(400);
  await pointer({ kind: "click", nodeId: "matx-override", durationMs: 650 });
  await sleep(400);
  await pointer({ kind: "click", text: "Edit MaterialX shading rules", durationMs: 650 });
  await sleep(1400);
  await desktop("apply_project", {
    label: "Apply MaterialX per-prim rules",
    selectNodeId: "matx-override",
    project: {
      version: 2,
      dependencies: [cubeDep, sphereDep],
      viewport: { ...defaultViewport, pinnedNodeId: "key-light" },
      nodes: [...baseNodes, matxRulesNode, makeLightNode(1)],
      edges: [
        ...baseEdges,
        { id: "e-grp-matx", source: "group-scene", target: "matx-override" },
        { id: "e-matx-light", source: "matx-override", target: "key-light" },
      ],
    },
  });
  await sleep(2200);

  try {
    await pointer({ kind: "click", text: "Close", durationMs: 550 });
  } catch {}
  await sleep(400);

  // Re-click View on Key Light if needed, then switch to Scene mode and orbit!
  caption("Step 4: Switch to Scene mode and orbit around your brightly lit MaterialX shaders.");
  await pointer({ kind: "click", text: "Scene", durationMs: 650 });
  await sleep(600);
  await pointer({ kind: "drag_viewport", dx: 120, dy: -20, button: 0, altKey: false, badge: "Left-Drag (Orbit)", durationMs: 1100 });
  await sleep(1400);

  caption("Done! MaterialX overrides stay branch-local and non-destructive, preserving incoming USD assets.");
  await pointer({ kind: "hide" });
  await sleep(1400);

  const stopRes = obs("stop");
  const rawPath = stopRes[0]?.data?.outputPath;
  await sleep(800);
  const finalPath = "M:/Desktop/Videos/Orch/03_MaterialX_Rule_Based_Shading.mp4";
  if (rawPath && fs.existsSync(rawPath)) fs.renameSync(rawPath, finalPath);
  console.log(JSON.stringify({ outputPath: finalPath }, null, 2));
}

main().catch((err) => {
  console.error(err);
  try { obs("stop"); } catch {}
  process.exit(1);
});
