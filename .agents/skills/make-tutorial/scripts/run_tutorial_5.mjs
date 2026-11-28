#!/usr/bin/env node
// Tutorial 5: Application Handoff & Non-Destructive Round-Trip Overview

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
const defaultViewport = {
  renderer: "HdStormRendererPlugin",
  pinnedNodeId: null,
  camera: { yaw: 35, pitch: 20, zoom: 1, panX: 0, panY: 0, projection: "perspective" },
};

async function main() {
  await desktop("apply_project", {
    label: "Reset for Tutorial 5",
    selectNodeId: "src-cube",
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 80, y: 260 }, data: { label: "Source (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
      ],
      edges: [],
    },
  });
  await pointer({ kind: "hide" });
  caption("");
  obs(
    "title-card",
    "show",
    "Sublayer Tutorial 5: Application Handoff & Round-Trip\\n\\nIn this tutorial we will:\\n1. Review global DCC profiles in the Applications tab\\n2. Drag-connect an Application node onto a Source stage\\n3. Inspect Handoff USD, Allowed Edits, and live sparse adjustments"
  );
  await sleep(600);

  obs("start");
  await sleep(4500);
  obs("title-card", "hide");
  await sleep(300);

  // Step 1: Open the Applications tab to show global DCC profiles
  caption("Step 1: Open the Applications tab to configure global DCC executables, target Up-Axis, and unit preferences.");
  await pointer({ kind: "show", x: 640, y: 420 });
  await pointer({ kind: "click", text: "Applications", durationMs: 750 });
  await sleep(3000);

  // Step 2: Return to Canvas and add an Application node downstream of Source
  caption("Step 2: Return to Canvas and drag + Application onto your Source node to prepare a DCC handoff.");
  await pointer({ kind: "click", text: "Canvas", durationMs: 700 });
  await sleep(600);
  await pointer({ kind: "move_to", text: "Application", durationMs: 650 });
  await sleep(250);
  await pointer({ kind: "move_to", nodeId: "src-cube", durationMs: 850 });
  await sleep(250);
  await desktop("apply_project", {
    label: "Add Application node",
    selectNodeId: "app-node",
    project: {
      version: 2,
      dependencies: [cubeDep],
      viewport: defaultViewport,
      nodes: [
        { id: "src-cube", type: "stage", position: { x: 80, y: 260 }, data: { label: "Source (cube.usda)", operation: "source", app: "", axis: "preserve", scale: 1, inputDependencyId: "usd-cube" } },
        { id: "app-node", type: "stage", position: { x: 420, y: 260 }, data: { label: "Blender Edit", operation: "application", app: "Blender", applicationProfileId: "blender", axis: "preserve", scale: 1 } },
      ],
      edges: [{ id: "src-app", source: "src-cube", target: "app-node" }],
    },
  });
  await sleep(2600);

  // Step 3: Highlight the Application Inspector on the right (Handoff, Native project, Live adjustments)
  caption("Step 3: Use the Node Inspector to create a Handoff USD, open your native project, and apply reviewed edits as live sparse USD layers.");
  await pointer({ kind: "move_to", text: "Create handoff", durationMs: 750 });
  await sleep(2600);

  caption("Done! Native projects stay editable in their original DCC while Sublayer composes sparse adjustments live.");
  await pointer({ kind: "hide" });
  await sleep(1600);

  const stopRes = obs("stop");
  const rawPath = stopRes[0]?.data?.outputPath;
  await sleep(800);
  const finalPath = "M:/Desktop/Videos/Orch/05_Application_Handoff_Workflow.mp4";
  if (rawPath && fs.existsSync(rawPath)) fs.renameSync(rawPath, finalPath);
  console.log(JSON.stringify({ outputPath: finalPath }, null, 2));
}

main().catch((err) => {
  console.error(err);
  try { obs("stop"); } catch {}
  process.exit(1);
});
