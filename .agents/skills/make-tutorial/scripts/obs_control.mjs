#!/usr/bin/env node
// Zero-dependency OBS Studio WebSocket v5 CLI controller (requires Node 22+ with global WebSocket).
// Environment variables:
//   OBS_WS_URL      (default: ws://127.0.0.1:4455)
//   OBS_WS_PASSWORD (default: "")
//
// Usage:
//   node obs_control.mjs status
//   node obs_control.mjs start
//   node obs_control.mjs stop
//   node obs_control.mjs pause
//   node obs_control.mjs resume
//   node obs_control.mjs scene "<Scene Name>"
//   node obs_control.mjs caption "<Text Source Name>" "<Caption Text>"

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Load optional .env.local next to the skill root if env vars aren't already set
const envPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", ".env.local");
if (fs.existsSync(envPath)) {
  for (const line of fs.readFileSync(envPath, "utf8").split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
    if (m && !process.env[m[1]]) process.env[m[1]] = m[2];
  }
}

const url = process.env.OBS_WS_URL || "ws://127.0.0.1:4455";
const password = process.env.OBS_WS_PASSWORD || "";
const [, , command, ...args] = process.argv;

if (!command) {
  console.error("Usage: node obs_control.mjs <status|start|stop|pause|resume|scene|caption> [args...]");
  process.exit(1);
}

function sha256Base64(input) {
  return crypto.createHash("sha256").update(input).digest("base64");
}

function buildAuth(pass, salt, challenge) {
  const secret = sha256Base64(pass + salt);
  return sha256Base64(secret + challenge);
}

async function runObsRequests(requests) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    const results = [];
    let pendingIdx = 0;

    const timeout = setTimeout(() => {
      ws.close();
      reject(new Error(`Timed out connecting to OBS WebSocket at ${url}. Is OBS Studio running with WebSocket Server enabled (Tools -> WebSocket Server Settings)?`));
    }, 10000);

    ws.addEventListener("error", (err) => {
      clearTimeout(timeout);
      reject(new Error(`Failed to connect to OBS WebSocket at ${url}: ${err.message || "connection refused"}`));
    });

    ws.addEventListener("message", (event) => {
      const msg = JSON.parse(String(event.data));

      if (msg.op === 0) {
        // Hello -> Identify
        const identify = { rpcVersion: 1 };
        if (msg.d?.authentication) {
          if (!password) {
            clearTimeout(timeout);
            ws.close();
            reject(new Error("OBS WebSocket requires a password. Set OBS_WS_PASSWORD in your environment."));
            return;
          }
          identify.authentication = buildAuth(
            password,
            msg.d.authentication.salt,
            msg.d.authentication.challenge
          );
        }
        ws.send(JSON.stringify({ op: 1, d: identify }));
      } else if (msg.op === 2) {
        // Identified -> send first request
        sendNext();
      } else if (msg.op === 7) {
        // RequestResponse
        if (!msg.d?.requestStatus?.result) {
          clearTimeout(timeout);
          ws.close();
          reject(new Error(`OBS request '${msg.d?.requestType}' failed: ${msg.d?.requestStatus?.comment || msg.d?.requestStatus?.code}`));
          return;
        }
        results.push({ requestType: msg.d.requestType, data: msg.d.responseData || {} });
        pendingIdx++;
        if (pendingIdx < requests.length) {
          sendNext();
        } else {
          clearTimeout(timeout);
          ws.close();
          resolve(results);
        }
      }
    });

    function sendNext() {
      const req = requests[pendingIdx];
      ws.send(
        JSON.stringify({
          op: 6,
          d: {
            requestType: req.requestType,
            requestId: `req-${pendingIdx}`,
            requestData: req.requestData || {},
          },
        })
      );
    }
  });
}

try {
  let reqs = [];
  switch (command) {
    case "status":
      reqs = [
        { requestType: "GetVersion" },
        { requestType: "GetCurrentProgramScene" },
        { requestType: "GetRecordStatus" },
      ];
      break;
    case "start":
      reqs = [{ requestType: "StartRecord" }];
      break;
    case "stop":
      reqs = [{ requestType: "StopRecord" }];
      break;
    case "pause":
      reqs = [{ requestType: "PauseRecord" }];
      break;
    case "resume":
      reqs = [{ requestType: "ResumeRecord" }];
      break;
    case "scene":
      if (!args[0]) throw new Error("Missing scene name");
      reqs = [{ requestType: "SetCurrentProgramScene", requestData: { sceneName: args[0] } }];
      break;
    case "caption":
      if (!args[0]) throw new Error("Missing text source name");
      reqs = [
        {
          requestType: "SetInputSettings",
          requestData: {
            inputName: args[0],
            inputSettings: { text: args.slice(1).join(" ") },
            overlay: true,
          },
        },
      ];
      break;
    case "ensure-caption": {
      const sourceName = args[0] || "TutorialCaption";
      const initialText = args.slice(1).join(" ") || "";
      const [{ data: sceneData }, { data: videoData }, { data: inputsData }] = await runObsRequests([
        { requestType: "GetCurrentProgramScene" },
        { requestType: "GetVideoSettings" },
        { requestType: "GetInputList" },
      ]);
      const sceneName = sceneData.currentProgramSceneName;
      const baseW = videoData.baseWidth || 1920;
      const baseH = videoData.baseHeight || 1080;
      const exists = (inputsData.inputs || []).some((i) => i.inputName === sourceName);
      const textSettings = {
        text: initialText,
        font: { face: "Segoe UI", size: 42, style: "SemiBold", flags: 0 },
        color: 0xffffffff,
        bk_color: 0xff141418,
        bk_opacity: 82,
        outline: true,
        outline_size: 2,
        outline_color: 0xff000000,
        align: "center",
        valign: "bottom",
        extents: true,
        extents_cx: Math.round(baseW * 0.88),
        extents_cy: 110,
        extents_wrap: true,
      };
      if (!exists) {
        const [{ data: created }] = await runObsRequests([
          {
            requestType: "CreateInput",
            requestData: {
              sceneName,
              inputName: sourceName,
              inputKind: "text_gdiplus_v3",
              inputSettings: textSettings,
              sceneItemEnabled: true,
            },
          },
        ]);
        await runObsRequests([
          {
            requestType: "SetSceneItemTransform",
            requestData: {
              sceneName,
              sceneItemId: created.sceneItemId,
              sceneItemTransform: {
                positionX: Math.round(baseW * 0.06),
                positionY: Math.round(baseH - 135),
              },
            },
          },
        ]);
        console.log(JSON.stringify({ created: true, sceneName, sourceName, sceneItemId: created.sceneItemId }, null, 2));
      } else {
        await runObsRequests([
          {
            requestType: "SetInputSettings",
            requestData: {
              inputName: sourceName,
              inputSettings: { text: initialText },
              overlay: true,
            },
          },
        ]);
        console.log(JSON.stringify({ created: false, sceneName, sourceName, updated: true }, null, 2));
      }
      process.exit(0);
    }
    case "title-card": {
      const mode = args[0] || "show";
      const sourceName = "TutorialTitleCard";
      const text = args.slice(1).join(" ").replace(/\\n/g, "\n");
      const [{ data: sceneData }, { data: videoData }, { data: inputsData }] = await runObsRequests([
        { requestType: "GetCurrentProgramScene" },
        { requestType: "GetVideoSettings" },
        { requestType: "GetInputList" },
      ]);
      const sceneName = sceneData.currentProgramSceneName;
      const baseW = videoData.baseWidth || 1920;
      const baseH = videoData.baseHeight || 1080;
      const exists = (inputsData.inputs || []).some((i) => i.inputName === sourceName);
      if (mode === "hide") {
        if (exists) {
          const [{ data: itemData }] = await runObsRequests([
            { requestType: "GetSceneItemId", requestData: { sceneName, sourceName } },
          ]);
          await runObsRequests([
            { requestType: "SetSceneItemEnabled", requestData: { sceneName, sceneItemId: itemData.sceneItemId, sceneItemEnabled: false } },
          ]);
        }
        console.log(JSON.stringify({ hidden: true }, null, 2));
        process.exit(0);
      }
      const cardW = Math.round(baseW * 0.72);
      const cardH = Math.round(baseH * 0.48);
      const cardSettings = {
        text,
        font: { face: "Segoe UI", size: 46, style: "SemiBold", flags: 0 },
        color: 0xffffffff,
        bk_color: 0xff12101a,
        bk_opacity: 92,
        outline: true,
        outline_size: 2,
        outline_color: 0xff000000,
        align: "center",
        valign: "center",
        extents: true,
        extents_cx: cardW,
        extents_cy: cardH,
        extents_wrap: true,
      };
      let itemId;
      if (!exists) {
        const [{ data: created }] = await runObsRequests([
          {
            requestType: "CreateInput",
            requestData: { sceneName, inputName: sourceName, inputKind: "text_gdiplus_v3", inputSettings: cardSettings, sceneItemEnabled: true },
          },
        ]);
        itemId = created.sceneItemId;
      } else {
        const [{ data: itemData }] = await runObsRequests([
          { requestType: "GetSceneItemId", requestData: { sceneName, sourceName } },
        ]);
        itemId = itemData.sceneItemId;
        await runObsRequests([
          { requestType: "SetInputSettings", requestData: { inputName: sourceName, inputSettings: cardSettings, overlay: true } },
          { requestType: "SetSceneItemEnabled", requestData: { sceneName, sceneItemId: itemId, sceneItemEnabled: true } },
        ]);
      }
      await runObsRequests([
        {
          requestType: "SetSceneItemTransform",
          requestData: {
            sceneName,
            sceneItemId: itemId,
            sceneItemTransform: { positionX: Math.round((baseW - cardW) / 2), positionY: Math.round((baseH - cardH) / 2) },
          },
        },
      ]);
      console.log(JSON.stringify({ shown: true, sceneName, sourceName, sceneItemId: itemId }, null, 2));
      process.exit(0);
    }
    default:
      throw new Error(`Unknown command: ${command}`);
  }

  const out = await runObsRequests(reqs);
  console.log(JSON.stringify(out, null, 2));
} catch (err) {
  console.error(err.message);
  process.exit(1);
}
