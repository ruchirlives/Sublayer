---
name: make-tutorial
description: >-
  Automatically record a live tutorial video of OrchFlow / Sublayer using OBS Studio
  WebSocket control and the OrchFlow MCP desktop_* tools. Use when the user asks to
  record, create, or generate a tutorial video or demo of the app.
---

# Make Tutorial Video (OrchFlow MCP + OBS Studio)

Use this skill when the user asks to create or record a tutorial video of OrchFlow / Sublayer.

## Prerequisites
1. **OrchFlow / Sublayer desktop app** must be open so the `orchflow` MCP `desktop_*` tools can drive the live UI.
2. **OBS Studio** must be running with **Tools -> WebSocket Server Settings -> Enable WebSocket server** turned on (default port `4455`).
   - If authentication is enabled in OBS, `OBS_WS_PASSWORD` must be set in the environment (or passed inline).
   - Optional: set `OBS_WS_URL` if using a non-default port (default `ws://127.0.0.1:4455`).
   - Optional: add a Text (GDI+) source (e.g. `TutorialCaption`) in the active OBS scene for live step captions.

## OBS Controller Script
Run the bundled zero-dependency Node script at:
`.agents/skills/make-tutorial/scripts/obs_control.mjs`

Commands:
- `node .agents/skills/make-tutorial/scripts/obs_control.mjs status`
- `node .agents/skills/make-tutorial/scripts/obs_control.mjs start`
- `node .agents/skills/make-tutorial/scripts/obs_control.mjs stop`
- `node .agents/skills/make-tutorial/scripts/obs_control.mjs scene "<Scene Name>"`
- `node .agents/skills/make-tutorial/scripts/obs_control.mjs caption "<Text Source>" "<Text>"`

## Step-by-Step Procedure

### 1. Preflight Check
1. Call `desktop_state` (via `orchflow` MCP) to verify the desktop window is open and inspect the current project/nodes/viewport.
2. Run `node .agents/skills/make-tutorial/scripts/obs_control.mjs status` to verify OBS is reachable and not already recording.
3. If either check fails, stop and tell the user what needs to be opened or enabled.

### 2. Plan the Storyboard
Before starting the recording, outline a short, clear sequence of 4–8 steps:
- **Opening state**: starting project/graph and viewport settings (`desktop_open_project` or `desktop_apply_project`, `desktop_set_viewport`).
- **Each step**:
  - One clear UI change (`desktop_apply_project`, `desktop_select_node`, `desktop_pin_node`, or `desktop_set_viewport`).
  - Short caption text (if using an OBS caption source).
  - Hold duration (typically 3–5 seconds so the USD viewport finishes rendering and viewers can read the change).

### 3. Record Live
1. Set up the opening state in the desktop app so the recording starts cleanly.
2. Start OBS recording:
   `node .agents/skills/make-tutorial/scripts/obs_control.mjs start`
3. Pause 2 seconds on the opening frame.
4. For each storyboard step:
   - Apply the change using `desktop_apply_project` (with a descriptive `label` and `selectNodeId`), `desktop_select_node`, `desktop_pin_node`, or `desktop_set_viewport`.
   - If the user has a caption source, update it with `obs_control.mjs caption "<Source>" "<Step text>"`.
   - Wait 3–5 seconds (`schedule` timer or brief pause) so the viewer and viewport settle before the next step.
5. Stop OBS recording:
   `node .agents/skills/make-tutorial/scripts/obs_control.mjs stop`
   Note the returned `outputPath` from `StopRecord`.

### 4. Report Result
- Share the recorded video file path returned by OBS.
- Include a brief timestamped summary of the steps recorded (useful if the user wants to add voiceover or trim with `ffmpeg`).
